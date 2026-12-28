"""Set decoding, differentiable glyph reconstruction and two-view consistency."""
import math
import random
import time
from collections import Counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from score_cycle_data import OUT, ROOT, SEED, manifest, save
from score_cycle_features import DURS

SIZES = dict(exists=2, pitch=64, alter=5, dur=len(DURS), stem=3, beam=4, bar=16, onset=128, voice=9)
LABELS = {"pitch":2,"alter":3,"dur":4,"stem":5,"beam":6,"bar":7,"onset":8,"voice":9}
VARIANTS = ["graph", "reconstruction", "full"]


def files(rows):
    items = []
    for row in rows:
        with np.load(OUT/"features"/(row["name"]+".npz")) as data:
            items.append({k: torch.from_numpy(data[k].copy()) for k in data.files})
    return items


def batch(items):
    valid = nn.utils.rnn.pad_sequence([torch.ones(len(x["features"]),dtype=torch.bool) for x in items],batch_first=True)
    def pad(key):
        return nn.utils.rnn.pad_sequence([x[key] for x in items],batch_first=True).cuda()
    return pad("features"), pad("patches").float()/255, pad("priors"), valid.cuda()


def glyphs():
    y,x = torch.meshgrid((torch.arange(32)-15.5)*9/32,(torch.arange(24)-11.5)*5/24,indexing="ij")
    ellipse = ((x+.22*y)/.66)**2+(y/.40)**2
    filled = torch.sigmoid(7*(1-ellipse))
    opened = filled * torch.sigmoid(8*(ellipse-.35))
    def line(dist, width):
        return torch.sigmoid((width-dist)*14)
    stem = line(abs(x-.52),.10)*(y<0)*(y>-3.5)
    bar = line(abs(y+3.35),.23)*(x>.46)
    second = line(abs(y+2.7),.19)*(x>.46)
    sharp = torch.maximum(line(abs(abs(x+1.55)-.19),.07)*(abs(y)<.85),
                          line(abs(abs(y+.13*(x+1.55))-.28),.075)*(abs(x+1.55)<.48))
    rest = torch.maximum(line(abs(x-.25*torch.sin(4*y)),.15)*(abs(y)<1.0),
                         line(abs(y-.7),.12)*(x>-.3)*(x<.2))
    return torch.stack((filled,opened,stem,stem.flip((0,1)),bar,bar.flip((0,1)),second,second.flip((0,1)),sharp,rest))


class Decoder(nn.Module):
    def __init__(self, features, variant):
        super().__init__()
        self.variant = variant
        self.encoder = nn.Sequential(nn.Conv2d(1,8,3,2,1), nn.GELU(), nn.Conv2d(8,16,3,2,1),
                                     nn.GELU(), nn.AdaptiveAvgPool2d((4,3)), nn.Flatten(), nn.Linear(192,32))
        self.input = nn.Linear(features+32,64)
        layer = nn.TransformerEncoderLayer(64,4,128,dropout=0,batch_first=True,activation="gelu")
        self.graph = nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.heads = nn.ModuleDict({k:nn.Linear(64,v) for k,v in SIZES.items()})
        self.edge = nn.Linear(64,16)
        self.refine = nn.Sequential(nn.Linear(64+32,64),nn.GELU(),nn.Linear(64,64))
        self.register_buffer("glyphs",glyphs())
        self.register_buffer("pitch_values",torch.arange(63))
        self.register_buffer("dur_values",torch.tensor([float(d) for d in DURS]))

    def readout(self,h,priors,features):
        out = {k:head(h) for k,head in self.heads.items()}
        dist = abs(priors[...,None]-self.pitch_values)
        bias = -(.85*dist).clamp(max=8)
        rest = torch.where(features[...,9:10]>.5, .8,-3.)
        out["pitch"] = out["pitch"]+torch.cat([bias,rest],-1)
        edge = F.normalize(self.edge(h),dim=-1)
        out["edge"] = (edge @ edge.transpose(-1,-2))*4-2
        return out

    def render(self,out,priors,features):
        prob = {k:out[k].softmax(-1) for k in SIZES}
        note = 1-prob["pitch"][...,63]
        dur = prob["dur"]
        opened = dur[...,self.dur_values>=2].sum(-1)
        short = dur[...,(self.dur_values>0)&(self.dur_values<1)].sum(-1)
        beam = (1-prob["beam"][...,0])*short
        stem_up,stem_down = prob["stem"][...,1],prob["stem"][...,2]
        weights = torch.stack([note*(1-opened), note*opened, note*stem_up, note*stem_down,
                               note*stem_up*beam, note*stem_down*beam,
                               note*stem_up*prob["beam"][...,2:].sum(-1)*short,
                               note*stem_down*prob["beam"][...,2:].sum(-1)*short,
                               note*(1-prob["alter"][...,2]),1-note],-1)
        ink = (weights @ self.glyphs.flatten(1)).unflatten(-1,(32,24)).clamp(0,1)
        # Marginalize upward/downward pitch offsets relative to the image anchor.
        pitched = prob["pitch"][...,:63]
        delta = self.pitch_values-priors[...,None]
        up = (pitched*(delta>0)).sum(-1)[...,None,None]
        down = (pitched*(delta<0)).sum(-1)[...,None,None]
        ink = (1-up-down)*ink+up*ink.roll(-2,-2)+down*ink.roll(2,-2)
        ink = ink*prob["exists"][...,1,None,None]
        y = (torch.arange(32,device=ink.device)-15.5)*9/32
        pos = features[...,3,None]*6-y
        staff = torch.exp(-((pos-pos.round())/.10)**2)*(pos>-.2)*(pos<4.2)
        return torch.maximum(ink,staff[...,None]*.8)

    def encode(self,patch):
        return self.encoder(patch.reshape(-1,1,32,24)).reshape(*patch.shape[:2],32)

    def forward(self,f,patch,priors,valid):
        h = self.input(torch.cat([f,self.encode(patch)],-1))
        if self.variant != "independent":
            h = self.graph(h,src_key_padding_mask=~valid)
        first = self.readout(h,priors,f)
        if self.variant in ("independent","graph"):
            return first, None, None
        rendered = self.render(first,priors,f)
        correction = self.refine(torch.cat([h,self.encode(patch-rendered)],-1))
        final = self.readout(h+correction,priors,f)
        return final, self.render(final,priors,f), first


def assign(out,f,priors,items):
    pairs = []
    for b,item in enumerate(items):
        t = item["target"].cuda()
        n = len(item["features"])
        pitch = t[:,2].long()
        is_rest = (pitch==63).float()
        geometry = 14*abs(f[b,:n,0,None]-t[:,0])+1.5*abs(f[b,:n,2,None]*3-t[:,1])
        geometry += .32*(priors[b,:n,None]-pitch).abs().clamp(max=12)*(1-is_rest)
        geometry += 2*abs(f[b,:n,9,None]-is_rest)
        posterior = out["pitch"][b,:n].log_softmax(-1)[:,pitch]
        dur = out["dur"][b,:n].log_softmax(-1)[:,t[:,4].long()]
        cost = geometry-.3*posterior-.15*dur-.3*out["exists"][b,:n].softmax(-1)[:,1,None]
        i,j = linear_sum_assignment(cost.detach().cpu().numpy())
        pairs.append((b,torch.as_tensor(i,device="cuda"),t[j]))
    return pairs


def supervised(out,pairs,valid):
    existence = torch.zeros_like(valid,dtype=torch.long)
    rows,targets = [], []
    edge_loss = []
    for b,indices,target in pairs:
        existence[b,indices]=1
        rows.append(torch.stack([torch.full_like(indices,b),indices]))
        targets.append(target.long())
        # Shared onset in the same measure, voice and staff supplies labeled chord edges.
        same = (target[:,None,[1,7,8,9]]==target[None,:,[1,7,8,9]]).all(-1)
        local = (abs(target[:,None,0]-target[None,:,0])<.10).triu(1)
        if local.any():
            logits = out["edge"][b][indices[:,None],indices]
            edge_loss.append(F.binary_cross_entropy_with_logits(logits[local],same[local].float()))
    b,i = torch.cat(rows,1)
    t = torch.cat(targets,0)
    loss = F.cross_entropy(out["exists"][valid],existence[valid])
    cardinality = (out["exists"].softmax(-1)[...,1]*valid).sum(1)
    counts = torch.tensor([len(x[2]) for x in pairs],device=cardinality.device)
    loss += .4*((cardinality-counts).abs()/counts.clamp(min=1)).mean()
    for key,weight in dict(pitch=1.,alter=.5,dur=1.,stem=.28,beam=.32,bar=.20,onset=.16,voice=.14).items():
        loss += weight*F.cross_entropy(out[key][b,i],t[:,LABELS[key]])
    return loss+.1*torch.stack(edge_loss).mean() if edge_loss else loss


def augment(patch):
    blur = F.avg_pool2d(patch.flatten(0,1)[:,None],3,1,1).reshape_as(patch)
    weight = torch.rand((*patch.shape[:1],1,1,1), device=patch.device)*.55
    gain = .65+.55*torch.rand_like(weight)
    return (((1-weight)*patch+weight*blur)*gain+torch.randn_like(patch)*.045).clamp(0,1)


def consistency(a,b,valid):
    loss = 0
    for key in SIZES:
        pa,pb = a[key][valid].softmax(-1), b[key][valid].softmax(-1)
        loss += F.mse_loss(pa,pb)*pa.shape[-1]
    na = (a["exists"].softmax(-1)[...,1]*valid).sum(1)
    nb = (b["exists"].softmax(-1)[...,1]*valid).sum(1)
    pair = valid[:,None,:]&valid[:,:,None]
    return loss+((na-nb)/valid.sum(1)).square().mean()+F.mse_loss(a["edge"][pair].sigmoid(),b["edge"][pair].sigmoid())


def visual_loss(rendered,observed,valid):
    def descriptors(x):
        x = x[valid].unsqueeze(1)
        pooled = F.avg_pool2d(x,4,4)
        return [pooled,pooled.diff(dim=-2),pooled.diff(dim=-1)]
    return sum(F.smooth_l1_loss(a,b,beta=.12) for a,b in zip(descriptors(rendered),descriptors(observed)))


@torch.no_grad()
def validation(model,data):
    model.eval()
    results = {t:[0,0,0] for t in [.35,.50,.65]}
    for offset in range(0,len(data),4):
        items = data[offset:offset+4]
        args = batch(items)
        pred,_,_ = model(*args)
        scores = pred["exists"].softmax(-1)[...,1].cpu().numpy()
        labels = torch.stack([pred[k].argmax(-1) for k in ("pitch","alter","dur")],-1).cpu().numpy()
        for j,item in enumerate(items):
            gold = item["target"][:,[2,3,4]].int().numpy()
            gold[gold[:,0]==63,1]=2
            for t,stat in results.items():
                n = len(item["features"])
                p = labels[j,:n][scores[j,:n]>=t].copy()
                p[p[:,0]==63,1]=2
                stat[0]+=sum((Counter(map(tuple,p)) & Counter(map(tuple,gold))).values())
                stat[1]+=len(p)
                stat[2]+=len(gold)
    return max((2*m/max(1,p+g),t) for t,(m,p,g) in results.items())


def train(variants=VARIANTS):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    splits = manifest()
    data,dev = files(splits["train"]),files(splits["validation"])
    for variant in variants:
        torch.manual_seed(SEED)
        rng = random.Random(SEED)
        model = Decoder(data[0]["features"].shape[1],variant).cuda()
        opt = torch.optim.AdamW(model.parameters(),lr=.0015)
        log,best = [],-1.
        for epoch in range(12):
            begin = time.perf_counter()
            order = list(range(len(data)))
            rng.shuffle(order)
            model.train()
            total = 0.
            for start in range(0,len(order),6):
                items = [data[i] for i in order[start:start+6]]
                f,patch,priors,valid = batch(items)
                pred,rendered,first = model(f,patch,priors,valid)
                pairs = assign(pred,f,priors,items)
                loss = supervised(pred,pairs,valid)
                if rendered is not None:
                    loss = loss+.25*supervised(first,pairs,valid)+.7*visual_loss(rendered,patch,valid)
                if variant=="full":
                    alt,_,_ = model(f,augment(patch),priors,valid)
                    loss = loss+.45*consistency(pred,alt,valid)+.15*supervised(alt,pairs,valid)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
                total += float(loss.detach())
            score,threshold = validation(model,dev)
            if score>best:
                best = score
                torch.save(dict(model=model.state_dict(),epoch=epoch+1,threshold=threshold,
                                dev_f1=score,features=f.shape[-1],variant=variant),OUT/(variant+".pt"))
            log.append(dict(epoch=epoch+1,loss=total/math.ceil(len(order)/6),val_f1=score,
                            threshold=threshold,seconds=time.perf_counter()-begin))
            save(OUT/(variant+"_training.json"),log)
            print(variant, epoch+1,round(score,4),round(log[-1]["seconds"],1),flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=["independent",*VARIANTS], default=["independent",*VARIANTS])
    train(parser.parse_args().variants)
