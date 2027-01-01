"""Matched EventNet transfer: train on sources only, then reset to the same checkpoint for each shot budget."""
import argparse,copy,csv,time,platform
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
import cv2,torch
from acl_cohorts import (D,ROOT,O,T,PRINT,OL,GS,DO,KO,MU,DE,SEEDS,SIZES,SHOTS,load,save,sha,validate)
from staff_query_model import EventNet, Headers, training_batch, loss_for, predict_strip, CLEF_BASES
from staff_query_data import strips
from staff_query_hand import read_page
from score_folds import counts,read,token

class Independent(EventNet):
    """Same logits, key supervision and CE; no key/letter -> accidental lookup at train or test."""
    def pitch_distribution(self,clef_logits,key_logits,local,gate,rows):
        return clef_logits.log_softmax(-1)[...,None]+local[:,None].clamp_min(1e-8).log()

def build(arm,seed):
    torch.manual_seed(seed)
    if arm=='dense':return EventNet().cuda()
    cls={'grammar':EventNet,'local':Independent}[arm]
    # Training uses the 1x staff tile as native input. Do the same at inference (not a 2x offset).
    return cls(phase_film=True,sparse_events=True,pitch_grammar=True,aligned_native=True).cuda()

CUTS=[.08,.12,.18,.25,.35,.45,.55,.65,.75]
STEPS=1200; EXTRA=120; BS=24
REVIEW=O/'staff_query_ten/selective_base/reference_consistency_audit.csv'
TOTAL={OL:1798,GS:884,KO:4482,DO:656,DE:4121,MU:1837}

def metrics(c):
    n=c['reference']+c['predicted'];return dict({k:c[k] for k in ("matches","predicted","reference","pitch_matches","duration_matches")},**{k+'_f1':200*c[v]/max(n,1) for k,v in [('event','matches'),('pitch','pitch_matches'),('duration','duration_matches')]})

def score(rows,pred,gold,threshold):
    groups=defaultdict(list);out=defaultdict(Counter)
    for i in pred:groups[rows[i]['page'] if rows[i]['dataset']==KO and rows[i]['test'] else i].append(i)
    for ids in groups.values():
        first=rows[ids[0]];assert len({rows[i]['reference'] for i in ids})==1
        p=Counter(token(e[1],e[2]) for i in ids for e in pred[i] if e[0]>=threshold)
        out[first['page']].update(counts(p,gold(ids[0])))
    return metrics(sum(out.values(),Counter())),{i:metrics(c) for i,c in out.items()}

class Data:
    def __init__(self):
        self.man=load(D/'manifest.json');self.rows=self.man['rows'];self.cache={};self.review=defaultdict(Counter)
        assert sha(O / "ten_per_dataset/manifest.json") == self.man["frozen"]
        if REVIEW.exists():
            assert sha(REVIEW) == self.man["reviewed"]
            with REVIEW.open(encoding="utf-8-sig") as fp:
                for row in csv.DictReader(fp):
                    if row["dataset"] == MU:
                        self.review[row["page"]][token(row["reviewed"], row["duration"])] += 1
        self.enc=Headers()
    @lru_cache(None)
    def gold(self,i):
        row = self.rows[i]
        if row["dataset"] == MU:
            if i not in self.review:
                raise FileNotFoundError(f"Reviewed MUSCIMA++ labels are required for {i}: {REVIEW}")
            return self.review[i]
        return read(ROOT / row["reference"])[0]
    def prepare(self,ids):
        missing=list(dict.fromkeys(i for i in ids if i not in self.cache));pending=[]
        for i in missing:
            r=self.rows[i];validate(r);entries=[]
            if r['dataset']==MU and not r['test']:
                entries=read_page(ROOT/r['reference'],use_c_line=True)
            elif r['dataset'] in (MU,DE):
                entries=[(i,j,im,np.empty((0,10))) for j,(im,_) in enumerate(strips(ROOT/r['image'],True,True,True))]
            else:
                path=ROOT/r['cache'];assert sha(path)==r['cache_sha256']
                with np.load(path) as npz:
                    for j in range(sum(k.startswith('im') for k in npz.files)):
                        lab=npz['labels'+str(j)]
                        if r['test']:assert not len(lab)
                        if r['dataset']==DO and len(lab):
                            # Native DoReMi coordinate export uses -100/0 placeholders. Never treat this as C major.
                            lab[:,8]=99
                            lab[(lab[:,6]<0)|(lab[:,6]>4),6]=-1
                        entries.append((i,j,npz['im'+str(j)],lab))
            self.cache[i]=[]
            for entry in entries:
                entry[3][:,1]=entry[3][:,1].clip(0,124);pending.append(entry)
        for n in range(0,len(pending),32):
            block=pending[n:n+32];vec=self.enc([e[2] for e in block]).clone()
            for e,v in zip(block,vec):self.cache[e[0]].append((e,v))
    def training(self,ids):
        assert len(set(ids))==len(ids) and not any(self.rows[i]['test'] for i in ids)
        self.prepare(ids);pairs=[p for i in ids for p in self.cache[i] if len(p[0][3])]
        entries=[p[0] for p in pairs];assert {r[0] for r in entries}==set(ids)
        return entries,torch.stack([p[1] for p in pairs])
    def predict(self,model,ids):
        model.eval();self.prepare(ids);pred={}
        for i in ids:
            pred[i]=[[conf,p,str(duration),int(j),x,y,att] for (_,j,im,_),v in self.cache[i]
                     for conf,p,duration,x,y,att in predict_strip(model,im,v[None])]
        return pred

def evaluate(data,model,threshold,targets,folder):
    result={}
    for d in targets:
        ids=data.man['tests'][d];pred=data.predict(model,ids)
        total,pages=score(data.rows,pred,data.gold,threshold)
        assert len(pages)==10 and total['reference']==TOTAL[d],(d,len(pages),total)
        save(folder/(d+'_predictions.json'),pred)
        result[d]=dict(total=total,pages=pages,inputs=len(ids),empty=sum(not any(e[0]>=threshold for e in es) for es in pred.values()))
    return result

def train(data,folder,arm,seed,train_ids,val,targets,steps,*,parent=None,mode='source'):
    if (folder/'result.json').exists():return
    folder.mkdir(parents=True,exist_ok=True);begin=time.monotonic();model=build(arm,seed)
    if parent:
        ck=torch.load(parent/'selected.pt',weights_only=True,map_location='cpu'); model.load_state_dict(ck['model'])
    entries,memory=data.training(train_ids)
    stream=seed+int(bool(parent))*10000;torch.manual_seed(stream);rng=np.random.default_rng(stream)
    lr=.00035 if parent else .0015
    opt=torch.optim.AdamW(model.parameters(),lr=lr);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr/12)
    meta=dict(arm=arm,seed=seed,mode=mode,train=train_ids,validation=val,targets=targets,updates=steps,batch=BS,lr=lr,
              staves=len(entries),locations=sum(len(e[3]) for e in entries),parent_sha256=sha(parent/'selected.pt') if parent else None,
              parameters=sum(p.numel() for p in model.parameters()),protocol_sha256=sha(folder.parents[3]/'protocol.json'))
    save(folder/'config.json',meta);print('BEGIN',folder,meta['locations'],flush=True)
    curve=[];losses=[];seen=set()
    # Explicit record of the crop/label stream for paired runs (no stochastic layers in either arm).
    import hashlib
    digest=hashlib.sha256()
    for step in range(1,steps+1):
        model.train();state=copy.deepcopy(rng.bit_generator.state)
        batch=training_batch(entries,memory,rng,n=BS,key_targets=True)
        while not batch[3].numel():
            state=copy.deepcopy(rng.bit_generator.state);batch=training_batch(entries,memory,rng,n=BS,key_targets=True)
        probe=np.random.default_rng(0);probe.bit_generator.state=state;idx=probe.integers(len(entries),size=BS)
        seen.update(entries[j][0] for j in idx);digest.update(idx.tobytes())
        loss=loss_for(model,batch);opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();sched.step();losses.append(float(loss.detach()))
        if step%200 and step!=steps:continue
        if parent:
            threshold=ck['threshold'];beststep=steps
            row=dict(step=step,loss=float(np.mean(losses)),threshold=threshold)
        else:
            valpred=data.predict(model,val)
            f,t=max((score(data.rows,valpred,data.gold,t)[0]['event_f1'],t) for t in CUTS)
            row=dict(step=step,loss=float(np.mean(losses)),val_event_f1=f,threshold=t)
            if step==steps:
                threshold=t;beststep=step
                weights=copy.deepcopy(model.state_dict());selected_seen=len(seen)
                save(folder/'selected_validation.json',valpred)
        curve.append(row);losses.clear();save(folder/'curve.json',curve);print(folder.name,row,flush=True)
    if steps>=EXTRA and mode!='continue':assert len(seen)==len(train_ids),(len(seen),len(train_ids))
    if not parent:model.load_state_dict(weights)
    torch.save(dict(model=model.state_dict(),threshold=threshold,step=beststep),folder/'selected.pt')
    result=evaluate(data,model,threshold,targets,folder)
    save(folder/'result.json',dict(**meta,selected=beststep,threshold=threshold,curve=curve,seen_inputs=len(seen) if parent else selected_seen,
                   sample_stream=digest.hexdigest(),checkpoint=sha(folder/'selected.pt'),results=result,seconds=time.monotonic()-begin))
    print('FINISH',str(folder),{k:round(v['total']['event_f1'],3) for k,v in result.items()},round(time.monotonic()-begin,2),flush=True)

def plan():
    for seed in SEEDS:
        for n in (480,120,240):
            for d in (OL,GS,MU,DO,KO):
                for arm in ('grammar','local','dense'):
                    yield seed,n,d,arm,'source'
                    if n==480 and d in (OL,GS,MU) and arm!='dense':
                        for k in [0]+SHOTS:yield seed,n,d,arm,'continue' if not k else 'shot'+str(k)

def path(base,job):
    s,n,d,arm,stage=job;return base/d/(str(s)+'_'+str(n))/arm/stage

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--shard',type=int,default=0);ap.add_argument('--parts',type=int,default=1);args=ap.parse_args()
    base=D/('pilot3' if args.smoke else 'runs');base.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
    hp=next((Path.home()/'.cache/huggingface/hub/models--facebook--dinov2-small/snapshots').iterdir())
    jobs=list(plan()) if not args.smoke else [(SEEDS[0],480,d,arm,stage) for d in [OL,MU,GS,DO,KO] for arm in (['grammar','local','dense'] if d==OL else ['grammar']) for stage in (['source','shot1'] if d in (OL,GS,MU) else ['source'])]
    protocol=dict(manifest=sha(D/'manifest.json'),device=torch.cuda.get_device_name(),torch=str(torch.__version__),python=platform.python_version(),encoder=sha(hp/'model.safetensors'),steps=STEPS if not args.smoke else 3,extra=EXTRA if not args.smoke else 2,
                  jobs=[list(j) for j in jobs],code={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'tools/acl_cohorts.py',ROOT/'tools/staff_query_model.py',ROOT/'tools/staff_query_data.py',ROOT/'tools/staff_query_hand.py',T/'score_folds.py',O/'external_comparison_v1/score.py']})
    if (base/'protocol.json').exists():assert load(base/'protocol.json')==protocol,'Protocol changed; use a new run directory'
    else:save(base/'protocol.json',protocol)
    data=Data()
    for job in jobs:
        seed,n,d,arm,stage=job
        if ((seed-SEEDS[0])*5+([OL,GS,MU,DO,KO].index(d)))%args.parts!=args.shard:continue
        folder=path(base,job);fold=data.man['folds'][d];ids=fold['train'][str(n)];parent=None
        if stage!='source':
            parent=folder.parent/'source';assert (parent/'result.json').exists()
            if stage!='continue':ids=sum(data.man['supports'][d][str(seed)][:int(stage[4:])],[])
        train(data,folder,arm,seed,ids,fold['val'] if not parent else [],fold['targets'],protocol['extra' if parent else 'steps'],parent=parent,mode=stage)
    print('QUEUE_COMPLETE',args.shard,flush=True)

if __name__=='__main__':

    main()
