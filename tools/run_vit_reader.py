"""Train and evaluate a ViT-style header reader on the frozen 50-page support."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import acl_ol_header_fusion as hf
from acl_transfer import Data
from acl_cohorts import D, OL, load, save, sha
from staff_full_header import KeyNet as BaseKeyNet

class ViTKeyNet(BaseKeyNet):
    def __init__(self):
        super().__init__()
        layer=nn.TransformerEncoderLayer(d_model=288,nhead=8,dim_feedforward=576,dropout=0.0,activation='gelu',batch_first=True,norm_first=True)
        self.seq=nn.TransformerEncoder(layer, num_layers=2)
        self.project=nn.Linear(288,96)
    def forward(self,x,width):
        z=self.visual(x[:,None].float()/255)
        z=F.adaptive_avg_pool2d(z,(6,z.shape[3])).permute(0,3,1,2).flatten(2)
        z=self.project(self.seq(z))
        valid=torch.arange(z.shape[1],device=z.device)[None,:] < ((width[:,None]+7)//8)
        pooled=(z*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True)
        att=self.attn(z).masked_fill(~valid[:,:,None],-1e4).softmax(1)
        slots=torch.einsum('btk,btd->bkd',att,z)
        pos=self.pos.weight.view(7,16,96)
        y=torch.einsum('bkd,kyd->bky',slots,pos)+self.pos.bias.view(7,16)
        return self.sign(pooled),self.count(pooled),self.clef(pooled),y,att

def main():
    hf.KeyNet=ViTKeyNet
    torch.set_num_threads(2); torch.set_float32_matmul_precision("high"); data=Data(); main_ids,extra_ids=hf.prepare_panels(data); targets=main_ids+extra_ids
    seed=77142; support=sum(data.man['supports'][OL][str(seed)][:50],[])
    src=hf.OUT/'720_50_480/grammar'/OL/str(seed)/'grammar/shot50'; ck=load(src/'result.json')
    checkpoint=torch.load(src/'selected.pt',map_location='cpu',weights_only=True); threshold=checkpoint['threshold']
    dst=hf.DEST/str(seed)/'vit'; dst.mkdir(parents=True,exist_ok=True)
    x,y,used=hf.training_set(data,support)
    net,meta=hf.fit(x,y,seed,'vit',dst/'vit.pt')
    learned=hf.read(net,data,targets); votes=hf.retrieve(data,support,targets)
    model=hf.build('grammar',seed); model.load_state_dict(checkpoint['model']); model.eval()
    mem={ij:tuple(.5*a+.5*b for a,b in zip(votes[ij],learned[ij])) for ij in votes}
    preds=hf.predict(data,targets,model,mem); out={}
    for name,ids in [('main',main_ids),('extra',extra_ids)]:
        pred={i:preds[i] for i in ids}; total,pages=hf.score(data.rows,pred,data.gold,threshold)
        save(dst/(name+'.json'),pred); out[name]=dict(total=total,pages=pages,hash=sha(dst/(name+'.json'))); print(name,total['event_f1'],flush=True)
    save(dst/'result.json',dict(reader='ViT',checkpoint=ck,threshold=threshold,training=meta,results=out)); print('DONE',flush=True)
if __name__=='__main__':main()



