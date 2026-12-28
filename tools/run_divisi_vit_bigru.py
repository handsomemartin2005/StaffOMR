"""Change only the visual stem of the 50-page header reader. Keep its BiGRU."""
from pathlib import Path
import torch
from torch import nn
import cv2
import acl_ol_header_fusion as hf
from acl_transfer import Data
from acl_cohorts import D,ROOT,OL,load,save,sha
from staff_full_header import KeyNet
from report_divisi_ablations import add

class PatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch=nn.Conv2d(1,48,kernel_size=8,stride=8)
        self.position=nn.Parameter(torch.empty(1,12*16,48))
        nn.init.trunc_normal_(self.position,std=.02)
        block=nn.TransformerEncoderLayer(d_model=48,nhead=4,dim_feedforward=192,
            dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(block,num_layers=2,norm=nn.LayerNorm(48),enable_nested_tensor=False)
    def forward(self,x):
        z=self.patch(x)
        assert z.shape[1:]==(48,12,16)
        hidden=self.encoder(z.flatten(2).transpose(1,2)+self.position)
        return hidden.transpose(1,2).reshape_as(z).contiguous()

class ViTBiGRU(KeyNet):
    def __init__(self):
        super().__init__()
        self.visual=PatchEncoder()
        assert isinstance(self.seq,nn.GRU) and self.seq.bidirectional

def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    seed=77142
    top=hf.DEST/str(seed)
    dest=top/'vit_bigru'
    data=Data()
    main_ids,extra_ids=hf.prepare_panels(data)
    targets=main_ids+extra_ids
    src=hf.OUT/'720_50_480/grammar'/OL/str(seed)/'grammar/shot50'
    support=sum(data.man['supports'][OL][str(seed)][:50],[])
    x,y,used=hf.training_set(data,support)
    cfg=load(top/'training.json')
    assert cfg['support']==support and cfg['used']==used
    assert len(support)==184 and hf.STEPS==500 and not set(support)&set(targets)
    ck=load(src/'result.json')
    assert ck['checkpoint']==sha(src/'selected.pt')
    state=torch.load(src/'selected.pt',map_location='cpu',weights_only=True)
    threshold=state['threshold']
    proto=dict(seed=seed,driver=sha(Path(__file__)),support=support,used=used,
               baseline=sha(top/'training.json'),frozen=data.man['frozen'],model=ck['checkpoint'],
               steps=hf.STEPS,header=sha(ROOT/'tools/acl_ol_header_fusion.py'),threshold=threshold,
               patch=8,width=48,heads=4,layers=2,aggregation='mean')
    if (dest/'protocol.json').exists():assert load(dest/'protocol.json')==proto
    else:save(dest/'protocol.json',proto)
    hf.KeyNet=ViTBiGRU
    path=dest/'vit_bigru.pt'
    if not (dest/'training.json').exists():
        net,meta=hf.fit(x,y,seed,'vit_bigru',path)
        save(dest/'training.json',meta)
    else:
        meta=load(dest/'training.json')
        assert sha(path)==meta['hash']
        net=ViTBiGRU().cuda().eval()
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    learned=hf.read(net,data,targets)
    votes=hf.retrieve(data,support,targets)
    model=hf.build('grammar',seed)
    model.load_state_dict(state['model'])
    model.eval()
    bank={key:tuple(.5*a+.5*b for a,b in zip(votes[key],learned[key])) for key in votes}
    preds=hf.predict(data,targets,model,bank)
    out={}
    for panel,ids,pages,refs in [('main',main_ids,10,1798),('extra',extra_ids,50,12976)]:
        pred={i:preds[i] for i in ids}
        totals,by_page=hf.score(data.rows,pred,data.gold,threshold)
        assert len(by_page)==pages and totals['reference']==refs
        assert abs(add(by_page.values())['event_f1']-totals['event_f1'])<1e-9
        save(dest/(panel+'.json'),pred)
        out[panel]=dict(total=totals,pages=by_page,hash=sha(dest/(panel+'.json')))
        print(panel,totals,flush=True)
    save(dest/'result.json',dict(reader='ViT-BiGRU',protocol=sha(dest/'protocol.json'),training=meta,results=out))

if __name__=='__main__':main()
