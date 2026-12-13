"""Fit a single accidental readout using source pages only."""
import json
import numpy as np
import cv2
import torch
from torch.nn import functional as F
from staff_query_data import OUT,save
from staff_query_model import CLEF_BASES
from staff_query_accidental import AccidentalHead,PATH
from prepare_staff_weak import pages
from staff_query_weak import DEST


def load(domain,group):
    keys=["header","wide","hidden","geometry","letter","alter","key","kind","old","state"]
    result={k:[] for k in keys}
    names=json.loads((DEST/"source_split.json").read_text())[domain][group]
    for i,name in enumerate(names):
        with np.load(DEST/"cache"/domain/group/f"{i:04}.npz") as d:
            if not d.files:continue
            kind=d["kind"];t=d["target"];old=d["old"];xy=d["xy"]
            # Anchor runs end each staff block in the cached source generator.
            anchors=np.where(kind==2)[0]
            _,sections=pages(domain,name)
            key=np.full(len(kind),-1,int)
            offset=0;start=0
            for _,_,labels,_,_ in sections:
                if not len(labels):continue
                ids=anchors[offset:offset+len(labels)];offset+=len(ids);end=ids[-1]+1
                assert np.max(abs(xy[ids]-np.asarray(labels)[:,:2]))<=4.1
                key[start:end]=int(np.asarray(labels)[0,8])+7
                start=end
            assert offset==len(anchors)
            keep=(t[:,0]==0)&(t[:,4]>=0)&(t[:,5]>=0)&(key>=0)
            letter=(np.array(CLEF_BASES)[np.where(kind==2,t[:,5],old[:,5])]+(80-xy[:,1])//4-
                    np.where(kind==2,t[:,7]-2,0))%7
            values=dict(letter=letter,alter=t[:,4],key=key,kind=kind,old=old[:,4],state=d["state"])
            for k in keys:
                result[k].append(torch.as_tensor((values[k] if k in values else d[k])[keep],device="cuda"))
    return {k:torch.cat(v) for k,v in result.items()}


def forward(net,d,idx):
    return net(*[d[k][idx] for k in ("header","wide","hidden","geometry","letter")])


@torch.inference_mode()
def validate(net,d):
    chunks=[forward(net,d,slice(i,i+512))[0].softmax(1) for i in range(0,len(d["key"]),512)]
    conf,pred=torch.cat(chunks).max(1)
    weak=(d["kind"]==0)&(d["state"]==2)
    actual=d["kind"]!=2
    # Prioritize actual source weak peaks, then all matched source peaks as tie-breaker.
    options=[]
    for cut in (0.,.45,.6,.75,.9,1.01):
        selected=torch.where(conf>=cut,pred,d["old"])==d["alter"]
        options.append((int(selected[weak].sum()),int(selected[actual].sum()),cut))
    return max(options)


def train():
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(73421)
    domains=["hand","print"]
    data={d:load(d,"train") for d in domains}
    dev={d:load(d,"calib") for d in domains}
    net=AccidentalHead().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    pools={}
    for d,v in data.items():
        pools[d]=[torch.where(v["alter"]==a)[0] for a in (1,2,3)]
    best=None;curve=[]
    for step in range(1,901):
        loss=0.
        for dom,v in data.items():
            # Mix the source distribution with extra flat/natural/sharp examples.
            idx=torch.cat([torch.randint(len(v["key"]),(100,),device="cuda"),
                           *[p[torch.randint(len(p),(30,),device="cuda")] for p in pools[dom] if len(p)]])
            a,k=forward(net,v,idx)
            loss+=F.cross_entropy(a,v["alter"][idx].long())+.65*F.cross_entropy(k,v["key"][idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%150==0:
            st={d:validate(net,v) for d,v in dev.items()}
            score=(sum(i[0] for i in st.values()),sum(i[1] for i in st.values()))
            curve.append(dict(step=step,calib=st))
            if best is None or score>best:
                best=score
                torch.save(dict(weights=net.state_dict(),cuts={d:i[2] for d,i in st.items()},step=step),PATH)
            print(curve[-1],flush=True)
    save(PATH.with_suffix(".json"),dict(seed=73421,curve=curve,training_counts={d:len(v["key"]) for d,v in data.items()}))

if __name__=="__main__":train()
