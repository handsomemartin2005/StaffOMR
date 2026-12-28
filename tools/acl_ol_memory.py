"""Support-only visual signature memory. Reuse the same page set without another gradient update."""
from collections import Counter
from pathlib import Path
import cv2, numpy as np, torch
from torch.nn import functional as F
from acl_ol_adapt_v2 import OUT,runtime,prepare_panels
from acl_cohorts import SEEDS,OL,D,load,save,sha
from acl_transfer import build,score,CLEF_BASES,predict_strip


def descriptor(im):
    # Suppress staff lines and tolerate a little antialiasing and staff drift.
    a=np.zeros((72,120),np.float32)
    w=min(120,im.shape[1])
    a[:,:w]=im[28:100,:w]/255.
    a=np.maximum(a-cv2.morphologyEx(a,cv2.MORPH_OPEN,np.ones((1,19),np.uint8)),0)
    return cv2.GaussianBlur(a,(5,5),.85)


def embed(arr,l,r):
    return F.normalize(arr[:,:,l:r].flatten(1),dim=1)


def retrieve(data,support,targets):
    entries,_=data.training(support)
    examples=[]
    for _,_,im,y in entries:
        valid=y[(y[:,2]==0)&(np.abs(y[:,8])<=7)]
        if not len(valid):continue
        base,key=map(int,valid[np.argmin(valid[:,0]),7:9])
        if base in CLEF_BASES:examples.append((descriptor(im),CLEF_BASES.index(base),key+7))
    assert examples
    ref=torch.tensor(np.stack([e[0] for e in examples]),device='cuda')
    staves=[((i,j),descriptor(im)) for i in targets for (_,j,im,_),_ in data.cache[i]]
    query=torch.tensor(np.stack([q for _,q in staves]),device='cuda')
    def nearest(l,r,col,n):
        a=embed(ref,l,r)
        sim=torch.stack([embed(query,l+s,r+s)@a.T for s in range(-3,4)]).amax(0)
        labels=torch.tensor([e[col] for e in examples],device='cuda')
        vals,ids=sim.topk(5,dim=1)
        probs=((vals*32).softmax(1)[:,:,None]*F.one_hot(labels[ids],n)).sum(1)
        strength=((vals[:,:1]-.42)/.38).clamp(0,1)
        return probs*strength
    c=nearest(4,33,1,len(CLEF_BASES))
    k=nearest(32,99,2,15)
    return {ij:(c[idx],k[idx]) for idx,(ij,_) in enumerate(staves)}


class Context:
    def __init__(self,model):
        self.original=model.pitch_distribution
        model.pitch_distribution=self.forward
    def forward(self,clef_logits,key_logits,local,gate,rows):
        return self.original(clef_logits+3.5*self.c,key_logits+5*self.k,local,gate,rows)


def predict(data,ids,model,memory):
    model.eval()
    context=Context(model)
    out={}
    for i in ids:
        out[i]=[]
        for (_,j,im,_),v in data.cache[i]:
            context.c,context.k=memory[i,j]
            out[i].extend([[conf,p,str(t),int(j),x,y,a] for conf,p,t,x,y,a in predict_strip(model,im,v[None])])
    return out


def run():
    data=runtime()
    main,extra=prepare_panels(data)
    dest=OUT/'memory'
    spec=dict(main=sha(D/'manifest.json'),rep=sha(D/'replication/manifest.json'),runner=sha(Path(__file__)),seeds=SEEDS,steps=[120,720],support=50)
    if (dest/'protocol.json').exists():assert spec==load(dest/'protocol.json')
    else:save(dest/'protocol.json',spec)
    for seed in SEEDS:
        ids=sum(data.man['supports'][OL][str(seed)][:50],[])
        memory=retrieve(data,ids,main+extra)
        for steps in spec['steps']:
            folder=dest/str(steps)/str(seed)
            if (folder/'result.json').exists():continue
            source=(D/'runs'/OL/f'{seed}_480' if steps==120 else OUT/'720_50_480'/'grammar'/OL/str(seed))/'grammar/shot50'
            meta=load(source/'result.json')
            assert ids==meta['train'] and meta['checkpoint']==sha(source/'selected.pt')
            model=build('grammar',seed)
            model.load_state_dict(torch.load(source/'selected.pt',map_location='cpu',weights_only=True)['model'])
            pred=predict(data,main+extra,model,memory)
            result=dict(source=meta['checkpoint'],support=ids,threshold=meta['threshold'],hashes={})
            for panel,items in [('main',main),('extra',extra)]:
                subset={i:pred[i] for i in items}
                total,pages=score(data.rows,subset,data.gold,meta['threshold'])
                assert total['reference']==(1798 if panel=='main' else 12976)
                save(folder/(panel+'.json'),subset)
                result['hashes'][panel]=sha(folder/(panel+'.json'))
                result[panel]=dict(total=total,pages=pages)
                print(seed,steps,panel,total,flush=True)
            save(folder/'result.json',result)

if __name__=='__main__':run()
