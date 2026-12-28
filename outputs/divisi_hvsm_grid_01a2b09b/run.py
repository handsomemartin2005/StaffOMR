from pathlib import Path
import sys,csv,json,os
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'tools'))
os.environ['HF_HUB_OFFLINE']='1'
import torch,cv2,numpy as np
from torch.nn import functional as F
from acl_ol_memory import retrieve,descriptor,embed,CLEF_BASES
from eventnet_replay_dev import rp,model,SEED,DEST,DEV
from eventnet_source_rest_fit import folder,SOURCE
from acl_cohorts import OL,load,sha
from run_eventnet_dual import configure

def variants(data,support,targets):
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
        s=vals[:,:1]
        return dict(current=probs*strength,direct=probs*s,squared=probs*s.square(),fixed=probs)
    c=nearest(4,33,1,len(CLEF_BASES))
    k=nearest(32,99,2,15)
    return {key:{ij:(c[key][idx],k[key][idx]) for idx,(ij,_) in enumerate(staves)} for key in c}

from eventnet_replay_dev import SPEC
from eventnet_rest_fit import OUT
from evaluate_eventnet_dual import HEAD,KeyNet,training_set,read_headers,SHIFT,combine,predict_strip
from staff_query_model import attrs_to_event,WIDTH
from functools import lru_cache
from collections import Counter
from itertools import product
from acl_transfer import metrics
@lru_cache(None)
def pitch(c,y):
    return attrs_to_event([0,4,0,0,c%5,c//5,0],y)[0]

def infer(net,data,ids,banks,four):
    # All variants use identical candidate scores, geometry and duration fields.
    K=len(banks)
    orig=net.pitch_distribution
    attr=net.event_attributes
    def capture(features,indices,*args,**kwargs):
        nonlocal grid
        grid=indices
        return attr(features,indices,*args,**kwargs)
    def batched(c,k,loc,g,r):
        nonlocal joint
        def stretch(z):return z.repeat((K,)+(1,)*(z.ndim-1))
        outp=orig((c[None]+3.5*C[:,None]).flatten(0,1),(k[None]+5*B[:,None]).flatten(0,1),stretch(loc),stretch(g),stretch(r))
        joint=outp.flatten(1).argmax(1).view(K,len(c)).cpu().numpy()
        return outp[:len(c)]
    net.pitch_distribution=batched
    net.event_attributes=capture
    raw=[{} for _ in banks]
    for n,i in enumerate(ids):
        if n%150==0:print('systems',n,len(ids))
        for t in raw:t[i]=[]
        for (_,j,im,_),h in data.cache[i]:
            C,B=[torch.stack(z) for z in zip(*(bank[i,j] for bank in banks))]
            views=[[] for _ in banks]
            for s in SHIFT if four else (0,):
                image=np.pad(im,((0,0),(s,0))) if s else im
                grid=joint=None
                events=predict_strip(net,image,h[None])
                if not events:
                    for v in views:v.append([])
                    continue
                t,rr,col=grid.cpu().numpy().T
                xx=t*(WIDTH-64)+col*4-32
                J=joint[:,(xx>=0)&(xx<image.shape[1])]
                assert len(events)==J.shape[1]
                cache={}
                for a,v in enumerate(views):
                    key=J[a].tobytes()
                    if key not in cache:
                        ev=[]
                        for code,(conf,p,d,x,y,row) in zip(J[a],events):
                            if x<s: continue
                            label='R' if p=='R' else pitch(int(code),y)
                            if a==0:assert label==p
                            ev.append([conf,label,str(d),j,x-s,y,row])
                        cache[key]=ev
                    v.append(cache[key])
            merged={}
            for res,v in zip(raw,views):
                key=tuple(map(id,v))
                if key not in merged:merged[key]=combine(v) if four else v[0]
                res[i].extend(merged[key])
    net.pitch_distribution=orig
    net.event_attributes=attr
    return raw

def write(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
@torch.inference_mode()
def run():
    cv2.setNumThreads(1);configure()
    data=rp.Data()
    main=data.man['tests'][OL]
    manifest=root/'outputs/ten_per_dataset/manifest.json'
    assert sorted((p['page'],r['image_sha256'],r['reference_sha256']) for p in load(manifest)['pages'] if p['dataset']==OL for r in p['items'])==sorted((data.rows[i]['page'],data.rows[i]['image_sha256'],data.rows[i]['reference_sha256']) for i in main)
    groups=load(DEV)
    panels={p:groups[p] if p in groups else load(SPEC)['rows'] for p in ('dev30','dev70','dev120')}
    dev=[r for rows in panels.values() for r in rows]
    assert len({r['page'] for r in dev})==375 and len(dev)==1438
    fifty=sum(data.man['supports'][OL][str(SEED)][:50],[])
    assert not ({data.rows[i]['work'] for i in fifty+main}&{r['work'] for r in dev})
    five=sum(data.man['supports'][OL][str(SEED)][:5],[])
    source=data.man['folds'][OL]['train']['480']
    head=HEAD/str(SEED)
    meta=load(head/'training.json')
    assert meta['support']==fifty and meta['bigru']['hash']==sha(head/'bigru.pt')
    assert training_set(data,fifty)[2]==meta['used']
    reader=KeyNet().cuda()
    reader.load_state_dict(torch.load(head/'bigru.pt',map_location='cpu',weights_only=True))
    reader.eval()
    results=[];pages=[]
    for k,mem,path,old,setting in [(50,fifty,OUT/'models/target50/dual/selected.pt',OUT/'scores.csv','hvsm4'),(5,five,DEST/'joint_rests/models/mixed5/dual/selected.pt',DEST/'joint_rests/scores.csv','vsm'),(0,source,folder('dual')/'selected.pt',SOURCE/'evaluation/scores.csv','vsm4')]:
        prev={r['panel']:r for r in csv.DictReader(old.open(encoding='utf-8-sig')) if r['arm']=='dual' and r['setting']==setting}
        assert sha(path)==prev['main']['checkpoint']
        net=model('dual',SEED)
        w=torch.load(path,map_location='cpu',weights_only=True)
        assert w['threshold']==.25
        net.load_state_dict(w['model']);net.eval()
        for panel in [*panels,'main']:
            print(k,panel)
            if panel=='main':
                data.prepare(main);ids=main
            else:
                ids=[r['id'] for r in panels[panel]]
                if k==50: assert ids==rp.cache(data,panels[panel])
            v=variants(data,mem,ids)
            configs=list(product(v,[.5,0,.25,.75]))+[('current',1)] if k==50 else [(key,0) for key in v]
            if k==50:
                learned=read_headers(reader,data,ids)
                banks=[{ij:tuple((1-a)*x+a*y for x,y in zip(pair,learned[ij])) for ij,pair in v[key].items()} for key,a in configs]
            else:banks=list(v.values())
            ref=rp.header_memory(data,mem,ids,k==50)
            assert all(torch.equal(x,y) for ij in ref for x,y in zip(ref[ij],banks[0][ij]))
            raw=infer(net,data,ids,banks,k!=5)
            for ix,((name,a),pred) in enumerate(zip(configs,raw)):
                m,p=rp.score(data.rows,pred,data.gold,.25)
                if ix==0:
                    base=p
                    if panel in prev:
                        for f in ['matches','reference','predicted','pitch_matches','duration_matches']:
                            assert m[f]==int(prev[panel][f]),(panel,k,m,f,prev[panel][f])
                assert all(p[i]['predicted']==base[i]['predicted'] for i in p)
                hdr=dict(shots=k,panel=panel,weight=name if a!=1 else 'none',alpha=a)
                results.append(dict(**hdr,pages=len(p),**m,checkpoint=sha(path)))
                pages.extend(dict(**hdr,page=i,**z) for i,z in p.items())
            write('scores',results);write('pages',pages)
            print('baseline',k,panel,results[-len(configs)]['event_f1'])
            if panel=='dev120':
                agg=[]
                for r in results[-len(configs):]:
                    counts=Counter()
                    for z in results:
                        if z['shots']==k and z['weight']==r['weight'] and z['alpha']==r['alpha'] and z['panel'].startswith('dev'):
                            counts.update({f:z[f] for f in ['matches','predicted','reference','pitch_matches','duration_matches']})
                    agg.append(dict(shots=k,weight=r['weight'],alpha=r['alpha'],**metrics(counts)))
                write('dev375_'+str(k),agg)
                print('dev pick',max(agg,key=lambda a:a['event_f1']))
if __name__=='__main__':run()

