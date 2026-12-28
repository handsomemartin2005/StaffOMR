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

@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    configure()
    data=rp.Data()
    print('encoder ready')
    main=data.man['tests'][OL]
    data.prepare(main)
    manifest=root/'outputs/ten_per_dataset/manifest.json'
    frozen=load(manifest)
    assert sorted((p['page'],r['image_sha256'],r['reference_sha256']) for p in frozen['pages'] if p['dataset']==OL for r in p['items'])==sorted((data.rows[i]['page'],data.rows[i]['image_sha256'],data.rows[i]['reference_sha256']) for i in main)
    dev=rp.cache(data,load(DEV)['dev30'])
    assert len(dev)==116 and len(main)==34
    support=sum(data.man['supports'][OL][str(SEED)][:5],[])
    source=data.man['folds'][OL]['train']['480']
    assert len(support)==14 and len(source)==480
    assert not {data.rows[i]['work'] for i in support}&{data.rows[i]['work'] for i in dev+main}
    data.training(source)
    data.training(support)
    results=[];pages=[]
    for k,mem,path,old,setting in [(5,support,DEST/'joint_rests/models/mixed5/dual/selected.pt',DEST/'joint_rests/scores.csv','vsm'),(0,source,folder('dual')/'selected.pt',SOURCE/'evaluation/scores.csv','vsm4')]:
        prev={r['panel']:r for r in csv.DictReader(old.open(encoding='utf-8-sig')) if r['arm']=='dual' and r['setting']==setting}
        assert sha(path)==prev['main']['checkpoint']
        net=model('dual',SEED)
        w=torch.load(path,map_location='cpu',weights_only=True)
        assert w['threshold']==.25
        net.load_state_dict(w['model'])
        original=net.pitch_distribution
        for panel,ids in [('main',main),('dev30',dev)]:
            banks=variants(data,mem,ids)
            baseline=retrieve(data,mem,ids)
            assert all(torch.equal(a,b) for ij in baseline for a,b in zip(baseline[ij],banks['current'][ij]))
            for name,bank in banks.items():
                net.pitch_distribution=original
                raw=rp.with_memory(net,data,ids,bank,k==0)[-1]
                m,p=rp.score(data.rows,raw,data.gold,.25)
                if name=='current':
                    if panel in prev:
                        for f in ['matches','reference','predicted','pitch_matches','duration_matches']:
                            assert m[f]==int(prev[panel][f]),(panel,k,m,f,prev[panel][f])
                    base=m;pp=p
                diff=m['event_f1']-base['event_f1']
                delta=[v['matches']-pp[i]['matches'] for i,v in p.items()]
                row=dict(pages=len(p),panel=panel,shots=k,views=4 if not k else 1,weight=name,**m,delta=diff,win=sum(v>0 for v in delta),loss=sum(v<0 for v in delta),same=delta.count(0),ckpt=sha(path),manifest=sha(manifest))
                results.append(row)
                pages.extend(dict(panel=panel,shots=k,weight=name,page=i,**v) for i,v in p.items())
                print(panel,k,name,m['matches'],m['predicted'],m['reference'],round(m['event_f1'],5),round(diff,5),row['win'],row['loss'])
                for filename,rows in [('scores',results),('pages',pages)]:
                    with (out/(filename+'.csv')).open('w',newline='',encoding='utf-8') as file:
                        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
                        writer.writeheader();writer.writerows(rows)
if __name__=='__main__':run()

