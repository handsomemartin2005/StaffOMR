"""Audit the coordinate signal without test predictions. Compare center ink with a horizontal shift."""
from acl_cohorts import D,S,ROOT,load,save,OL,GS,DO,KO,SEEDS,sha
from collections import defaultdict
import numpy as np,cv2

def evidence(im,lab):
    pts=lab[lab[:,2]==0,:2].astype(int);x=pts[:,0].clip(3,im.shape[1]-4);y=pts[:,1].clip(3,im.shape[0]-4)
    smooth=cv2.blur(im,(5,5));peak=cv2.dilate(im,np.ones((7,7),np.uint8))
    return np.stack([smooth[y,x],smooth[y,(x+51)%im.shape[1]],peak[y,x]<50],axis=1)

def run():
    doc=load(D/'manifest.json');rows=doc['rows'];report={};demo=[]
    for d in [GS,OL,DO,KO]:
        groups={'source':sorted({i for f in doc['folds'].values() for i in f['train']['480'] if rows[i]['dataset']==d})}
        if d in doc['supports']:
            for seed in SEEDS:groups[str(seed)]=sum(doc['supports'][d][str(seed)],[])
        for name,ids in groups.items():
            vals=[]
            for i in ids:
                p=ROOT/rows[i]['cache'];assert sha(p)==rows[i]['cache_sha256']
                with np.load(p) as f:
                    for j in range(sum(k.startswith('im') for k in f.files)):
                        im=f['im'+str(j)];lab=f['labels'+str(j)];vals.append(evidence(im,lab))
                        if name=='77141' and d==GS and len(demo)<6:
                            view=cv2.cvtColor(255-im,cv2.COLOR_GRAY2BGR)
                            for x,y in lab[:,:2]:cv2.circle(view,(int(x),int(y)),5,(0,0,255),1)
                            demo.append(cv2.resize(view,(1152,128)))
            arr=np.concatenate(vals);center,shift,blank=arr.mean(0)
            report[d+'_'+name]=dict(inputs=len(ids),notes=len(arr),center=center,shift=shift,blank_fraction=blank)
            print(d,name,len(ids),len(arr),*[round(x,3) for x in (center,shift,blank)])
    save(D/'coordinate_audit.json',report);cv2.imwrite(str(D/'gs_alignment_check.png'),np.vstack(demo))
if __name__=='__main__':run()
