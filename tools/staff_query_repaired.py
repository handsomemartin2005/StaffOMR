"""Image-only routing and the versioned full-header recognition path."""
import json
import cv2
import numpy as np
import torch
from staff_query_data import OUT,CORPUS,ROOT,strips,split,save
from staff_query_glimpse import original_ink
from staff_header_reader import HeaderReader
from staff_query_evaluate import Transcriber
from staff_query_model import EventNet, Headers
from sklearn.linear_model import LogisticRegression

DEST=OUT/"repair_v1"


def features(encoder,sections):
    patches=[]
    for i in np.unique(np.linspace(0,len(sections)-1,min(len(sections),4)).astype(int)):
        im=sections[i][0]
        for f in (.28,.65):
            start=round(max(0,im.shape[1]-160)*f)
            patches.append(im[:,start:start+160])
    return encoder(patches).mean((0,1)).cpu().numpy() if patches else np.zeros(384)


def train():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    net=Headers()
    hand=json.loads((OUT/"hand_split.json").read_bytes())
    m=json.loads((OUT/"all_local_test/manifest.json").read_bytes())
    files={r["sample"]:ROOT/r["image"] for r in m if r["dataset"]=="MUSCIMA++"}
    records=[]
    for split_name in ("train","validation"):
        # At most two source systems per work, and no work shared with validation.
        used={}
        for n in split()[split_name]:
            w=n.split("/")[1]
            if used.get(w,0)>=2:continue
            used[w]=used.get(w,0)+1
            records.append((split_name,0,n,CORPUS/(n+".png")))
            if sum(used.values())>=240:break
        records.extend((split_name,1,n,files[n]) for n in hand[split_name])
    vectors=[features(net,strips(p,True,False)) for _,_,_,p in records]
    x=np.asarray(vectors)
    y=np.asarray([v[1] for v in records])
    tr=np.asarray([v[0]=="train" for v in records])
    clf=LogisticRegression(class_weight="balanced",C=1,max_iter=500,random_state=182)
    clf.fit(x[tr],y[tr])
    score=clf.predict(x)
    save(DEST/"router.json",dict(weight=clf.coef_[0].tolist(),bias=float(clf.intercept_[0]),
         sources=[dict(split=s,hand=h,name=n,correct=int(p==h)) for (s,h,n,_),p in zip(records,score)]))
    for k in (0,1):
        sel=(~tr)&(y==k);print(k,int((score[sel]==y[sel]).sum()),int(sel.sum()))


class RepairedReader:
    def __init__(self,print_name="print",hand_name="hand",print_checkpoint=None):
        self.reader=HeaderReader(Transcriber())
        self.base=self.reader.base
        for domain,name,model in [("print",print_name,self.base.model),("hand",hand_name,self.base.hand)]:
            if name:
                d=torch.load(DEST/(name+".pt"),weights_only=True,map_location="cuda")
                model.load_state_dict(d["model"])
                setattr(self.base,"threshold" if domain=="print" else "hand_threshold",d["threshold"])
        if print_checkpoint is not None:
            state = torch.load(print_checkpoint, weights_only=True, map_location="cpu")
            self.base.model = EventNet(**state["options"]).cuda().eval()
            self.base.model.load_state_dict(state["model"])
            self.base.threshold = state["threshold"]
        router=json.loads((DEST/"router.json").read_bytes())
        self.weight=np.asarray(router["weight"]);self.bias=router["bias"]

    def route(self,sec):
        v=float(features(self.base.header,sec)@self.weight+self.bias)
        return float(1/(1+np.exp(-np.clip(v,-60,60))))

    def read(self,path,expert=None,track=None,threshold=None,alter_domain=None,*,anchor_header=True,expand_bounds=False,
             include_weak=False,capture_event_pitch=False):
        gray=cv2.imread(str(path),0)
        sec=strips(path,True,False,with_warp=True)
        prob=self.route(sec) if expert is None else None
        hand=prob>=.5 if expert is None else expert=="hand"
        if track is None:track=hand
        expand_bounds=expand_bounds and hand
        original=sec
        if track or expand_bounds:
            sec=strips(path,True,track,with_warp=True,expand_bounds=expand_bounds)
        header_images=None
        if hand and anchor_header and (track or expand_bounds):
            header_images=[]
            for (native,(staff_origin_x,_,_,_)),(_,geometry) in zip(original,sec,strict=True):
                left,_,scale,warp=geometry
                patch=native[:,:160]
                if warp is not None:
                    # Sample on the original horizontal phase; keep the event strip's vertical warp.
                    xx,yy=np.meshgrid(np.arange(patch.shape[1],dtype=np.float32),
                                      np.arange(patch.shape[0],dtype=np.float32))
                    offset=(staff_origin_x-left)*scale
                    dy=np.interp(offset+xx[0],np.arange(len(warp)),warp).astype(np.float32)
                    if dy.any():
                        patch=cv2.remap(patch,xx,yy+dy,cv2.INTER_LINEAR)
                header_images.append(patch)
        if threshold is None:threshold=self.base.hand_threshold if hand else self.base.threshold
        out,h=self.reader.sections(sec,original_ink(gray),self.base.hand if hand else self.base.model,threshold,alter_domain or ("hand" if hand else "print"),header_images=header_images,capture_event_pitch=capture_event_pitch)
        for info,(native,original_geometry),(event,geometry) in zip(h,original,sec,strict=True):
            anchored=header_images is not None
            info.update(staff_origin_x=original_geometry[0],event_left_x=geometry[0],
                        header_origin_x=original_geometry[0] if anchored else geometry[0],
                        header_valid_width=min(160,(native if anchored else event).shape[1]),
                        scale=geometry[2],staff_mid_y=geometry[1])
        return (out["C"] if include_weak else [e for e in out["C"] if e["kept"]]),h,prob


if __name__=="__main__":train()
