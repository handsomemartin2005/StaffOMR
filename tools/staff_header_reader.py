"""Frozen-candidate full-header experiment; shared by the panel and the image CLI."""
import cv2
import numpy as np
import torch
from staff_query_data import strips
from staff_query_glimpse import original_ink
from staff_query_model import CLEF_BASES,attrs_to_event
from staff_query_weak import inputs
from staff_query_accidental import AccidentalReader
from staff_full_header import DEST,KeyNet,native_crop,fit_canvas,keylog

MODES=("base","A","B","C")


class HeaderReader:
    def __init__(self,base):
        self.base=base
        self.base_selector=None
        self.old=AccidentalReader()
        self.net=KeyNet().cuda().eval()
        self.net.load_state_dict(torch.load(DEST/"head.pt",map_location="cuda",weights_only=True)["weights"])

    def header_values(self,im,g,raw,mem):
        crop,end=native_crop(raw,im,g)
        canvas,_=fit_canvas(crop,128,160)
        dyn=self.base.header([canvas]).mean(1).half().float()
        fixed=mem.mean(1).half().float()
        img,w=fit_canvas(crop,96,512)
        h=self.net(torch.as_tensor(img[None],device="cuda"),torch.tensor([w],device="cuda"))
        keys=[self.old.head.key(fixed),self.old.head.key(dyn),keylog(h)]
        count=abs(int(keys[-1].argmax())-7)
        slots=(h[3][0,:count].argmax(1)-3).tolist()
        weights=h[4][0,:,:count]
        xs=((weights*torch.arange(weights.shape[0],device="cuda")[:,None]).sum(0)*8/max(1,w)*end).tolist()
        return keys,dict(crop_end=end,native_width=crop.shape[1],canvas_width=w,
                         clef_base=CLEF_BASES[int(h[2].argmax())],slot_staff_steps=slots,slot_x=xs,
                         **{m:int(k.argmax())-7 for m,k in zip(MODES[1:],keys)})

    @torch.inference_mode()
    def image(self,path):
        gray=cv2.imread(str(path),0)
        scan=self.base.hand is not None and np.percentile(gray,75)<245
        domain="hand" if scan else "print"
        model,threshold=(self.base.hand,self.base.hand_threshold) if scan else (self.base.model,self.base.threshold)
        sec=strips(path,True,scan,with_warp=True)
        return self.sections(sec,original_ink(gray),model,threshold,domain)

    @torch.inference_mode()
    def sections(self,sec,raw,model,threshold,domain,header_images=None,capture_event_pitch=False):
        events={m:[] for m in MODES};headers=[]
        if not sec:return events,headers
        mem=self.base.header([s[0] for s in sec] if header_images is None else header_images)
        for j,(im,g) in enumerate(sec):
            d=inputs(model,im,mem[j:j+1],threshold,raw,g,j+1,len(sec))
            keys,info=self.header_values(im,g,raw,mem[j:j+1]);headers.append(info)
            if self.base_selector is not None:
                override=self.base_selector(raw,im,g,info)
                if override is not None:
                    d["old"][d["old"][:,0]==0,5]=CLEF_BASES.index(override)
            for start in range(0,len(d["xy"]),512):
                ix=slice(start,start+512)
                old=d["old"][ix];xy=d["xy"][ix]
                letter=(np.asarray(CLEF_BASES)[old[:,5]]+(80-xy[:,1])//4)%7
                letter=torch.as_tensor(letter,device="cuda")
                head=self.old.head
                wide=torch.as_tensor(d["wide"][ix],device="cuda")[:,None].float()/255
                loc=head.local(torch.cat([head.glyph(wide),torch.as_tensor(d["hidden"][ix],device="cuda").float(),
                    torch.nn.functional.one_hot(letter,7).float(),torch.as_tensor(d["geometry"][ix],device="cuda")],1))
                result=[old[:,4]]
                for key in keys:
                    prior=torch.einsum("k,nka->na",key.softmax(1)[0],head.keymap[:,letter,:].transpose(0,1))
                    prob,pred=((prior+.06).log()+loc).softmax(1).max(1)
                    result.append(np.where((prob.cpu().numpy()>=self.old.cuts[domain])&(old[:,0]==0),pred.cpu().numpy(),old[:,4]))
                for n,(x,y) in enumerate(xy):
                    for m,alters in zip(MODES,result):
                        a=old[n].tolist();a[4]=int(alters[n])
                        pitch,duration=attrs_to_event(a,int(y))
                        events[m].append(dict(staff=j+1,x=int(x),y=int(y),pitch=pitch,duration=str(duration),attributes=a,
                            confidence=float(d["score"][start+n]),kept=bool(d["kind"][start+n]==1)))
                        if capture_event_pitch and m == "C" and "joint_pitch" in d:
                            events[m][-1]["event_pitch"] = d["joint_pitch"][start+n]
                            events[m][-1]["event_logits"] = d["event_logits"][start+n]
        return events,headers
