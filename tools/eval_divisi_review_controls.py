"""Evaluate newly trained ablations on the frozen ten-page OLiMPiC panel."""
from pathlib import Path
import cv2,torch
import divisi_same_encoder as hom
import divisi_review_train as review
from divisi_same_encoder import rp,save,load,sha,SEED
from eval_divisi_same_encoder import panels
from run_eventnet_dual import configure
from eventnet_rest_eval import tally
import evaluate_eventnet_dual as inference
from staff_query_model import predict_strip as original_predict_strip, header
OUT=hom.OUT/"review_controls/evaluation"
ARMS=("no_attention","no_header","random_dino","cnn_header")

def raw_header_predict(model,im,mem,*args,**kwargs):
 raw=torch.as_tensor(header(im),device="cuda")[None].float()/255
 return original_predict_strip(model,im,raw,*args,**kwargs)
def main():
 configure();cv2.setNumThreads(1);torch.set_num_threads(2)
 data=rp.Data()
 for panel,tab,ids,pools in panels(data):
  if panel!="main":continue
  for k in (0,5):
   bank=rp.header_memory(data,pools[k],ids,False)
   for arm in ARMS:
    dest=OUT/str(k)/arm
    predfile=dest/"events.json";record=dest/"result.json"
    if not record.exists():
     model=review.build(arm,SEED)
     path=review.BASE/arm/"OLiMPiC"/"77142_480"/arm/"source"/"selected.pt"
     if k:path=review.BASE/arm/"models"/"mixed5"/arm/"selected.pt"
     ck=torch.load(path,map_location="cpu",weights_only=True)
     model.load_state_dict(ck["model"],strict=True)
     if arm=="cnn_header":inference.predict_strip=raw_header_predict
     raw=rp.with_memory(model.eval(),data,ids,bank,k==0)[-1]
     pred={i:[e for e in ev if e[0]>=.25] for i,ev in raw.items()}
     counts=tally(tab,pred,data,[])
     save(predfile,pred)
     save(record,dict(checkpoint=sha(path),predictions=sha(predfile),pages=counts,threshold=.25,
       shots=k,views=4 if k==0 else 1,manifest=data.man["frozen"]))
    info=load(record);assert info["predictions"]==sha(predfile)
    c=sum((v["matches"]+v["reference"]+v["predicted"] for v in info["pages"].values()),0)
    matches=sum(v["matches"] for v in info["pages"].values());ref=sum(v["reference"] for v in info["pages"].values());pr=sum(v["predicted"] for v in info["pages"].values())
    print(panel,k,arm,matches,pr,ref,round(200*matches/(pr+ref),3),flush=True)
if __name__=="__main__":main()


