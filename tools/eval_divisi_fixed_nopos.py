"""Evaluate attribute readout without detector heat-map supervision at fixed anchors."""
from pathlib import Path
from collections import Counter
import cv2,torch
from acl_cohorts import load,save,sha
import divisi_review_train as review
import divisi_fixed_candidates as fixed
from divisi_same_encoder import rp,SEED
from run_eventnet_dual import configure
from score_divisi_binding import REF,match,cases,count,rates
from summarize_eventnet_dual import write
ARM="no_position";OUT=review.BASE/"fixed_candidates"
review.ARMS=review.ARMS+(ARM,)
def main():
 configure();cv2.setNumThreads(1)
 data=rp.Data()
 panel,tab,ids,pools=next(fixed.panels(data))
 assert panel=="main"
 points=fixed.coordinates(panel,ids,pools[5]);bank=rp.header_memory(data,pools[5],ids,False)
 batches=list(fixed.blocks(data,ids,bank,points))
 summaries=[]
 for k in (0,5):
  path=(review.BASE/"OLiMPiC"/"77142_480"/ARM/"source"/"selected.pt") if k==0 else (review.BASE/"models"/"mixed5"/ARM/"selected.pt")
  net=review.build(ARM,SEED);ck=torch.load(path,map_location="cpu",weights_only=True);net.load_state_dict(ck["model"],strict=True)
  pred=fixed.decode(net.eval(),batches,points)
  c=Counter();goldtab=load(REF/"main.json")
  for i,r in goldtab.items():
   assignment=match([e[:3] for e in r["items"]],points[i])
   c.update(count(r["items"],pred[i],assignment,cases(r["items"],assignment)))
  c["notes"]=sum(r["notes"] for r in goldtab.values())
  row=dict(shots=k,checkpoint=sha(path),manifest=data.man["frozen"],threshold=.25,**dict(c),**rates(c))
  summaries.append(row);print(k,row,flush=True)
  save(OUT/str(k)/"result.json",row);save(OUT/str(k)/"predictions.json",pred)
  del net
 save(OUT/"scores.json",summaries)
if __name__=="__main__":main()
