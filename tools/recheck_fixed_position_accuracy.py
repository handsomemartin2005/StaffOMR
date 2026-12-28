"""Recompute Divisi controls at the exact fixed detector proposals used by no-heatmap."""
from collections import Counter
import cv2,torch
import divisi_fixed_candidates as fixed
from divisi_same_encoder import rp,SEED,JOINT
from eventnet_dual_control import build
from acl_cohorts import load as read_json,sha,save
from score_divisi_binding import REF,match,count,cases,rates
def main():
 from run_eventnet_dual import configure
 configure();cv2.setNumThreads(1)
 data=rp.Data();panel,tab,ids,pools=next(fixed.panels(data));assert panel=="main"
 points=fixed.coordinates(panel,ids,pools[5]);bank=rp.header_memory(data,pools[5],ids,False)
 batches=list(fixed.blocks(data,ids,bank,points));gold=read_json(REF/"main.json")
 files={
  0:fixed.ROOT/"outputs/acl_transfer/eventnet_dual/source_rests/training/OLiMPiC/77142_480/dual/source/selected.pt",
  5:JOINT/"models/mixed5/dual/selected.pt"}
 out=[]
 for k,path in files.items():
  ck=torch.load(path,map_location="cpu",weights_only=True);model=build("dual",SEED);model.load_state_dict(ck["model"],strict=True)
  pred=fixed.decode(model.eval(),batches,points);c=Counter()
  for i,r in gold.items():
   a=match([x[:3] for x in r["items"]],points[i]);c.update(count(r["items"],pred[i],a,cases(r["items"],a)))
  c["notes"]=sum(r["notes"] for r in gold.values())
  row=dict(shots=k,matched=c["matched"],joint=c["joint"],joint_accuracy=100*c["joint"]/c["matched"],checkpoint=sha(path),predictions=pred)
  out.append(row);print({x:row[x] for x in row if x!="predictions"},flush=True)
 save(fixed.OUT/"position_supervision/recheck.json",[{x:v for x,v in row.items() if x!="predictions"} for row in out])
if __name__=="__main__":main()
