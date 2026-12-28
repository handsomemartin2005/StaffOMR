"""Geometry-proxy symbol occlusions at frozen candidate locations on the fixed panel."""
from collections import Counter
import copy,cv2,numpy as np,torch
from acl_cohorts import load,save,sha
import divisi_fixed_candidates as fixed
from divisi_same_encoder import rp
from run_eventnet_dual import configure
from score_divisi_binding import REF,match,count,cases,rates
from summarize_eventnet_dual import write
ARMS=("cnn_cnn","modern_modern","dual")
REGIONS=("none","notehead","stem","beam_flag","augmentation_dot","staff_line","equal_area_background")
OUT=fixed.OUT/"visual_interventions"
def mask(tiles,indices,mode):
 out=[t.copy() for t in tiles]
 for ti,row,col in indices:
  x=(col-8)*4;y=row*4;im=out[ti]
  if mode=="none":continue
  if mode=="notehead":cv2.ellipse(im,(x,y),(3,2),0,0,360,255,-1)
  elif mode=="stem":cv2.rectangle(im,(x-1,y-24),(x+1,y+24),255,-1)
  elif mode=="beam_flag":
   cv2.rectangle(im,(x-16,y-22),(x+2,y-16),255,-1)
   cv2.rectangle(im,(x-2,y+16),(x+16,y+22),255,-1)
  elif mode=="augmentation_dot":cv2.rectangle(im,(x+4,y-2),(x+10,y+2),255,-1)
  elif mode=="staff_line":
   yy=round(y/8)*8;cv2.rectangle(im,(x-12,yy),(x+12,yy),255,-1)
  elif mode=="equal_area_background":cv2.rectangle(im,(x+14,y+14),(x+20,y+18),255,-1)
 return out
def main():
 configure();cv2.setNumThreads(1);torch.set_num_threads(2)
 data=rp.Data();panel,tab,ids,pools=next(fixed.panels(data));assert panel=="main"
 points=fixed.coordinates(panel,ids,pools[5]);bank=rp.header_memory(data,pools[5],ids,False)
 base=list(fixed.blocks(data,ids,bank,points));gold=load(REF/"main.json")
 allrows=[]
 paths={a:fixed.weights(a) for a in ARMS}
 for arm,path in paths.items():
  for region in REGIONS:
   c=Counter();model=fixed.network(arm,path)
   if region=="none":batches=base
   else:
    batches=[]
    for tiles,headers,indices,keys,priors in base:
     batches.append((mask(tiles,indices,region),headers,indices,keys,priors))
   pred=fixed.decode(model,batches,points)
   for i,r in gold.items():
    assignment=match([e[:3] for e in r["items"]],points[i])
    c.update(count(r["items"],pred[i],assignment,cases(r["items"],assignment)))
   c["notes"]=sum(r["notes"] for r in gold.values())
   row=dict(arm=arm,region=region,**dict(c),**rates(c),checkpoint=sha(path),panel="main")
   allrows.append(row);print(arm,region,round(row["pitch_acc"],2),round(row["duration_acc"],2),round(row["joint_acc"],2),flush=True)
   save(OUT/(arm+"_"+region+".json"),row);del model
 write(OUT/"scores.csv",allrows);save(OUT/"protocol.json",dict(driver=sha(__file__),manifest=data.man["frozen"],
  points=sha(fixed.OUT/"main/points.json"),weights={a:sha(p) for a,p in paths.items()},
  masks="Fixed geometry proxies around all frozen candidates. White erasure, equal-area off-event control."))
if __name__=="__main__":main()
