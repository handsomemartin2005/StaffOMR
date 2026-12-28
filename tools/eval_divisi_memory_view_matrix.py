"""Cross weight and retrieval-bank/view factors on fixed OLiMPiC pages."""
import cv2,torch
import divisi_same_encoder as hom
from divisi_same_encoder import rp,load,save,sha,SEED
from eval_divisi_same_encoder import panels
from run_eventnet_dual import configure
from eventnet_rest_eval import tally
import evaluate_eventnet_dual as inference
from eventnet_dual_control import build
OUT=hom.OUT/"memory_view_matrix_v2"
def main():
 configure();cv2.setNumThreads(1);torch.set_num_threads(2)
 data=rp.Data()
 for panel,tab,ids,pools in panels(data):
  if panel!="main":continue
  banks={k:rp.header_memory(data,pools[k],ids,False) for k in (0,5)}
  for weight in (0,5):
   path=(hom.JOINT.parent/"source_rests"/"training"/"OLiMPiC"/"77142_480"/"dual"/"source"/"selected.pt") if weight==0 else (hom.JOINT/"models"/"mixed5"/"dual"/"selected.pt")
   ck=torch.load(path,map_location="cpu",weights_only=True)
   for bank in (0,5):
    for views in (1,4):
     name=f"w{weight}_b{bank}_v{views}";dest=OUT/name;pf=dest/"events.json";rf=dest/"result.json"
     if not rf.exists():
      model=build("dual",SEED);model.load_state_dict(ck["model"],strict=True)
      raw=rp.with_memory(model.eval(),data,ids,banks[bank],views==4)[-1]
      pred={i:[e for e in ev if e[0]>=float(ck["threshold"])] for i,ev in raw.items()}
      counts=tally(tab,pred,data,[]);save(pf,pred)
      save(rf,dict(weight_shots=weight,bank_shots=bank,views=views,threshold=ck["threshold"],
        checkpoint=sha(path),prediction=sha(pf),pages=counts,manifest=data.man["frozen"]))
     x=load(rf);assert x["prediction"]==sha(pf)
     m=sum(v["matches"] for v in x["pages"].values());p=sum(v["predicted"] for v in x["pages"].values());g=sum(v["reference"] for v in x["pages"].values())
     print(name,m,p,g,round(200*m/(p+g),3),flush=True)
  break
if __name__=="__main__":main()
