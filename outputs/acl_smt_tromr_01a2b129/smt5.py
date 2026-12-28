from adapt import *
import cv2,math,time
sys.path.insert(0,str(R/'.local-tools/SMT'))
from smt_model import SMTModelForCausalLM
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.22)
net=SMTModelForCausalLM.from_pretrained(str(R/'.local-tools/external-comparison-models/smt-fp-grandstaff')).eval().cuda().requires_grad_(False)
def tensor(r):
 x=cv2.imread(str(R/r['image']),0);h,w=x.shape
 ratio=min(1,net.config.maxh/h,net.config.maxw/w)
 if ratio<1:x=cv2.resize(x,(math.ceil(w*ratio),math.ceil(h*ratio)))
 h,w=x.shape
 im=torch.ones((1,1,max(256,h),max(128,w)),device='cuda')
 im[0,0,:h,:w]=torch.from_numpy(x).cuda().float()/255
 return im
head=net.decoder.vocab_projection
if not (D/'SMT5.pt').exists():
 H=[];Y=[]
 with torch.no_grad():
  for r,t in zip(load(D/'support.json'),load(D/'smt_labels.json'),strict=True):
   y=torch.tensor(t,device='cuda')
   h=net(tensor(r),y[None,:-1]).hidden_states[0]
   H.append(h);Y.append(y[1:,None])
 train('SMT5',[head],H,Y)
else:head.load_state_dict(torch.load(D/'SMT5.pt',weights_only=True)[0])
out=D/'raw/SMT5';out.mkdir(exist_ok=True)
with torch.inference_mode():
 for r in load(D/'manifest.json')+load(D/'full.json'):
  p=out/r['id']
  if p.with_suffix('.json').exists():continue
  start=time.time()
  t,_=net.predict(tensor(r),convert_to_str=True)
  p.with_suffix('.txt').write_text(''.join(t),encoding='utf8')
  p.with_suffix('.json').write_text(json.dumps(dict(status='ok',tokens=len(t),truncated=len(t)>=net.maxlen-1,seconds=time.time()-start)))
  print(r['id'],len(t))
