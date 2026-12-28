import json,sys,cv2,torch,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parents[1]
T=D/'official/tromr'
sys.path[:0]=[str(D/'deps'),str(T),str(R/'tools')]
from staff_query_data import locate
from configs import getconfig
from model import TrOMR
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.28)
a=getconfig(str(T/'workspace/config.yaml'))
net=TrOMR(a)
net.load_state_dict(torch.load(a.filepaths.checkpoint,map_location='cpu',weights_only=True),strict=True)
net.cuda().eval()
V=[{v:k for k,v in json.loads(Path(a.filepaths[x+'tokenizer']).read_bytes())['model']['vocab'].items()} for x in ('rhythm','pitch','lift')]
def crops(im):
 lines=locate(255-im)
 for j,L in enumerate(lines):
  y=int(L[2]); margin=round(6*(L[4]-L[0])/4)
  top=max(0,y-margin,(int(lines[j-1][4])+int(L[0]))//2 if j else 0)
  bot=min(len(im),y+margin,(int(lines[j+1][0])+int(L[4]))//2 if j+1<len(lines) else len(im))
  w=max(16,min(1280,16*int(128*im.shape[1]/(bot-top)/16)))
  x=cv2.resize(im[top:bot],(w,128))
  yield [top,bot,w],((torch.tensor(x,device='cuda').float()/255-.7931)/.1738)[None,None]
def infer(rows,out):
 out.mkdir(exist_ok=True,parents=True)
 for r in rows:
  path=out/(r['id']+'.json')
  if path.exists():continue
  assert hashlib.sha256((R/r['image']).read_bytes()).hexdigest()==r['image_sha256']
  torch.manual_seed(77142+int(r['id'][1:]))
  raw=[]
  for box,x in crops(cv2.imread(str(R/r['image']),0)):
   ids=net.generate(x,temperature=.2)
   tok=[[v[i] for i in t[0].tolist()] for v,t in zip(V,ids)]
   raw.append(dict(box=box,tokens=list(zip(*tok)),truncated='[EOS]' not in tok[0]))
  path.write_text(json.dumps(raw))
  print(r['id'],[len(z['tokens']) for z in raw])
if __name__=='__main__':infer(json.loads((D/'manifest.json').read_bytes()),D/'raw/TrOMR')
