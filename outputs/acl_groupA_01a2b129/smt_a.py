from dataA import *
import sys,torch,cv2,re
sys.path.insert(0,str(D.parent/'five_domain_transfer'))
from train_smt import SMTConfig,SMTModelForCausalLM,image_batch
torch.set_num_threads(2)
torch.manual_seed(77142)
torch.cuda.set_per_process_memory_fraction(.4)
torch.set_float32_matmul_precision('high')
rows=load(D/'train.json')
def image(r):
 im=cv2.imread(str(R/r['image']),0)
 h,w=im.shape;k=min(128/h,1024/w)
 return cv2.resize(im,(max(16,round(k*w)),max(16,round(k*h))),interpolation=cv2.INTER_AREA)
images={r['id']:image(r) for r in rows}
seq={i:(D/'labels'/(i+'.simple')).read_text().replace(' ',' <s> ').replace('\t',' <t> ').replace('\n',' <b> ').split() for i in images}
words=['<pad>','<bos>','<eos>','<unk>']+sorted({w for r in rows[:480] for w in seq[r['id']]})
v={w:j for j,w in enumerate(words)}
cfg=dict(maxh=128,maxw=1024,maxlen=1024,out_categories=len(words),w2i=v,i2w={str(j):w for j,w in enumerate(words)})
save(D/'smt_config.json',cfg)
seq={i:torch.tensor([1]+[v.get(w,3) for w in s]+[2]) for i,s in seq.items()}
print(max(map(len,seq.values())),len(v))
assert max(map(len,seq.values()))<=1024
model=SMTModelForCausalLM(SMTConfig(**cfg)).cuda()
if not (D/'SMT5.pt').exists():
 model.train()
 for step,ids in enumerate(load(D/'batches.json'),1):
  if step in (1,1201):opt=torch.optim.Adam(model.parameters(),lr=1e-4 if step==1 else 3e-5)
  opt.zero_grad(set_to_none=True)
  y=torch.nn.utils.rnn.pad_sequence([seq[i] for i in ids],batch_first=True).cuda()
  with torch.autocast('cuda',dtype=torch.bfloat16):
   loss=model(encoder_input=image_batch(ids,images),decoder_input=y[:,:-1],labels=y[:,1:]).loss
  loss.backward()
  torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
  opt.step()
  if step<5 or step%10==0:print(step,loss.item())
  if step in (1200,1320):torch.save(model.state_dict(),D/('SMT'+('5' if step==1320 else '')+'.pt'))
model.eval()
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 for panel in ('manifest','full'):
  for arm in ('SMT','SMT5'):
   model.load_state_dict(torch.load(D/(arm+'.pt'),map_location='cpu',weights_only=True))
   out=D/'raw'/arm;out.mkdir(exist_ok=True,parents=True)
   for r in load(D/(panel+'.json')):
    p=out/r['id']
    if p.with_suffix('.json').exists():continue
    assert hashlib.sha256((R/r['image']).read_bytes()).hexdigest()==r['image_sha256']
    t,_=model.predict(image_batch([0],{0:image(r)}),convert_to_str=True)
    p.with_suffix('.txt').write_text(''.join(t),encoding='utf8')
    save(p.with_suffix('.json'),dict(status='ok',tokens=len(t),truncated=len(t)>=1023))
    print(r['id'],len(t))
