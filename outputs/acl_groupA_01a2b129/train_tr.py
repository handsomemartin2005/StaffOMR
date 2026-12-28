from tr_a import *
from dataA import *
net.decoder.note_mask.requires_grad_(False)
data={}
for r in load(D/'train.json'):
 x=list(crops(cv2.imread(str(R/r['image']),0)))
 assert len(x)==2
 data[r['id']]=[(im,sequence(r,j+1)) for j,(_,im) in enumerate(x)]
print(len(data),max(len(t) for pair in data.values() for _,t in pair))
import torch.nn.functional as fn
net.train()
torch.set_float32_matmul_precision('high')
for step,ids in enumerate(load(D/'batches.json'),1):
 if step in (1,1201):opt=torch.optim.Adam(net.parameters(),lr=1e-4 if step==1 else 3e-5)
 opt.zero_grad(set_to_none=True)
 pairs=sorted([p for i in ids for p in data[i]],key=lambda p:p[0].shape[-1])
 total=0
 for j in [0,4]:
  xx,yy=zip(*pairs[j:j+4])
  x=torch.cat([fn.pad(im,(0,xx[-1].shape[-1]-im.shape[-1]),value=(1-.7931)/.1738) for im in xx])
  y=torch.nn.utils.rnn.pad_sequence(yy,batch_first=True)
  mask=y[:,1:,0]!=0
  with torch.autocast('cuda',dtype=torch.bfloat16):
   out=net.decoder.net(*y[:,:-1].unbind(-1),context=net.encoder(x),mask=mask)
   logits=[v[mask].float() for v in out[:4]]
   labels=list(y[:,1:][mask].unbind(-1))
   labels.append((labels[1]>0).long())
   loss=(sum(fn.cross_entropy(v,w) for v,w in zip(logits,labels))+net.decoder.calConsistencyLoss(*(v[None] for v in logits)))/2
  loss.backward();total+=loss.item()
 torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
 opt.step()
 if step<6 or step%10==0:print(step,total,flush=True)
 if step in (1200,1320):torch.save(net.state_dict(),D/('TrOMR'+('5' if step==1320 else '')+'.pt'))

