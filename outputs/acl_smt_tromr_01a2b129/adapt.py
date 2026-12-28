from pathlib import Path
import torch,json,sys,numpy as np,hashlib
D=Path(__file__).resolve().parent
R=D.parents[1]
load=lambda p:json.loads(p.read_bytes())
def train(arm,heads,H,Y):
 x=torch.cat(H).detach()
 y=torch.cat(Y)
 assert x.shape[0]==y.shape[0]
 print(arm,x.shape,y.shape)
 params=[p for h in heads for p in h.parameters()]
 for p in params:p.requires_grad_(True)
 opt=torch.optim.Adam(params,lr=.00035)
 cos=torch.optim.lr_scheduler.CosineAnnealingLR(opt,120,eta_min=.00035/12)
 rng=np.random.default_rng(77142)
 trace=[]
 for j in range(120):
  ids=torch.tensor(rng.integers(len(x),size=1024),device=x.device)
  loss=sum(torch.nn.functional.cross_entropy(h(x[ids]),y[ids,k]) for k,h in enumerate(heads))
  assert torch.isfinite(loss)
  opt.zero_grad();loss.backward();opt.step();cos.step()
  trace.append(loss.item())
 torch.save([h.state_dict() for h in heads],D/(arm+'.pt'))
 (D/(arm+'_curve.json')).write_text(json.dumps(dict(n=len(y),loss=trace,seed=77142,steps=120,lr=.00035,alpha=1/12,batch=1024,mode='output projections only',support=hashlib.sha256((D/'support.json').read_bytes()).hexdigest())))
 print(trace[0],trace[-1])
