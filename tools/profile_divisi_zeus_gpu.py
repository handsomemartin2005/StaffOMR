"""FP32 PyTorch inference for the released GrandStaff Zeus checkpoint.

Require exact equality of all generated token IDs with TensorFlow before
recording a memory figure. Reference tensors never enter GPU memory.
"""
from pathlib import Path
import gc
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from acl_cohorts import ROOT,O,OL,DO,KO,save,load,sha
DEST=O/'divisi_peak_memory'
E=DEST/'zeus_export'
def name(key,i):return key+('_'+str(i) if i else '')
def load_model(arr):
    with np.load(E/'layers.npz') as f:
        w={k:torch.from_numpy(f[k]) for k in f.files}
    w.update(kernel=torch.from_numpy(arr['kernel']),bias=torch.from_numpy(arr['bias']))
    count=sum(x.numel() for x in w.values())
    rnn=[]
    for i in range(2):
        m=nn.LSTM(2304 if not i else 192,192,bidirectional=True,batch_first=True)
        prefix=name('bidirectional',i)
        state={}
        for j,suffix in enumerate(['','_reverse']):
            inp,rec,b=[w.pop(prefix+'_'+str(3*j+t)) for t in range(3)]
            for k,v in [('weight_ih',inp.T),('weight_hh',rec.T),('bias_ih',b),('bias_hh',torch.zeros_like(b))]:
                state[k+'_l0'+suffix]=v
        m.load_state_dict(state)
        rnn.append(m.eval().cuda())
    for key,x in w.items():
        if key.startswith('conv2d'):x=x.permute(3,2,0,1).contiguous()
        w[key]=x.cuda()
    return w,rnn,count

def encode(x,w,rnn):
    def block(i,x,stride=1):
        y=F.conv2d(x,w[name('conv2d',i)+'_0'],stride=stride,padding=1 if stride==1 else 0)
        g,b,mean,var=[w[name('batch_normalization',i-1)+'_'+str(n)] for n in range(4)]
        return F.batch_norm(y,mean,var,g,b,training=False,eps=.001)
    h=F.conv2d(x,w['conv2d_0'],padding=1)
    for i in range(1,21,5):
        # Keras SAME puts an odd extra pixel on the bottom or right.
        padded=F.pad(h,(h.shape[-1]%2,1,h.shape[-2]%2,1))
        del h
        skip=block(i,padded,2)
        h=block(i+1,padded,2).relu_()
        del padded
        h=block(i+2,h).add_(skip).relu_()
        del skip
        h=block(i+4,block(i+3,h).relu_()).add_(h).relu_()
    h=h.permute(0,3,2,1).flatten(2).contiguous()
    for j,m in enumerate(rnn):
        y=m(h)[0]
        z=y[:,:,:192]+y[:,:,192:]
        h=z if j==0 else z+h
    return h

def decode(encoded,w):
    def project(key,x):return x@w[key+'_0']+w[key+'_1']
    memory=project('enc',encoded)
    h=encoded.new_zeros((1,192))
    c=torch.zeros_like(h)
    ids=[]
    idx=0
    for _ in range(700):
        score=project('att',torch.tanh(memory+project('dec',torch.cat([h,c],1))[:,None,:]))
        context=(encoded*score.softmax(1)).sum(1)
        inp=torch.cat([w['emb_0'][idx:idx+1],context],1)
        gates=inp@w['lstm_0']+h@w['lstm_1']+w['lstm_2']
        i,f,g,o=gates.chunk(4,dim=1)
        c=f.sigmoid()*c+i.sigmoid()*g.tanh()
        h=o.sigmoid()*c.tanh()
        idx=int((h@w['kernel']+w['bias']).argmax())
        if not idx:break
        ids.append(idx)
    return ids

@torch.inference_mode()
def profile(ds,k):
    path=E/f'{ds}{k}.npz'
    info=load(path.with_suffix('.json'))
    assert info['driver']==sha(ROOT/'tools/export_divisi_zeus_profile.py')
    assert info['layers']==sha(E/'layers.npz') and info['file']==sha(path)
    with np.load(path) as arr:
        w,rnn,count=load_model(arr)
        assert count==info['parameters']
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        x=torch.from_numpy(arr['x']).permute(2,0,1)[None].cuda()
        memory=encode(x,w,rnn)
        ids=decode(memory,w)
        torch.cuda.synchronize()
        peak=torch.cuda.max_memory_allocated()
        expected=arr['pred'].tolist()
        diff=float(np.max(np.abs(memory.cpu().numpy()-arr['encoded'])))
        print(ds,k,round(peak/2**20,3),diff,len(ids),len(expected),ids==expected,flush=True)
        assert diff<1e-3 and ids==expected
        save(DEST/ds/f'Zeus{k}.json',dict(sample=info['sample'],image=info['image'],arm='Zeus',shots=k,
             peak_bytes=peak,device=torch.cuda.get_device_name(),checkpoint=info['checkpoint'],readout=info['readout'],
             export=sha(path.with_suffix('.json')),driver=sha(Path(__file__)),torch=str(torch.__version__),
             output_length=len(ids),tokens_identical=True,encoder_max_abs_error=diff,parameters=count))

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    for ds in (OL,DO,KO):
        for k in (0,5):
            gc.collect()
            torch.cuda.empty_cache()
            profile(ds,k)
