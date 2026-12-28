from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
C=O/'acl_cross_01a2b129'
A=D/'eventnet_dual'
m=load(D/'manifest.json');rows=m['rows']
from acl_zeus import tf,z,argparse,lib
for gpu in tf.config.list_physical_devices('GPU'):
 tf.config.set_logical_device_configuration(gpu,[tf.config.LogicalDeviceConfiguration(memory_limit=3800)])
plan=load(X/'plan.json')
conf=load(D/'zeus'/OL/'protocol.json')
path=ROOT/'.local-tools/external-comparison-models'/conf['source']
assert sha(path/'weights.h5')==conf['model'] and sha(path/'tags.txt')==conf['tags']
args=z.parser.parse_args([],namespace=argparse.Namespace(**load(path/'options.json')))
args.load=str(path);args.batch_size=1
tags=z.LMXDataset.from_tags(str(path/'tags.txt'));tf.keras.utils.set_random_seed(77141)
net=z.Model(args,tags);net.decoder_inference(net.encoder(tf.RaggedTensor.from_tensor(tf.ones([1,args.height,128,1]),ragged_rank=2)),1)
net.built=True;net.load_weights(str(path/'weights.h5'));proj=net._target_output_layer;initial=proj.get_weights()
from score_folds import read,xml_events,lmx_to_xml,counts
samples=[r for r in load(A/'supplement/manifest.json')['rows'] if r['panel']!='dev30']
assert len(samples)==1493 and len({r['page'] for r in samples})==407
ks=[1,10,20,50]
w=[];b=[];old={}
for k in ks:
 f=D/'zeus'/OL/f'77142_{k}'
 a=load(f/'result.json')
 assert a['support']==sum(plan[OL]['groups'][:k],[]) and a['updates']==120 and a['weights']==sha(f/'readout.npz')
 with np.load(f/'readout.npz') as z:
  v,u=list(z.values());w.append(v);b.append(u)
 old[k]=load(f/'predictions.json')
W=tf.constant(np.stack(w));B=tf.constant(np.stack(b))
@tf.function(reduce_retracing=True)
def decode(x):
 cell=net._target_rnn.cell
 n=tf.shape(x)[0]
 cell.setup_memory(tf.repeat(x,len(ks),axis=0))
 state=cell.get_initial_state(batch_size=n*4,dtype=tf.float32)
 t=tf.zeros([n*4],tf.int32);done=tf.zeros_like(t,tf.bool)
 res=tf.TensorArray(tf.int32,size=0,dynamic_size=True)
 i=tf.constant(0)
 while tf.logical_and(i<700,tf.reduce_any(~done)):
  h,state=cell(net._target_embedding(t),state)
  scores=tf.einsum('bkd,kdf->bkf',tf.reshape(h,[n,4,args.rnn_dim]),W)+B
  t=tf.reshape(tf.argmax(scores,-1,output_type=tf.int32),[-1])
  done=done|(t==0);res=res.write(i,t);i+=1
 return tf.transpose(res.stack())
def enc(r):
 validate(r);im=tf.io.decode_image((ROOT/r['image']).read_bytes(),channels=1,expand_animations=False)
 x=tf.image.resize(tf.image.convert_image_dtype(im,tf.float32),[args.height,args.max_width],preserve_aspect_ratio=True,antialias=True)
 gap=args.height-int(x.shape[0])
 return net.encoder(tf.ragged.stack([tf.pad(x,[[gap//2,gap-gap//2],[0,0],[0,0]],constant_values=1.)]),training=False)
def text(t):
 t=list(t)
 return ' '.join(tags.tags[i-1] for i in (t[:t.index(0)] if 0 in t else t))
def predict(batch):
 groups=defaultdict(list)
 for r in batch:
  x=enc(r);groups[int(x.shape[1])].append((r,x))
 out={}
 for g in groups.values():
  for j in range(0,len(g),10):
   h=g[j:j+10];t=decode(tf.concat([v for _,v in h],0)).numpy()
   for a,(r,_) in enumerate(h):out[r['id']]={str(k):text(t[a*4+l]) for l,k in enumerate(ks)}
 return out
samples.sort(key=lambda r:r['panel']!='main')
out={}
for j in range(0,len(samples),64):
 f=X/'full_zeus'/f'{j}.json'
 if not f.exists():save(f,predict(samples[j:j+64]))
 out.update(load(f));print(len(out))
 if j==0:
  print('exact main',[(k,sum(out[i][str(k)]==s for i,s in old[k].items())) for k in ks])
for k in ks:
 c=Counter();errors=[]
 for r in samples:
  s=old[k].get(r['id'],out[r['id']][str(k)])
  try:p=xml_events(lmx_to_xml(s))[0]
  except Exception:errors.append(r['id']);p=Counter()
  c+=counts(p,read(ROOT/r['reference'])[0]);c['capped']+=int(len(s.split())>=700)
 assert c['reference']==95369
 c['event_f1']=200*c['matches']/(c['reference']+c['predicted'])
 save(X/'full_zeus'/f'k{k}.json',dict(total=c,errors=errors));print(k,c)
