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
@tf.function(reduce_retracing=True)
def embed(memory,y):
 net._target_rnn.cell.setup_memory(memory)
 return net._target_rnn(net._target_embedding(tf.concat([tf.fill([1,1],0),y[:,:-1]],axis=1)),training=False)
def enc(i,cuts=None):
 r=rows[i];validate(r)
 raw=tf.io.decode_image((ROOT/r['image']).read_bytes(),channels=1,expand_animations=False)
 if cuts:raw=raw[cuts[0]:cuts[1]]
 x=tf.image.resize(tf.image.convert_image_dtype(raw,tf.float32),[args.height,args.max_width],preserve_aspect_ratio=True,antialias=True)
 gap=args.height-int(x.shape[0])
 return net.encoder(tf.ragged.stack([tf.pad(x,[[gap//2,gap-gap//2],[0,0],[0,0]],constant_values=1.)]),training=False)
for d in [DO,KO]:
 p=plan[d];bank={};labeldir=O/'acl_groupA_01a2b129/labels'
 test={r['id']:enc(r['id'],r['cuts'][0]) for r in load(C/'panels.json')[d]}
 for k in p['shots'][1:]:
  dst=X/d/str(k)/'zeus'
  if (dst/'result.json').exists():continue
  ids=sum(p['groups'][:k],[])
  for i in ids:
   if i in bank:continue
   y=[tags.tags_map.get(t,0)+1 for t in (labeldir/(i+'.lmx')).read_text().split()]+[0]
   bank[i]=(embed(enc(i),tf.constant([y],tf.int32))[0].numpy(),np.int32(y))
  x,y=[tf.constant(np.concatenate(v)) for v in zip(*(bank[i] for i in ids))]
  proj.set_weights(initial);opt=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(.00035,120,alpha=1/12))
  rng=np.random.default_rng(p['seed']+10000);losses=[]
  for step in range(120):
   idx=tf.constant(rng.integers(len(y),size=1024),tf.int32)
   with tf.GradientTape() as tape:
    loss=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.gather(y,idx),logits=proj(tf.gather(x,idx))))
   opt.apply_gradients(zip(tape.gradient(loss,proj.trainable_variables),proj.trainable_variables));losses.append(float(loss))
  assert np.isfinite(losses).all()
  pred={}
  for i,a in test.items():
   t=net.decoder_inference(a,args.max_predict_length)[0].numpy()-1
   pred[i]=' '.join(tags.tags[j] for j in t)
  save(dst/'predictions.json',pred)
  np.savez(dst/'readout.npz',*proj.get_weights())
  save(dst/'result.json',dict(support=ids,updates=120,losses=losses,unknown=int(tf.reduce_sum(tf.cast(y==1,tf.int32))),model=conf['model'],capped=sum(len(s.split())>=700 for s in pred.values())))
  print(d,k,len(ids),len(pred))
