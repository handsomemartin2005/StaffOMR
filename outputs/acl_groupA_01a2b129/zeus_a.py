from dataA import *
import sys,types
sys.path.insert(0,str(R/'.local-tools/olimpic-icdar24/zeus'))
import zeus as z
tf=z.tf
for gpu in tf.config.list_physical_devices('GPU'):
 tf.config.set_logical_device_configuration(gpu,[tf.config.LogicalDeviceConfiguration(memory_limit=5200)])
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.keras.utils.set_random_seed(77142)
args=z.parser.parse_args('--batch_size 4 --height 128 --max_width 1024 --epochs 10 --max_train_length 1024 --max_predict_length 1024 --seed 77142 --decay none'.split())
args.train_batches=120;args.logdir=str(D)
rows=load(D/'train.json')
seq={r['id']:(D/'labels'/(r['id']+'.lmx')).read_text().split() for r in rows}
tags=['<unk>']+sorted({w for r in rows[:480] for w in seq[r['id']]})
save(D/'zeus_tags.json',tags)
v={w:j for j,w in enumerate(tags)}
seq={i:[v.get(w,0) for w in s] for i,s in seq.items()}
model=z.Model(args,types.SimpleNamespace(tags=tags))
def image(r):
 b=(R/r['image']).read_bytes()
 assert hashlib.sha256(b).hexdigest()==r['image_sha256']
 im=tf.io.decode_image(b,channels=1,expand_animations=False)
 x=tf.image.resize(tf.image.convert_image_dtype(im,tf.float32),[128,1024],preserve_aspect_ratio=True,antialias=True)
 n=128-int(x.shape[0])
 return tf.pad(x,[[n//2,n-n//2],[0,0],[0,0]],constant_values=1.)
images={r['id']:image(r) for r in rows}
@tf.function(input_signature=[tf.RaggedTensorSpec([None,128,None,1],tf.float32,2),tf.RaggedTensorSpec([None,None],tf.int32,1)])
def update(x,y):return model.train_step((x,y))
if not (D/'Zeus5.h5').exists():
 for step,ids in enumerate(load(D/'batches.json'),1):
  if step==1201:model.optimizer.learning_rate.assign(.0003)
  if step%10==1:model.reset_metrics()
  loss=update(tf.ragged.stack([images[i] for i in ids]),tf.ragged.constant([seq[i] for i in ids],dtype=tf.int32))['loss']
  tf.debugging.assert_all_finite(loss,'loss')
  if step<5 or step%10==0:print(step,float(loss))
  if step in (1200,1320):
   model.built=True
   model.save_weights(str(D/('Zeus'+('5' if step==1320 else '')+'.h5')))
else:
 model.predict_step(tf.ragged.stack([images[rows[0]['id']]]));model.built=True
for panel in ('manifest','full'):
 for arm in ('Zeus','Zeus5'):
  model.load_weights(str(D/(arm+'.h5')))
  out=D/'raw'/arm;out.mkdir(exist_ok=True,parents=True)
  for r in load(D/(panel+'.json')):
   p=out/(r['id']+'.json')
   if p.exists():continue
   t=model.predict_step(tf.ragged.stack([image(r)]))[0].numpy()
   save(p,dict(text=' '.join(tags[i] for i in t),truncated=len(t)>=1024))
   print(r['id'],len(t))
