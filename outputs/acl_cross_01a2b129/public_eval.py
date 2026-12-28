from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
from acl_zeus import tf,z,argparse,lib
for gpu in tf.config.list_physical_devices('GPU'):
 tf.config.set_logical_device_configuration(gpu,[tf.config.LogicalDeviceConfiguration(memory_limit=4500)])
panels=load(X/'panels.json')
for src in [OL,GS]:
 conf=load(D/'zeus'/src/'protocol.json')
 path=ROOT/'.local-tools/external-comparison-models'/conf['source']
 assert sha(path/'weights.h5')==conf['model'] and sha(path/'tags.txt')==conf['tags']
 assert sha(lib/'zeus/zeus.py')==conf['upstream']
 args=z.parser.parse_args([],namespace=argparse.Namespace(**load(path/'options.json')))
 args.load=str(path);args.batch_size=1
 tags=z.LMXDataset.from_tags(str(path/'tags.txt'));tf.keras.utils.set_random_seed(77141)
 model=z.Model(args,tags);model.decoder_inference(model.encoder(tf.RaggedTensor.from_tensor(tf.ones([1,args.height,128,1]),ragged_rank=2)),1)
 model.built=True;model.load_weights(str(path/'weights.h5'))
 for d,rows in panels.items():
  if (d=='FP-GrandStaff')!=(src==GS):continue
  path_out=X/(d+'.json')
  if path_out.exists():continue
  preds={}
  for r in rows:
   validate(r)
   raw=tf.io.decode_image((ROOT/r['image']).read_bytes(),channels=1,expand_animations=False)
   texts=[]
   for top,bot in r['cuts']:
    x=tf.image.resize(tf.image.convert_image_dtype(raw[top:bot],tf.float32),[args.height,args.max_width or tf.int32.max],preserve_aspect_ratio=True,antialias=True)
    gap=args.height-int(x.shape[0])
    x=tf.pad(x,[[gap//2,gap-gap//2],[0,0],[0,0]],constant_values=1.)
    t=model.predict_step(tf.ragged.stack([x]))[0].numpy()
    texts.append(' '.join(tags.tags[j] for j in t))
   preds[r['id']]=texts
   print(d,len(preds),[len(t.split()) for t in texts])
  save(path_out,dict(source=conf['source'],model=conf['model'],cap=args.max_predict_length,outputs=preds))
 tf.keras.backend.clear_session()
