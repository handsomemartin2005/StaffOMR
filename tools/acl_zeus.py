"""Cross-domain Zeus: published opposite-domain weights and cached teacher-forced readout adaptation.
Run with .local-tools/zeus-venv/Scripts/python. No target validation, no truncation in teacher forcing.
"""
import argparse,sys,time,hashlib,json,os,io
from pathlib import Path
import numpy as np
from acl_cohorts import D,ROOT,OL,GS,SHOTS,SEEDS,load,save,sha,validate
lib=ROOT/'.local-tools/olimpic-icdar24';sys.path.insert(0,str(lib/'zeus'))
import zeus as z
tf=z.tf
tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(3)
BASE=D/'zeus';M=load(D/'manifest.json');R=M['rows']

def lmx_path(i):
    r=R[i];p=ROOT/r['reference'];return p.with_suffix('.lmx' if r['dataset']==OL else '.lmx.txt')

def run(ds):
    dest=BASE/ds;dest.mkdir(exist_ok=True,parents=True)
    model_id='zeus-'+('grandstaff-lmx' if ds==OL else 'olimpic')+'-1.0-2024-02-12.model'
    path=ROOT/'.local-tools/external-comparison-models'/model_id
    args=z.parser.parse_args([],namespace=argparse.Namespace(**load(path/'options.json')));args.load=str(path);args.batch_size=1
    tags=z.LMXDataset.from_tags(str(path/'tags.txt'));tf.keras.utils.set_random_seed(77141)
    model=z.Model(args,tags);model.decoder_inference(model.encoder(tf.RaggedTensor.from_tensor(tf.ones([1,args.height,128,1]),ragged_rank=2)),1)
    model.built=True;model.load_weights(str(path/'weights.h5'));proj=model._target_output_layer
    initial=proj.get_weights();test=M['tests'][ds];support=sorted({i for v in M['supports'][ds].values() for g in v for i in g})
    conf=dict(source=model_id,version=tf.__version__,model=sha(path/'weights.h5'),tags=sha(path/'tags.txt'),protocol=sha(D/'manifest.json'),
              upstream=sha(lib/'zeus/zeus.py'),runner=sha(Path(__file__)),mode='decoder output projection only',lr=.00035,updates=120,tokens_per_update=1024,
              max_predict_length=args.max_predict_length,support_lmx={i:sha(lmx_path(i)) for i in support},test=test)
    if (dest/'protocol.json').exists():assert load(dest/'protocol.json')==conf
    else:save(dest/'protocol.json',conf)
    def image(i):
        r=R[i];validate(r);im=tf.io.decode_image((ROOT/r['image']).read_bytes(),channels=1,expand_animations=False)
        im=tf.image.resize(tf.image.convert_image_dtype(im,tf.float32),[args.height,args.max_width or tf.int32.max],preserve_aspect_ratio=True,antialias=True)
        gap=args.height-int(im.shape[0]);assert gap>=0
        if gap:im=tf.pad(im,[[gap//2,gap-gap//2],[0,0],[0,0]],constant_values=1.)
        return im
    def enc(ids):
        x=tf.ragged.stack([image(i) for i in ids]);return model.encoder(x,training=False)
    # Cache only image encoder outputs, never gold targets or predictions from the fixed test.
    @tf.function(reduce_retracing=True)
    def embed(memory,ys):
        model._target_rnn.cell.setup_memory(memory)
        decoder_input=tf.concat([tf.fill([tf.shape(ys)[0],1],0),ys[:,:-1]],axis=1)
        return model._target_rnn(model._target_embedding(decoder_input),training=False)
    bank={};test_bank={}
    def evaluate(folder,meta):
        folder.mkdir(parents=True,exist_ok=True);out={}
        for i in test:
            if i not in test_bank:test_bank[i]=enc([i])
            tokens=model.decoder_inference(test_bank[i],args.max_predict_length)[0].numpy()-1
            assert (tokens>=0).all();out[i]=' '.join(tags.tags[k] for k in tokens)
        save(folder/'predictions.json',out);np.savez(folder/'readout.npz',*proj.get_weights())
        lens=[len(v.split()) for v in out.values()];save(folder/'result.json',dict(**meta,inputs=len(out),lengths=lens,capped=sum(n>=args.max_predict_length for n in lens),weights=sha(folder/'readout.npz')))
        print(ds,folder.name,'decoded',len(out),'capped',sum(n>=args.max_predict_length for n in lens),flush=True)
    if not (dest/'zero/result.json').exists():evaluate(dest/'zero',dict(shots=0,support=[],updates=0))
    # Teacher forcing once per support system. Embedding, encoder and recurrent decoder stay frozen.
    for j,i in enumerate(support):
        cache=dest/'features'/(i+'.npz');cache.parent.mkdir(exist_ok=True)
        if not cache.exists():
            tgt=[tags.tags_map.get(w,0)+1 for w in lmx_path(i).read_text(encoding='utf8').split()]+[0]
            y=tf.constant([tgt],tf.int32);vec=embed(enc([i]),y)[0].numpy()
            assert vec.shape==(len(tgt),args.rnn_dim) and np.isfinite(vec).all()
            np.savez(cache,h=vec,y=np.int32(tgt))
        with np.load(cache) as f:bank[i]=(f['h'],f['y'])
        if j%20==0:print(ds,'cached',j+1,len(support),flush=True)
    for seed in SEEDS:
        for shot in SHOTS:
            folder=dest/f'{seed}_{shot}'
            if (folder/'result.json').exists():continue
            ids=sum(M['supports'][ds][str(seed)][:shot],[]);assert set(ids).isdisjoint(test)
            x,y=[tf.constant(np.concatenate(v)) for v in zip(*(bank[i] for i in ids))]
            proj.set_weights(initial);opt=tf.keras.optimizers.Adam(learning_rate=tf.keras.optimizers.schedules.CosineDecay(.00035,120,alpha=1/12))
            rng=np.random.default_rng(seed+10000);losses=[]
            for step in range(120):
                idx=tf.constant(rng.integers(len(y),size=1024),dtype=tf.int32)
                with tf.GradientTape() as tape:
                    logits=proj(tf.gather(x,idx));loss=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.gather(y,idx),logits=logits))
                grads=tape.gradient(loss,proj.trainable_variables);opt.apply_gradients(zip(grads,proj.trainable_variables));losses.append(float(loss))
            assert np.isfinite(losses).all()
            evaluate(folder,dict(seed=seed,shots=shot,support=ids,updates=120,labels=len(y),unknown=int(tf.reduce_sum(tf.cast(y==1,tf.int32))),losses=losses))
    tf.keras.backend.clear_session()
if __name__=='__main__':
    for d in [GS,OL]:run(d)
    print('ZEUS_COMPLETE',flush=True)
