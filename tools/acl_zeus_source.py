"""Use the opposite-domain public Zeus initialization, matching source IDs exactly.
Zero target train/val. Frozen recurrent features; same 1200-step readout optimization across budgets.
"""
import sys, argparse, io, time, contextlib
from pathlib import Path
from xml.etree import ElementTree as ET
from collections import Counter
from acl_zeus import ROOT, D, M, R, z, tf, np, sha, validate, load, save, SEEDS, lib, OL, GS
from acl_cohorts import KO,DO,PRINT,SIZES
sys.path.insert(0,str(lib))
from app.linearization.Linearizer import Linearizer
from app.linearization.Delinearizer import Delinearizer
from app.symbolic.part_to_score import part_to_score
from score_folds import xml_events,read
OUT=D/'zeus_source'

def reference(i):
    r=R[i];p=ROOT/r['reference'];piece=ET.parse(p).find('part');fix=False
    if r['dataset'] in (OL,GS):
        text=p.with_suffix('.lmx').read_text(encoding='utf8').strip()
    else:
        bar=piece.find('measure');att=bar.find('attributes');w=Linearizer()
        if att is not None and bar.find('note') is not None and list(bar).index(att)>list(bar).index(bar.find('note')):
            # Source excerpt inherited the header halfway through its first measure.
            early=ET.Element('attributes')
            for k in ('divisions','staves'):
                item=att.find(k)
                if item is not None:att.remove(item);early.append(item)
            bar.insert(0,early);fix=True
        w.process_part(piece);text=' '.join(w.output_tokens)
    assert text
    decoder=Delinearizer();decoder.process_text(text)
    p1=xml_events(part_to_score(decoder.part_element).getroot())[0];truth=read(p)[0]
    return dict(text=text,early_header=fix,missing=(truth-p1).total(),extra=(p1-truth).total(),events=truth.total())

def make_meta():
    out={};ids=sorted({i for f in M['folds'].values() for i in f['train']['480']+f['val']})
    for i in ids:
        validate(R[i]);out[i]=reference(i)
    for d in PRINT:
        group=[v for i,v in out.items() if R[i]['dataset']==d];print(d,len(group),'exact',sum(not(v['missing']+v['extra']) for v in group),'missing/extra/events',*[sum(v[k] for v in group) for k in ['missing','extra','events']],flush=True)
    save(OUT/'labels.json',out)

def run(source,domains):
    folder=OUT/source;folder.mkdir(parents=True,exist_ok=True);labels=load(OUT/'labels.json')
    path=ROOT/'.local-tools/external-comparison-models'/('zeus-'+source+'-1.0-2024-02-12.model')
    args=z.parser.parse_args([],namespace=argparse.Namespace(**load(path/'options.json')));args.load=str(path);args.batch_size=1
    tags=z.LMXDataset.from_tags(str(path/'tags.txt'));tf.keras.utils.set_random_seed(77141)
    model=z.Model(args,tags);model.decoder_inference(model.encoder(tf.RaggedTensor.from_tensor(tf.ones([1,args.height,128,1]),ragged_rank=2)),1)
    model.built=True;model.load_weights(str(path/'weights.h5'));proj=model._target_output_layer;initial=proj.get_weights()
    protocol=dict(source=source,model=sha(path/'weights.h5'),labels=sha(OUT/'labels.json'),manifest=sha(D/'manifest.json'),mode='Zeus pretrained, readout only',seeds=SEEDS,sizes=SIZES,steps=1200,lr=.00035,tokens=1024,max_predict_length=1024,code=sha(Path(__file__)),upstream=sha(lib/'zeus/zeus.py'))
    if (folder/'protocol.json').exists():assert load(folder/'protocol.json')==protocol
    else:save(folder/'protocol.json',protocol)
    def enc(i):
        r=R[i];validate(r);im=tf.io.decode_image((ROOT/r['image']).read_bytes(),channels=1,expand_animations=False)
        im=tf.image.resize(tf.image.convert_image_dtype(im,tf.float32),[args.height,args.max_width or tf.int32.max],preserve_aspect_ratio=True,antialias=True)
        gap=args.height-int(im.shape[0]);assert gap>=0
        if gap:im=tf.pad(im,[[gap//2,gap-gap//2],[0,0],[0,0]],constant_values=1.)
        return model.encoder(tf.ragged.stack([im]),training=False)
    @tf.function(reduce_retracing=True)
    def embed(memory,ys):
        model._target_rnn.cell.setup_memory(memory)
        return model._target_rnn(model._target_embedding(tf.concat([tf.fill([tf.shape(ys)[0],1],0),ys[:,:-1]],axis=1)),training=False)
    def get(i):
        p=folder/'features'/(i+'.npz');p.parent.mkdir(exist_ok=True)
        if not p.exists():
            tgt=[tags.tags_map.get(w,0)+1 for w in labels[i]['text'].split()]+[0]
            h=embed(enc(i),tf.constant([tgt],tf.int32))[0].numpy();assert np.isfinite(h).all()
            np.savez(p,h=h,y=np.int32(tgt))
        with np.load(p) as z1:return z1['h'],z1['y']
    @tf.function(input_signature=[tf.TensorSpec([1,None,args.rnn_dim],tf.float32)])
    def decode(mem):return model.decoder_inference(mem,1024)[0]-1
    # Train only the linear layer; feature cache is keyed by encoder + actual input ID.
    @tf.function(input_signature=[tf.TensorSpec([1024,args.rnn_dim],tf.float32),tf.TensorSpec([1024],tf.int32)])
    def update(x,y):
        with tf.GradientTape() as tape:
            loss=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y,logits=proj(x)))
        opt.apply_gradients(zip(tape.gradient(loss,proj.trainable_variables),proj.trainable_variables));return loss
    opt=tf.keras.optimizers.Adam(learning_rate=tf.keras.optimizers.schedules.CosineDecay(.00035,1200,alpha=1/12));opt.build(proj.trainable_variables)
    for d in domains:
        f=M['folds'][d];dev=f['val'];test=M['tests'][d];assert not set(dev+f['train']['480'])&set(test)
        assert all(R[i]['dataset']!=d for i in dev+f['train']['480'])
        test_mem={i:enc(i) for i in test+dev}
        def predict(ids):
            pred={}
            for i in ids:
                a=decode(test_mem[i]).numpy();assert (a>=0).all();pred[i]=' '.join(tags.tags[t] for t in a)
            return pred
        for n in SIZES:
            ids=f['train'][str(n)]
            print('FEATURES',source,d,n,flush=True)
            x,y=[np.concatenate(v) for v in zip(*(get(i) for i in ids))];assert x.shape[0]==len(y)
            for seed in SEEDS:
                out=folder/d/(str(seed)+'_'+str(n));out.mkdir(parents=True,exist_ok=True)
                if (out/'result.json').exists():continue
                proj.set_weights(initial);rng=np.random.default_rng(seed);losses=[]
                for v in opt.variables():v.assign(tf.zeros_like(v))
                for step in range(1200):
                    idx=rng.integers(len(y),size=1024);losses.append(float(update(x[idx],y[idx])))
                assert np.isfinite(losses).all() and int(opt.iterations)==1200
                val=predict(dev);pred=predict(test);np.savez(out/'readout.npz',*proj.get_weights())
                save(out/'predictions.json',pred);save(out/'val.json',val)
                save(out/'result.json',dict(domain=d,seed=seed,train=ids,validation=dev,labels=len(y),unknown=int((y==1).sum()),steps=len(losses),
                    loss_by_100=np.mean(np.array(losses).reshape(-1,100),axis=1).tolist(),capped=sum(len(v.split())>=1024 for v in pred.values()),weights=sha(out/'readout.npz')))
                print('ZEUS_SOURCE',source,d,n,seed,round(losses[0],3),round(losses[-1],3),flush=True)
            del x,y
    tf.keras.backend.clear_session()
if __name__=='__main__':
    if not (OUT/'labels.json').exists():make_meta()
    if '--labels' not in sys.argv:
        run('grandstaff-lmx',[OL]);run('olimpic',[GS,DO,KO]);print('SOURCE_COMPLETE',flush=True)
