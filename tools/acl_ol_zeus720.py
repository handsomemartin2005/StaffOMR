"""Replay 720-step output-layer adaptation with the exact original Zeus support features."""
from acl_zeus import D,ROOT,OL,M,R,load,save,sha,validate,tf,z,np,argparse,Path,SEEDS,lmx_path
OUT=D/'ol_adapt_v2'/'zeus720'


def run():
    public=D/'zeus'/OL
    original=load(public/'protocol.json')
    path=ROOT/'.local-tools/external-comparison-models'/original['source']
    assert sha(path/'weights.h5')==original['model'] and sha(path/'tags.txt')==original['tags']
    assert sha(D/'manifest.json')==original['protocol'] and sha(ROOT/'tools/acl_zeus.py')==original['runner']
    args=z.parser.parse_args([],namespace=argparse.Namespace(**load(path/'options.json')))
    args.batch_size=1
    args.load=str(path)
    tags=z.LMXDataset.from_tags(str(path/'tags.txt'))
    tf.keras.utils.set_random_seed(77141)
    model=z.Model(args,tags)
    model.decoder_inference(model.encoder(tf.RaggedTensor.from_tensor(tf.ones([1,args.height,128,1]),ragged_rank=2)),1)
    model.built=True
    model.load_weights(str(path/'weights.h5'))
    proj=model._target_output_layer
    initial=proj.get_weights()
    rep=load(D/'replication/manifest.json')
    assert rep['main']==original['protocol']
    panels={'main':M['tests'][OL],'extra':[r['id'] for r in rep['rows']]}
    R.update({r['id']:r for r in rep['rows']})
    spec=dict(runner=sha(Path(__file__)),previous=sha(public/'protocol.json'),extra=sha(D/'replication/manifest.json'),steps=720,lr=.00035,shots=50,seeds=SEEDS)
    if (OUT/'protocol.json').exists():assert load(OUT/'protocol.json')==spec
    else:save(OUT/'protocol.json',spec)
    def encode(i):
        r=R[i]
        validate(r)
        im=tf.io.decode_image((ROOT/r['image']).read_bytes(),channels=1,expand_animations=False)
        im=tf.image.resize(tf.image.convert_image_dtype(im,tf.float32),[args.height,args.max_width or tf.int32.max],preserve_aspect_ratio=True,antialias=True)
        gap=args.height-int(im.shape[0])
        if gap:im=tf.pad(im,[[gap//2,gap-gap//2],[0,0],[0,0]],constant_values=1.)
        return model.encoder(tf.ragged.stack([im]),training=False)
    def decode(mem):
        idx=model.decoder_inference(mem,args.max_predict_length)[0].numpy()-1
        assert (idx>=0).all()
        return ' '.join(tags.tags[t] for t in idx)
    bank={i:encode(i) for ids in panels.values() for i in ids}
    test=panels['main'][0]
    assert decode(bank[test])==load(public/'zero/predictions.json')[test]
    for seed in SEEDS:
        folder=OUT/str(seed)
        if (folder/'result.json').exists():continue
        support=sum(M['supports'][OL][str(seed)][:50],[])
        assert support==load(public/f'{seed}_50/result.json')['support']
        assert not set(bank)&set(support)
        feats=[]
        for i in support:
            assert sha(lmx_path(i))==original['support_lmx'][i]
            with np.load(public/'features'/(i+'.npz')) as f:
                truth=[tags.tags_map.get(w,0)+1 for w in lmx_path(i).read_text(encoding='utf8').split()]+[0]
                assert np.array_equal(f['y'],truth)
                feats.append((f['h'],f['y']))
        x,y=[tf.constant(np.concatenate(v)) for v in zip(*feats)]
        proj.set_weights(initial)
        opt=tf.keras.optimizers.Adam(learning_rate=tf.keras.optimizers.schedules.CosineDecay(.00035,720,alpha=1/12))
        rng=np.random.default_rng(seed+10000)
        losses=[]
        for step in range(720):
            idx=tf.constant(rng.integers(len(y),size=1024),dtype=tf.int32)
            with tf.GradientTape() as tape:
                logits=proj(tf.gather(x,idx))
                loss=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.gather(y,idx),logits=logits))
            opt.apply_gradients(zip(tape.gradient(loss,proj.trainable_variables),proj.trainable_variables))
            losses.append(float(loss))
        assert np.isfinite(losses).all()
        hashes={}
        for key,ids in panels.items():
            pred={i:decode(bank[i]) for i in ids}
            save(folder/(key+'.json'),pred)
            hashes[key]=sha(folder/(key+'.json'))
            print(seed,key,len(ids),flush=True)
        np.savez(folder/'readout.npz',*proj.get_weights())
        save(folder/'result.json',dict(support=support,steps=len(losses),losses=losses,hashes=hashes,weights=sha(folder/'readout.npz')))

if __name__=='__main__':run()
