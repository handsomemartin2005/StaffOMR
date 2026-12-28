"""Replay existing Zeus checkpoints on frozen OLiMPiC-50. Run with zeus-venv."""
from acl_zeus import D, ROOT, OL, M, load, save, sha, validate, tf, z, np, argparse, Path
from acl_cohorts import SEEDS

OUT = D/'zeus_replication'

def run():
    panel = load(D/'replication/manifest.json')
    assert panel['main'] == sha(D/'manifest.json')
    rows = panel['rows']
    assert len(rows) == 191 and len({r['work'] for r in rows}) == 50
    public = D/'zeus'/OL
    cfg = load(public/'protocol.json')
    path = ROOT/'.local-tools/external-comparison-models'/cfg['source']
    assert cfg['model']==sha(path/'weights.h5') and cfg['tags']==sha(path/'tags.txt')
    assert cfg['upstream']==sha(ROOT/'.local-tools/olimpic-icdar24/zeus/zeus.py')
    cases = [('zero', public/'zero')]
    for k in (50, 5, 20):
        for seed in SEEDS:
            folder=public/f'{seed}_{k}'
            assert load(folder/'result.json')['support']==sum(M['supports'][OL][str(seed)][:k],[])
            cases.append((folder.name,folder))
    for n in (240,480):
        for seed in SEEDS:
            folder=D/'zeus_source/grandstaff-lmx'/OL/f'{seed}_{n}'
            assert load(folder/'result.json')['train']==M['folds'][OL]['train'][str(n)]
            cases.append(('source_'+folder.name,folder))
    protocol=dict(panel=sha(D/'replication/manifest.json'),script=sha(Path(__file__)),model=cfg['model'],readouts={name:sha(p/'readout.npz') for name,p in cases})
    if (OUT/'protocol.json').exists():assert load(OUT/'protocol.json')==protocol
    else:save(OUT/'protocol.json',protocol)
    args=z.parser.parse_args([],namespace=argparse.Namespace(**load(path/'options.json')))
    args.load=str(path)
    args.batch_size=1
    tags=z.LMXDataset.from_tags(str(path/'tags.txt'))
    tf.keras.utils.set_random_seed(77141)
    model=z.Model(args,tags)
    model.decoder_inference(model.encoder(tf.RaggedTensor.from_tensor(tf.ones([1,args.height,128,1]),ragged_rank=2)),1)
    model.built=True
    model.load_weights(str(path/'weights.h5'))
    proj=model._target_output_layer
    def enc(r):
        validate(r)
        im=tf.io.decode_image((ROOT/r['image']).read_bytes(),channels=1,expand_animations=False)
        im=tf.image.resize(tf.image.convert_image_dtype(im,tf.float32),[args.height,args.max_width or tf.int32.max],preserve_aspect_ratio=True,antialias=True)
        gap=args.height-int(im.shape[0])
        if gap:im=tf.pad(im,[[gap//2,gap-gap//2],[0,0],[0,0]],constant_values=1.)
        return model.encoder(tf.ragged.stack([im]),training=False)
    def decode(memory):
        tokens=model.decoder_inference(memory,args.max_predict_length)[0].numpy()-1
        assert (tokens>=0).all()
        return ' '.join(tags.tags[k] for k in tokens)
    bank={r['id']:enc(r) for r in rows}
    check_id=M['tests'][OL][0]
    check_mem=enc(M['rows'][check_id])
    for name,p in cases:
        dest=OUT/(name+'.json')
        assert protocol['readouts'][name]==load(p/'result.json')['weights']
        if dest.exists():continue
        with np.load(p/'readout.npz') as w:
            if name=='zero':assert all(np.array_equal(a,b) for a,b in zip(proj.get_weights(),w.values()))
            proj.set_weights(list(w.values()))
        assert decode(check_mem)==load(p/'predictions.json')[check_id]
        pred={i:decode(memory) for i,memory in bank.items()}
        save(dest,pred)
        print(name,len(pred),flush=True)

if __name__=='__main__':run()
