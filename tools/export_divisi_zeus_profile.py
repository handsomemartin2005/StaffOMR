"""Export the public Zeus forward pass for cross-runtime GPU profiling."""
from acl_cohorts import D,O,ROOT,OL,DO,KO,load,save,sha,validate
from acl_zeus import z,tf,lib,argparse
from pathlib import Path
import numpy as np
M=load(D/'manifest.json')
X=O/'acl_cross_01a2b129'
B=O/'acl_budget_01a2b129'
DEST=O/'divisi_peak_memory/zeus_export'
DEST.mkdir(exist_ok=True)
conf=load(D/'zeus'/OL/'protocol.json')
path=ROOT/'.local-tools/external-comparison-models'/conf['source']
assert sha(path/'weights.h5')==conf['model'] and sha(path/'tags.txt')==conf['tags']
assert sha(lib/'zeus/zeus.py')==conf['upstream']
assert sha(O/'ten_per_dataset/manifest.json')==M['frozen']
args=z.parser.parse_args([],namespace=argparse.Namespace(**load(path/'options.json')))
args.load=str(path);args.batch_size=1
assert (args.rnn_layers,args.rnn_layers_decoder,args.rnn_dim,args.timestep_width,args.cnn_resblocks,args.cnn_stages)==(2,1,192,16,2,4)
tags=z.LMXDataset.from_tags(str(path/'tags.txt'))
tf.keras.utils.set_random_seed(77141)
net=z.Model(args,tags)
net.decoder_inference(net.encoder(tf.RaggedTensor.from_tensor(tf.ones([1,args.height,128,1]),ragged_rank=2)),1)
net.built=True;net.load_weights(str(path/'weights.h5'))
proj=net._target_output_layer
initial=proj.get_weights()
weights={}
for layer in net.encoder.layers:
    w=layer.get_weights()
    if not w:continue
    print(layer.name,[a.shape for a in w])
    if isinstance(layer,tf.keras.layers.BatchNormalization):assert layer.epsilon==.001
    for j,a in enumerate(w):weights[layer.name+'_'+str(j)]=a
cell=net._target_rnn.cell
for key,layer in [('emb',net._target_embedding),('enc',cell._project_encoder_layer),
                  ('dec',cell._project_decoder_layer),('att',cell._output_layer),('lstm',cell._cells[0])]:
    for j,a in enumerate(layer.get_weights()):weights[key+'_'+str(j)]=a
assert sum(x.size for x in weights.values())+sum(x.size for x in initial)==net.count_params()
np.savez(DEST/'layers.npz',**weights)
panels=load(X/'panels.json')
for ds in [OL,DO,KO]:
    i=M['tests'][ds][0]
    r=M['rows'][i]
    validate(r)
    raw=tf.io.decode_image((ROOT/r['image']).read_bytes(),channels=1,expand_animations=False)
    cuts=[[0,len(raw)]] if ds==OL else next(q['cuts'] for q in panels[ds] if q['id']==i)
    assert len(cuts)==1
    raw=raw[cuts[0][0]:cuts[0][1]]
    x=tf.image.resize(tf.image.convert_image_dtype(raw,tf.float32),[args.height,args.max_width],preserve_aspect_ratio=True,antialias=True)
    gap=args.height-int(x.shape[0])
    x=tf.pad(x,[[gap//2,gap-gap//2],[0,0],[0,0]],constant_values=1.)
    memory=net.encoder(tf.ragged.stack([x]),training=False)
    for k in [0,5]:
        folder=(D/'zeus'/OL/('77142_5' if k else 'zero')) if ds==OL else B/ds/'5/zeus'
        if k:
            with np.load(folder/'readout.npz') as f:head=[f['arr_0'],f['arr_1']]
            assert load(folder/'result.json')['support']==sum(load(B/'plan.json')[ds]['groups'][:5],[])
        else:head=initial
        proj.set_weights(head)
        truth=(load(folder/'predictions.json')[i] if ds==OL or k else load(X/(ds+'.json'))['outputs'][i][0])
        out=net.decoder_inference(memory,args.max_predict_length)[0].numpy()
        assert ' '.join(tags.tags[j-1] for j in out)==truth
        f=DEST/f'{ds}{k}.npz'
        np.savez(f,x=x.numpy(),encoded=memory.numpy(),pred=out,kernel=head[0],bias=head[1])
        save(f.with_suffix('.json'),dict(sample=i,shots=k,image=sha(ROOT/r['image']),cut=cuts[0],driver=sha(Path(__file__)),
             readout=sha(folder/'readout.npz') if k else conf['model'],checkpoint=conf['model'],file=sha(f),layers=sha(DEST/'layers.npz'),
             output_length=len(out),parameters=net.count_params(),tensorflow=tf.__version__,expected_text=truth))
        print(ds,k,x.shape,memory.shape,len(out),flush=True)
