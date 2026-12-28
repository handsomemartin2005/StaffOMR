"""Diagnostic Zeus readout adaptation on five pages of projected MUSCIMA++ labels.
Run 'labels' and 'score' under project Python and 'adapt' in zeus-venv.
"""
import argparse,io,csv
from collections import Counter
from pathlib import Path
import numpy as np
from acl_cohorts import D,O,ROOT,OL,MU,sha,load,save,validate
X=O/'acl_cross_01a2b129'
OUT=O/'divisi_muscima_zeus'
MAN=load(D/'manifest.json')
assert sha(O/'ten_per_dataset/manifest.json')==MAN['frozen']
support=load(X/'matched'/MU/'5/dual/result.json')['support']
assert support==load(X/'matched'/MU/'5/grammar/result.json')['support']
assert len(set(support))==5 and not set(support)&set(MAN['tests'][MU])
test=load(X/'panels.json')[MU]
assert {r['id'] for r in test}==set(MAN['tests'][MU])
def labels():
    from staff_query_hand import read_page,attrs_to_event,CLEF_BASES
    from staff_query_evaluate import score_xml
    from staff_query_lmx import staff_query_parts,piano_part,linearize_piano
    from acl_rescore import Linearizer,xml_events,token,lmx_to_xml
    from xml.etree import ElementTree as ET
    import cv2
    result=[]
    for i in support:
        r=MAN['rows'][i]
        validate(r)
        assert not r['test']
        h=cv2.imread(str(ROOT/r['image']),0).shape[0]
        bars=sorted(read_page(ROOT/r['reference'],with_geometry=True,use_c_line=True),key=lambda b:b[-1][1])
        for j in range(0,len(bars),2):
            pair=bars[j:j+2]
            low=round((bars[j-1][-1][1]+bars[j][-1][1])/2) if j else 0
            high=round((bars[j+1][-1][1]+bars[j+2][-1][1])/2) if j+2<len(bars) else h
            assert 0<=low<high<=h
            ev=[]
            for staff,(_,_,_,rows,_) in enumerate(pair,1):
                for x,y,rest,typ,dots,ratio,alter,base,key,grace in rows:
                    attr=list(map(int,[rest,typ,dots,ratio,alter,CLEF_BASES.index(base),grace]))
                    p,d=attrs_to_event(attr,float(y))
                    ev.append(dict(pitch=p,duration=str(d),x=float(x),y=float(y),staff=staff,attributes=attr))
            gold=Counter(token(e['pitch'],e['duration']) for e in ev)
            root=score_xml(ev).getroot()
            assert xml_events(root)[0]==gold
            part=piano_part(staff_query_parts(root))
            for n in part.iter('note'):
                if n.find('pitch') is None:continue
                alteration=int(n.findtext('pitch/alter'))
                ET.SubElement(n,'accidental').text={0:'natural',1:'sharp',-1:'flat'}[alteration]
            t=linearize_piano(part,Linearizer,io.StringIO())
            back=xml_events(lmx_to_xml(t))[0]
            result.append(dict(id=i,cut=[low,high],tokens=t.split(),events=len(ev),
                               missing=(gold-back).total(),extra=(back-gold).total()))
    assert {r['id'] for r in result}==set(support)
    print(len(result),max(len(r['tokens']) for r in result),{k:sum(r[k] for r in result) for k in ['events','missing','extra']})
    save(OUT/'labels.json',result)
def adapt():
    from acl_zeus import tf,z,lib
    cfg=load(D/'zeus'/OL/'protocol.json')
    path=ROOT/'.local-tools/external-comparison-models'/cfg['source']
    assert sha(path/'weights.h5')==cfg['model']==load(X/(MU+'.json'))['model']
    assert sha(path/'tags.txt')==cfg['tags'] and sha(lib/'zeus/zeus.py')==cfg['upstream']
    args=z.parser.parse_args([],namespace=argparse.Namespace(**load(path/'options.json')))
    args.load=str(path);args.batch_size=1
    tags=z.LMXDataset.from_tags(str(path/'tags.txt'))
    tf.keras.utils.set_random_seed(77141)
    net=z.Model(args,tags)
    net.decoder_inference(net.encoder(tf.RaggedTensor.from_tensor(tf.ones([1,args.height,128,1]),ragged_rank=2)),1)
    net.built=True;net.load_weights(str(path/'weights.h5'))
    proj=net._target_output_layer
    @tf.function(reduce_retracing=True)
    def embed(memory,y):
        net._target_rnn.cell.setup_memory(memory)
        return net._target_rnn(net._target_embedding(tf.concat([tf.fill([1,1],0),y[:,:-1]],axis=1)),training=False)
    def enc(r,cut):
        validate(r)
        raw=tf.io.decode_image((ROOT/r['image']).read_bytes(),channels=1,expand_animations=False)
        x=tf.image.resize(tf.image.convert_image_dtype(raw[cut[0]:cut[1]],tf.float32),[args.height,args.max_width],preserve_aspect_ratio=True,antialias=True)
        gap=args.height-int(x.shape[0])
        return net.encoder(tf.ragged.stack([tf.pad(x,[[gap//2,gap-gap//2],[0,0],[0,0]],constant_values=1.)]),training=False)
    cfg=dict(driver=sha(Path(__file__)),support=support,labels=sha(OUT/'labels.json'),model=cfg['model'],
             panels=sha(X/'panels.json'),seed=77141,updates=120,cap=args.max_predict_length)
    if not (OUT/'trained.json').exists():
        bank=[];unknown=0
        for r in load(OUT/'labels.json'):
            assert r['id'] in support
            unknown+=sum(t not in tags.tags_map for t in r['tokens'])
            y=[tags.tags_map.get(t,0)+1 for t in r['tokens']]+[0]
            bank.append((embed(enc(MAN['rows'][r['id']],r['cut']),tf.constant([y],tf.int32))[0].numpy(),np.int32(y)))
        x,y=[tf.constant(np.concatenate(v)) for v in zip(*bank)]
        opt=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(.00035,120,alpha=1/12))
        rng=np.random.default_rng(87141)
        losses=[]
        for step in range(120):
            idx=tf.constant(rng.integers(len(y),size=1024),tf.int32)
            with tf.GradientTape() as tape:
                loss=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.gather(y,idx),logits=proj(tf.gather(x,idx))))
            opt.apply_gradients(zip(tape.gradient(loss,proj.trainable_variables),proj.trainable_variables))
            losses.append(float(loss))
        assert np.isfinite(losses).all()
        np.savez(OUT/'readout.npz',*proj.get_weights())
        save(OUT/'trained.json',dict(protocol=cfg,checkpoint=sha(OUT/'readout.npz'),losses=losses,unknown=unknown))
    info=load(OUT/'trained.json')
    assert info['protocol']==cfg and info['checkpoint']==sha(OUT/'readout.npz')
    with np.load(OUT/'readout.npz') as data:proj.set_weights([data[k] for k in data.files])
    for r in test:
        f=OUT/'predictions'/(r['id']+'.json')
        if f.exists():continue
        texts=[]
        for cut in r['cuts']:
            t=net.decoder_inference(enc(r,cut),args.max_predict_length)[0].numpy()-1
            texts.append(' '.join(tags.tags[j] for j in t))
        save(f,texts)
        print(r['id'],[len(t.split()) for t in texts],flush=True)
def score():
    from acl_rescore import gold,counts,xml_events,lmx_to_xml
    pages={}
    for r in test:
        validate(r)
        p=Counter();errors=0
        f=OUT/'predictions'/(r['id']+'.json')
        texts=load(f)
        assert len(texts)==len(r['cuts'])
        for s in texts:
            try:p.update(xml_events(lmx_to_xml(s))[0])
            except Exception:errors+=1
        pages[r['id']]=dict(**counts(p,gold(r['id'])),errors=errors,capped=sum(len(s.split())>=700 for s in texts),predictions=sha(f))
    c={k:sum(v[k] for v in pages.values()) for k in ['reference','matches','predicted','errors','capped']}
    assert len(pages)==10 and c['reference']==1837
    c['event_f1']=200*c['matches']/(c['predicted']+c['reference'])
    save(OUT/'scores.json',dict(total=c,pages=pages,training=sha(OUT/'trained.json')))
    print(c)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=['labels','adapt','score'])
    globals()[ap.parse_args().task]()
