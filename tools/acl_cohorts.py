"""Freeze low-resource transfer panels, whole-page support sets and input provenance."""
from collections import Counter,defaultdict
import hashlib,json,random,sys,tarfile
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'outputs'; S=O/'rigor_scale'; D=O/'acl_transfer'; T=O/'five_domain_transfer'
sys.path.insert(0,str(T))
OL,GS,DO,KO,MU,DE='OLiMPiC','GrandStaff-LMX','DoReMi','Kozeluh','MUSCIMA++','Debussy'
PRINT=[OL,GS,DO,KO]; SEEDS=[77141,77142,77143]; SIZES=[120,240,480]; SHOTS=[1,5,10,20,50]
def load(path):
    data = json.loads(path.read_bytes())
    if path == D / "manifest.json":
        for row in data["rows"].values():
            for field in ("image", "reference", "cache"):
                if field in row:
                    row[field] = row[field].replace(chr(92), "/")
    return data
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8');tmp.replace(path)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pixels(p):
    x=cv2.imread(str(p),0);return hashlib.sha256(str(x.shape).encode()+x.tobytes()).hexdigest()
def validate(r):
    for k in ['image','reference']:
        assert sha(ROOT/r[k])==r[k+'_sha256'],(r['id'],k)
def archive_ids(test):
    # The flat file indices are NOT the official ordering. Join by XML contents.
    targets={tuple((ROOT/r['reference']).read_bytes().split()):r['id'] for r in test}
    hits=defaultdict(list)
    with tarfile.open(ROOT/'data/shared_training_sources/grandstaff-lmx.2024-02-12.tar.gz') as f:
        for item in f:
            if item.name.endswith('.musicxml'):
                key=tuple(f.extractfile(item).read().split())
                if key in targets:hits[targets[key]].append(item.name.split('/',1)[1][:-9])
    allowed=set((ROOT/'data/shared_training_sources/samples.test.txt').read_text().splitlines())
    assert len(hits)==10 and all(len(v)==1 and v[0] in allowed for v in hits.values()),hits
    return {i:v[0] for i,v in hits.items()}
def main():
    from staff_query_data import CORPUS,strips,derive
    from check_works import signatures
    from staff_query_hand import read_page
    cv2.setNumThreads(1);D.mkdir(exist_ok=True)
    frozen=O/'ten_per_dataset/manifest.json';pages=load(frozen)['pages']
    m={r['id']:r for r in load(S/'manifest.json')};a={r['id']:r for r in load(S/'staff_supervision.json')}
    prior=load(S/'640/native_folds.json');tests={d:f['test'] for d,f in prior.items()}
    for d in [OL,GS,DE]:
        assert Counter((r['image_sha256'],r['reference_sha256'],r['page']) for i in tests[d] for r in [m[i]])==Counter((v['image_sha256'],v['reference_sha256'],p['page']) for p in pages if p['dataset']==d for v in p['items'])
    for d,fn in [(DO,'doremi_expanded'),(KO,'zero_shot_new_pages')]:
        old=[r for r in load(O/fn/'manifest.json') if r.get('fixed_id') or r.get('dataset')==KO]
        assert len(old)==10
        for r in old:validate(r)
        assert {r['reference_sha256'] for r in old}=={m[i]['reference_sha256'] for i in tests[d]}
        if d==DO:assert {r['image_sha256'] for r in old}=={m[i]['image_sha256'] for i in tests[d]}
        else:
            from cohort import spans
            for r in old:
                im=cv2.imread(str(ROOT/r['image']),0)
                assert Counter(hashlib.sha256(im[y:z].tobytes()).hexdigest() for y,z in spans(im))==Counter(hashlib.sha256(cv2.imread(str(ROOT/m[i]['image']),0).tobytes()).hexdigest() for i in tests[d] if m[i]['reference_sha256']==r['reference_sha256'])
    gs=archive_ids([m[i] for i in tests[GS]])
    for i,stem in gs.items():m[i]['work']=stem.rsplit('/',1)[0]
    print('GrandStaff test works',set(gs.values()),flush=True)
    pools={d:[i for i,r in m.items() if r['dataset']==d and r['split']=='train' and a[i]['locations']>0] for d in PRINT}
    dev={d:[i for i,r in m.items() if r['dataset']==d and r['split']=='val'] for d in PRINT}
    for d in PRINT:
        assert len(pools[d])>=160
        assert not {m[i]['work'] for i in dev[d]}&{m[i]['work'] for i in pools[d]}
    # No target validation; even the operating threshold is chosen on source only.
    folds={}
    for d in PRINT+[MU]:
        sources=[x for x in PRINT if x!=d]
        folds[d]=dict(val=sum((dev[x] for x in sources),[]),train={str(n):sum((pools[x][:n//len(sources)] for x in sources),[]) for n in SIZES},targets=[d] if d!=MU else [MU,DE])
    mus=load(O/'style_experts/hand/split.json');tests[MU]=mus['test']
    by_sample={r['sample']:r for r in load(O/'staff_query_ten/all_local_test/manifest.json') if r['dataset']==MU}
    for i in mus['train']+tests[MU]:
        test=i in tests[MU];r=next(p['items'][0] for p in pages if p['page']==i) if test else by_sample[i]
        m[i]=dict(r,id=i,dataset=MU,work=i.split('_')[2],page=i,test=test,split='test' if test else 'support')
        if not test:
            full=ROOT/'data/muscima_pp/CVC_MUSCIMA_PP_Annotated-Images/fulls'/(i+'.png')
            m[i].update(image=full.relative_to(ROOT).as_posix(),image_sha256=sha(full))
    assert set(tests[MU])=={p['page'] for p in pages if p['dataset']==MU}
    for k in (1,2):assert not {i.split('_')[k] for i in mus['train']}&{i.split('_')[k] for i in tests[MU]}
    unit={MU:[[i] for i in mus['train']],GS:[],OL:[]}
    gs_test={v.split('-')[0] for v in (m[i]['work'].rsplit('/',1)[1] for i in tests[GS])}
    seen=set()
    for i in pools[GS]:
        r=m[i]; work=r['work'].rsplit('/',1)[1].split('-')[0];bars=r['page'].split('_m-')[-1]
        if work not in gs_test and (work,bars) not in seen:
            seen.add((work,bars));unit[GS].append([i])
    print('support GS',len(unit[GS]),'MU',len(unit[MU]),flush=True)
    tr=defaultdict(list)
    for s in (CORPUS/'samples.train.txt').read_text().splitlines():tr[s.rsplit('-s',1)[0]].append(s)
    possible=sorted(tr);random.Random(41173).shuffle(possible)
    used={m[i]['work'] for i in tests[OL]+dev[OL]};seen_px=set();titles=set();grams=set()
    for i in tests[OL]:
        t,g=signatures(m[i]);titles.update(t);grams.update(g);seen_px.add(pixels(ROOT/m[i]['image']))
    cache=D/'support';cache.mkdir(exist_ok=True)
    for pg in possible:
        work=pg.split('/')[1]
        if work in used:continue
        entries=[];px=set()
        for s in sorted(tr[pg]):
            i='support_'+s.replace('/','_');img=CORPUS/(s+'.png');xml=CORPUS/(s+'.musicxml')
            r=dict(id=i,dataset=OL,work=work,page=pg,test=False,split='support',image=img.relative_to(ROOT).as_posix(),reference=xml.relative_to(ROOT).as_posix(),image_sha256=sha(img),reference_sha256=sha(xml))
            t,g=signatures(r);digest=pixels(img)
            if t&titles or g&grams or digest in seen_px|px:break
            sections=strips(img,True,False,True);labels=derive(xml,sections,visible_only=True)
            if not labels or not any(labels):break
            arrays={}
            for j,((im,_),lab) in enumerate(zip(sections,labels)):
                arrays['im'+str(j)]=im;arrays['labels'+str(j)]=np.float32(lab).reshape(-1,10)
            px.add(digest);entries.append((r,arrays))
        else:
            used.add(work);seen_px.update(px);unit[OL].append([r['id'] for r,_ in entries])
            for r,arrays in entries:
                i=r['id'];m[i]=r;np.savez_compressed(cache/(i+'.npz'),**arrays)
            if len(unit[OL])==64:break
    supports={}
    for d,groups in unit.items():
        print(d,len(groups),flush=True);assert len(groups)>=max(SHOTS)
        supports[d]={}
        for seed in SEEDS:
            order=groups[:];random.Random(seed+29).shuffle(order);supports[d][str(seed)]=order[:max(SHOTS)]
    ids={i for f in folds.values() for i in f['train']['480']+f['val']}|{i for v in tests.values() for i in v}|{i for v in unit.values() for g in v for i in g}
    m={i:m[i] for i in sorted(ids)}
    for i,r in m.items():
        validate(r);r['pixels']=pixels(ROOT/r['image'])
        if r['dataset']!=MU:
            path=(cache if i.startswith('support_') else S/'staff_inputs')/(i+'.npz')
            r['cache']=path.relative_to(ROOT).as_posix();r['cache_sha256']=sha(path)
    for d,f in folds.items():
        src=f['train']['480']+f['val'];test=sum([tests[x] for x in f['targets']],[]);support=sum(unit.get(d,[]),[])
        assert all(m[i]['dataset'] not in f['targets'] for i in src)
        for x,y in [(src,test),(support,test),(src,support),(f['train']['480'],f['val'])]:
            assert not {m[i]['pixels'] for i in x}&{m[i]['pixels'] for i in y}
        assert not {m[i]['work'] for i in support}&{m[i]['work'] for i in test}
        if d!=MU:
            title=set();grams=set()
            for i in test:
                t,g=signatures(m[i]);title.update(t);grams.update(g)
            for i in src+support:
                t,g=signatures(m[i]);assert not (t&title or g&grams),(d,i,t&title,len(g&grams))
    for d,v in tests.items():assert len({m[i]['page'] for i in v})==10
    payload=dict(frozen=sha(frozen),rows=m,folds=folds,tests=tests,supports=supports,grandstaff_stems=gs,reviewed=sha(O/'staff_query_ten/selective_base/reference_consistency_audit.csv'))
    if (D/'manifest.json').exists():assert load(D/'manifest.json')==payload
    save(D/'manifest.json',payload);print('FROZEN',len(m),sha(D/'manifest.json'))
if __name__=='__main__':main()
