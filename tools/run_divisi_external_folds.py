"""Run the archived OLiMPiC low-budget sequence recipes on other frozen folds."""
import argparse, json, hashlib, random, subprocess, sys, os
from pathlib import Path
from collections import Counter,defaultdict

ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'outputs'
ORIG=O/'acl_groupA_01a2b129'
TR=O/'acl_smt_tromr_01a2b129/official/tromr'
PLAN=O/'acl_budget_01a2b129/plan.json'
MAN=O/'acl_transfer/manifest.json'
load=lambda p: json.loads(p.read_bytes())
digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def prepare(d,ds):
    m=load(MAN)
    assert m['frozen']==digest(O/'ten_per_dataset/manifest.json')
    source=m['folds'][ds]['train']['480']
    target=sum(load(PLAN)[ds]['groups'][:5],[])
    test=m['tests'][ds]
    assert len(set(source+target+test))==len(source+target+test)
    rows=m['rows']
    assert len(source)==480 and all(rows[i]['dataset']!=ds for i in source)
    assert len({rows[i]['page'] for i in target})==5 and len({rows[i]['page'] for i in test})==10
    for i in source+target+test:
        for key in ['image','reference']:
            assert digest(ROOT/rows[i][key])==rows[i][key+'_sha256']
    assert not {rows[i]['image_sha256'] for i in test}&{rows[i]['image_sha256'] for i in source+target}
    gen=random.Random(77142)
    def stream(pool,n):return sum([gen.sample(pool,len(pool)) for _ in range(n//len(pool)+1)],[])[:n]
    a,b,c=stream(source,4800),stream(source,360),stream(target,120)
    batches=[a[j:j+4] for j in range(0,4800,4)]+[[v]+b[j*3:j*3+3] for j,v in enumerate(c)]
    (d/'labels').mkdir(exist_ok=True,parents=True)
    tests=[dict(rows[i],id=f'i{j:03}',original_id=i) for j,i in enumerate(test)]
    for name,data in [('train',[rows[i] for i in source+target]),('manifest',tests),('batches',batches)]:
        p=d/(name+'.json')
        if p.exists():assert data==load(p)
        else:p.write_text(json.dumps(data,indent=1),encoding='utf8')
    scripts={}
    for f in ['dataA','metrics','labels_a','tr_a','train_tr','infer_tr','smt_a','zeus_a']:
        p=ORIG/(f+'.py')
        s=p.read_text(encoding='utf8').replace("('manifest','full')","('manifest',)").replace("['manifest','full']","['manifest']")
        s=s.replace("if len(results)==len(rows):assert total['reference']==(1798 if len(rows)==34 else 95369)","")
        s=s.replace('for panel in (\'manifest\',):','for panel in (\'manifest\',):')
        s=s.replace("str(R/'.local-tools/olimpic-icdar24/zeus')","str(R/'.local-tools/olimpic-icdar24/zeus')")
        q=d/p.name
        if q.exists():assert s==q.read_text(encoding='utf8')
        else:q.write_text(s,encoding='utf8')
        scripts[f]=[digest(p),digest(q)]
    proto=dict(dataset=ds,seed=77142,manifest=digest(MAN),frozen=m['frozen'],plan=digest(PLAN),scripts=scripts,
               train=digest(d/'train.json'),test=digest(d/'manifest.json'),stream=digest(d/'batches.json'))
    p=d/'protocol.json'
    if p.exists():assert load(p)==proto
    else:p.write_text(json.dumps(proto,indent=1))
    launch(d,'labels_a')

def launch(d,name):
    exe=ROOT/'.local-tools/zeus-venv/Scripts/python.exe' if name=='zeus_a' else Path(sys.executable)
    log=d/(name+'.log')
    with log.open('a',encoding='utf8') as f:
        res=subprocess.run([str(exe),'-u',str(d/(name+'.py'))],cwd=TR if name in ('train_tr','infer_tr') else ROOT,
                            env=dict(os.environ,PYTHONUTF8='1',HF_HUB_OFFLINE='1'),stdout=f,stderr=subprocess.STDOUT)
    if res.returncode:raise RuntimeError(log.read_text(encoding='utf8',errors='replace')[-1100:])

def score(d,ds,arm):
    sys.path.insert(0,str(ORIG))
    from metrics import read,counts,xml_events,lmx_to_xml,kern_events,krn,decode
    groups=defaultdict(list)
    for r in load(d/'manifest.json'):groups[r['page']].append(r)
    records={}
    for page,rs in groups.items():
        assert len({r['reference'] for r in rs})==1
        gold=read(ROOT/rs[0]['reference'])[0]
        pred=Counter()
        caps=errors=0
        hashes={}
        for r in rs:
            p=d/'raw'/arm/(r['id']+'.json')
            raw=load(p)
            hashes[p.name]=digest(p)
            if arm.startswith('Zeus'):
                caps+=int(raw['truncated'])
                try:pred.update(xml_events(lmx_to_xml(raw['text']))[0])
                except Exception:errors+=1
            elif arm.startswith('SMT'):
                caps+=int(raw['truncated'])
                path=p.with_suffix('.txt')
                hashes[path.name]=digest(path)
                pred.update(kern_events(krn(path.read_text(encoding='utf8')))[0])
            else:
                for st in raw:
                    caps+=int(st['truncated'])
                    pred.update(decode(st))
        records[page]=dict(**counts(pred,gold),caps=caps,errors=errors,inputs=len(rs),hashes=hashes)
    c=sum((Counter({k:v for k,v in row.items() if k!='hashes'}) for row in records.values()),Counter())
    assert len(records)==10 and c['reference']=={'DoReMi':656,'Kozeluh':4482,'GrandStaff-LMX':884}[ds]
    score=200*c['matches']/(c['reference']+c['predicted'])
    ck=d/(arm+('.h5' if arm.startswith('Zeus') else '.pt'))
    (d/(arm+'_scores.json')).write_text(json.dumps(dict(protocol=digest(d/'protocol.json'),checkpoint=digest(ck),total=c,event_f1=score,pages=records),indent=1))
    print(ds,arm,score,c,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=['prepare','SMT','TrOMR','Zeus','score'])
    ap.add_argument('folds',nargs='*',default=['DoReMi','Kozeluh','GrandStaff-LMX'])
    args=ap.parse_args()
    for ds in args.folds:
        d=O/('divisi_external_'+ds)
        if args.task=='prepare':prepare(d,ds);continue
        for arm in (['SMT','TrOMR','Zeus'] if args.task=='score' else [args.task]):
            if args.task!='score':
                if arm=='TrOMR':
                    if not (d/'TrOMR5.pt').exists():launch(d,'train_tr')
                    launch(d,'infer_tr')
                else:launch(d,{'Zeus':'zeus_a','SMT':'smt_a'}[arm])
            for suffix in ('','5'):score(d,ds,arm+suffix)
