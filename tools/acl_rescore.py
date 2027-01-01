"""Read-only rescore of every complete trial. No dropping empty outputs, failures or long sequences."""
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import sys,csv,json,io,contextlib,math,argparse,statistics
from acl_cohorts import D,ROOT,O,OL,GS,MU,KO,DE,DO,PRINT,SEEDS,SHOTS,SIZES,load,save,sha,validate
from score_folds import read,token,counts,xml_events,lmx_to_xml
import numpy as np
sys.path.insert(0,str(ROOT/'.local-tools/olimpic-icdar24'))
from staff_query_lmx import linearize_staff_query,staff_query_parts
from rapidfuzz.distance.Levenshtein import distance
M=load(D/'manifest.json');R=M['rows']
REVIEW=O/'staff_query_ten/selective_base/reference_consistency_audit.csv'
EXPECTED={OL:1798,GS:884,MU:1837,DE:4121,KO:4482,DO:656}
@lru_cache(None)
def gold(i):
    if R[i]['dataset']!=MU:return read(ROOT/R[i]['reference'])[0]
    with REVIEW.open(encoding='utf-8-sig') as f:return Counter(token(r['reviewed'],r['duration']) for r in csv.DictReader(f) if r['dataset']==MU and r['page']==i)
@lru_cache(None)
def truth_seq(i):
    p=(ROOT/R[i]['reference']).with_suffix('.lmx' if R[i]['dataset']==OL else '.lmx.txt');return p.read_text(encoding='utf8').split()
def seq_from_events(ev):
    from app.linearization.Linearizer import Linearizer
    from staff_query_evaluate import score_xml
    if not ev:return []
    items=[dict(pitch=p,duration=t,staff=s+1,x=x,y=y,attributes=a) for _,p,t,s,x,y,a in ev]
    root=score_xml(items).getroot();assert xml_events(root)[0]==Counter(token(e[1],e[2]) for e in ev)
    return linearize_staff_query(staff_query_parts(root),Linearizer,io.StringIO()).split()
def flatten(c):
    return {**{k:int(c[k]) for k in ['reference','predicted','matches','pitch_matches','duration_matches','edit','tokens','failed','empty','capped','conversion_failed','inputs']},
            **{k:200*c[v]/max(1,c['predicted']+c['reference']) for k,v in [('event_f1','matches'),('pitch_f1','pitch_matches'),('duration_f1','duration_matches')]},
            'ser':100*c['edit']/c['tokens'] if c['tokens'] else None}

def rescore(pred,d,threshold=None,cap=None,dev=False):
    if not dev:assert set(pred)==set(M['tests'][d])
    pages=defaultdict(Counter);groups=defaultdict(Counter);failures=[];details={}
    for i,v in pred.items():
        page=R[i]['page'] if not dev else i;group=page if d==KO and not dev else i
        c=pages[page];c['inputs']+=1;seq=[]
        if threshold is None:
            seq=v.split();c['capped']+=int(len(seq)>=cap)
            try:
                with contextlib.redirect_stderr(io.StringIO()):p=xml_events(lmx_to_xml(v))[0]
            except Exception as e:
                p=Counter();c['failed']+=1;failures.append([i,'lmx_to_xml',repr(e)])
        else:
            ev=[e for e in v if e[0]>=threshold];p=Counter(token(e[1],e[2]) for e in ev)
            if d in (OL,GS) and not dev:
                try:seq=seq_from_events(ev)
                except Exception as e:
                    if isinstance(e,(ImportError,ModuleNotFoundError)):raise
                    c['conversion_failed']+=1;failures.append([i,'xml_to_lmx',repr(e)])
        if d in (OL,GS) and not dev:
            ref=truth_seq(i);c['tokens']+=len(ref);c['edit']+=distance(seq,ref)
        c['empty']+=int(not p);groups[group].update(p);details[group]=(page,i)
    for group,p in groups.items():
        page,i=details[group];pages[page].update(counts(p,gold(i)))
    total=flatten(sum(pages.values(),Counter()))
    if not dev:assert len(pages)==10 and total['reference']==EXPECTED[d],(d,total)
    return dict(total=total,pages={p:flatten(c) for p,c in pages.items()},failures=failures)

def table(path,rows):
    if not rows:return
    tmp=path.with_suffix('.partial')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)

def check_data():
    protocol = D / "runs/protocol.json"
    PROTO = load(protocol)
    assert sha(D/'manifest.json')==PROTO['manifest'] and sha(REVIEW)==M['reviewed'] and sha(O/'ten_per_dataset/manifest.json')==M['frozen']
    for p,h in PROTO['code'].items():assert sha(ROOT/p)==h
    for i,r in R.items():
        validate(r)
        if 'cache' in r:assert sha(ROOT/r['cache'])==r['cache_sha256']
    for d,f in M['folds'].items():
        prev=set();test=sum((M['tests'][target] for target in f['targets']),[])
        for n in SIZES:
            ids=f['train'][str(n)];assert len(set(ids))==len(ids)==n and prev<set(ids);prev=set(ids)
            dom=Counter(R[i]['dataset'] for i in ids);assert set(dom)==set(PRINT)-{d} and len(set(dom.values()))==1
        assert not set(f['val'])&prev
        assert not any(R[i]['dataset'] in f['targets'] for i in list(prev)+f['val'])
        for units in M['supports'].get(d,{}).values():
            ids=sum(units,[]);assert len(units)==len({R[i]['page'] for i in ids})==50 and not set(ids)&set(test)
            assert not {R[i]['work'] for i in ids}&{R[i]['work'] for i in test}
            if d==MU:assert not {i.split('_')[1] for i in ids}&{i.split('_')[1] for i in test}
            if d==OL:
                official=(ROOT/'.local-tools/olimpic-1.0-synthetic/samples.train.txt').read_text().splitlines()
                assert {R[i]['image'] for i in ids}=={'.local-tools/olimpic-1.0-synthetic/'+s+'.png' for s in official if s.rsplit('-s',1)[0] in {R[i]['page'] for i in ids}}

def main():
    protocol = D / "runs/protocol.json"
    PROTO = load(protocol)
    PH = sha(protocol)
    ap=argparse.ArgumentParser();ap.add_argument('--audit',action='store_true');ap.add_argument('--strict',action='store_true');ap.add_argument('--external-only',action='store_true');args=ap.parse_args()
    if args.audit or args.strict:check_data()
    metrics=[];pages=[];errors=[];missing=[];streams={};inventory=[]
    scorer=sha(Path(__file__))+sha(ROOT/'tools/staff_query_evaluate.py')+sha(ROOT/'tools/staff_query_lmx.py')
    def evaluate(folder,d,arm,seed,n,stage,meta,threshold=None,cap=None):
        file=folder/('predictions.json' if threshold is None else d+'_predictions.json');key=folder.relative_to(D).as_posix()
        dest=D/'rescore'/key/(d+'.json');h=sha(file)+sha(folder/'result.json')+scorer
        cache=load(dest) if dest.exists() else {}
        if args.audit or cache.get('hash')!=h:
            cache=rescore(load(file),d,threshold,cap);cache['hash']=h
            if threshold is None and n:
                val=load(folder/'val.json');assert set(val)==set(meta['validation']);cache['source_dev']=rescore(val,d,cap=cap,dev=True)
            save(dest,cache)
        if threshold is not None:
            for pg,c in cache['pages'].items():
                old=meta['results'][d]['pages'][pg]
                for field in ('reference','predicted','matches','pitch_matches','duration_matches','event_f1'):assert c[field]==old[field],(key,pg,field)
            assert cache['total']['event_f1']==meta['results'][d]['total']['event_f1']
        else:assert cache['total']['capped']==meta['capped']
        info=dict(dataset=d,arm=arm,seed=seed,source=n,stage=stage,run=key)
        items=meta.get('support',meta.get('train',[]));dev=cache.get('source_dev',{}).get('total',{})
        metrics.append(dict(**info,**cache['total'],steps=meta.get('steps',meta.get('updates')),labels=meta.get('locations',meta.get('labels',0)),train_systems=len(items),val_systems=len(meta.get('validation',[])),validation_event_f1=dev.get('event_f1',meta.get('curve',[{}])[-1].get('val_event_f1')),val_capped=dev.get('capped'),val_failed=dev.get('failed'),threshold=threshold,unknown=meta.get('unknown',0)))
        for pg,c in cache['pages'].items():pages.append(dict(**info,page=pg,**c))
        for i,status,e in cache['failures']:errors.append(dict(**info,id=i,status=status,error=e))
        inventory.append(dict(run=key,dataset=d,prediction_sha256=sha(file),result_sha256=sha(folder/'result.json'),rescore_sha256=sha(dest)))
    for d in PRINT:
        base=D/'zeus_source'/('grandstaff-lmx' if d==OL else 'olimpic')
        for n in SIZES:
            for seed in SEEDS:
                folder=base/d/f'{seed}_{n}'
                if not (folder/'result.json').exists():missing.append(str(folder));continue
                meta=load(folder/'result.json');assert sha(folder/'readout.npz')==meta['weights'] and meta['steps']==1200
                assert meta['train']==M['folds'][d]['train'][str(n)] and meta['validation']==M['folds'][d]['val']
                assert load(base/'protocol.json')['code']==sha(ROOT/'tools/acl_zeus_source.py')
                evaluate(folder,d,'Zeus-source',seed,n,'source',meta,cap=1024)
    for d in [OL,GS]:
        for seed,k in [(0,0)]+[(s,k) for s in SEEDS for k in SHOTS]:
            folder=D/'zeus'/d/('zero' if not k else f'{seed}_{k}')
            if not (folder/'result.json').exists():missing.append(str(folder));continue
            meta=load(folder/'result.json');p=load(folder.parent/'protocol.json');assert sha(folder/'readout.npz')==meta['weights'] and p['runner']==sha(ROOT/'tools/acl_zeus.py')
            assert meta['support']==(sum(M['supports'][d][str(seed)][:k],[]) if k else [])
            evaluate(folder,d,'Zeus-public',seed,0,'shot'+str(k) if k else 'source',meta,cap=p['max_predict_length'])
    if not args.external_only:
        extension=load(D/'dense_extension.json')
        assert extension['main']==PH and extension['runner']==sha(ROOT/'tools/acl_dense_extension.py')
        all_jobs=PROTO['jobs']+extension['jobs']
        assert len(set(map(tuple,all_jobs)))==297
        for seed,n,d,arm,stage in all_jobs:
            folder=D/'runs'/d/f'{seed}_{n}'/arm/stage
            if not (folder/'result.json').exists():missing.append(str(folder));continue
            meta=load(folder/'result.json');f=M['folds'][d];ids=f['train'][str(n)];src=stage=='source'
            if stage.startswith('shot'):ids=sum(M['supports'][d][str(seed)][:int(stage[4:])],[])
            assert meta['train']==ids and meta['validation']==(f['val'] if src else []) and meta['targets']==f['targets'] and meta['protocol_sha256']==PH
            assert meta['updates']==meta['selected']==(1200 if src else 120) and meta['checkpoint']==sha(folder/'selected.pt')
            if stage!='continue':assert meta['seen_inputs']==len(ids)
            if not src:
                orig=load(folder.parent/'source/result.json');assert orig['checkpoint']==meta['parent_sha256'] and orig['threshold']==meta['threshold']
            else:
                val=load(folder/'selected_validation.json');assert set(val)==set(f['val'])
                fv=rescore(val,d,threshold=meta['threshold'],dev=True)['total']['event_f1'];assert abs(fv-meta['curve'][-1]['val_event_f1'])<1e-8
            k=(seed,n,d,stage);sig=(meta['sample_stream'],meta['locations'],meta['staves']);assert streams.setdefault(k,sig)==sig
            for target in f['targets']:evaluate(folder,target,arm,seed,n,stage,meta,threshold=meta['threshold'])
    stem='external_' if args.external_only else ''
    for name,records in [('metrics',metrics),('pages',pages),('errors',errors),('artifacts',inventory)]:table(D/(stem+name+'.csv'),records)
    groups=defaultdict(list)
    for r in metrics:groups[r['dataset'],r['arm'],r['source'],r['stage']].append(r)
    avg=[]
    for (d,arm,n,stage),rows in groups.items():
        item=dict(dataset=d,arm=arm,source=n,stage=stage,repeats=len(rows),complete=len(rows)==(1 if arm=='Zeus-public' and stage=='source' else 3))
        for metric in ['event_f1','pitch_f1','duration_f1','ser','validation_event_f1']:
            v=[r[metric] for r in rows if r[metric] is not None];item[metric]=statistics.mean(v) if v else None;item[metric+'_sd']=statistics.stdev(v) if len(v)>1 else None
        avg.append(item)
    table(D/(stem+'summary.csv'),avg)
    status=dict(trials=len({r['run'] for r in metrics}),evaluations=len(metrics),pages=len(pages),missing=len(missing),failed_conversions=len(errors),remaining=missing)
    save(D/(stem+'status.json'),status);print({k:v for k,v in status.items() if k!='remaining'})
    if args.strict:assert not missing and status['trials']==365 and not args.external_only
if __name__=='__main__':main()
