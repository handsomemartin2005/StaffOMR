"""Score page LMX once per reference, preserving staff-system order."""
import argparse,csv
from pathlib import Path
from collections import Counter
from acl_cohorts import O,ROOT,D,DO,KO,load,save,sha
import acl_rescore as sc
from audit_divisi_lmx_pages import OUT
X=O/'acl_cross_01a2b129'
B=O/'acl_budget_01a2b129'
def run(ds,k,model):
    refs=load(OUT/f'{ds}_reference_check.json')
    expected=set(sc.M['tests'][ds])
    assert all(p['valid'] for p in refs.values()) and len(refs)==10
    counts=[r for r in csv.DictReader((B/'counts.csv').open(encoding='utf-8-sig')) if r['dataset']==ds and r['shots']==str(k) and r['test_units']=='10']
    files=[]
    if model=='Zeus':
        folder=O/('divisi_external_'+ds)
        arm='Zeus'+('5' if k else '')
        target=load(folder/(arm+'_scores.json'))['total']
        files=[folder/'raw'/arm/(r['id']+'.json') for r in load(folder/'manifest.json')]
        pred={r['original_id']:[load(f)['text']] for r,f in zip(load(folder/'manifest.json'),files)}
    elif model=='YOLO':
        folder=D/'eventnet_dual/center_swaps/yolo'/ds/str(k)
        res=load(folder/'main.json')
        target=res['total']
        threshold=res['threshold']
        files=[folder/'main_events.json']
        assert sha(files[0])==res['predictions']
        pred=load(files[0])
    else:
        name={'CNN':'grammar','Divisi':'dual','public':'zeus'}[model]
        target,=[r for r in counts if r['model']==('Zeus' if model=='public' else model)]
        if model=='public' and not k:
            files=[X/(ds+'.json')]
            pred=load(files[0])['outputs']
        else:
            folder=(B if k else X/'matched')/ds/str(k)/name
            files=[folder/'predictions.json']
            pred=load(files[0])
            if model=='public':pred={i:[v] for i,v in pred.items()}
            else:threshold=load(folder/'result.json')['threshold']
    assert set(pred)==expected
    pages={}
    for page,r in refs.items():
        assert len(r['systems'])==(6 if ds==KO else 1)
        seq=[];events=Counter();errors=[]
        for i in r['systems']:
            assert sc.R[i]['page']==page and sha(ROOT/sc.R[i]['reference'])==r['reference']
            if model in ('Zeus','public'):
                for s in pred[i]:
                    seq.extend(s.split())
                    try:events.update(sc.xml_events(sc.lmx_to_xml(s))[0])
                    except Exception as exc:errors.append([i,repr(exc)])
            else:
                ev=[e for e in pred[i] if e[0]>=threshold]
                events.update(sc.token(e[1],e[2]) for e in ev)
                seq.extend(sc.seq_from_events(ev))
        pages[page]=dict(**sc.counts(events,sc.gold(r['systems'][0])),tokens=len(r['tokens']),
                         edit=sc.distance(seq,r['tokens']),errors=errors,hypothesis=seq)
    total={key:sum(p[key] for p in pages.values()) for key in ['reference','predicted','matches','edit','tokens']}
    assert all(total[key]==int(target[key]) for key in ['reference','predicted','matches']),(total,target)
    total['ser']=100*total['edit']/total['tokens']
    print(ds,k,model,total,flush=True)
    save(OUT/'page_ser'/ds/f'{model}{k}.json',dict(total=total,pages=pages,files={str(f.relative_to(ROOT)):sha(f) for f in files},
         references=sha(OUT/f'{ds}_reference_check.json'),driver=sha(Path(__file__))))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('models',nargs='+')
    ap.add_argument('--datasets',nargs='+',default=[DO,KO])
    args=ap.parse_args()
    for ds in args.datasets:
        for model in args.models:
            for k in [0,5]:run(ds,k,model)
