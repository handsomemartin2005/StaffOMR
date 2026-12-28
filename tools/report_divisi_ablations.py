"""Rebuild ACL ablation rows from verified per-page counts. No model selection."""
from pathlib import Path
from collections import Counter
import csv, json, hashlib, argparse
from format_divisi_tables import highlight
R=Path(__file__).resolve().parents[1]
O=R/'outputs'
BASE=O/'acl_transfer/eventnet_dual'
MIX=BASE/'module_ablation/mixed5_rests_protocol_final'
ZERO=BASE/'module_ablation/independent_reads'
COMP=BASE/'component_ablation/four_panels'
TAB=R/'paper/acl27/tables'
SAVE=O/'divisi_final_audit'
SAVE.mkdir(exist_ok=True)
FIELDS=['reference','predicted','matches','pitch_matches','duration_matches']
PANELS=['main','extra','new42','other']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,data):p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def verified(base,prefix=''):
    done=load(base/(prefix+'complete.json'))
    for key in ['scores','protocol','pages']:
        if key in done:
            path=base/(prefix+key+('.json' if key=='protocol' else '.csv'))
            assert sha(path)==done[key],path
    return rows(base/(prefix+'scores.csv'))
def add(records):
    c=Counter()
    for r in records:
        for f in FIELDS+['edit','tokens']:
            if f in r:c[f]+=int(r[f])
    n=c['reference']+c['predicted']
    for key,col in [('event','matches'),('pitch','pitch_matches'),('duration','duration_matches')]:
        c[key+'_f1']=200*c[col]/n
    if 'tokens' in c:c['ser']=100*c['edit']/c['tokens']
    return dict(c)
def collect(records):
    assert len(records)==4
    by_panel={r['panel']:r for r in records}
    assert len({r['checkpoint'] for r in records})==1
    for p,n,ref in zip(PANELS,[10,50,116,231],[1798,12976,31210,49385]):
        row=by_panel[p]
        assert int(row['pages'])==n and int(row['reference'])==ref
        assert abs(add([row])['event_f1']-float(row['event_f1']))<1e-9
    return {**{p:add([by_panel[p]]) for p in PANELS},'full':add(records)}
def put(path,first,after,data):
    path=TAB/path
    s=path.read_text(encoding='utf8')
    start=s.index(first)+len(first)
    end=s.index(after,start)
    source=s[:start]+'\n'+data.strip()+'\n'+s[end:]
    path.write_text(highlight(path.stem,source),encoding='utf8')
def row(fields):
    return ' & '.join(f'{v:.2f}' if isinstance(v,float) else str(v) for v in fields)+r' \\'
def read_results(base):
    data=verified(base)
    assert len(data)==48
    for r in data:
        a=base/r['panel']/r['shots']/r['arm']
        record=load(a/'result.json')
        assert sha(a/'events.json')==record['predictions']==r['predictions']
        assert record['protocol']==sha(base/'protocol.json') and record['checkpoint']==r['checkpoint']
        agg=add(record['pages'].values())
        assert len(record['pages'])==int(r['pages'])
        assert all(int(r[k])==agg[k] for k in FIELDS)
    return data
def archive():
    results={}
    for shots,base,setting,recipe in [(0,BASE/'source_rests/evaluation','vsm4','source'),(5,BASE/'joint_rests','vsm','mixed5')]:
        for name,arm in [('CNN','grammar'),('Divisi','dual')]:
            group=[r for r in verified(base) if r['arm']==arm and r['setting']==setting and r['panel'] in PANELS]
            for r in group:
                pred=base/'predictions'/r['panel']/recipe/arm/(setting+'.json')
                assert sha(pred)==r['predictions']
                model=BASE/'source_rests/training/OLiMPiC/77142_480'/arm/'source' if shots==0 else base/'models/mixed5'/arm
                assert sha(model/'selected.pt')==r['checkpoint']
            scores=collect(group)
            results[f'{name}/{shots}']=scores
            print(name,shots,[(p,scores[p]['event_f1'],scores[p]['ser']) for p in ['main','full']])
    save(SAVE/'archive.json',results)
SEI=BASE/'module_ablation/sei_toggle_0_5_v2'
def attention_off():
    scores=verified(SEI)
    results=[]
    for condition in ('0-shot','5-shot'):
        group=[r for r in scores if r['condition']==condition]
        assert len({r['checkpoint'] for r in group})==1
        on,off=[collect([r for r in group if r['arm']==arm]) for arm in ('sei_on','sei_off')]
        assert all(on[p]['predicted']==off[p]['predicted'] for p in PANELS)
        results.append((on,off))
    return results

def module_tables(results):
    names={'current':'Divisi','no_mahs_sr':'w/o MAHS','sei_off':'w/o SEI attention','no_dpgl_sr':'w/o DPGL prior','no_hvsm':'w/o HVSM retrieval'}
    def cells(arm,panel):
        return [shot[panel][metric+'_f1'] for shot in results[arm]
                for metric in ('pitch','duration','event')]
    main=[row([label,*cells(a,'full')[2:]]) for a,label in names.items()]
    detail=[]
    for p,n in zip(PANELS+['full'],['Fixed (10)','Additional (50)','New works (116)','Remaining (231)','Full (407)']):
        for a,label in names.items():
            detail.append(row([n if a=='current' else '',label,*cells(a,p)]))
        detail.append(r'\midrule')
    return '\n'.join(main),'\n'.join(detail[:-1])

def modules():
    # The controlled rescaled evaluation remains in the archive. The paper
    # uses the direct-weight run shared with the readout comparison.
    from report_divisi_smax import tables
    tables()

def archived_module_results():
    z=read_results(ZERO)
    m=verified(MIX,'full_test_')
    assert len(m)==40
    pages=rows(MIX/'full_test_pages.csv')
    assert len(pages)==4070
    for r in m:
        group=[p for p in pages if all(p[k]==r[k] for k in ['arm','panel','setting'])]
        assert len(group)==int(r['pages'])==len({p['page'] for p in group})
        pooled=add(group)
        assert all(pooled[k]==int(r[k]) for k in FIELDS)
        if r['arm'] in ['no_hvsm_retrieval','full']:
            assert sha(BASE/'joint_rests/models/mixed5/dual/selected.pt')==r['checkpoint']
        else:
            d=MIX/'models'/r['arm']
            assert sha(d/'selected.pt')==r['checkpoint']
            assert load(d/'result.json')['stream']==rows(BASE/'joint_rests/training.csv')[-1]['stream']
            assert load(d/'result.json')['parent']==next(t['checkpoint'] for t in z if t['shots']=='0' and t['arm']==r['arm'])
    results={}
    for a in ('current','no_mahs_sr','no_dpgl_sr','no_hvsm'):
        b={'current':'full','no_hvsm':'no_hvsm_retrieval'}.get(a,a)
        results[a]=[collect([r for r in z if r['shots']=='0' and r['arm']==a]),
                    collect([r for r in m if r['setting']=='vsm' and r['arm']==b])]
    results['sei_off']=[]
    for k,(on,off) in enumerate(attention_off()):
        assert all(on[p][f]==results['current'][k][p][f] for p in PANELS for f in FIELDS)
        results['sei_off'].append(off)
        for p in PANELS:
            assert results['current'][k][p]['predicted']==results['no_hvsm'][k][p]['predicted']
    return results

def components():
    d=read_results(COMP)
    names={'dual':'Divisi (original labels)','duration_resnet_sr':'Duration, ResNet','duration_convnext_sr':'Duration, ConvNeXt-lite','pitch_resnet_sr':'Pitch, ResNet','local_patch_sr':'Local, pointwise','stem_patch_sr':'Stem, patch projection'}
    results={a:[collect([r for r in d if r['arm']==a and r['shots']==k]) for k in ['0','5']] for a in names}
    save(SAVE/'components.json',results)
    body=[row([label,*[results[a][k][p]['event_f1'] for p in ['main','full'] for k in (0,1)]]) for a,label in names.items()]
    print(*body,sep='\n')
    put('abl_components.tex',r'\midrule',r'\bottomrule','\n'.join(body))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('parts',nargs='+',choices=['archive','modules','components'])
    for part in ap.parse_args().parts:globals()[part]()
