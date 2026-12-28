"""Audit the direct-weight OLiMPiC results and build Tables 1--5 and their panel breakdown."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import report_divisi_ablations as ab
from report_divisi_ablations import (O, R, ZERO, FIELDS, PANELS, SAVE, load, save, sha, add,
                                      put, row, module_tables, verified, collect, rows)
from format_divisi_tables import highlight

RUN=O/'divisi_smax_ablation'
READOUTS={'grammar':'CNN','grammar_modern':'ConvNeXt-lite','shared':'Mean before SEI',
          'late_mean':'Mean after SEI','cnn_cnn':'Dual CNN','modern_modern':'Dual ConvNeXt-lite',
          'swap':'Swapped branches','dual':'Divisi'}
MODULES=['dual','no_mahs_sr','sei_off','no_dpgl_sr','no_hvsm']

def audit():
    from score_eventnet_budgets import fresh, sc, members
    from acl_cohorts import validate
    lock=load(RUN/'protocol.json')
    assert lock['driver']==sha(R/'tools/eval_divisi_smax_ablations.py')
    assert lock['smax']==sha(R/'tools/divisi_smax.py')
    assert lock['original']==sha(ZERO/'protocol.json')
    assert lock['manifest']==sha(O/'acl_transfer/manifest.json')
    assert load(ZERO/'protocol.json')['frozen']==sha(O/'ten_per_dataset/manifest.json')
    assert [len(lock['banks'][k]) for k in ('0','5')]==[480,14]
    assert lock['weight']=='s_max' and lock['views']==[4,1] and lock['threshold']==.25
    done=load(RUN/'complete.json')
    assert len(done)==72
    archived=load(RUN/'ser/verified.json')
    out={}; pages={}; works={}; meta={}
    frozen=load(O/'acl_transfer/manifest.json')['rows']
    for p,n in zip(PANELS,[10,50,116,231]):
        tab={r['id']:r for r in members() if r['panel']==p}
        assert len(set(r['page'] for r in tab.values()))==n
        for i,r in tab.items():
            validate(r)
            if p=='main':
                # The original fixed split uses underscores in its page keys.
                original=frozen[i]
                assert original['page']==r['page'].replace('/','_')
                assert all(original[f]==r[f] for f in ('work','reference_sha256','image_sha256'))
                r['page']=original['page']
            assert sha((R/r['reference']).with_suffix('.lmx'))==r['lmx_sha256']
            sc.R[i]=r
            assert r['page'] not in works or r['work']==works[r['page']]
            works[r['page']]=r['work']
        for k in [0,5]:
            for a in dict.fromkeys([*MODULES,*(READOUTS if k else ['grammar'])]):
                file=RUN/p/str(k)/a/'result.json'
                assert sha(file)==done[f'{p}/{k}/{a}']
                record=load(file)
                assert (record['panel'],record['shots'],record['arm'])==(p,k,a)
                assert record['protocol']==sha(RUN/'protocol.json')
                assert sha(O/record['file'])==record['predictions']
                raw=load(O/record['file'])
                assert raw.keys()==tab.keys()
                g=f'{a}/{k}'
                if g in meta:assert record['checkpoint']==meta[g]
                meta[g]=record['checkpoint']
                recomputed=defaultdict(Counter)
                if a=='grammar':
                    by_system,errors=fresh(raw,.25,tab)
                    assert not errors
                    for i,c in by_system.items():recomputed[tab[i]['page']].update(c)
                else:
                    for i,events in raw.items():
                        assert all(e[0]>=.25 for e in events)
                        pred=Counter(sc.token(e[1],e[2]) for e in events)
                        recomputed[tab[i]['page']].update(sc.counts(pred,sc.gold(i)))
                assert len(recomputed)==n
                assert all(all(c[f]==record['pages'][pg][f] for f in FIELDS) for pg,c in recomputed.items())
                v=add(recomputed.values())
                assert all(record['score'][f]==v[f] for f in FIELDS)
                out.setdefault(g,{})[p]=v
                pages.setdefault(g,{}).update(recomputed)
        print('Checked all counts on',p,n,flush=True)
    assert len(works)==407 and len(set(works.values()))==100
    by_work={}
    for g,result in out.items():
        result['full']=add([result[p] for p in PANELS])
        assert len(pages[g])==407 and result['full']['reference']==95369
        groups=defaultdict(list)
        for pg,c in pages[g].items():groups[works[pg]].append(c)
        by_work[g]={w:add(v) for w,v in groups.items()}
    checks={}
    for k in (0,5):
        m=out[f'dual/{k}']
        for p in ['main','full']:
            assert all(m[p][f]==archived[f'OLiMPiC/{p}/{k}']['direct'][f] for f in FIELDS)
        assert out[f'grammar/{k}']['full']['tokens']==405104
        for a in ('sei_off','no_hvsm'):
            assert meta[f'{a}/{k}']==meta[f'dual/{k}']
            checks[f'{a}/{k}']=dict(same_prediction_count=sum(
                c['predicted']==pages[f'dual/{k}'][pg]['predicted'] for pg,c in pages[f'{a}/{k}'].items()),
                same_duration_count=sum(c['duration_matches']==pages[f'dual/{k}'][pg]['duration_matches']
                                         for pg,c in pages[f'{a}/{k}'].items()))
    checks['swap_wins']=sum(c['event_f1']>by_work['swap/5'][w]['event_f1'] for w,c in by_work['dual/5'].items())
    checks['mahs_reversal']=[p for p in PANELS if out['dual/0'][p]['event_f1']<out['no_mahs_sr/0'][p]['event_f1']
                            and out['dual/5'][p]['event_f1']>out['no_mahs_sr/5'][p]['event_f1']]
    checks['sei_duration']=[p for p in PANELS if out['dual/0'][p]['duration_f1']<out['sei_off/0'][p]['duration_f1']]
    checks['sei_delta']={f:out['sei_off/0']['full'][f]-out['dual/0']['full'][f] for f in FIELDS}
    print(checks)
    save(RUN/'by_work.json',by_work)
    save(RUN/'summary.json',out)
    save(RUN/'checks.json',checks)
    save(RUN/'audit.json',dict(inputs=sha(RUN/'complete.json'),summary=sha(RUN/'summary.json'),
                                checks=sha(RUN/'checks.json'),by_work=sha(RUN/'by_work.json'),checkpoints=meta))

def audited():
    audit=load(RUN/'audit.json')
    assert audit['inputs']==sha(RUN/'complete.json')
    for key in ['summary','checks','by_work']:assert audit[key]==sha(RUN/(key+'.json'))
    return load(RUN/'summary.json')

def weights():
    z=verified(ZERO)
    prev=rows(O/'divisi_hvsm_grid_01a2b09b/comparison.csv')
    body=[]
    for a,label in [('fixed','$1$'),('direct',r'$s_{\max}$'),('squared',r'$s_{\max}^2$'),('current','Rescaled')]:
        vals=[]
        for panel in ('main','dev375','full'):
            for k in ('0','5'):
                data=collect([r for r in z if r['shots']==k and r['arm']==a])
                if panel=='full':x=data[panel]['event_f1']
                else:
                    r,=[t for t in prev if t['panel']==panel and t['weight']==a and t['shots']==k]
                    x=float(r['event_f1'])
                    if panel=='main':assert abs(x-data[panel]['event_f1'])<1e-9
                vals.append(x)
        body.append(row([label,*vals]))
    put('abl_similarity.tex',r'\midrule',r'\bottomrule','\n'.join(body))

def tables():
    data=audited()
    body=[]
    for a,label in READOUTS.items():
        if a in ('shared','cnn_cnn'):body.append(r'\midrule')
        c=data[f'{a}/5']
        body.append(row([label,c['main']['event_f1'],*[c['full'][f+'_f1'] for f in ('pitch','duration','event')]]))
    put('tab01_readout_comparison.tex',r'\midrule',r'\bottomrule','\n'.join(body))
    results={('current' if a=='dual' else a):[data[f'{a}/{k}'] for k in [0,5]] for a in MODULES}
    main,detail=module_tables(results)
    put('abl_modules.tex',r'\midrule',r'\bottomrule',main)
    put('app_module_panels.tex',r'\midrule',r'\bottomrule',detail)
    save(RUN/'modules.json',results)
    print(*body,main,detail,sep='\n')
    weights()

def cnn_cells():
    data=audited()
    # Keep the other collections and the other budgets intact.
    for name in ('main_targets','tab03_zeus','tab05_cross_dataset','aux_budget'):
        p=ab.TAB/(name+'.tex')
        lines=p.read_text(encoding='utf8').splitlines()
        for i,line in enumerate(lines):
            if name in ('main_targets','tab03_zeus') and 'Single-branch CNN &' in line:
                v=[data[f'grammar/{k}']['main' if name=='main_targets' else 'full'][f]
                   for f in ('event_f1','ser') for k in (0,5)]
                fields=line.split(' & ')
                start=2 if name=='main_targets' else 1
                fields[start:start+4]=[f'{x:.2f}' for x in v]
                lines[i]=' & '.join(fields)+(' \\\\' if name=='tab03_zeus' else '')
                break
            if name=='tab05_cross_dataset' and line.startswith('OLiMPiC &'):
                fields=line.split(' & ')
                fields[6]=f"{data['grammar/0']['main']['event_f1']:.2f}"
                lines[i]=' & '.join(fields)
            if name=='aux_budget' and line.startswith(('0 &','5 &')):
                fields=line.split(' & ')
                for j,label in [(2,'main'),(5,'full')]:
                    fields[j]=f"{data['grammar/'+fields[0]][label]['event_f1']:.2f}"
                lines[i]=' & '.join(fields)
        p.write_text(highlight(name,'\n'.join(lines)+'\n'),encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--tables',type=Path)
    args=parser.parse_args()
    if args.audit:audit()
    if args.tables:
        ab.TAB=args.tables
        tables()
        cnn_cells()
