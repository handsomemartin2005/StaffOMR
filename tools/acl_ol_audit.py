"""Rescore original and improved OLiMPiC methods from predictions, including sequence errors."""
import numpy as np
from collections import defaultdict
from pathlib import Path
import acl_rescore as sc
from acl_score_zeus_replication import score
from acl_cohorts import D,ROOT,OL,SEEDS,load,save,sha,validate
OUT=D/'ol_adapt_v2'

def main():
    sc.check_data()
    main_ids=sc.M['tests'][OL]
    rep=load(D/'replication/manifest.json')
    assert rep['main']==sha(D/'manifest.json')
    ids=[]
    for r in rep['rows']:
        validate(r)
        assert r['lmx_sha256']==sha((ROOT/r['reference']).with_suffix('.lmx'))
        ids.append(r['id'])
        sc.R[r['id']]=r
    assert len(set(ids))==191 and len({sc.R[i]['work'] for i in ids})==50
    assert not {sc.R[i]['work'] for i in ids}&{sc.R[i]['work'] for i in main_ids}
    totals=[]
    pages=[]
    groups=defaultdict(list)
    for d,runner in [('low','low'),('memory','memory'),('zeus720','zeus720')]:
        protocol=load(OUT/d/'protocol.json')
        assert protocol['runner']==sha(ROOT/f'tools/acl_ol_{runner}.py')
        assert protocol.get('rep',protocol.get('extra'))==sha(D/'replication/manifest.json')
    def add(name,s,files,thr=None,check=None,base=None):
        for panel,path in zip(['main','extra'],files):
            pred=load(path)
            assert set(pred)==set(main_ids if panel=='main' else ids)
            if base:
                prior=load(base[int(panel=='extra')])
                # Only the accidental and clef may change. Compare all candidates, even rejected ones.
                for i,ev in pred.items():
                    assert len(ev)==len(prior[i])
                    for a,b in zip(ev,prior[i]):
                        assert a[0]==b[0] and a[2:6]==b[2:6] and a[6][:4]==b[6][:4] and a[6][6:]==b[6][6:]
            item=sc.rescore(pred,OL,threshold=thr,cap=700) if panel=='main' else score(pred,thr)
            t=item['total']
            assert not t['failed'] and not t['conversion_failed']
            assert t['tokens']==(7662 if panel=='main' else 55436)
            if check is not None:
                actual=check[int(panel=='extra')]
                assert t['event_f1']==actual['total']['event_f1']
                for page,counts in item['pages'].items():
                    assert all(counts[k]==actual['pages'][page][k] for k in ('predicted','reference','matches','duration_matches','pitch_matches'))
            tag=dict(panel=panel,name=name,seed=s)
            groups[panel,name].append(item)
            totals.append({**tag,**t,'file':str(path.relative_to(D)),'sha256':sha(path)})
            pages.extend({**tag,'page':page,**c} for page,c in item['pages'].items())
        print(name,s,round(totals[-2]['event_f1'],2),round(totals[-1]['event_f1'],2),flush=True)
    for s in SEEDS:
        support=sum(sc.M['supports'][OL][str(s)][:50],[])
        assert not {sc.R[i]['work'] for i in support}&{sc.R[i]['work'] for i in ids+main_ids}
        streams=set()
        for arm in ['grammar','local','dense']:
            base=OUT/'720_50_480'/arm
            folder=base/OL/str(s)/arm/'shot50'
            cfg=load(base/'protocol.json')
            assert cfg['script']==sha(ROOT/'tools/acl_ol_adapt_v2.py') and cfg['extra']==sha(D/'replication/manifest.json')
            meta=load(folder/'result.json')
            assert meta['protocol_sha256']==sha(base/'protocol.json')
            parent=D/'runs'/OL/f'{s}_480'/arm/'source'
            assert meta['parent_sha256']==sha(parent/'selected.pt') and meta['threshold']==load(parent/'result.json')['threshold']
            assert meta['train']==support and len(support)==meta['seen_inputs'] and meta['updates']==meta['selected']==720
            assert meta['checkpoint']==sha(folder/'selected.pt')
            streams.add(meta['sample_stream'])
            files=[folder/'OLiMPiC_predictions.json',folder/'extra_predictions.json']
            ext=load(folder/'extra.json')
            assert ext['predictions']==sha(files[1])
            add(arm+'720',s,files,meta['threshold'],[meta['results'][OL],ext])
            if arm=='grammar':
                parent720=files,meta
        assert len(streams)==1
        for steps in [120,720]:
            z=OUT/'zeus720'/str(s) if steps==720 else D/'zeus'/OL/f'{s}_50'
            zm=load(z/'result.json')
            assert zm['support']==support and zm['weights']==sha(z/'readout.npz')
            if steps==720:
                assert zm['steps']==720
                files=[z/'main.json',z/'extra.json']
                assert all(sha(f)==zm['hashes'][f.stem] for f in files)
            else:files=[z/'predictions.json',D/'zeus_replication'/f'{s}_50.json']
            add('Zeus'+str(steps),s,files)
        for n,k,steps in [(480,50,720),(480,50,120),(240,0,0),(480,0,0),(480,5,120),(480,20,120)]:
            if steps==720:
                previous,prev_meta=parent720
            else:
                trial=Path(OL)/f'{s}_{n}'/'grammar'/(f'shot{k}' if k else 'source')
                src=D/'runs'/trial
                ext=D/'replication'/trial
                previous=[src/'OLiMPiC_predictions.json',ext/'predictions.json']
                prev_meta=load(src/'result.json')
                assert sha(src/'selected.pt')==prev_meta['checkpoint']
                name='grammar120' if k==50 else f'base_{n}_{k}'
                add(name,s,previous,prev_meta['threshold'],[prev_meta['results'][OL],load(ext/'result.json')])
            folder=(OUT/'memory'/str(steps) if k==50 else OUT/'low'/f'{n}_{k}')/str(s)
            m=load(folder/'result.json')
            assert m['support']==prev_meta['train'] and m['threshold']==prev_meta['threshold'] and m['source']==prev_meta['checkpoint']
            if k: assert m['support']==sum(sc.M['supports'][OL][str(s)][:k],[])
            else: assert m['support']==sc.M['folds'][OL]['train'][str(n)]
            files=[folder/'main.json',folder/'extra.json']
            assert all(sha(f)==m['hashes'][f.stem] for f in files)
            name='memory'+str(steps) if k==50 else f'mem_{n}_{k}'
            add(name,s,files,m['threshold'],[m['main'],m['extra']],previous)
    assert len(totals)==96 and len(pages)==2880
    sc.table(OUT/'metrics.csv',totals)
    sc.table(OUT/'pages.csv',pages)
    summary=[]
    comparisons=[]
    for panel in ['main','extra']:
        keys=sorted(groups[panel,'grammar120'][0]['pages'])
        m=len(keys)
        draws=np.random.default_rng(203152).integers(m,size=(10000,m))
        grouped={}
        for (key,name),trials in groups.items():
            if key!=panel:continue
            assert len(trials)==3
            a=np.array([[[r['pages'][p][k] for k in ['matches','predicted','reference']] for p in keys] for r in trials])
            assert (a[:,:,2]==a[0,:,2]).all()
            def f(x):return 200*x[...,0]/(x[...,1]+x[...,2])
            grouped[name]=(f(a.sum(1)),f(a[:,draws,:].sum(2)).mean(0),f(a).mean(0))
            row=dict(panel=panel,name=name)
            for k in ['event_f1','pitch_f1','duration_f1','ser']:
                vec=[r['total'][k] for r in trials]
                row[k]=np.mean(vec)
                row[k+'_sd']=np.std(vec,ddof=1)
            summary.append(row)
        pairs=[('memory720','grammar120'),('memory720','Zeus720'),('memory720','grammar720'),('memory120','grammar120'),('memory120','Zeus120'),('grammar720','grammar120'),('grammar720','dense720'),('grammar720','local720'),('grammar720','Zeus720')]
        pairs.extend((f'mem_{n}_{k}',f'base_{n}_{k}') for n,k in [(240,0),(480,0),(480,5),(480,20)])
        for first,second in pairs:
            x,b,p=grouped[first]
            y,c,q=grouped[second]
            lo,hi=np.percentile(b-c,[2.5,97.5])
            comparisons.append(dict(panel=panel,method=first,control=second,delta=(x-y).mean(),lo=lo,hi=hi,wins=int((p>q).sum()),units=m))
    sc.table(OUT/'summary.csv',summary)
    sc.table(OUT/'paired.csv',comparisons)
    save(OUT/'audit.json',dict(evaluations=len(totals),pages=len(pages),empty=sum(x['empty'] for x in totals),capped=sum(x['capped'] for x in totals),failed=sum(x['failed']+x['conversion_failed'] for x in totals),script=sha(Path(__file__)),hashes={a:sha(OUT/a) for a in ['metrics.csv','pages.csv','summary.csv','paired.csv']}))
    print('AUDIT COMPLETE')

if __name__=='__main__':main()
