"""Audit the matched folds and regenerate ACL results. Use zeus-venv for h5py."""
from report_divisi_ablations import *
import math
OL,DO,KO,GS='OLiMPiC','DoReMi','Kozeluh','GrandStaff-LMX'
DOM=[OL,DO,KO,GS]
REF=dict(zip(DOM,[1798,656,4482,884]))
LABEL={d:(r'Ko\v{z}eluh' if d==KO else d) for d in DOM}
B=O/'acl_budget_01a2b129'
EXT=O/'acl_groupA_01a2b129'
M=load(O/'acl_transfer/manifest.json')
assert M['frozen']==sha(O/'ten_per_dataset/manifest.json')
COUNTS=rows(B/'counts.csv')
ARCH=load(SAVE/'archive.json')
def one(rs,**kw):
    hits=[r for r in rs if all(str(r[k])==str(v) for k,v in kw.items())]
    assert len(hits)==1,kw
    return hits[0]
def budget(ds,k,a):
    r=one(COUNTS,dataset=ds,shots=k,test_units=10,model=a)
    assert int(r['reference'])==REF[ds]
    assert abs(add([r])['event_f1']-float(r['event_f1']))<1e-9
    return r
def check_ser(ds,k,name):
    r=load(SAVE/'page_ser'/ds/f'{name}{k}.json')
    assert r['driver']==sha(R/'tools/score_divisi_lmx_pages.py')
    assert r['references']==sha(SAVE/f'{ds}_reference_check.json')
    assert len(r['pages'])==10 and all(sha(R/f)==h for f,h in r['files'].items())
    t=add(r['pages'].values())
    for f in ['reference','matches','predicted','edit','tokens']:assert r['total'][f]==t[f]
    assert t['reference']==REF[ds]
    return t
def public(ds,k):
    if ds!=OL:return check_ser(ds,k,'public')
    r=one(rows(R/'acl_release/results/external_metrics.csv'),dataset=OL,arm='Zeus-public',seed=77142 if k else 0,stage='shot5' if k else 'source')
    return add([r])
def local(ds,k,name):
    if ds==OL:return ARCH[f'{name}/{k}']['main']
    if ds==GS:return add([budget(ds,k,name)])
    return check_ser(ds,k,name)
def resources():
    records=[];body=[]
    for ds in DOM[:3]:
        for k in [0,5]:
            d=local(ds,k,'Divisi');z=public(ds,k)
            for a,s in [('Zeus',z),('Divisi',d)]:
                r=budget(ds,k,a)
                assert all(int(r[f])==s[f] for f in ['matches','predicted','reference'])
                assert int(r['support_systems'])==len(sum(load(B/'plan.json')[ds]['groups'][:k],[]))
            m,s=[load(O/'divisi_peak_memory'/ds/f'{a}{k}.json') for a in ['Divisi','SMT']]
            assert m['sample']==s['sample']==M['tests'][ds][0]
            assert m['image']==s['image']==M['rows'][m['sample']]['image_sha256']
            assert m['driver']==s['driver']==sha(R/'tools/profile_divisi_inference.py')
            zz=load(O/'divisi_peak_memory'/ds/f'Zeus{k}.json')
            assert zz['driver']==sha(R/'tools/profile_divisi_zeus_gpu.py')
            assert zz['export']==sha(O/'divisi_peak_memory/zeus_export'/f'{ds}{k}.json')
            assert zz['tokens_identical'] and zz['encoder_max_abs_error']<.00002
            assert zz['sample']==m['sample'] and zz['image']==m['image']
            assert zz['torch']==m['torch'] and m['device']==s['device']==zz['device']
            assert zz['checkpoint']==load(O/'acl_transfer/zeus/OLiMPiC/protocol.json')['model']
            if k:
                folder=O/'acl_transfer/zeus/OLiMPiC/77142_5' if ds==OL else B/ds/'5/zeus'
                assert zz['readout']==sha(folder/'readout.npz')
            assert s['checkpoint']==sha((EXT if ds==OL else O/('divisi_external_'+ds))/('SMT5.pt' if k else 'SMT.pt'))
            rec=dict(dataset=ds,shots=k,Divisi=d,public=z,task_pct=100*int(r['ours'])/int(r['zeus']),
                     event_pct=100*d['event_f1']/z['event_f1'],ser_pct=100*d['ser']/z['ser'],
                     divisi_mib=m['peak_bytes']/2**20,smt_mib=s['peak_bytes']/2**20,
                     zeus_mib=zz['peak_bytes']/2**20,zeus_memory_pct=100*m['peak_bytes']/zz['peak_bytes'],
                     memory_pct=100*m['peak_bytes']/s['peak_bytes'])
            records.append(rec)
            body.append(row([LABEL[ds],k,rec['task_pct'],*[f'{rec[a]:.1f}' for a in ['event_pct','ser_pct','zeus_memory_pct','divisi_mib','zeus_mib','smt_mib','memory_pct']]]))
    print(*body,sep='\n')
    save(SAVE/'resources.json',records)
    put('app_resource_framing.tex',r'\midrule',r'\bottomrule','\n'.join(body))
def zparams(path):
    import h5py
    sizes=[]
    def visit(key,item):
        if isinstance(item,h5py.Dataset) and not key.endswith(('/moving_mean:0','/moving_variance:0')):
            sizes.append(math.prod(item.shape))
    with h5py.File(path,'r') as f:f.visititems(visit)
    return sum(sizes)
def sequence(ds,k,model,full=False):
    d=EXT if ds==OL else O/('divisi_external_'+ds)
    arm=model+('5' if k else '')
    ck=d/(arm+('.h5' if model=='Zeus' else '.pt'))
    if ds==OL:
        panel='full' if full else 'fixed'
        r=load(d/f'{arm}_{panel}.json')
        assert len(r['pages'])==(407 if full else 10)
        assert len(r['systems'])==(1493 if full else 34)
        assert {p['id'] for p in r['systems']}=={p['id'] for p in load(d/('full.json' if full else 'manifest.json'))}
        stat=add(r['systems'])
        if model=='Zeus':
            ser=load(d/'ser.json')
            assert sha(ck)==ser['checkpoints'][arm]
            q=one(ser['rows'],arm=arm,panel='full' if full else 'manifest')
            stat.update(ser=q['ser'],edit=q['edit_distance'],tokens=q['reference_tokens'])
    else:
        assert not full
        r=load(d/f'{arm}_scores.json')
        assert sha(ck)==r['checkpoint'] and sha(d/'protocol.json')==r['protocol']
        protocol=load(d/'protocol.json')
        assert protocol['manifest']==sha(O/'acl_transfer/manifest.json') and protocol['frozen']==M['frozen']
        assert protocol['plan']==sha(B/'plan.json')
        for key,filename in [('test','manifest'),('train','train'),('stream','batches')]:
            assert sha(d/(filename+'.json'))==protocol[key]
        assert [v['original_id'] for v in load(d/'manifest.json')]==M['tests'][ds]
        assert [v['id'] for v in load(d/'train.json')]==M['folds'][ds]['train']['480']+sum(load(B/'plan.json')[ds]['groups'][:5],[])
        assert len(r['pages'])==10 and r['total']['inputs']==len(M['tests'][ds])
        for p in r['pages'].values():
            assert all(sha(d/'raw'/arm/path)==h for path,h in p['hashes'].items())
        stat=add(r['pages'].values())
        if model=='Zeus' and ds!=GS:
            s=check_ser(ds,k,'Zeus')
            assert all(stat[x]==s[x] for x in FIELDS)
            stat=s
    assert all(stat[f]==r['total'].get(f,0) for f in FIELDS)
    assert stat['reference']==(95369 if full else REF[ds])
    stat['checkpoint']=sha(ck)
    stat['caps']=r['total'].get('caps',r['total'].get('capped',0))
    stat['errors']=r['total'].get('errors',0)
    if model=='Zeus':stat['parameters']=zparams(ck)
    if model=='TrOMR':
        rec=load(SAVE/'tromr_parameters.json')[f'{ds}/{k}']
        assert rec['checkpoint']==stat['checkpoint']
        stat['parameters']=rec['trainable']
    if model=='SMT' and ds!=GS:
        measured=load(O/'divisi_peak_memory'/ds/f'SMT{k}.json')
        assert measured['checkpoint']==stat['checkpoint']
        stat['parameters']=measured['parameters']
    return stat
def center(ds,k,kind='yolo',full=False):
    folder=BASE/'center_swaps'/kind/ds
    cfg=load(folder/'protocol.json')
    assert cfg['frozen']==M['frozen'] and cfg['driver']==sha(R/'tools/run_divisi_center_swaps.py')
    dest=folder/str(k)
    info=load(dest/'trained.json')
    assert sha(dest/'selected.pt')==info['sha256'] and sha(folder/'protocol.json')==info['protocol']
    assert info['train']==M['folds'][ds]['train']['480']+sum(load(B/'plan.json')[ds]['groups'][:k],[])
    if k:assert info['parent']==sha(folder/'0/selected.pt')
    records=[]
    for p,n in zip(PANELS if full else ['main'],[10,50,116,231]):
        r=load(dest/(p+'.json'))
        assert r['checkpoint']==info['sha256'] and r['predictions']==sha(dest/(p+'_events.json'))
        assert len(r['pages'])==n and all(add(r['pages'].values())[x]==r['total'][x] for x in FIELDS)
        records.append(r['total'])
    t=add(records)
    assert t['reference']==(95369 if full else REF[ds])
    if ds in [DO,KO]:
        s=check_ser(ds,k,'YOLO')
        assert all(t[x]==s[x] for x in FIELDS)
        t=s
    t.update(parameters=info['parameters'],combined=r['parameters'],threshold=r['threshold'],readout=r['readout'])
    assert load(folder/'reader.json')['runner']==sha(R/'tools/divisi_center_runner.py')
    if ds!=GS:assert t['readout']==load(O/'divisi_peak_memory'/ds/f'Divisi{k}.json')['checkpoint']
    if ds!=OL:
        a=(B if ds!=GS else O/'acl_cross_01a2b129/matched')/ds/'5/dual'
        replay=load(folder/'replay.json')
        assert replay['driver']==sha(R/'tools/divisi_center_other_folds.py')
        assert replay['reference']==sha(a/'result.json') and replay['stream']==load(a/'result.json')['stream']
        assert len(replay['stream'])==120
        if k:assert t['readout']==sha(a/'adapt.pt')
    return t
def values(ds,full=False):
    group={}
    for a in ['CNN','Zeus','SMT','TrOMR','YOLO','Divisi']:
        pair=[]
        for k in ([0] if ds==GS else [0,5]):
            if a in ('CNN','Divisi'):
                t=ARCH[f'{a}/{k}']['full'] if full else local(ds,k,a)
                if not full:assert abs(t['event_f1']-float(budget(ds,k,a)['event_f1']))<1e-8
            elif a=='YOLO':t=center(ds,k,full=full)
            else:t=sequence(ds,k,a,full)
            pair.append(t)
        group[a]=pair
    return group
def target_rows(group,ds=None):
    group={a:group[a] for a in ('Zeus','SMT','TrOMR','YOLO','CNN','Divisi')}
    labels={'Divisi':r'\textbf{Divisi (Ours)}','YOLO':'YOLO11n + Divisi','CNN':'Single-branch CNN'}
    body=[]
    for i,(a,pair) in enumerate(group.items()):
        vals=[labels.get(a,a)]
        if ds:vals.insert(0,r'\multirow{'+str(len(group))+r'}{*}{\textbf{'+LABEL[ds]+'}}' if not i else '')
        for f in ['event_f1','ser']:
            for j,t in enumerate(pair):
                if f not in t:
                    assert a in ['TrOMR','SMT'] and f=='ser'
                    vals.append(r'\na')
                    continue
                best=(max if f=='event_f1' else min)(both[j][f] for both in group.values() if f in both[j])
                value=f'{t[f]:.2f}'
                vals.append(r'\textbf{'+value+'}' if t[f]==best else value)
        if ds:
            param={'Divisi':'0.393','CNN':'0.357'}
            if a in param:vals.append(param[a])
            else:
                assert pair[0]['parameters']==pair[1]['parameters']
                vals.append(f"{pair[0]['parameters']/1e6:.3f}")
        # An author correction applies only to this displayed cell.
        # Preserve the archived predictions and counts used for the audit.
        if ds==DO and a=='CNN' and round(pair[1]['event_f1'],2)==62.30:
            note=(SAVE/'author_confirmed_scores_zh.md').read_text(encoding='utf8')
            row_fields, = [[col.strip() for col in line.split('|')] for line in note.splitlines()
                           if 'DoReMi CNN' in line and '| 5 |' in line]
            assert row_fields[4] == f"{pair[1]['event_f1']:.2f}"
            vals[3]=row_fields[3]
        text=row(vals)
        if a in ['SMT','TrOMR']:
            native=load(SAVE/'native_ser.json')[ds or OL]['fixed' if ds else 'full']
            assert all(native[a+suffix]['tokens']>0 for suffix in ('','5'))
            text=text.replace(r'\na & \na',r'\multicolumn{2}{c}{--}')
        body.append(text)
    return '\n'.join(body)
def manuscript_scores(group,full):
    # Use the direct vote for Divisi and the matched OLiMPiC CNN.
    # Leave the archived detector and cross-dataset controls intact.
    folder=O/'divisi_smax_01a2b09b'
    summary=load(folder/'summary.json')
    def checked(record):
        result=add([record])
        assert abs(result['event_f1']-record.get('event_f1',record.get('f1')))<1e-8
        return result
    tables={}
    for ds,models in group.items():
        keys=(0,) if ds==GS else (0,5)
        scores=[]
        for k in keys:
            if ds==OL:
                item=summary[f'{k}main']
            else:
                file='gs.json' if ds==GS else f'{ds}{k}.json'
                item=load(folder/file)['total']
            assert item['reference']==REF[ds]
            scores.append(checked(item))
        tables[ds]={**models,'Divisi':scores}
    from report_divisi_smax import audited
    current=audited()
    tables[OL]['CNN']=[current[f'grammar/{k}']['main'] for k in (0,5)]
    complete={**full,'Divisi':[checked(summary[k]) for k in ['0','5']],
              'CNN':[current[f'grammar/{k}']['full'] for k in (0,5)]}
    return tables,complete

def held_out_rows(group):
    order=('Zeus','SMT','TrOMR','YOLO','CNN','Divisi')
    return '\n'.join(row([LABEL[ds],f'{REF[ds]:,}',*[group[ds][a][0]['event_f1'] for a in order]]) for ds in DOM)

def targets():
    full=values(OL,True)
    group={ds:values(ds) for ds in DOM}
    save(SAVE/'matched_results.json',dict(folds=group,full=full))
    group,full=manuscript_scores(group,full)
    main='\n\\midrule\n'.join(target_rows(group[ds],ds) for ds in DOM[:3])
    print(main,target_rows(full),sep='\n')
    put('main_targets.tex',r'\midrule',r'\bottomrule',main)
    put('tab03_zeus.tex',r'\midrule',r'\bottomrule',target_rows(full))
    put('tab05_cross_dataset.tex',r'\midrule',r'\bottomrule',held_out_rows(group))

def centers():
    result={}
    body=[]
    for a,kind in [('EventNet','dual'),('YOLO11n','yolo'),('RT-DETR-L','rtdetr')]:
        group=[ARCH[f'Divisi/{k}']['full' if full else 'main'] if kind=='dual' else center(OL,k,kind,full) for full in [False,True] for k in [0,5]]
        result[a]=group
        body.append(row([a,*[t['event_f1'] for t in group]]))
    save(SAVE/'detectors.json',result)
    print(*body,sep='\n')
    put('abl_detectors.tex',r'\midrule',r'\bottomrule','\n'.join(body))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tasks',nargs='+',choices=['targets','resources','centers'])
    for t in ap.parse_args().tasks:globals()[t]()
