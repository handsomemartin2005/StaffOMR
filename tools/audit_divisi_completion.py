"""Map every originally blank result cell to a numeric table entry and evidence."""
from report_divisi_targets import *
import subprocess,re
from report_divisi_outline import table
BASE_COMMIT='2cc7ea76c19eb0506f45ebfa6165b428dd9100b1'
LOG=R/'paper/acl27_support'
def reader():
    directory=O/'acl_transfer/ol_adapt_v2/header_fusion/77142'
    control=load(directory/'training.json')
    results={}
    for name in ['vit','vit_bigru']:
        d=directory/name
        r=load(d/'result.json')
        assert r['training']['hash']==sha(d/(name+'.pt'))
        if name=='vit':
            assert r['checkpoint']['checkpoint']==control['checkpoint']
        else:
            proto=load(d/'protocol.json')
            assert proto['model']==control['checkpoint'] and proto['steps']==500
            assert proto['support']==control['support'] and proto['used']==control['used']
            assert proto['driver']==sha(R/'tools/run_divisi_vit_bigru.py')
            assert r['protocol']==sha(d/'protocol.json')
        vals=[]
        for p,n,ref in [('main',10,1798),('extra',50,12976)]:
            q=r['results'][p]
            assert q['hash']==sha(d/(p+'.json'))
            assert q['total']['reference']==ref and len(q['pages'])==n
            t=add(q['pages'].values())
            assert all(t[k]==q['total'][k] for k in FIELDS)
            vals.append(t['event_f1'])
        results[name]=vals
    body=[row([label,*results[a]]) for a,label in [('vit','Retrieval + CNN--Transformer'),('vit_bigru','Retrieval + ViT--BiGRU')]]
    p=TAB/'abl_reader.tex'
    s=p.read_text(encoding='utf8')
    start=s.index('\n',s.index('Retrieval + CNN--BiGRU'))
    p.write_text(highlight(p.stem,s[:start]+'\n'+'\n'.join(body)+'\n'+s[s.index(r'\bottomrule'):]),encoding='utf8')
    save(SAVE/'readers.json',results)
    print(*body,sep='\n')

def blank_cells(name):
    b=subprocess.check_output(['git','--no-pager','show',BASE_COMMIT+':paper/acl27/tables/'+name+'.tex'],cwd=R).decode('utf8')
    return [(j,k) for j,l in enumerate(b.splitlines(),1) if '&' in l for k,c in enumerate(l.split('&'),1) if 'TBD' in c or r'\pendingScore' in c]
def audit():
    batch=load(SAVE/'matched_results.json')
    native=load(SAVE/'native_ser.json')
    resources=load(SAVE/'resources.json')
    from report_divisi_smax import RUN, audited
    current=audited()
    ab=load(RUN/'modules.json')
    comp=load(SAVE/'components.json')
    centers=load(SAVE/'detectors.json')
    readers=load(SAVE/'readers.json')
    mu=load(O/'divisi_muscima_zeus/scores.json')
    assert mu['training']==sha(O/'divisi_muscima_zeus/trained.json')
    assert all(r['predictions']==sha(O/'divisi_muscima_zeus/predictions'/(p+'.json')) for p,r in mu['pages'].items())
    assert mu['total']['matches']==293 and mu['total']['reference']==1837
    data=[]
    def push(ds,model,panel,k,metric,val,source,table_name=None,note='',digits=2):
        table_name=table_name or name
        s=f'{val:.{digits}f}'
        assert s in (TAB/(table_name+'.tex')).read_text(encoding='utf8'),(name,s)
        j,c=pos.pop(0)
        data.append(dict(原表=name,原行=j,原列=c,数据集=ds,面板=panel,目标标注数=k,模型或配置=model,
            指标=metric,数值=s,现表=table_name,证据=str(source.relative_to(R)),说明=note))
    def init(t):
        nonlocal name,pos
        assert not pos,(name,pos)
        name=t;pos=blank_cells(name)
    name=None;pos=[]
    for full in (False,True):
        init('tab03_zeus' if full else 'main_targets')
        for ds in ([OL] if full else DOM[:3]):
            group=batch['full'] if full else batch['folds'][ds]
            panel='full' if full else 'fixed'
            for model in ['YOLO','CNN','Zeus','SMT','TrOMR','Divisi']:
                for f in ['event_f1','ser','parameters']:
                    if model in ('CNN','Divisi') and (ds==OL or f!='ser'):continue
                    if full and f=='parameters':continue
                    for j,t in enumerate(group[model]):
                        if f=='parameters' and j:continue
                        k=[0,5][j]
                        if model in ['SMT','TrOMR'] and f=='ser':
                            v=native[ds][panel][model+('5' if j else '')]['ser']
                            push(ds,model,panel,k,'原生 SER (%)',v,SAVE/'native_ser.json','app_native_ser','原生符号序列，不能跨词表排名')
                        else:
                            metric={'parameters':'参数量 (M)','event_f1':'Event-F1','ser':'LMX SER (%)'}[f]
                            note='替换中心，属性头固定。参数仅计检测器' if model=='YOLO' else ''
                            push(ds,model,panel,k if f!='parameters' else '0/5',metric,t[f]/(1e6 if f=='parameters' else 1),SAVE/'matched_results.json',note=note,digits=3 if f=='parameters' else 2)
    init('app_lodo_baselines')
    for ds in DOM:
        for model in ['YOLO','CNN','Zeus','SMT','TrOMR']:
            updated=ds==OL and model=='CNN'
            metric=current['grammar/0']['main'] if updated else batch['folds'][ds][model][0]
            push(ds,model,'fixed',0,'Event-F1',metric['event_f1'],RUN/'summary.json' if updated else SAVE/'matched_results.json',table_name='tab05_cross_dataset',note='固定 Divisi 属性头' if model=='YOLO' else '')
    init('abl_modules')
    for a in ['no_mahs_sr','sei_off','no_dpgl_sr','no_hvsm']:
        source=RUN/'modules.json'
        note='同一检查点，仅关闭注意力，保留 LayerNorm 和 FFN' if a=='sei_off' else '独立读出对照'
        for p in ['main','full']:
            for j,k in enumerate([0,5]):
                push(OL,a,p,k,'Event-F1',ab[a][j][p]['event_f1'],source,table_name='app_module_panels' if p=='main' else name,note=note)
    init('abl_components')
    for a in ['YOLO11n','RT-DETR-L']:
        for j,t in enumerate(centers[a]):
            push(OL,a,['main','full'][j//2],[0,5][j%2],'Event-F1',t['event_f1'],SAVE/'detectors.json','abl_detectors','补标、混合适配，固定 Divisi 属性头')
    for a in ['duration_resnet_sr','duration_convnext_sr','pitch_resnet_sr','local_patch_sr','stem_patch_sr']:
        for p in ['main','full']:
            for j,k in enumerate([0,5]):
                push(OL,a,p,k,'Event-F1',comp[a][j][p]['event_f1'],SAVE/'components.json',note='原标注，目标独训。局部替换为 1×1 卷积' if a=='local_patch_sr' else '原标注，目标独训')
    init('abl_similarity')
    z=verified(ZERO)
    for a in ['fixed','direct','squared']:
        for k in (0,5):
            v=collect([r for r in z if r['arm']==a and int(r['shots'])==k])['full']['event_f1']
            push(OL,a,'full',k,'Event-F1',v,ZERO/'scores.csv')
    init('abl_reader')
    for p,v in zip(['main','extra'],readers['vit_bigru']):
        push(OL,'Retrieval + ViT-BiGRU',p,50,'Event-F1',v,SAVE/'readers.json')
    init('app_resource_framing')
    for r in resources:
        push(r['dataset'],'Divisi / public Zeus','first input',r['shots'],'显存比 (%)',r['zeus_memory_pct'],SAVE/'resources.json',note='PyTorch 推理，原版逐词元核对',digits=1)
        if r['dataset']!=OL:push(r['dataset'],'Divisi / public Zeus','fixed',r['shots'],'SER 比 (%)',r['ser_pct'],SAVE/'resources.json',digits=1)
    init('aux_domains')
    push('MUSCIMA++','public Zeus','fixed',5,'Event-F1',mu['total']['event_f1'],O/'divisi_muscima_zeus/scores.json',note='支持符号转 LMX 后训练输出层')
    assert not pos and len(data)==167 and len(set((r['原表'],r['原行'],r['原列']) for r in data))==167
    assert len([r for r in data if r['指标']=='原生 SER (%)'])==16
    with (LOG/'EXPERIMENT_RESULTS_167.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(len(data),Counter(r['原表'] for r in data))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('parts',nargs='+',choices=['reader','audit'])
    for part in parser.parse_args().parts:globals()[part]()
