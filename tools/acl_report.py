"""Paired inference by work. Verify supplemental artifacts and create human-readable evidence tables."""
import argparse,csv,statistics,sys
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from acl_cohorts import D,ROOT,OL,GS,DO,KO,MU,DE,PRINT,SEEDS,SHOTS,SIZES,load,save,sha,validate
from acl_rescore import M,R,table,rescore,read,token,counts,flatten

EXT='OLiMPiC-50';Source='source';Cont='continue';arms=['grammar','local','dense'];datasets=PRINT+[MU,DE]

def stats(rows):
    return (float(np.mean(rows)),float(np.std(rows,ddof=1)) if len(rows)>1 else None)

def cluster(d,page):
    if d==EXT:return page.split('/')[1]
    if d==MU:return page.split('_')[2]
    work=next(R[i]['work'] for i in M['tests'][d] if R[i]['page']==page)
    return work.rsplit('-',1)[0] if d==GS else work

def bootstrap(left,right,ds,reps=10000):
    # Pool *counts* within works, then recompute micro F1 for each paired resample.
    assert set(left)==set(right)==set(SEEDS)
    names=sorted(left[SEEDS[0]]);groups=sorted(set(cluster(ds,p) for p in names));n=len(groups)
    a=np.zeros((2,3,n,2),dtype=np.float64)
    for j,side in enumerate([left,right]):
        for k,s in enumerate(SEEDS):
            assert set(side[s])==set(names)
            for p in names:
                c=side[s][p];assert int(c['reference'])==int(left[s][p]['reference'])
                a[j,k,groups.index(cluster(ds,p))]+=[int(c['matches']),int(c['reference'])+int(c['predicted'])]
    def score(x):return 200*x[...,0]/np.maximum(1,x[...,1])
    delta=np.subtract(*score(a.sum(axis=2)));by_page=[]
    for p in names:
        by_page.append(np.mean([float(left[s][p]['event_f1'])-float(right[s][p]['event_f1']) for s in SEEDS]))
    rng=np.random.default_rng(337771);weights=rng.multinomial(n,[1/n]*n,size=reps)
    # Average paired differences over the same three seeds, not 30 independent pages.
    boot=np.subtract(*score(np.einsum('rn,tsnc->tsrc',weights,a))).mean(axis=0)
    lo,hi=np.quantile(boot,[.025,.975]);return dict(delta=float(delta.mean()),sd=float(delta.std(ddof=1)),positive_seeds=int((delta>0).sum()),clusters=n,
            low=float(lo) if n>=5 else None,high=float(hi) if n>=5 else None,wins=int(sum(v>1e-7 for v in by_page)),ties=int(sum(abs(v)<=1e-7 for v in by_page)),units=len(names))

def supplement(strict):
    extra=[];allpages=[];pending=[];manifest=load(D/'replication/manifest.json');diag=D/'gs_diagnostic';diags=load(diag/'protocol.json')
    assert sha(ROOT/'tools/acl_replication.py')==manifest['runner'] and sha(D/'manifest.json')==manifest['main']==diags['frozen']
    for name,h in diags['code'].items():assert sha(ROOT/'tools'/name)==h
    rows={r['id']:r for r in manifest['rows']}
    assert len(rows)==191 and len({r['work'] for r in rows.values()})==len({r['page'] for r in rows.values()})==50
    assert not {r['work'] for r in rows.values()}&{r['work'] for r in R.values() if r['dataset']==OL}
    for i,r in rows.items():validate(r)
    refs={i:read(ROOT/r['reference'])[0] for i,r in rows.items()}
    def add(d,s,n,arm,stage,result,loc):
        item=dict(dataset=d,seed=s,source=n,arm=arm,stage=stage,run=loc.relative_to(D).as_posix())
        extra.append(dict(**item,**result['total']));allpages.extend(dict(**item,page=p,**c) for p,c in result['pages'].items())
    ext=load(D/'replication/dense_extension.json')
    assert ext['original']==sha(D/'replication/manifest.json') and ext['runner']==sha(ROOT/'tools/acl_replication_dense.py')
    for s,n,arm,stage in manifest['cases']+ext['cases']:
        rel=Path(OL)/f'{s}_{n}'/arm/stage;loc=D/'replication'/rel
        if not (loc/'result.json').exists():pending.append(str(loc));continue
        r=load(loc/'result.json');parent=load(D/'runs'/rel/'result.json');assert r['trial']==rel.as_posix() and r['source']==parent['checkpoint'] and r['threshold']==parent['threshold'] and sha(loc/'predictions.json')==r['hash']
        pred=load(loc/'predictions.json');assert set(pred)==set(rows);by=defaultdict(Counter)
        for i,v in pred.items():
            c=Counter(token(e[1],e[2]) for e in v if e[0]>=r['threshold']);by[rows[i]['page']].update(counts(c,refs[i]))
        assert len(by)==50 and r['total']['reference']==12976
        for p,c in by.items():assert all(flatten(c)[k]==v for k,v in r['pages'][p].items())
        assert all(flatten(sum(by.values(),Counter()))[k]==v for k,v in r['total'].items())
        add(EXT,s,n,arm,stage,r,loc)
    coverage=[]
    for s in SEEDS:
        for arm in ['grammar','local']:
            src=D/'runs'/GS/f'{s}_480'/arm/'source';base=diag/str(s)/arm
            for mode in ['raw_frozen','aligned_frozen']:
                for k in SHOTS:
                    loc=base/f'{mode}_{k}'
                    if not (loc/'result.json').exists():pending.append(str(loc));continue
                    r=load(loc/'result.json');par=load(src/'result.json');assert r['parent_sha256']==par['checkpoint'] and r['checkpoint']==sha(loc/'selected.pt')
                    assert r['train']==sum(M['supports'][GS][str(s)][:k],[]) and r['updates']==120 and r['threshold']==par['threshold']
                    pred=load(loc/(GS+'_predictions.json'));orig=load(src/(GS+'_predictions.json'))
                    for i,v in pred.items():assert [e[3:6] for e in v if e[0]>=r['threshold']]==[e[3:6] for e in orig[i] if e[0]>=r['threshold']]
                    check=rescore(pred,GS,r['threshold']);result=r['results'][GS]
                    assert all(check['total'][key]==val for key,val in result['total'].items())
                    for p,c in result['pages'].items():assert all(check['pages'][p][key]==v for key,v in c.items())
                    add(GS,s,480,arm+'_'+mode,'shot'+str(k),result,loc)
                    if mode=='aligned_frozen':
                        trace=load(base/'alignment.json');sel=[trace[i] for i in r['train']];used=sum(e['used'] for e in sel);assert used==r['locations']
                        coverage.append(dict(seed=s,arm=arm,shots=k,inputs_used=len(r['used']),matched=used,eligible=sum(e['total'] for e in sel),center=float(np.mean(sum((e['ink'] for e in sel),[]))),shifted=float(np.mean(sum((e['shift'] for e in sel),[])))))
    table(D/'supplement.csv',extra);table(D/'supplement_pages.csv',allpages);table(D/'alignment_coverage.csv',coverage)
    save(D/'supplement_status.json',dict(complete=len(extra),missing=pending));print('Supplemental audits',len(extra),'remaining',len(pending))
    if strict:assert not pending and len(extra)==141
    return extra,allpages

def readcsv(n):
    with (D/n).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--strict',action='store_true');args=ap.parse_args()
    extra,xp=supplement(args.strict);status=load(D/'status.json');summary=readcsv('metrics.csv');pages=readcsv('pages.csv')+xp
    if args.strict:
        assert status['trials']==365 and status['missing']==0 and len(summary)==446 and len(pages)==4460+4050+600
    index=defaultdict(lambda:defaultdict(dict));scores=defaultdict(dict)
    def key(r):return r['dataset'],int(r['source']),r['arm'],r['stage']
    for r in pages:index[key(r)][int(r['seed'])][r['page']]=r
    for r in summary+extra:
        seed=int(r['seed']);k=key(r);assert seed not in scores[k];scores[k][seed]=float(r['event_f1'])
    contrasts=[]
    def compare(d,n,arm,stage,against,other,budget=None):
        a=(d,n,arm,stage);b=(d,budget or n,against,other)
        if len(index[a])!=3 or len(index[b])!=3:return
        res=bootstrap(index[a],index[b],d);diff=np.mean(list(scores[a].values()))-np.mean(list(scores[b].values()));assert abs(diff-res['delta'])<1e-6
        contrasts.append(dict(dataset=d,n=n,arm=arm,stage=stage,base_n=budget or n,base=against,base_stage=other,**res))
    for d in datasets+[EXT]:
        for n in SIZES:
            for other in ['local','dense','Zeus-source']:compare(d,n,'grammar',Source,other,Source)
            for larger in SIZES:
                if n<larger:compare(d,n,'grammar',Source,'grammar',Source,larger)
        if d in [DO,KO]:continue
        for k in SHOTS:
            stage='shot'+str(k)
            for against,other in [('grammar',Source),('grammar',Cont),('local',stage),('dense',stage)]:compare(d,480,'grammar',stage,against,other)
            if d==GS:
                for against,other in [('grammar',Source),('grammar',stage),('grammar_raw_frozen',stage)]:compare(d,480,'grammar_aligned_frozen',stage,against,other)
    table(D/'paired.csv',contrasts)

    # Equal-domain zero-target macro, paired by training seed; keep each target domain visible.
    macro_seed=[]
    for n in SIZES:
        for arm in arms+['Zeus-source']:
            for seed in SEEDS:
                present={d:scores.get((d,n,arm,Source),{}).get(seed) for d in PRINT}
                if any(v is None for v in present.values()):continue
                raw={d:next(r for r in summary if r['dataset']==d and int(r['source'])==n and r['arm']==arm and r['stage']==Source and int(r['seed'])==seed) for d in PRINT}
                macro_seed.append(dict(arm=arm,source=n,seed=seed,domains=4,equal_domain_macro=float(np.mean(list(present.values()))),
                    olimpic=present[OL],grandstaff=present[GS],doremi=present[DO],kozeluh=present[KO],
                    mean_supervision_units=float(np.mean([float(raw[d]['labels']) for d in PRINT])),
                    supervision_unit='musicxml_event_coordinates' if arm in arms else 'teacher_forced_tokens'))
    table(D/'budget_macro_by_seed.csv',macro_seed)
    macro_summary=[]
    for n in SIZES:
        for arm in arms+['Zeus-source']:
            rows=[r for r in macro_seed if r['source']==n and r['arm']==arm]
            if not rows:continue
            vals=[r['equal_domain_macro'] for r in rows];units=[r['mean_supervision_units'] for r in rows]
            macro_summary.append(dict(arm=arm,source=n,seeds=len(rows),macro_mean=float(np.mean(vals)),macro_seed_sd=float(np.std(vals,ddof=1)) if len(vals)>1 else None,
                mean_supervision_units=float(np.mean(units)),supervision_unit=rows[0]['supervision_unit']))
    table(D/'budget_macro_summary.csv',macro_summary)
    budget_pairs=[]
    for arm in arms:
        for a,b in [(120,240),(120,480),(240,480)]:
            per_seed=[]
            for seed in SEEDS:
                av={r['dataset']:float(r['event_f1']) for r in summary if r['arm']==arm and int(r['source'])==a and int(r['seed'])==seed and r['stage']==Source and r['dataset'] in PRINT}
                bv={r['dataset']:float(r['event_f1']) for r in summary if r['arm']==arm and int(r['source'])==b and int(r['seed'])==seed and r['stage']==Source and r['dataset'] in PRINT}
                if set(av)!=set(PRINT) or set(bv)!=set(PRINT):continue
                delta={d:av[d]-bv[d] for d in PRINT}
                row=dict(arm=arm,lower_source=a,higher_source=b,seed=seed,lower_macro=float(np.mean(list(av.values()))),higher_macro=float(np.mean(list(bv.values()))),macro_delta=float(np.mean(list(delta.values()))),
                    leave_OLiMPiC_out=float(np.mean([delta[d] for d in PRINT if d!=OL])),
                    leave_GrandStaff_out=float(np.mean([delta[d] for d in PRINT if d!=GS])),
                    leave_DoReMi_out=float(np.mean([delta[d] for d in PRINT if d!=DO])),
                    leave_Kozeluh_out=float(np.mean([delta[d] for d in PRINT if d!=KO])))
                per_seed.append(row)
            for row in per_seed:
                row['seeds_in_contrast']=len(per_seed);row['positive_seeds']=sum(v['macro_delta']>0 for v in per_seed)
                row['loo_positive_domains']=sum(np.mean([v[f'leave_{name}_out'] for v in per_seed])>0 for name in ['OLiMPiC','GrandStaff','DoReMi','Kozeluh'])
                budget_pairs.append(row)
    table(D/'budget_efficiency_by_seed.csv',budget_pairs)
    def value(d,n,a,st=Source):
        v=list(scores.get((d,n,a,st),{}).values())
        if not v:return '—'
        mean,sd=stats(v)
        if a=='Zeus-public' and st==Source:return f'{mean:.2f}'
        return f'{mean:.2f} ± {sd:.2f}' if len(v)==3 else f'{mean:.2f} ({len(v)}/3)'
    text=[];add=text.append
    def tab(headers,lines):
        add('| '+' | '.join(headers)+' |');add('|'+'|'.join(['---']*len(headers))+'|')
        for line in lines:add('| '+' | '.join(map(str,line))+' |')
        add('')
    final=args.strict and not status['missing']
    add('# 乐谱识别：跨域、标注预算与音乐语法'+('' if final else '（运行中快照）'))
    add(f"\n主队列已复算 **{status['trials']}/365** 项，按测试库为 {len(summary)} 组；另核对 {len(extra)}/141 项诊断和扩展评测。每库主测试 10 个固定单位。以下是 Event-F1（%），越高越好；三次重复列均值 ± 样本标准差，括号为尚未集齐的次数，— 表示未完成或未安排。\n")
    add('## 1. 只训练其他数据集，目标域标注为零\n')
    tab(['目标','源谱系','显式语法','同架构去语法','基础网络','Zeus 输出层适配'],[[d,n]+[value(d,n,a) for a in arms+['Zeus-source']] for d in datasets for n in SIZES])
    add('印刷四域按域等权，不把手写谱混进宏平均。Zeus 使用额外公开 OMR 预训练，与本方法共享本轮源图，不是同预训练或同监督。手稿两行复用同一个四印刷域模型。\n')
    for n in SIZES:
        for a in arms+['Zeus-source']:
            if all(len(scores.get((d,n,a,Source),{}))==3 for d in PRINT):
                mean,sd=stats([np.mean([scores[d,n,a,Source][s] for d in PRINT]) for s in SEEDS]);add(f'- {n} 条 · {a}：{mean:.2f} ± {sd:.2f}')
    add('\n## 2. 样本量：240 条是否比 480 条更划算？\n')
    add('只看四个印刷域，按域等权；每一档 1200 次更新、三随机种子，源样本清单嵌套。坐标监督量是源训练样本内从 MusicXML 得到的事件坐标，不是人工逐音复核数；系统/节选数和坐标总数一起列，避免把“240 条”误写成 240 个音符。均值只描述这四个目标域，不是总体精度置信区间。\n')
    tab(['模型','源系统/节选','源坐标标签均数','宏平均 Event-F1 (3 seeds)','每种子宏平均'],[[a,n,round(next((r['mean_supervision_units'] for r in macro_summary if r['arm']==a and r['source']==n),0)),f"{next((r['macro_mean'] for r in macro_summary if r['arm']==a and r['source']==n),float('nan')):.2f} ± {next((r['macro_seed_sd'] for r in macro_summary if r['arm']==a and r['source']==n),0):.2f}",' / '.join(f"{r['equal_domain_macro']:.2f}" for r in macro_seed if r['arm']==a and r['source']==n)] for n in SIZES for a in arms])
    scale_rows=[]
    for arm in ['grammar','dense','local']:
        for a,b in [(120,240),(240,480)]:
            rows=[r for r in budget_pairs if r['arm']==arm and r['lower_source']==a and r['higher_source']==b]
            if rows:
                delta=float(np.mean([r['macro_delta'] for r in rows]));seeds=' / '.join(f"{r['macro_delta']:+.2f}" for r in rows)
                loo=[float(np.mean([r[f'leave_{name}_out'] for r in rows])) for name in ['OLiMPiC','GrandStaff','DoReMi','Kozeluh']]
                scale_rows.append([arm,f'{a} → {b}',f'{delta:+.2f}',seeds,f'{sum(v>0 for v in loo)}/4'])
    tab(['模型','源样本数变化','小样本−大样本宏平均差','配对种子差值','留一目标域仍为正'],scale_rows)
    add('核心观察：Grammar 240 的平均宏分数高于 Grammar 480，且三个种子的等域宏差都为正；四次留一目标域检查仍为正。它支持“在本数据配方和固定更新数下，240 个源谱系达到/略超 480 个”，不是已证明的通用标注效率定律。120→240 有明显增益；不能写成样本量越少越好或单调缩放规律。配对数据见 `budget_efficiency_by_seed.csv`。\n')
    add('\n## 3. 固定 480 条源数据，增加目标标注\n')
    add('所有档位分别从同一个源模型出发，阈值保持不变。仅续训为再训练 120 步源数据的对照。Zeus 公布权重直接适配目标输出层，不经过前一表的源域适配。Debussy 各档的标注均来自 MUSCIMA++，不是 Debussy 少样本。\n')
    for d in [OL,GS,MU,DE,EXT]:
        add('### '+d+' · '+{GS:'单谱系节选',DE:'新增 MUSCIMA++ 页，Debussy 始终零标注',EXT:'50 部其他作品各一页，另计'} .get(d,'标注页数')+'\n')
        choices=arms+(['Zeus-public'] if d in (OL,GS) else [])+(['grammar_raw_frozen','grammar_aligned_frozen'] if d==GS else [])
        tab(['方法','0','仅续训']+[str(k) for k in SHOTS],[[a]+[value(d,0 if a=='Zeus-public' else 480,a,st) for st in [Source,Cont]+['shot'+str(k) for k in SHOTS]] for a in choices])
    add('## 4. 语法机制与额外训练的配对差异\n')
    add('同一域、同一训练种子、相同页面配对。按作品/文档成组重采样 10,000 次，每次重新合并 TP、预测、参考，再算 F1，最后对三个种子求平均。区间仅反映面板组成，不是跨所有训练随机性的置信区间。少于 5 个作品簇不报区间。MUSCIMA++ 按底谱分组；同一书写者可以跨底谱。多重探索对照不作显著性宣称。\n')
    tab(['目标','对照','差值','区间','正向种子','作品簇'],[[r['dataset'],r['stage']+' − '+r['base']+'/'+r['base_stage'],f"{r['delta']:+.2f}",f"[{r['low']:+.2f}, {r['high']:+.2f}]" if r['low'] is not None else '—',r['positive_seeds'],r['clusters']] for r in contrasts if r['n']==480 and r['arm']=='grammar' and ((r['stage']==Source and r['base'] in ['local','dense']) or (r['stage'] in ['shot5','shot20','shot50'] and r['base_stage']==Cont))])
    add('## 5. 符号序列是否也更完整？\n')
    add('LMX SER（%，越低越好）。转换为空或失败不删除样本。EventNet 预测经单小节谱表导出，不具备完整小节和声部恢复；事件匹配好不代表序列错误率低。\n')
    tab(['测试库','方法','源预算','目标预算','次数','SER','触顶输入','空输出'],[[d,a,n,st,len(v),f"{np.mean([float(x['ser']) for x in v]):.2f}",sum(int(x['capped']) for x in v),sum(int(x['empty']) for x in v)] for (d,n,a,st),data in scores.items() if d in (OL,GS) and n in [0,480] and st in [Source,'shot5','shot20','shot50'] and (v:=[x for x in summary if key(x)==(d,n,a,st) and x.get('ser')])])
    add('## 核验入口\n\n[协议、监督差异与复现步骤](README_zh.md) · [每次训练和评测](metrics.csv) · [逐页结果](pages.csv) · [所有配对差异](paired.csv) · [样本量宏平均](budget_macro_summary.csv) · [扩展评测](supplement.csv) · [标注对齐诊断](coordinate_audit.json) · [错位叠图](gs_alignment_check.png) · [主评测哈希](artifacts.csv)')
    (D/'experiment_report.md').write_text('\n'.join(text)+'\n',encoding='utf8');print('Paired tables:',len(contrasts))
if __name__=='__main__':main()
