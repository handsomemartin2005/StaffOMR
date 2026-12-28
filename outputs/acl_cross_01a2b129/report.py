from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
import csv
m=load(D/'manifest.json')
fp='FP-GrandStaff'
s=X/'fixed.py'
s.write_text(s.read_text(encoding='utf-8-sig').replace('total=measure(sum(pages.values(),Counter()))','c=sum(pages.values(),Counter());c.setdefault("hidden",0);total=measure(c)'),encoding='utf8')
for path in (X/'matched'/fp/'0').glob('*/result.json'):
 a=load(path);b=a['results'][fp];c=sum(map(Counter,b['pages'].values()),Counter())
 assert c['reference']==3055 and c['matches']==b['total']['matches']
 b['total']=dict(c,metric='event_f1',event_f1=200*c['matches']/(c['reference']+c['predicted']))
 save(path,a)
datasets=[GS,DO,KO,fp,'Polish Scores',DE,MU]
out=[]
raw=list(csv.DictReader((ROOT/'acl_release/results/eventnet_improvement/cross_dataset_10units.csv').open(encoding='utf-8-sig')))
lines=['# 跨数据集对照 · Event-F1 (%)','','每库固定 10 个单位。GrandStaff-LMX 为单谱系节选，其余为原页。每行用总命中数的两倍除以预测与参考事件总数。Koželuh 按页合并谱系，Debussy 按谱系匹配后汇总。','']
for k in [0,5]:
 lines+=['## '+('5 个目标单位' if k else '零目标标注'),'','|数据集|参考事件|Zeus|CNN|Divisi|Divisi − Zeus（百分点）|Zeus 截断/输入|','|---|---:|---:|---:|---:|---:|---:|']
 for d in (datasets if not k else [GS,MU]):
  folder=X/'matched'/(MU if d==DE else d)/str(k)
  pair=[load(folder/a/'result.json') for a in ['grammar','dual']]
  if k:
   assert pair[0]['stream']==pair[1]['stream'] and len(pair[0]['stream'])==120
   assert pair[0]['support']==pair[1]['support']==sum(m['supports'][d][str(pair[0]['seed'])][:5],[])
  vals=[];ref=None
  for model,r in zip(['CNN','Divisi'],pair):
   t=r['results'][d];c=t['total']
   assert len(t['pages'])==10 and all(c[q]==sum(v.get(q,0) for v in t['pages'].values()) for q in ('matches','reference','predicted'))
   ref=c['reference'];vals.append(c['event_f1'])
   out.append([d,k,model,'mixed' if k else 'VSM4',ref,c['predicted'],c['matches'],c['event_f1'],r['seed']])
  zpath=X/'scores'/(d+str(k)+'.json');z=load(zpath)['total'] if zpath.exists() else None
  if z:
   assert z['reference']==ref
   out.append([d,k,'Zeus','OLiMPiC' if d in [GS,fp] else 'GrandStaff',ref,z['predicted'],z['matches'],z['event_f1'],77142 if k else ''])
  f=lambda x:f'{x:.2f}'
  lines.append('|'+ '|'.join([d,str(ref),f(z['event_f1']) if z else '—',*map(f,vals),f(vals[1]-z['event_f1']) if z else '—',str(z.get('capped',0))+'/'+str(z['inputs']) if z else '—'])+'|')
 lines+=['']
lines+=['CNN 和 Divisi 使用归档跨域折的 480 个源谱系和原始标注，按源验证集沿用种子和阈值。零样本采用源域谱头检索和四视图。5 样本用 18 源、6 目标切片混合训练 120 步，单视图。GrandStaff-LMX 检索目标谱头，MUSCIMA++ 不使用目标谱头库。各折没有复用 OLiMPiC 专用的补标权重。','','Zeus 在 GrandStaff-LMX 和 FP-GrandStaff 使用 OLiMPiC 权重，其他库沿用 GrandStaff 权重。GrandStaff-LMX 5 样本只适配输出层。手写库缺对应 LMX 支持序列，其余库没有固定的 5 样本支持集。DeepScoresV2 仅有符头定位指标，未并入。','','Zeus 输入使用现成谱系或按检测到的相邻谱表两两切图，末尾单表保留。整页切图是近似处理。700 个符号截断会影响结果。训练输入比例 1.19% 仅适用于 OLiMPiC 5 页设置。','','## 另列原始单视图与仅目标微调','','|数据集|原始 CNN|原始 Divisi|仅目标 5 样本 CNN|仅目标 5 样本 Divisi|','|---|---:|---:|---:|---:|']
for d in datasets:
 a=[next(r for r in raw if r['dataset']==d and r['arm']==arm) for arm in ['grammar','dual']]
 b=['—','—']
 if d in (GS,MU):
  b=[]
  for root,arm in [(D/'runs','grammar'),(X,'dual')]:
   rec=load(root/d/(a[0]['seed']+'_480')/arm/'shot5/result.json');c=rec['results'][d]['total'];b.append(f(c['event_f1']))
   out.append([d,5,arm,'target-only',c['reference'],c['predicted'],c['matches'],c['event_f1'],rec['seed']])
 lines.append('|'+ '|'.join([d,*[f(float(r['score'])) for r in a],*b])+'|')
for row in out:assert abs(row[7]-200*row[6]/(row[4]+row[5]))<1e-7
with (X/'counts.csv').open('w',encoding='utf-8-sig',newline='') as h:
 w=csv.writer(h);w.writerow('dataset shots model protocol_or_source reference predicted matches event_f1 seed'.split());w.writerows(out)
(X/'results.md').write_text('\n'.join(lines),encoding='utf8')
print(len(out),'verified')
