from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
C=O/'acl_cross_01a2b129'
A=D/'eventnet_dual'
m=load(D/'manifest.json');rows=m['rows']

import csv
R=ROOT/'acl_release/results'
def readcsv(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
cross=readcsv(C/'counts.csv');ext=readcsv(R/'external_metrics.csv');ev=readcsv(R/'eventnet_improvement/rest_repair.csv');ze=readcsv(R/'eventnet_improvement/olimpic_407page.csv')
plan=load(X/'plan.json');records=[];audit=load(X/'audit_budget.json')
def one(rs,**kw):
 a=[r for r in rs if all(str(v)==r[b] for b,v in kw.items())]
 assert len(a)==1,kw
 return a[0]
def row(d,k,full=False):
 p=plan.get(d) or (plan[GS if d=="FP-GrandStaff" else OL] if not k else None);tgt=sum(p['groups'][:k],[]) if p else []
 n=len(tgt);a=480+n;b=p['source']+n if p else 0
 scores=[];refs=set();paired=None
 for arm,model in [('zeus','Zeus'),('grammar','CNN'),('dual','Divisi')]:
  folder=X/d/str(k)/arm
  if full and k not in [0,5]:
   path=X/'full_zeus'/f'k{k}.json' if arm=='zeus' else X/'full_event'/f'{k}{arm}.json'
   s=load(path)['total'];origin=str(path.relative_to(X))
  elif full and arm=='zeus':
   s=one(ze,source_systems=41598,shots=k,panel='test');origin='olimpic_407page.csv'
  elif arm=='zeus' and d in [OL,GS]:
   s=one(ext,dataset=d,stage='shot'+str(k) if k else 'source',seed=77142 if k else 0,arm='Zeus-public');origin='external_metrics.csv'
   if k:
    z=load(D/'zeus'/d/f'77142_{k}'/'result.json');assert z['support']==tgt and z['updates']==120
  elif d==OL and k in [0,5]:
   s=one(ev,arm=arm,panel='test' if full else 'main',recipe='mixed5' if k else 'source',setting='vsm' if k else 'vsm4',labels='joint' if k else 'repaired');origin='rest_repair.csv'
  elif not k or (k==5 and d in [GS,MU]):
   if d==MU and k and arm=='zeus':scores.append(None);continue
   s=one(cross,dataset=d,shots=k,model=model,**({} if arm=='zeus' else dict(protocol_or_source='mixed' if k else 'VSM4')));origin='acl_cross_01a2b129/counts.csv'
  else:
   r=load(folder/'result.json');assert r['support']==tgt
   if arm=='zeus':
    assert r['updates']==120
    s=load(folder/'score.json')['total']
   else:
    assert len(r['stream'])==120
    if paired:assert paired['stream']==r['stream'] and paired['seen']==r['seen']
    paired=r;s=r['results'][d]['total']
   origin=str(folder.relative_to(X))
  ref,pr,ma=[int(s[q]) for q in ['reference','predicted','matches']]
  f=200*ma/(ref+pr);assert abs(f-float(s['event_f1']))<1e-6
  refs.add(ref);scores.append(f)
  records.append(dict(dataset=d,test_units=407 if full else 10,shots=k,model=model,support_systems=n if p else '',ours=a if p else '',zeus=b or '',percent=100*a/b if p else '',reference=ref,predicted=pr,matches=ma,event_f1=f,origin=origin))
 assert len(refs)==1
 z,c,v=scores
 return '|'+ '|'.join([d.replace('Kozeluh','Koželuh'),str(k),str(ref),str(n) if p else '—',f'{a}/{b} ({100*a/b:.2f}%)' if p else '—']+[f'{q:.2f}' if q!=None else '—' for q in scores]+[f'{v-z:+.2f}' if z!=None else '—',f'{v-c:+.2f}'])+'|'
header=['|数据集|支持单位|参考事件|支持谱系|任务输入比|Zeus|CNN|Divisi|Δ Zeus|Δ CNN|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
def table(pairs,full=False):return '\n'.join(header+[row(d,k,full) for d,k in pairs])
main=['# 正文 · Event-F1 (%)','每库固定 10 个测试单位。根据已观察到的零样本表现选出三个展示库，全部八库见正文和附录。Δ 为 Divisi 减对应基线的百分点。按总命中数 × 200 /（总预测事件 + 总参考事件）计算。','## OLiMPiC · 跨作品',table([(OL,k) for k in plan[OL]['shots']]),'## DoReMi 与 Koželuh · 同作品不同页适配','零样本不使用目标标注。其余各档的支持页均来自测试作品，已排除与测试页存在连续 20 音重合的候选页。Koželuh 的 28 个候选页排除 5 个后只剩 23 页，最高报告 20 页。支持谱系按每页可用训练条目计。',table([(d,k) for d in [DO,KO] for k in plan[d]['shots']])]
if (X/'full_zeus/k50.json').exists() and (X/'full_event/50dual.json').exists():
 main+=['## OLiMPiC · 扩展测试 407 页','100 部作品，1,493 个谱系，含上述固定 10 页。两表不相加。',table([(OL,k) for k in plan[OL]['shots']],True)]
app=['# 附录 · 其他数据集','## GrandStaff-LMX · 跨作品，单位为单谱系节选',table([(GS,k) for k in plan[GS]['shots']]),'## 其他固定测试页','各库 10 页。Zeus 在 FP-GrandStaff、Polish Scores、Debussy、MUSCIMA++ 零样本分别有 1/33、39/63、31/44、3/36 个输入达到 700 符号上限。整页切图为近似处理。MUSCIMA++ 缺少 Zeus 适配用 LMX，其余三库缺固定支持集。',table([(d,0) for d in ['FP-GrandStaff','Polish Scores',DE,MU]]+[(MU,5)]),'## 协议与限制','各档均为单次结果。各库使用固定嵌套支持集。训练输入比按两边的源任务训练清单各加相同的目标支持谱系数计算。CNN 和 Divisi 用 480 个源谱系，Zeus 在 GrandStaff-LMX 和 FP-GrandStaff 用 15,014 个 OLiMPiC 合成谱系，其余库用 41,598 个 GrandStaff 谱系。比例不含通用预训练、验证数据和计算成本。OLiMPiC 50 页的 184 个支持谱系用于检索，训练切片实际抽到其中 176 个。','CNN 与 Divisi 使用冻结 DINOv2、坐标监督和 1,200 步源训练，OLiMPiC 另做休止符补标。零样本采用四视图与源谱头检索。适配为单视图，120 步，每批 18 源和 6 目标切片。DoReMi 各档及 GrandStaff-LMX 的 1 样本档沿用源谱头库，MUSCIMA++ 不用目标谱头。Zeus 用公开权重，仅更新输出层 120 步。各模型训练资源和监督形式不同，零到小样本的变化也包含推理设置变化。','## Zeus 适配标签转换审计','LMX 回转后的参考事件差异，按缺失和新增分别统计。测试评分保留原始参考。','|库|支持页|缺失|新增|\n|---|---:|---:|---:|\n'+'\n'.join(f"|{d}|{k}|{audit[d+str(k)]['lmx_missing']}|{audit[d+str(k)]['lmx_extra']}|" for d in [DO,KO] for k in plan[d]['shots'][1:])]
for name,parts in [('main',main),('appendix',app),('results',main+app)]:
 (X/(name+'.md')).write_text('\n\n'.join(parts)+'\n',encoding='utf8')
with (X/'counts.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
print(len(records))

