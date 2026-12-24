"""Generate offline interactive comparisons from recounted EventNet CSV files."""
import csv
import json
from pathlib import Path

DEST = Path(__file__).resolve().parents[1]/"acl_release/results/eventnet_improvement"


def read(name):
    with (DEST/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def dataset():
    values = {}
    for name in ("olimpic_10page.csv", "olimpic_407page.csv", "olimpic_dev375.csv"):
        for r in read(name):
            if r["correction"] != "none" or r["source_systems"] not in ("480", "41598"):
                continue
            key = "/".join([r["panel"],r["shots"],r["steps"],r["setting"],r["training"],r["arm"]])
            assert key not in values
            values[key] = {m:float(r[m]) for m in ("event_f1", "duration_f1","pitch_f1","ser",
                                                   "matches","predicted","reference","edit","tokens")}
    fixed = [r for r in read("cross_dataset_10units.csv") if r["arm"]=="dual"]
    assert len(fixed) == 9
    cfg = json.loads((DEST/"protocol_summary.json").read_bytes())
    paired = read("paired.csv")
    pairs = {"/".join((x["panel"],x["run"],x["baseline"])): [int(x["work_"+v])
             for v in ("wins","ties","losses")] for x in paired if x["contrast"]=="architecture"}
    diagnostic = next(r for r in read("zeus_sensitivity.csv")
                      if r["run"]=="480-5-120-source_replay-vsm-none-dual" and r["rule"]!="all")
    repairs={}
    for r in read("rest_repair.csv"):
        key="/".join(r[a] for a in ("panel","recipe","setting","labels","arm"))
        assert key not in repairs
        repairs[key]={f:float(r[f]) for f in ("event_f1","rest_f1","note_f1","ser","matches",
                     "predicted","matches_rest","predicted_rest","matches_note","predicted_note",
                     "reference_rest","reference_note","edit","tokens")}
    assert len(repairs)==178
    routing={}
    for r in read("routing.csv"):
        k="/".join(r[n] for n in ("panel","recipe","setting"))
        a=r["arm"]
        route=routing.setdefault(k,{})
        assert a not in route
        route[a]=dict(event_f1=float(r["event_f1"]),reads=int(r["sei_reads"]),works=int(r["works"]))
    for r in read("routing_paired.csv"):
        if r["arm"]!="dual":
            continue
        k="/".join(r[n] for n in ("panel","recipe","setting"))
        entry=routing[k][r["baseline_arm"]]
        entry["pair"]=[int(r["work_"+n]) for n in ("wins","ties","losses")]
        assert sum(entry["pair"])==entry["works"]
        assert abs(routing[k]["dual"]["event_f1"]-entry["event_f1"]-float(r["delta_event_f1"]))<1e-7
    assert len(routing)==10 and all(len(v)==6 for v in routing.values())
    packed=json.loads((DEST/"packed/timing.json").read_bytes())
    robust=next(r for r in read("rest_zeus.csv") if r["recipe"]=="mixed5" and r["labels"]=="joint"
                and r["setting"]=="vsm" and r["rule"]!="all")
    return dict(scores=values, fixed=fixed, pairs=pairs, totals=cfg["panels"], views=cfg["four_view_five"],
                diagnostic=diagnostic,repairs=repairs,robust=robust,packed=packed["results"],routing=routing)


HTML = r'''<!doctype html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EventNet 双路识别实验</title>
<style>
:root{--paper:#f9fbff;--ink:#172c48;--blue:#2549ad;--teal:#006f68;--red:#aa3452;--muted:#50647c;--line:#d2dfec}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:1rem}
body{margin:0;font:16px/1.68 "Noto Sans SC","Microsoft YaHei",sans-serif;color:var(--ink);background:var(--paper);font-variant-numeric:tabular-nums}
a{color:var(--blue);text-decoration-thickness:1px;text-underline-offset:.26em}
:focus-visible{outline:3px solid #9a438e;outline-offset:3px}
header,main,footer{width:min(1150px,92%);margin:auto}
header{height:76px;display:flex;align-items:center;justify-content:space-between;gap:10px}
.logo{display:flex;gap:13px;align-items:center;font:bold 25px/1 Cambria,serif}
header svg{width:48px;color:var(--blue)}
nav{display:flex;gap:24px;align-items:center;font-size:14px}
nav a{text-decoration:none;color:var(--muted)}
nav a:hover{text-decoration:underline}
section{margin:0 0 52px}
h1,h2,h3,p{margin:0}
h1,h2{font-family:"Noto Serif SC",SimSun,serif;line-height:1.35;font-weight:750}
h1{font-size:clamp(31px,3.5vw,48px);letter-spacing:.01em}
h2{font-size:clamp(24px,2.5vw,32px)}
h3{font-size:17px;line-height:1.5}
.lead{font-size:16px;color:var(--muted);margin:10px 0;max-width:55em}
.intro{display:grid;grid-template-columns:1fr auto;align-items:center;margin:20px 0 25px}
.intro svg{width:240px;height:116px;display:block}
.plate{background:#fff;box-shadow:0 9px 25px #173a7210;border:1px solid var(--line);border-radius:12px;overflow:hidden}
.controls{display:flex;align-items:end;gap:20px;flex-wrap:wrap;padding:18px 26px;background:#ecf2fd}
label,select{display:block}
label{font-size:13px;font-weight:600;color:var(--muted);line-height:1.4}
select{margin-top:6px;color:var(--ink);border:1px solid #c0cee4;border-radius:5px;padding:8px 12px;background:white;min-height:40px;font:500 15px "Microsoft YaHei",sans-serif;width:100%}
select:enabled{cursor:pointer}
select:disabled{background:#e7edf6;color:#5b6577}
.control-panel{flex:1.05;min-width:190px}
.control-pages{flex:.6;min-width:130px}
.control-view{flex:.86;min-width:166px}
.control-metric{flex:.98;min-width:195px}
#info{color:var(--muted);padding:14px 26px 0;font-size:14px}
.comparison{display:grid;grid-template-columns:1fr 255px;gap:26px;padding:22px 26px 24px;align-items:center}
.table{min-width:0}
.tr{display:grid;grid-template-columns:140px minmax(95px,1fr) 78px 78px 75px;gap:8px;align-items:center}
.tr.chartrow{min-height:62px;border-top:1px solid #e1ebf4;text-align:right}
.tr.chartrow strong{text-align:left;font-size:15px;font-weight:550}
.tr.chartrow b{font:500 19px/1.5 Cambria,serif}
.tr.hd{font-size:13px;color:var(--muted);text-align:right;align-items:center;margin:0 0 10px}
.tr.hd>span:first-child{text-align:left}
.tr.hd>span{white-space:nowrap}
#plot .focus{background:#eaf6f5}
#plot .focus strong{font-weight:bold;color:var(--teal)}
#plot .focus b{font-weight:bold}
.axis{display:flex;justify-content:space-between;color:var(--muted);font:14px Cambria,serif;margin:0 10px}
.staff{height:60px;position:relative;margin:0 10px;display:block}
.staff .line{height:1px;position:absolute;width:100%;background:#d1dcec;left:0}
.staff .bridge{position:absolute;top:30px;height:2px;background:#90aaca}
.note{position:absolute;transform:translate(-50%,-50%);width:14px;height:10px;top:30px;z-index:1;color:var(--blue)}
.note::before{content:"";border:2px solid currentColor;display:block;background:white;height:7px;width:11px;border-radius:50%;transform:rotate(-24deg)}
.note::after{position:absolute;content:"";width:2px;height:19px;background:currentColor;top:6px;left:0;transform:translateX(.3px)}
.note.mixed{color:var(--teal);z-index:2}
.note.mixed::before{background:currentColor}
.note.mixed::after{top:-14px;left:13px;transform:translateX(-.3px)}
.note.mini{display:inline-block;position:relative;top:1px;transform:scale(.8);margin-right:5px}
.blue{color:var(--blue)}
.up{color:var(--teal)}
.down{color:var(--red)}
.insight{background:#eaf6f5;border-left:4px solid var(--teal);padding:20px 21px;min-height:242px}
.insight.negative{background:#fceef3;border-color:var(--red)}
.insight .delta{font:bold 43px/1.35 Cambria,serif;letter-spacing:-.02em;display:block;margin:6px 0}
.insight p{font-size:14px;line-height:1.8}
.note-text{padding:15px 26px 18px;border-top:1px solid var(--line);font-size:14px;color:var(--muted)}
.note-text p+p{margin-top:6px}
.sub{margin:12px 0 22px;color:var(--muted);max-width:62em;font-size:15px}
#world{padding:24px 30px}
.dx{display:grid;grid-template-columns:170px 78px minmax(80px,1fr) 78px 70px 110px;gap:16px;align-items:center;min-height:45px;font-size:15px}
.dx.top{color:var(--muted);font-size:13px;min-height:32px}
.dx>div:nth-child(2),.dx>div:nth-child(n+4){text-align:right}
.dx>div:nth-child(3){text-align:center}
.dx.datarow{border-top:1px solid #e1ebf4}
.dx .bar{position:relative;display:block;width:100%;height:44px;background:linear-gradient(to right,transparent calc(40% - .5px),#8193aa calc(40% - .5px),#8193aa calc(40% + .5px),transparent calc(40% + .5px))}
.bar i{display:block;height:9px;width:var(--width);position:absolute;left:var(--left);top:calc(50% - 4.5px);background:currentColor;border-radius:2px}
.bar i:after{content:"";position:absolute;background:currentColor;width:3px;height:15px;top:-3px;right:0}
.bar i.down:after{left:0}
#local{border-top:1px solid var(--line);padding-top:16px;font-size:14px;color:var(--muted)}
.details{border-left:4px solid var(--blue);padding:8px 0 8px 20px;margin-top:18px}
.details summary{cursor:pointer;color:var(--blue);font-weight:600;font-size:16px}
.details p{margin:10px 0;color:var(--muted);line-height:1.85;font-size:15px;max-width:62em}
.compare-table{width:100%;border-collapse:collapse;font-size:15px;line-height:1.55;text-align:right}
.compare-table td,.compare-table th{padding:13px 16px}
.compare-table td:first-child,.compare-table th:first-child{text-align:left}
.compare-table th{background:#ecf2fd;white-space:nowrap}
.compare-table td{border-top:1px solid #e1ebf4}
.compare-table .event{font-weight:700;color:var(--teal)}
.compare-table .ser{color:var(--blue);font-weight:700}
.overflow{overflow-x:auto}
.zeus-summary{color:var(--ink);background:#ecf2fd;padding:13px 18px;font-size:14px}
.repair-controls{display:grid;grid-template-columns:1fr 1.35fr 1.05fr .94fr;gap:14px}
.repair-controls label{min-width:0}
.route-controls{display:grid;grid-template-columns:1fr 1.35fr;gap:14px}
.route-controls label{min-width:0}
.route-note{margin-top:12px;font-size:14px;color:var(--muted)}
.repair-table tbody tr.focus{background:#eaf6f5;font-weight:bold}
.repair-table thead th{background:#fff;color:var(--muted);font-size:13px}
.repair-table th,.repair-table td{padding:12px 24px}
.reading{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px 34px;padding:20px 24px;border-top:1px solid var(--line)}
.reading article{display:grid;grid-template-columns:auto 1fr;align-items:center;gap:5px 16px}
.reading article p{font-size:14px;line-height:1.6;color:var(--muted)}
.reading .large{font:bold 34px/1.2 Cambria,serif;grid-row:span 2}
.reading h3{font-size:15px}
.ruler{display:flex;align-items:center;gap:8px;margin:0 0 12px;color:var(--blue);font-size:13px;font-weight:bold}
.ruler span{width:24px;height:2px;background:var(--blue)}
.original{margin-bottom:18px}
.original .sub{margin-bottom:0}
footer{border-top:1px solid #c5d4e5;display:flex;align-items:center;justify-content:space-between;gap:20px;flex-wrap:wrap;font-size:14px;padding:22px 0 35px;color:var(--muted)}
footer a{margin-right:16px}
@media(max-width:1080px){
 .repair-controls{grid-template-columns:1fr 1.3fr 1fr 1fr;gap:9px}
 .repair-controls select{padding:6px;font-size:14px}
 .comparison{grid-template-columns:1fr}
 .insight{display:grid;grid-template-columns:150px 145px 1fr;align-items:center;min-height:0;gap:15px}
 .intro svg{width:165px}
 .dx{grid-template-columns:145px 74px minmax(80px,1fr) 73px 65px 95px;gap:10px}
}
@media(max-width:780px){
 .repair-controls{grid-template-columns:1fr 1fr}
 .reading{grid-template-columns:1fr;padding:14px;gap:12px}
 .reading .large{font-size:28px;width:76px}
 header{height:62px}.intro{margin:14px 0}.intro svg{display:none}nav{gap:12px}.lead{font-size:15px}
 .tr{grid-template-columns:118px minmax(75px,1fr) 70px 70px 65px;gap:4px}
 .controls{display:grid;grid-template-columns:1fr 1fr;gap:12px}
 .controls label{min-width:0}
 .comparison,#world,.controls{padding:16px}
 .insight{grid-template-columns:1fr auto;gap:4px 12px;padding:10px 14px}
 .insight p{grid-column:1/-1}.insight .delta{font-size:32px}
 #info,.note-text{padding:13px 16px}
 .dx{grid-template-columns:135px 56px 1fr 54px 54px;gap:9px}
 .dx>div:last-child{display:none}
 .compare-table th,.compare-table td{padding:12px}
}
@media(max-width:680px){
 .compare-table,.compare-table tbody{display:block}
 .compare-table thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
 .compare-table tbody tr{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));text-align:center}
 .compare-table tbody tr td{padding:10px 0;border:0;font-size:16px}
 .compare-table tbody tr td:first-child{grid-column:1/-1;background:#ecf2fd;padding:8px 12px;font-size:14px;font-weight:600}
 .compare-table td[data-label]::before{display:block;content:attr(data-label);font-size:12px;color:var(--muted);font-weight:500}
 .zeus-summary{padding:13px 12px}
}
@media(max-width:570px){
 .route-controls{grid-template-columns:1fr}
 .route-table tbody tr{grid-template-columns:.7fr 1fr 1fr 1.4fr}
 .route-table tbody tr td{font-size:14px}
 nav a[href="#transfer"]{display:none}
 .repair-controls label:nth-child(2){grid-column:1/-1;grid-row:1}
 .repair-controls label:nth-child(4){grid-column:1/-1}
 .repair-controls select{font-size:13px}
 .reading article{gap:3px 8px}
 .reading h3{font-size:14px}
 .reading article p{font-size:13px}
 .reading .large{font-size:26px;width:70px}
 .repair-table tbody tr.focus td:first-child{background:#d9f1ed;color:var(--teal)}
 .tr{grid-template-columns:minmax(103px,1fr) 65px 65px 51px;gap:3px}
 .tr.hd{font-size:12px}
 .tr>div:nth-child(2){display:none}
 .tr.chartrow{min-height:48px}
 .tr.chartrow strong{font-size:13px}
 .tr.chartrow b{font-size:16px}
 .dx{grid-template-columns:minmax(108px,1fr) 52px 52px 50px;gap:6px;font-size:14px}
 .dx>div:nth-child(3){display:none}
 .dx.top{font-size:12px}
 .logo{font-size:21px;gap:5px}header svg{width:33px}
 nav a{font-size:13px}
 nav a:last-child{display:none}
 h1{font-size:30px}
 .note.mini{margin-right:2px;transform:scale(.67)}
 .comparison{gap:14px}
 .controls,#world,.comparison{padding:12px}
 .controls{gap:11px 8px}
 select{padding:6px 5px;font-size:13px}
 .lead{margin-top:9px}
 .compare-table{font-size:13px}
 .compare-table td,.compare-table th{padding:9px 6px}
 section{margin-bottom:36px}
}
@media(max-width:360px){
 .repair-controls select{font-size:12px;padding:4px 1px}
 header,main,footer{width:95%}nav{gap:7px}
 .tr{grid-template-columns:minmax(91px,1fr) 56px 56px 48px;gap:1px}
 .tr.chartrow strong{font-size:12px}
 .dx{grid-template-columns:minmax(100px,1fr) 48px 48px 46px;font-size:13px;gap:4px}
 select{font-size:12px;padding:5px 1px}
 .compare-table td[data-label]::before{font-size:11px}
 .comparison{padding:10px}
}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media print{
 body{background:white;font-size:13px}header,main,footer{width:100%}
 nav,footer{display:none}
 .plate{box-shadow:none}
 .insight,section,.tr{break-inside:avoid}
}
</style>
</head>
<body>
<header>
<div class="logo"><svg viewBox="0 0 56 45" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="3" d="M16 36V10L46 4V29"/><path d="M16 11L46 5V13L16 19Z" fill="currentColor"/><g fill="currentColor"><ellipse cx="10" cy="37" rx="8" ry="5" transform="rotate(-20 10 37)"/><ellipse cx="40" cy="31" rx="8" ry="5" transform="rotate(-20 40 31)"/></g></svg>EventNet</div>
<nav aria-label="导航"><a href="#repair">补标</a><a href="#routing">分工</a><a href="#few">微调</a><a href="#external">Zeus</a><a href="#transfer">跨库</a><a href="#notes">实验说明</a></nav>
</header>
<main>
<section id="repair">
<div class="intro">
<div>
<h1>把音高和时值分开读</h1>
<p class="lead">两条视觉分支共用一组候选位置。ConvNeXt-lite 负责定位、区分音符与休止符并读出音高，CNN 负责判断时值。</p>
</div>
<svg viewBox="0 0 240 116" role="img" aria-label="共用音符位置，分开读取音高和时值">
<path d="M8 38H232M8 51H232M8 64H232M8 77H232M8 90H232" fill="none" stroke="#b5c6db"/>
<path d="M127 74V14Q128 23 137 30Q156 43 142 61Q147 45 135 39L127 35" fill="#006f68" stroke="#006f68" stroke-width="2.5"/>
<ellipse cx="117" cy="77" rx="12.5" ry="7.3" transform="rotate(-20 117 77)" fill="#2549ad"/>
<path d="M156 20H185M156 20L143 32" fill="none" stroke="#006f68" stroke-width="1.3"/>
<path d="M55 104H87L109 81" fill="none" stroke="#2549ad" stroke-width="1.3"/>
<g font-size="14" font-weight="600" font-family="Microsoft YaHei,sans-serif"><text x="191" y="25" fill="#006f68">时值</text><text x="19" y="109" fill="#2549ad">音高</text></g>
</svg>
</div>
<div class="ruler"><span></span>OLiMPiC 合成印刷谱 · 休止符补标实验</div>
<div class="plate">
<div class="controls repair-controls">
<label>评测范围<select id="rPanel"><option value="main">固定主测 · 10 页</option><option value="test">完整测试 · 407 页</option><option value="dev">开发集 · 375 页</option></select></label>
<label>目标标注与推理<select id="recipe">
<option value="source/vsm">零标注 · 单视图</option><option value="source/vsm4">零标注 · 四视图</option>
<option value="mixed5/vsm" selected>5 页混合 · 单视图</option><option value="mixed5/vsm4">5 页混合 · 四视图</option>
<option value="target5/vsm">5 页仅目标 · 单视图</option><option value="target50/hvsm4">50 页 · HVSM 四视图</option>
<option value="target50/context">50 页 · HVSM 四视图 + 节奏</option>
</select></label>
<label>训练标注<select id="recovery"><option value="repaired">只补目标库</option><option value="joint" selected>源库和目标库</option></select></label>
<label>比较指标<select id="rMetric"><option value="event_f1">事件 F1 ↑</option><option value="note_f1">音符 F1 ↑</option>
<option value="rest_f1">休止符 F1 ↑</option><option value="ser">序列错误率 ↓</option></select></label>
</div>
<table class="compare-table repair-table" aria-label="在同一推理配置下比较补标前后"><thead id="rHead"></thead><tbody id="rPlot"></tbody></table>
<div class="reading" id="reading" aria-live="polite"></div>
<div class="note-text" id="rNote"></div>
</div>
<details class="details"><summary>补了哪些标注，怎样区分网络和数据的作用？</summary>
<p>每行前两列比较同一架构的两套标注。选择“两边补标”时，左列只补目标库，右列再补源库。最后一列比较同样补标的架构和原 CNN。改变推理视图只会重新读图，不会增加训练页。分差按原始精度计算，绿色表示好转。音符 F1 只计带音高的音符，事件 F1 同时计入休止符。两者都要求时值正确。</p>
<p>从训练谱的 MusicXML 可以知道休止时值，但一些文件缺了横坐标。我们在原训练图上找回位置，保留原图与原缓存，新增位置有可能误配。5 页和 50 页的筛选只使用各档自己的训练谱。零样本只修正源库。<a href="METHOD_zh.md">方法与公式</a> · <a href="rest_paired.csv">配对计数</a></p>
<p>前期实验暴露了休止符遗漏，随后做了这批补标对照。完整测试包含固定 10 页，开发集和测试集无共同作品。零标注补标实验只跑了主测与完整测试。下方的分工对照额外比较两种同样运行两次事件注意力的模型。</p>
</details>
</section>
<section id="routing">
<h2>同样运行两次注意力，分工还有用吗？</h2>
<p class="sub">看最后三行。它们的参数量和起始权重相同，每条分支各运行一次事件注意力（SEI）。分工版由新分支读音高、原 CNN 读时值。另两种让它们交换任务，或在读完后把特征取平均。</p>
<div class="plate">
<div class="controls route-controls">
<label>评测范围<select id="routePanel"><option value="main">固定主测 · 10 页</option><option value="test">完整测试 · 407 页</option><option value="dev">开发集 · 375 页</option></select></label>
<label>同一批训练谱和补标<select id="routeCase"><option value="joint5/vsm">5 页混合 · 两边补标 · 单视图</option><option value="joint5/vsm4">5 页混合 · 两边补标 · 四视图</option><option value="source/vsm4">零标注 · 补源库 · 四视图</option><option value="source/vsm">零标注 · 补源库 · 单视图</option></select></label>
</div>
<table class="compare-table repair-table route-table" aria-label="在相同监督下比较分工和平均"><thead>
<tr><th>模型</th><th>SEI 次数</th><th>事件 F1 ↑</th><th>分工减本行</th><th>分工胜 / 平 / 负</th></tr></thead><tbody id="routeTable"></tbody></table>
<div class="note-text" id="routeNote" aria-live="polite"></div>
</div>
<p class="route-note">每部作品一票。分差取未舍入的数值计算，正值表示分工得分较高。两种新增对照在看到前期结果后设计。<a href="routing.csv">各项指标</a> · <a href="routing_paired.csv">逐组差值</a> · <a href="figure/OLiMPiC_407.pdf">与原 CNN 的逐作品对比图</a></p>
</section>
<section id="few">
<div class="original"><h2>用原标注，混合微调有多大用？</h2>
<p class="sub">固定 120 步。左列只看目标谱例，右列在同一批次加入训练过的源谱例。这组实验保留补标前的所有结果。</p></div>
<div class="plate">
<div class="controls">
<label class="control-panel">OLiMPiC 合成印刷谱
<select id="panel"><option value="main">固定主测 · 10 页</option><option value="test">完整测试 · 407 页</option><option value="dev">开发集 · 375 页</option></select></label>
<label class="control-pages">目标标注量
<select id="shots"><option value="1">1 页</option><option value="5" selected>5 页</option><option value="10">10 页</option><option value="20">20 页</option></select></label>
<label class="control-view">推理方式<select id="view"><option value="vsm">单视图 VSM</option><option value="vsm4">四视图 VSM</option></select></label>
<label class="control-metric">比较指标<select id="metric"><option value="event_f1">事件 F1 ↑</option><option value="pitch_f1">音高 F1 ↑</option><option value="duration_f1">时值 F1 ↑</option><option value="ser">序列错误率 ↓</option></select></label>
</div>
<p id="info"></p>
<div class="comparison">
<div class="table" id="plot" role="table" aria-label="各模型在两种微调方式下的得分"></div>
<aside class="insight" id="insight" aria-live="polite"></aside>
</div>
<div class="note-text" id="footnotes"></div>
</div>
<details class="details"><summary>怎么读这组对照</summary>
<p>左列只用目标谱例微调。右列每步拿 18 个原训练图块和 6 个目标图块混合微调。两边都用 120 步、每步 24 个图块，谱首检索用同一批目标标注。最右列是混合减去仅目标，绿色表示该指标变好。</p>
<p>双路均值把两路特征先取平均，再读全部属性。双路分工让每路各读一组属性。对调分工只把读音高和读时值的任务换过来，检测器仍在 ConvNeXt-lite 分支。三者都是 393,050 个参数。原 CNN 为 357,442 个。</p>
<p>完整测试包含固定的 10 页。开发集与测试集的作品互不重复。在这组少样本对照中，开发集和四视图只评估了 5 页档。同一架构的各档都从该架构的源模型独立开始微调。比较基于单次运行。</p>
</details>
</section>
<section id="external">
<h2>音符识别与整谱转写</h2>
<p class="sub">完整测试共 100 部作品，1,493 个谱系，95,369 个参考事件。事件 F1 看书写音高和时值能否同时对上。序列错误率还会惩罚声部、小节和顺序错误。</p>
<div class="plate overflow"><table class="compare-table"><thead><tr><th>目标数据与推理</th><th>双路 F1 ↑</th><th>Zeus F1 ↑</th><th>双路 SER ↓</th><th>Zeus SER ↓</th></tr></thead><tbody id="zeus"></tbody></table><p class="zeus-summary" id="sensitivity"></p></div>
<p class="sub">前六行沿用原标注。后续各行只给 EventNet 补训练位置。EventNet 使用 480 个源谱例和冻结的 DINOv2。Zeus 使用公开的 GrandStaff 权重，有目标标注时只更新输出层。相同标注量下的各行共用同一份 Zeus 结果。两者的训练经历、监督和推理开销不同。<a href="rest_zeus.csv">逐项比较</a></p>
</section>
<section id="transfer">
<h2>换一套谱子，效果还在吗？</h2>
<p class="sub">每库固定 10 个单位。使用零目标标注的原始网络输出，不加谱首检索和四视图。不同数据集按留域或迁移协议使用相应权重。</p>
<div class="plate" id="world">
<div class="dx top"><div>数据集</div><div>CNN</div><div>双路相对 CNN 的变化</div><div>双路</div><div>分差</div><div>胜 / 平 / 负</div></div>
<div id="dx"></div>
<p id="local"></p>
</div>
</section>
<section id="notes">
<h2>哪些改动值得保留</h2>
<details class="details" open><summary>先看少样本时的分工</summary>
<p id="jointsummary"></p>
<p id="fewsummary"></p>
<p>在完整测试上，双路用 1 页反复微调会退步。混入原来的谱例能缓解，但谱首检索也只用这 1 页时仍低于单视图零样本。改查源库可从 54.62 升至 56.20。到了 20 页，混合微调比仅用目标微调低 0.13 分。</p>
</details>
<details class="details"><summary>为什么 50 页节奏校正要单独算</summary>
<p>补足 50 页目标谱的部分休止符坐标后，完整测试中双路分工和原 CNN 分别为 71.12 和 71.31。都加节奏校正后，分别为 73.28 和 72.30。固定主测上双路均值在两种条件下都更好。50 页实验沿用原标注源模型。</p>
<p>沿用原标注，同为 50 页、720 步、四视图 HVSM，双路在主测从原 CNN 的 75.42 降至 74.26，完整测试从 67.13 增至 67.84。额外训练的双谱表节奏校正器把双路分别提高到 76.70 和 69.05。</p>
<p>把所有符合条件的三连音八分音符都当成普通八分音符，完整测试会达到 70.44，却丢失全部 1/3 拍事件命中。这个诊断揭示了指标偏好，不能当成可用的节奏恢复方案。</p>
</details>
<details class="details"><summary>训练量、计算量与适用范围</summary>
<p>5 页对应 14 个目标谱系。加上 480 个源谱例，系统看到 494 个任务训练输入。Zeus 的源清单有 41,598 个图像条目，再加同样 14 个目标输入。这个计数没有折算重复采样、通用预训练和坐标标注成本。</p>
<p>在 RTX 5070 Ti 上，原始双路实现单个图块耗时 5.97 毫秒，CNN 为 3.38 毫秒。这里只测网络和指定位置的属性读取，整页还要做预处理、谱首编码、候选搜索与解码。</p><p id="packed"></p>
</details>
</section>
</main>
<footer><span>EventNet 实验记录</span><div><a href="README_zh.md">完整报告</a><a href="EventNet_brief.pdf">英文摘要</a><a href="eventnet_table.tex">LaTeX 表格</a><a href="rest_repair.csv">补标结果</a><a href="olimpic_10page.csv">原主测</a><a href="olimpic_407page.csv">原完整测试</a><a href="rest_protocol.json">补标协议</a></div></footer>
<script>
const D=__DATA__;
const el=id=>document.getElementById(id);
const num=x=>x.toFixed(2);
const sign=x=>(x>0?"+":"")+num(x);
const commas=x=>x.toLocaleString("en-US");
const label={event_f1:"事件 F1",pitch_f1:"音高 F1",duration_f1:"时值 F1",ser:"序列错误率"};
const names={grammar:"原 CNN",grammar_modern:"ConvNeXt-lite",shared:"双路均值",dual:"双路分工",swap:"对调分工"};
const find=(p,k,v,m,a,n=120)=>D.scores[[p,k,n,v,m,a].join("/")];
const mood=(x,ser)=>x===0?"":((ser?x<0:x>0)?"up":"down");
const signedCount=(x,what)=>x===0?what+"不变":(x>0?"多":"少")+what+" "+commas(Math.abs(x))+" 个";
function repair(){
 const spec=el("recipe").value, source=spec.startsWith("source/"), mixed=spec.startsWith("mixed5/");
 const large=spec.startsWith("target50/");
 const split=el("rPanel"), policy=el("recovery"), f=el("rMetric").value, ser=f==="ser";
 if(source&&split.value==="dev")split.value="main";
 split.options[2].disabled=source;
 policy.options[0].textContent=source?"只补源库":"只补目标库";
 policy.disabled=!mixed;
 if(!mixed)policy.value="repaired";
 const joint=policy.value==="joint";
 const current=policy.value,prev=joint?"repaired":"original",p=split.value;
 const findR=(a,v)=>D.repairs[[p,spec,v,a].join("/")];
 const labels=[joint?"只补目标":"原标注",joint?"两边补标":source?"补源库":"补目标","前后差","与 CNN 比"];
 const dual=findR("dual",current),original=findR("dual",prev),cnn=findR("grammar",current);
 const topic=ser?"序列错误率":f==="event_f1"?"事件 F1":f==="note_f1"?"音符 F1":"休止符 F1";
 const delta=(v)=>'<span class="'+mood(v,ser)+'">'+sign(v)+'</span>';
 const table=[];
 el("rHead").innerHTML="<tr><th>模型</th>"+labels.map(t=>"<th>"+t+"</th>").join("")+"</tr>";
 for(const a of Object.keys(names)){
  const old=findR(a,prev),now=findR(a,current);
  if(!now)continue;
  const fields=[old?num(old[f]):"—",num(now[f]),old?delta(now[f]-old[f]):"—",a==="grammar"?"基准":delta(now[f]-cnn[f])];
  table.push('<tr class="'+(a==="dual"?"focus":"")+'" data-arm="'+a+'"><td>'+names[a]+'</td>'+
    fields.map((x,k)=>'<td data-label="'+labels[k]+'">'+x+'</td>').join("")+"</tr>");
 }
 el("rPlot").innerHTML=table.join("");
 const desc=(a,b)=>{
  if(ser)return "编辑次数变化 "+(a.edit-b.edit>0?"+":"")+commas(a.edit-b.edit)+"，参考符号共 "+commas(a.tokens)+" 个。";
  const k=f==="event_f1"?"":f==="rest_f1"?"_rest":"_note";
  return signedCount(a["matches"+k]-b["matches"+k],"匹配")+"，"+signedCount(a["predicted"+k]-b["predicted"+k],"输出")+"。";
 };
 const article=(a,b,title)=>'<article><div class="large">'+delta(a[f]-b[f])+'</div><h3>'+title+'</h3><p>'+desc(a,b)+'</p></article>';
 el("reading").innerHTML=article(dual,original,joint?"双路再补源库 · "+topic:"双路补标前后 · "+topic)+
  article(dual,cnn,"同样补标，双路分工比原 CNN · "+topic);
 const added=source?"480 个源谱例新增 910 处位置，目标标注为零。":large?
  "50 页目标谱例找回 629 / 854 个休止符。":joint?
  "源库新增 910 处，目标库找回 46 / 58 个休止符。两边都用相同的 5 页目标谱。":
  "只在 5 页目标谱例中找回 46 / 58 个休止符。";
 el("rNote").textContent=added+" 评测含 "+commas(dual.reference_note)+" 个带音高的音符和 "+commas(dual.reference_rest)+
  " 个休止符。"+(ser?" 序列错误率越低越好。":" F1 越高越好。")+
  (large&&p==="dev"?" 原 CNN 和 ConvNeXt-lite 缺少完整的 50 页微调原标注开发集结果，记为横线。":"")+
  (p==="test"?" 完整测试中已包含固定主测。":"");
}
for(const id of ["rPanel","recipe","recovery","rMetric"])el(id).addEventListener("change",repair);
repair();
function routing(){
 const panel=el("routePanel"), setting=el("routeCase").value;
 const source=setting.startsWith("source/");
 if(source&&panel.value==="dev")panel.value="main";
 panel.options[2].disabled=source;
 const group=D.routing[panel.value+"/"+setting], dual=group.dual;
 const order={grammar:"原 CNN",grammar_modern:"ConvNeXt-lite",shared:"注意力前取平均",
              late_mean:"注意力后取平均",swap:"对调分工",dual:"双路分工"};
 const cols=["SEI 次数","事件 F1","分工减本行","分工胜 / 平 / 负"];
 el("routeTable").innerHTML=Object.entries(order).map(([a,title])=>{
  const value=group[a], gap=dual.event_f1-value.event_f1;
  const cells=[value.reads,num(value.event_f1),a==="dual"?"—":'<span class="'+mood(gap,false)+'">'+sign(gap)+'</span>',
    value.pair?value.pair.join(" / "):"—"];
  return '<tr data-arm="'+a+'" class="'+(a==="dual"?"focus":"")+'"><td>'+title+'</td>'+
    cells.map((x,k)=>'<td data-label="'+cols[k]+'">'+x+'</td>').join("")+"</tr>";
 }).join("");
 const diff=dual.event_f1-group.late_mean.event_f1;
 el("routeNote").textContent="分工与注意力后取平均同为 393,050 个参数。当前设置下，分工的事件 F1 "+
 (diff===0?"相同":(diff>0?"高 ":"低 ")+num(Math.abs(diff))+" 分")+"，"+dual.works+" 部作品中有 "+
 group.late_mean.pair[0]+" 部作品得分更高。";
}
for(const id of ["routePanel","routeCase"])el(id).addEventListener("change",routing);
routing();
el("packed").textContent="另一次成对计时中，合批推理把"+D.packed.map(t=>t.batch+" 块的耗时从 "+num(t.reference_ms)+" 降至 "+num(t.packed_ms)+" 毫秒").join("，把")+"。原标注的 4 个检查点共 136 次谱系读取、7,053 个事件，合批前后的预测和导出 XML 一致。";
function draw(){
 const p=el("panel").value;
 if(p==="dev")el("shots").value="5";
 el("shots").disabled=p==="dev";
 const k=+el("shots").value;
 const onlyOne=!D.views||k!==5;
 if(onlyOne)el("view").value="vsm";
 el("view").disabled=onlyOne;
 const v=el("view").value, f=el("metric").value, ser=f==="ser";
 const dt=D.totals[p], items=Object.keys(names).map(a=>[a,find(p,k,v,"target_only",a),find(p,k,v,"source_replay",a)]);
 const values=items.flatMap(r=>[r[1][f],r[2][f]]);
 const min=Math.floor(Math.min(...values)-.7), max=Math.ceil(Math.max(...values)+.7);
 const at=x=>100*(x-min)/(max-min);
 el("info").textContent=dt.works+" 部作品，"+commas(dt.inputs)+" 个谱系，"+commas(dt.reference_events)+" 个参考事件。"+(p==="test"?"完整测试包含固定主测。":p==="dev"?"开发集单独计分。":"按原页汇总各谱系的匹配计数。");
 let html='<div class="tr hd" role="row"><span role="columnheader">模型</span><div class="axis" aria-hidden="true"><span>'+min+'</span><span>'+((min+max)/2)+'</span><span>'+max+'</span></div><span class="blue" role="columnheader"><i class="note mini"></i>仅目标</span><span role="columnheader" class="up"><i class="note mixed mini"></i>混合</span><span role="columnheader">分差</span></div>';
 const lines=[12,21,30,39,48].map(y=>'<i class="line" style="top:'+y+'px"></i>').join("");
 for(const [a,left,right] of items){
  const x=left[f],y=right[f],gain=y-x,u=at(x),w=at(y);
  html+='<div class="tr chartrow '+(a==="dual"?"focus":"")+'" role="row"><strong role="rowheader">'+names[a]+'</strong><div class="staff" aria-hidden="true">'+lines+
  '<i class="bridge" style="left:'+Math.min(u,w)+'%;width:'+Math.abs(w-u)+'%"></i><i class="note" style="left:'+u+'%"></i><i class="note mixed" style="left:'+w+'%"></i></div><b role="cell" class="blue">'+num(x)+'</b><b role="cell" class="up">'+num(y)+'</b><b role="cell" class="'+mood(gain,ser)+'">'+sign(gain)+'</b></div>';
 }
 el("plot").innerHTML=html;
 const a=items[3][2],b=items[0][2],c=items[2][2],gap=a[f]-b[f],delta=a[f]-c[f];
 let explain=ser?"与原 CNN 相比，编辑距离"+(a.edit>b.edit?"增加 ":"减少 ")+commas(Math.abs(a.edit-b.edit))+"，参考符号共 "+commas(a.tokens)+" 个。":
 f==="event_f1"?signedCount(a.matches-b.matches,"匹配")+"事件，"+signedCount(a.predicted-b.predicted,"输出")+"事件。":
 "同一批预测同时满足音高和时值要求时，事件 F1 为 "+num(a.event_f1)+"，CNN 为 "+num(b.event_f1)+"。";
 el("insight").classList.toggle("negative",mood(gap,ser)==="down");
 el("insight").innerHTML="<h3>同样混合训练<br>双路分工比原 CNN</h3><span class='delta "+mood(gap,ser)+"'>"+sign(gap)+"</span><p>"+label[f]+(gap>=0?"上升":"下降")+" "+num(Math.abs(gap))+" 分。"+explain+"</p>";
 const run=a=>"480-"+k+"-120-source_replay-"+v+"-none-"+a;
 const pair=D.pairs[[p,run("dual"),run("grammar")].join("/")];
 const paired=f==="event_f1"&&pair?" 逐部作品与原 CNN 比，双路分工 "+pair[0]+" 胜、"+pair[1]+" 平、"+pair[2]+" 负。":"";
 el("footnotes").innerHTML="<p>同样混合微调、参数量相同，双路分工的"+label[f]+"比双路均值"+(delta>=0?"高 ":"低 ")+num(Math.abs(delta))+" 分。"+paired+"</p>"+
 "<p>同一行看训练方式，同一列看网络结构。分差按原始精度相减。"+(ser?"序列错误率越低越好。":"F1 越高越好。")+"</p>";
}
for (const id of ["metric","shots","panel","view"])el(id).addEventListener("change",draw);
draw();
const comparisons=[[0,0,"vsm4","source","零标注 · 四视图 VSM"],[5,120,"vsm","target_only","5 页仅目标 · 单视图 VSM"],[5,120,"vsm","source_replay","5 页混合 · 单视图 VSM"]];
if(D.views)comparisons.push([5,120,"vsm4","target_only","5 页仅目标 · 四视图 VSM"],[5,120,"vsm4","source_replay","5 页混合 · 四视图 VSM"]);
comparisons.push([50,720,"hvsm4","target_only","50 页 · 四视图 HVSM"]);
comparisons.push([0,0,"vsm4","source","补源库 · 零标注四视图","source/vsm4/repaired"],
 [5,120,"vsm","source_replay","补目标 · 5 页混合单视图","mixed5/vsm/repaired"],
 [5,120,"vsm","source_replay","两边补标 · 5 页混合单视图","mixed5/vsm/joint"],
 [5,120,"vsm4","source_replay","补目标 · 5 页混合四视图","mixed5/vsm4/repaired"],
 [5,120,"vsm4","source_replay","两边补标 · 5 页混合四视图","mixed5/vsm4/joint"],
 [50,720,"hvsm4","target_only","补目标 · 50 页 HVSM 四视图","target50/hvsm4/repaired"],
 [50,720,"hvsm4","target_only","补目标 · 50 页加节奏校正","target50/context/repaired"]);
const links=[];
for(const [k,n,v,mode,title,repairKey] of comparisons){
 const method=k?"readout":"public", a=repairKey?D.repairs["test/"+repairKey+"/dual"]:find("test",k,v,mode,"dual",n), z=find("test",k,method,method,"zeus",n);
 links.push("<tr><td>"+title+"</td><td data-label='双路 F1 ↑' class='event'>"+num(a.event_f1)+"</td><td data-label='Zeus F1 ↑'>"+num(z.event_f1)+"</td><td data-label='双路 SER ↓'>"+num(a.ser)+"</td><td data-label='Zeus SER ↓' class='ser'>"+num(z.ser)+"</td></tr>");
}
el("zeus").innerHTML=links.join("");
const dg=D.diagnostic;
el("sensitivity").textContent="上表保留全部 407 页。另做一次核查，在原标注 5 页混合微调、单视图下，双方同时去掉 Zeus 触及长度上限的 "+dg.excluded_pages+" 页后，剩下 "+dg.pages+" 页中，双路事件 F1 高 "+num(+dg.delta_f1)+" 分，Zeus 序列错误率低 "+num(+dg.delta_ser)+" 个百分点。";
el("sensitivity").textContent+=" 同样排除这些页面，两边补标后，双路事件 F1 高 "+num(+D.robust.delta_f1)+" 分，Zeus 序列错误率低 "+num(+D.robust.delta_ser)+" 个百分点。";
const ds=D.fixed.filter(r=>r.metric==="event_f1").sort((a,b)=>b.delta_vs_cnn-a.delta_vs_cnn);
el("dx").innerHTML=ds.map(r=>{
 const v=+r.delta_vs_cnn,w=100*Math.abs(v)/15,left=v<0?40-w:40;
 return '<div class="dx datarow"><div>'+r.dataset.replace("Kozeluh","Koželuh")+'</div><div>'+num(+r.score-v)+'</div><div class="bar" aria-hidden="true"><i class="'+mood(v,false)+'" style="--left:'+left+'%;--width:'+w+'%"></i></div><div>'+num(+r.score)+'</div><div class="'+mood(v,false)+'">'+sign(v)+'</div><div>'+[r.unit_wins,r.unit_ties,r.unit_losses].join(" / ")+'</div></div>';
}).join("");
el("local").textContent="GrandStaff-LMX 的 10 个单位是单谱系节选。DeepScoresV2 单独评符头中心定位，F1 从 93.17 升到 97.71。手写谱 MUSCIMA++ 的双路 F1 只有 0.65。";
const j5=a=>D.repairs["test/mixed5/vsm/joint/"+a].event_f1;
el("jointsummary").textContent="5 页混合、单视图，两边补标后，完整测试的双路分工为 "+num(j5("dual"))+"，同样补标的 CNN 为 "+num(j5("grammar"))+"，双路均值为 "+num(j5("shared"))+"。";
el("fewsummary").textContent="原标注、5 页混合微调、单视图时，固定主测从 65.54 到 66.07，完整测试从 56.23 到 59.26。仅把 CNN 换成 ConvNeXt-lite，完整测试为 54.19。两路参数量相同的均值对照为 58.12。";
</script>
</body>
</html>'''


if __name__ == "__main__":
    payload = json.dumps(dataset(), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = HTML.replace("__DATA__", payload)
    (DEST/"compare.html").write_text(page, encoding="utf-8", newline="\n")
    print("Offline page", len(page.encode("utf-8")), "bytes")
