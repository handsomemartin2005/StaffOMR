"""Build reviewer-facing tables from recorded results, without editing the paper."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from rebuttal_common import OUT, ROOT, QUEUE, read_json, record_state, relative, sha256, timestamp, write_csv, write_json
from rebuttal_metrics import aggregate_counts, kern_events, multiset_counts, musicxml_element_events, semantics_events, xml_root

DOC = ROOT / "paper/aaai27/rebuttal"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(rows, columns):
    def value(v):
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(label for key, label in columns) + " |", "| " + " | ".join("---" for _ in columns) + " |", *["| " + " | ".join(value(r.get(key, "—")) for key, label in columns) + " |" for r in rows]])


def attributes_and_map():
    items = {r["item_id"]: r for r in read_json(OUT / "G0/evaluation_manifest.json")["items"]}
    rows = read_json(OUT / "B2/per_item_results.json")
    attrs = []
    for method in ("rigor", "smt", "zeus", "audiveris"):
        counts = {p: [] for p in ("joint", "pitch", "duration")}
        for row in [r for r in rows if r["dataset"] == "debussy" and r["method"] == method]:
            gold = musicxml_element_events(xml_root(ROOT / items[row["item_id"]]["gold"]))
            sources = [ROOT / p for p in json.loads(row["sources"])]
            if method == "rigor":
                predicted = semantics_events(sources[0])
            elif method == "smt":
                predicted = kern_events(sources[0].read_text(encoding="utf-8"))[0]
            elif method == "audiveris":
                predicted = [e for p in sources for e in musicxml_element_events(xml_root(p))]
            else:
                predicted = musicxml_element_events(xml_root(OUT / "B2/adapted/debussy" / row["sample_id"] / "zeus.musicxml"), implicit_rest=False)
            for projection in counts:
                counts[projection].append(multiset_counts(gold, predicted, projection))
        attrs.extend({"method": method, "projection": p, **aggregate_counts(c)} for p, c in counts.items())
    write_csv(OUT / "Z0/debussy_attribute_recovery.csv", attrs)
    write_json(OUT / "Z0/debussy_attribute_recovery.json", attrs)
    assert round(next(r["f1"] for r in attrs if r["method"] == "rigor" and r["projection"] == "joint"), 3) == 8.985
    mappings = [
        {"result": "submitted Debussy full", "value": 8.984635938543754, "matches": 269, "predicted": 3613, "gold": 2375, "source": "outputs/debussy_staff_aware_factorial_ablation/summary.json", "current_evidence": "B3/summary.csv", "scope": "AB+C+D user-confirmed submitted variant; exact per-input reproduction"},
        {"result": "local-paper Debussy table/attribute figure", "value": 8.517034068136272, "matches": 255, "predicted": 3613, "gold": 2375, "source": "outputs/ijcv_repro/order_invariant_event_f1/debussy_transfer24.json", "current_evidence": "Z0/debussy_attribute_recovery.csv", "scope": "different archived result path; not the user-confirmed submitted variant; both configuration and serialization provenance matter"},
        {"result": "historical single-pass no SAM2", "value": 8.74537504204507, "matches": 260, "predicted": 3571, "gold": 2375, "source": "outputs/rebuttal_20261025/B5/summary.json", "current_evidence": "B5/summary.csv", "scope": "different assembly pass count from submitted full"},
        {"result": "matched two-pass no SAM2", "value": 8.91355533131517, "matches": 265, "predicted": 3571, "gold": 2375, "source": "outputs/rebuttal_20261025/B5/summary.json", "current_evidence": "B5/summary.csv", "scope": "new controlled comparison; same two-pass backend"},
        {"result": "Polish submitted projection", "value": 17.083266139869917, "matches": 1589, "predicted": 8482, "gold": 10121, "source": "outputs/rebuttal_20261025/B2/per_item_results.json", "current_evidence": "B2/summary.csv", "scope": "historical mixed written-kern/temporal-XML grace policy"},
        {"result": "Polish harmonized grace projection", "value": 16.932752781809384, "matches": 1575, "predicted": 8482, "gold": 10121, "source": "outputs/rebuttal_20261025/A2/canonical_grace_per_item.json", "current_evidence": "A2/canonical_grace_summary.csv", "scope": "zero temporal grace duration in all representations; Debussy and OLiMPiC unchanged"},
    ]
    for row in mappings:
        row["source_sha256"] = sha256(ROOT / row["source"])
    write_csv(OUT / "G0/submission_result_map.csv", mappings)
    return attrs


def build_report(attrs):
    main = csv_rows(OUT / "B2/summary.csv")
    main = [{**r, **{k: float(r[k]) for k in ("f1", "precision", "recall", "measure_onset_error_percent")}} for r in main]
    canonical = {(r["dataset"], r["method"]): r for r in read_json(OUT / "A2/canonical_grace_summary.json")["results"]}
    for row in main:
        row["historical_f1"] = row["f1"]
        uniform = canonical[(row["dataset"], row["method"])]
        row.update({key: uniform[key] for key in ("f1", "precision", "recall", "matches", "predicted_events", "gold_events")})
        row["event_projection_policy"] = "zero_time_grace_in_all_formats"
    write_csv(OUT / "Z0/main_comparison.csv", main)
    official = read_json(OUT / "B2/olimpic_official_summary.json")["summaries"]
    b3, b4, b5 = [read_json(OUT / job / "summary.json") for job in ("B3", "B4", "B5")]
    boots = read_json(OUT / "B8/bootstrap_summary.json")["results"]
    debussy_comparison = next(r for r in boots if r["experiment"] == "main" and r["dataset"] == "debussy" and r["right"] == "audiveris")
    polish_scores = "/".join(f"{canonical[('polish', method)]['f1']:.3f}" for method in ("rigor", "smt", "zeus", "audiveris"))
    extension_lead = ""
    if (OUT / "X2/summary.json").exists():
        additional = {(r["scope"], r["method"]): r for r in read_json(OUT / "X2/summary.json")}
        paired = {r["scope"]: r for r in read_json(OUT / "X2/bootstrap.json")}
        extension_lead = f"新增13个来源文档的固定配置扩测得到 {additional['extension13','rigor']['f1']:.3f} 对 {additional['extension13','audiveris']['f1']:.3f}；合并37个输入为 {additional['combined37','rigor']['f1']:.3f} 对 {additional['combined37','audiveris']['f1']:.3f}，配对差值 {paired['combined37']['delta']:+.3f}，95% CI [{paired['combined37']['delta_ci95_low']:.3f}, {paired['combined37']['delta_ci95_high']:.3f}]。37个输入分别来自全部37个公开来源文档；完整表保留原始、扩展与合并范围。"
    cases = read_json(OUT / "B8/olimpic_metric_cases.json")
    status = []
    for job in ("G0", "A1", "A2", "B1", "B1_ocr", "B1_oemer", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "X1", "X2", "Z0"):
        path = OUT / job / "state.json"
        state = read_json(path) if path.exists() else {"status": "not_recorded"}
        status.append({"job": job, "status": state["status"], "evidence": f"outputs/rebuttal_20261025/{job}/"})
    write_csv(OUT / "Z0/experiment_index.csv", status)
    text = ["# 三位审稿人的联合实验证据包", f"\n生成时间：{timestamp()}。用户确认的送审 Debussy Event-F1：**8.985**。", f"""
## Rebuttal 主线

**RIGOR-OMR 的主要实验价值是：在 Debussy 扫描输入上，显式关系组装支持可追溯的事件恢复，并在相同输入、相同事件投影下超过成熟的模块化系统 Audiveris。** 在固定的 Debussy24 上，8.985 对 {debussy_comparison['right_f1']:.3f}；配对差值 {debussy_comparison['delta']:+.3f}，95% 文档 bootstrap CI [{debussy_comparison['delta_ci95_low']:.3f}, {debussy_comparison['delta_ci95_high']:.3f}]。固定视觉输入的关系实验给出 4.196→8.985，阈值局部扰动的最大绝对变化为 0.234 个百分点。回复先建立这条证据链，再分别交代结构恢复、SAM2 成本和组件来源。

下面按模块化比较、关系机制、稳健性及运行成本组织证据；每个数值均可追溯到逐输入输出与冻结配置。

{extension_lead}

## 相同输入的完整比较

下表采用所有格式一致的零时间 grace-note 事件投影，并并列保留历史投影用于送审版本映射；数值均为百分数。Debussy 8.985 不变。失败输入进入总分母。Polish 是完整公开 test split 的 24 张页面图像；Debussy 是 24 个不同来源文档的 system crops；OLiMPiC200 全部为 synthetic，来自 13 个 score groups。
""", table(main, [("dataset", "集合"), ("method", "方法"), ("items_in_manifest", "N"), ("precision", "Event-P"), ("recall", "Event-R"), ("f1", "Event-F1（统一grace）"), ("historical_f1", "历史投影F1"), ("measure_onset_error_percent", "小节／onset 序列错误率↓")]), f"""

Polish 的 Audiveris 比较与 Debussy 比较同时提供；跨模块化系统的优势主张具体对应 Debussy。结构指标保留小节顺序、onset 和 pitch-duration event，不评价声部或 staff identity，也不命名为官方 SER/TEDn；插入错误可使其超过 100%。结构不可解析的输出按空结构、完整参考分母计分，内容评分单独计算。

事件投影附加核查统一了 grace-note 的时间定义：Polish 的 RIGOR/SMT/Zeus/Audiveris 分别为 {polish_scores}，排序保持一致；Debussy 与 OLiMPiC 不变。原投影与统一零时值投影分别命名，不混合或择高使用。对应 `A2/canonical_grace_*` 及 `B8/bootstrap_summary.csv`。

Audiveris 5.10.2 在补齐默认英文 OCR 模型后，对全部 48 个原始输入和 13 个新增输入独立重跑；主表采用该完整依赖环境。所有输出 MXL segments 均计入，所有失败保留在分母。先前缺少 OCR 语言数据的运行完整保存在 `B1/` 与 `X2/audiveris/`；两套环境的逐输入影响见 `B1_ocr/dependency_comparison_*`，语言模型 SHA256 与日志均可核查。

SMT 的原始 beKern 直接用于事件投影；OLiMPiC 修正后的内容 F1 为 4.742，199 个非空输出和 1 个空输出。其结构转换失败与内容有效性分别记录；191/200 次解码触及 4352-token 长度上限是独立记录的生成诊断。

## OLiMPiC：三个指标对应同一批输出
""", table(official, [("method", "方法"), ("items", "N"), ("SER", "SER↓"), ("SERnotuplets", "SER 去连音 token↓"), ("TEDn", "TEDn↓")]), """

SERnotuplets 是对同一 200 个样本删除 tuplet tokens 后评价，不能称为另一个“无连音样本集”。TEDn 全量采用官方原始 ZSS；试验性的替代优化器未用于此表。RIGOR 的 pitch-only/duration-only/joint Event-F1 分别为 24.032/42.286/8.786。Event-F1 要求音高与时值的完整配对相等；序列／树编辑则对部分结构和属性分别计价。

两个可检查案例按“TEDn 更低但 Event-F1 更低”的明确条件选择，来自 37 个排序不一致的输入，不声称代表总体：
""", table(cases["cases"], [("item_id", "输入"), ("rigor_event_f1", "RIGOR F1"), ("zeus_event_f1", "Zeus F1"), ("rigor_SER", "RIGOR SER"), ("zeus_SER", "Zeus SER"), ("rigor_TEDn", "RIGOR TEDn"), ("zeus_TEDn", "Zeus TEDn")]), """

在 `00157_5654342_p2-s3`，参考含 6 个 A4 八分音符，而 RIGOR 输出含 2 个 A4 四分音符；相同音高并不产生相同事件配对。该输出的 joint F1 为 0，但序列仍保留了可由编辑距离部分计入的小节与记谱信息。`00155` 的参考/RIGOR/Zeus 分别含 207/129/356 个 LMX tokens，Zeus 的额外记谱与节奏 tokens 带来更多编辑成本，同时仍可匹配更多完整事件。原始 LMX、所有指标与 token-family 诊断见 `B8/olimpic_metric_cases.json` 和 `olimpic_case_token_families.csv`；过滤后的类别编辑数不相加冒充总体 SER。

## 关系机制与稳健性
""", table(b3, [("variant", "关系变体"), ("items", "N"), ("f1", "Event-F1"), ("measure_onset_error_percent", "小节／onset 错误率↓")]), """

视觉检测与 mask 输入固定。完整关系模块相对 no-relation 的差值为 +4.788，95% CI [2.429, 7.397]；beam–stem 关系的对应差值为 +2.037，CI [0.849, 3.250]。后者保持 3,613 个输出事件，移除关系使正确匹配由 269 变为 208，提供了事件数量不变时的关系绑定证据。local-nearest 是本轮明确命名的几何诊断，其 9.953 结果保留在完整表中；它与 full 使用完全相同的冻结符号候选、关系类型集合、后处理、事件字段和失败分母，但只保留每个 notehead 的最近 stem 并按最近 beam 分配 stem。它减少了 notehead–stem/beam–stem 边（例如 test_0000 为 280/23→244/15），而 24 个输入的预测事件数和参考事件数保持相同；因此该结果应解释为不同 precision–recall trade-off 的诊断简化，不等同于已发表 conventional parser，也不能据此声称 full 规则解析器普遍最优。逐输入核查见 `B3/local_nearest_audit.json`。

三个阈值单独乘以 0.8、0.9、1.1、1.2，共 13 配置 × 24 输入；使用原始默认值作为主结果，没有从扫描中选择新的目标最优值。实际阈值变化、pixel floor 和关系边变化均保存。
""", table(b4, [("variant", "阈值配置"), ("f1", "Event-F1")]), """

## SAM2 与后处理分离
""", table(b5, [("variant", "配置"), ("items", "N"), ("f1", "Event-F1")]), """

同一两次组装后端：no-SAM2 为 8.914，完整配置为 8.985；box-only 加同一 residual 函数也为 8.985。新的因子控制将 SAM2 的端点效果与组装次数分别量化：历史 8.745→8.985 同时包含后处理变化，固定后端的 SAM2 对照则为 8.914→8.985。这使系统可以明确提供几何细化的开关选择，并用下述真实耗时说明其成本。
"""]
    for job, title in (("B6", "实际推理成本"), ("X1", "学习式关系对照"), ("X2", "扩展文档覆盖")):
        path = OUT / job / "summary.json"
        text.append(f"\n## {title}\n")
        if not path.exists():
            text.append("运行尚未汇总；见任务状态。\n")
        elif job == "B6":
            rows = read_json(path)["results"]
            text.extend([table(rows, [("dataset", "集合"), ("configuration", "配置"), ("distinct_inputs", "独立输入"), ("runs", "运行数"), ("unit", "单位"), ("mean_seconds", "平均秒数"), ("sam2_mean_seconds", "SAM2 秒数"), ("peak_cuda_allocated_gib", "峰值 CUDA GiB")]), "\n模型常驻，预热排除，三次重复先按输入求均值，再对三个固定输入平均；包括真实图像读取、检测、细化、关系组装及输出写入。完整页与 system crop 分开报告，精度使用原 24-input 控制实验；测速探针精度另存 `per_input_summary.csv`，与冻结输出的逐项核对见 `probe_agreement.json`。两种配置均保留同一套已加载模型，显存数值不代表单独部署 no-SAM2 的最小占用。\n"])
            prompt_path = OUT / "B6/sam2_prompt_summary.json"
            if prompt_path.exists():
                prompt_rows = read_json(prompt_path)["rows"]
                text.extend(["\nSAM2 的 prompt 级 instrumentation（每次真实运行，P95 为 nearest-rank 运行级 P95；per-symbol 用同次输入的 detector symbol count 归一化）：\n", table(prompt_rows, [("dataset", "集合"), ("prompt", "prompt"), ("runs", "运行数"), ("mean_seconds", "平均秒数"), ("p95_seconds", "P95 秒数"), ("mean_seconds_per_symbol", "平均秒／符号"), ("p95_seconds_per_symbol", "P95 秒／符号"), ("peak_cuda_allocated_gib", "峰值 CUDA GiB"), ("peak_cuda_reserved_gib", "峰值 reserved GiB")]), "\n"])
        elif job == "X1":
            data = read_json(path)
            text.extend([table(data["results"], [("family", "关系"), ("method", "方法"), ("precision", "P"), ("recall", "R"), ("f1", "F1")]), f"\n公开 MuNGLinker BaseConvnet 架构在共享四类关系上重训。writer-disjoint 86/27/27 页；同一 GT 符号框、类别、二值图像与候选边；规则另使用同一标注的 staff geometry。固定 10 epochs，以 validation loss 选择 epoch {data['checkpoint_epoch']}，阈值 0.5，test 不参与选择。全图论文指标不与本表直接比较；最终事件后端未替换为学习模型。writer-level CI 见 `X1/writer_bootstrap.csv`。\n"])
            cost_path = OUT / "X1/relation_cost_profile.json"
            if cost_path.exists():
                cost = read_json(cost_path)
                cost_rows = [
                    {"component": "rule relation builder", "device": "CPU", "parameters": 0, "mean_seconds_per_page": cost["rule"]["mean_seconds"], "p95_seconds_per_page": cost["rule"]["p95_seconds"], "peak_memory_gib": cost["rule"]["peak_process_rss_gib"], "training": "none", "relation_labels": "none"},
                    {"component": "MuNGLinker BaseConvnet", "device": cost["protocol"]["device"], "parameters": cost["model"]["trainable_parameters"], "mean_seconds_per_page": cost["learned"]["mean_seconds"], "p95_seconds_per_page": cost["learned"]["p95_seconds"], "peak_memory_gib": cost["learned"]["peak_cuda_reserved_gib"], "training": f"10 epochs; recorded X1 wall {cost['training']['recorded_elapsed_seconds']:.1f}s (training+checkpoint+test; stage timer unavailable)", "relation_labels": "four shared edge families"},
                ]
                text.extend(["\n成本对照在同一 MUSCIMA++ writer-disjoint test pages上单独测量；rule 与 learned 的 profile 使用各自声明的执行设备，因此不把它写成跨设备的速度优越性。参数量、edge-label requirement 和 training requirement 如下：\n", table(cost_rows, [("component", "组件"), ("device", "设备"), ("parameters", "可训练参数"), ("mean_seconds_per_page", "平均秒／页"), ("p95_seconds_per_page", "P95 秒／页"), ("peak_memory_gib", "峰值内存 GiB"), ("training", "训练需求"), ("relation_labels", "关系标注")]), "\n"])
        else:
            text.extend([table(read_json(path), [("scope", "样本范围"), ("method", "方法"), ("items", "N"), ("f1", "Event-F1"), ("measure_onset_error_percent", "小节／onset 错误率↓")]), "\n新增输入来自原 24-subset 未覆盖的全部 13 个 document_id，每个文档按 folio/system_number/filename 排序取中位系统，推理前固定。共同图像处理与 RIGOR/Audiveris 设置保持固定。合并覆盖 37/37 来源文档、37/491 systems；不称为完整 491-system 测试。该扩测预先聚焦模块化系统比较，SMT/Zeus 保留在原完整主比较中。\n"])
            text.append(table(read_json(OUT / "X2/bootstrap.json"), [("scope", "范围"), ("delta", "RIGOR−Audiveris"), ("delta_ci95_low", "95% 下界"), ("delta_ci95_high", "95% 上界")]))
    exported = OUT / "B1_ocr/export_conditioned_comparison.json"
    if exported.exists():
        text.extend(["\n## 双方导出成功时的模块化比较\n",
                     "这项事后诊断使用双方均产生可解析输出的相同输入，直接检验主比较的差异是否仅由导出失败造成。可解析但空的输出仍保留；主表继续采用完整冻结样本。\n",
                     table(read_json(exported)["results"], [("scope", "样本来源"), ("inputs", "共同导出输入"), ("rigor_f1", "RIGOR F1"), ("audiveris_f1", "Audiveris F1"), ("delta", "差值"), ("delta_ci95_low", "95% 下界"), ("delta_ci95_high", "95% 上界")])])
    oemer_path = OUT / "B1_oemer/state.json"
    if oemer_path.exists():
        oemer_state = read_json(oemer_path)
        oemer_protocol = read_json(OUT / "B1_oemer/protocol.json") if (OUT / "B1_oemer/protocol.json").exists() else {}
        oemer_rows = read_json(OUT / "B1_oemer/per_run.json") if (OUT / "B1_oemer/per_run.json").exists() else []
        status_counts = {}
        for row in oemer_rows:
            status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
        if len(oemer_rows) == 48:
            oemer_conclusion = "48/48 输入均已尝试，但没有可解析 MusicXML 输出，故不报告 oemer Event-F1；timeout、ONNX bad-allocation process error 和 runner resource error 均保留在失败分母中。"
        else:
            oemer_conclusion = "完整批次尚未结束，因此不报告 oemer Event-F1，也不把未尝试项当作算法失败。"
        text.extend(["\n## oemer 0.1.8 同输入尝试\n", f"oemer 使用与主比较相同的 Polish24/Debussy24 manifest、原始图像路径和统一事件投影/失败分母。运行协议固定为 oemer {oemer_protocol.get('version', 'unknown')}、`--without-deskew`、CPUExecutionProvider、{oemer_protocol.get('timeout_seconds', 'unknown')} 秒/输入；当前运行状态为 `{oemer_state.get('status')}`，已尝试 {len(oemer_rows)}/48，状态计数为 `{status_counts}`。每个输入的 CUDA provider warning、timeout、native stdout/stderr 和 output hash 位于 `outputs/rebuttal_20261025/B1_oemer/raw/`，聚合失败原因见 `B1_oemer/failure_summary.json`。在当前机器上，CUDA provider 缺少 `cublasLt64_13.dll`；CPU fallback 进一步出现 ONNX `bad allocation` 进程错误和并行运行时的 WinError 1450 resource error。{oemer_conclusion}\n"])
    text.extend(["""

## 样本、来源与复现资料

- Polish24 经逐像素及 transcription 核验，正是公开完整 test split；train/val/test 为 83/10/24。Debussy 原 24-system 选择为确定排序后等间隔取样，候选池 491 systems、37 documents。OLiMPiC200 对应 synthetic test list 前 200 项；本地输入与 staged `zzsi/olimpic` 副本 200/200 文件相同，LMX 与官方 synthetic archive 200/200 相同；图像与 archive PNG 存在编码／重采样差别，不称为 archive 逐像素原图。
- DeepScores detector train+validation 1714 张图像与 248 个目标输入，无文件／像素完全相同项，无 256-bit dHash Hamming≤12 候选；可用 score-ID 无目标交集。审计覆盖 detector 数据及可用来源 ID，基础模型未知训练集不在可核查范围。
- Clef ROI 辅助头历史使用了 Polish test_0000–0004 的 54 个 pseudo-labelled crops。新增 48-input 控制在关系消费／重建前移除其全部符号输出，逐输入事件计数保持相同；该控制隔离端点依赖，不倒推历史训练完全 source-only。
- OLiMPiC crop classifier 为 source-trained，但现有日志记录了按目标评测选择 fusion/export 参数。参数表逐项记录这一来源，以及历史选择依据未能确认的规则。回复准确使用“source-trained detector”和新增固定配置迁移的证据；不能统一声称历史上所有组件与参数均 source-only。
- Bootstrap 使用固定 seed 20261025、10,000 次配对重采样并从计数重算 micro-F1；Polish 按页面、Debussy 按文档、OLiMPiC 按 13 个 score groups。单个确定性输入提供观测结果，不编造单项预测的 CI。

## Debussy 图表版本统一

当前本地属性图脚本绑定的旧路径包含 255 个匹配事件，对应 8.517；用户确认的送审配置经逐输入重建得到 269 个匹配事件，对应 8.985。`G0/submission_result_map.csv` 保存两条数值来源和 SHA256。以下属性数值从同一批 8.985 配置输出重新计算，供替换图表使用；不把差异未经核查地称为笔误。源论文正文与旧结果未被覆盖。
""", table(attrs, [("method", "方法"), ("projection", "投影"), ("f1", "F1")]), "\n## 任务状态\n", table(status, [("job", "ID"), ("status", "状态"), ("evidence", "输出位置")]), "\n全部路径相对于仓库根目录。每项原始输出、运行协议和逐输入结果位于 `outputs/rebuttal_20261025/`；本文件由 `tools/build_rebuttal_evidence.py` 从结果生成。相关工作定位见同目录 `prior_work_positioning_20261025.md`。\n"])
    (DOC / "evidence_report_20261025.md").write_text("\n".join(text), encoding="utf-8")


def main():
    (OUT / "Z0").mkdir(parents=True, exist_ok=True)
    attrs = attributes_and_map()
    build_report(attrs)
    if (OUT / "B6/summary.json").exists() and (OUT / "X2/summary.json").exists():
        times = {(r["dataset"], r["configuration"]): r for r in read_json(OUT / "B6/summary.json")["results"]}
        extra = {(r["scope"], r["method"]): r for r in read_json(OUT / "X2/summary.json")}
        paired = {r["scope"]: r for r in read_json(OUT / "X2/bootstrap.json")}
        exported = {r["scope"]: r for r in read_json(OUT / "B1_ocr/export_conditioned_comparison.json")["results"]}
        ledger = DOC / "reviewer_evidence_ledger_20261025.md"
        marker = "<!-- measured runtime and extension -->"
        prefix = ledger.read_text(encoding="utf-8").split(marker)[0].rstrip()
        content = f"""

{marker}

## 完成运行后的补充回复段落

**bdAh Q5：实际成本。**

> We measured 36 fresh runs on six inputs selected before timing by image area (minimum, median, maximum within each dataset), with three repetitions per configuration. On an RTX 5070 Ti, the mean over the three Polish page probes is {times['polish','no_sam2']['mean_seconds']:.2f} s without SAM2 and {times['polish','with_sam2']['mean_seconds']:.2f} s with SAM2; for the three Debussy system-crop probes, it is {times['debussy','no_sam2']['mean_seconds']:.2f} s and {times['debussy','with_sam2']['mean_seconds']:.2f} s. SAM2 itself takes {times['polish','with_sam2']['sam2_mean_seconds']:.2f} s per Polish probe and {times['debussy','with_sam2']['sam2_mean_seconds']:.2f} s per Debussy probe on average. Models are resident, warmups are excluded, GPU stages are synchronized, and intermediate/output writes are included. The matched Debussy accuracy control gives 8.914 without SAM2 and 8.985 with it. These measurements make refinement an explicit cost–accuracy choice; system crops are not reported as full pages.

**bdAh／NCN7：新增文档覆盖。**

> We froze one deterministically selected system from each of the 13 Debussy source documents absent from the original subset, then ran RIGOR-OMR and Audiveris with unchanged configurations. On these additional 13 inputs, their Event-F1 scores are {extra['extension13','rigor']['f1']:.3f} and {extra['extension13','audiveris']['f1']:.3f}, a paired difference of {paired['extension13']['delta']:+.3f} points (95% document-bootstrap CI [{paired['extension13']['delta_ci95_low']:.3f}, {paired['extension13']['delta_ci95_high']:.3f}]); on the combined 37 inputs they are {extra['combined37','rigor']['f1']:.3f} and {extra['combined37','audiveris']['f1']:.3f}. The combined paired difference is {paired['combined37']['delta']:+.3f} points (95% CI [{paired['combined37']['delta_ci95_low']:.3f}, {paired['combined37']['delta_ci95_high']:.3f}]). A separate diagnostic on the {exported['combined37']['inputs']} combined inputs with parseable outputs from both systems gives {exported['combined37']['rigor_f1']:.3f} versus {exported['combined37']['audiveris_f1']:.3f}, a difference of {exported['combined37']['delta']:+.3f} [{exported['combined37']['delta_ci95_low']:.3f}, {exported['combined37']['delta_ci95_high']:.3f}]. The full-manifest results remain primary. This covers all 37 public source documents through 37 of the 491 systems. Original, additional, and combined results are reported separately, with all failures retained.
"""
        cost_profile = OUT / "X1/relation_cost_profile.json"
        if cost_profile.exists():
            cost = read_json(cost_profile)
            content += f"""
**bdAh／9PRF：规则与 learned 的成本边界。**

> On the shared MUSCIMA++ test pages, the deterministic relation builder has zero trainable parameters, requires no edge-supervised fitting, and takes {cost['rule']['mean_seconds']:.3f} s/page on average (P95 {cost['rule']['p95_seconds']:.3f} s; peak RSS {cost['rule']['peak_process_rss_gib']:.3f} GiB). The retrained MuNGLinker BaseConvnet has {cost['model']['trainable_parameters']:,} trainable parameters, requires four shared edge-label families and 10 epochs, and takes {cost['learned']['mean_seconds']:.3f} s/page on the RTX 5070 Ti (P95 {cost['learned']['p95_seconds']:.3f} s; peak CUDA reserved {cost['learned']['peak_cuda_reserved_gib']:.3f} GiB). The X1 wall time was {cost['training']['recorded_elapsed_seconds']:.1f} s for training, checkpointing and test scoring together; a stage-specific training timer was not recorded. Because the two profiles use CPU rules and CUDA learned inference, we report these as measured resource profiles rather than a cross-device speed claim.
"""
        oemer_state_path = OUT / "B1_oemer/state.json"
        if oemer_state_path.exists():
            state = read_json(oemer_state_path)
            oemer_rows = read_json(OUT / "B1_oemer/per_run.json") if (OUT / "B1_oemer/per_run.json").exists() else []
            oemer_statuses = {}
            for row in oemer_rows:
                oemer_statuses[row["status"]] = oemer_statuses.get(row["status"], 0) + 1
            oemer_result = "All 48 inputs were attempted, but no parseable MusicXML was produced; we therefore report the complete failure breakdown and no oemer Event-F1." if len(oemer_rows) == 48 else "The complete batch has not finished, so not-attempted inputs remain outside the failure denominator."
            content += f"""
**bdAh：oemer baseline status.**

> We launched oemer 0.1.8 on the same Polish24/Debussy24 manifest with the same event projection and failure denominator. The run records the version, onnxruntime version, model hashes, native logs, timeout and per-input status in `B1_oemer/`; it attempted {state.get('completed', 0)}/{state.get('total', 48)} inputs with status counts {oemer_statuses}. CUDA provider initialization reports the missing `cublasLt64_13.dll`; the forced CPU fallback additionally produced ONNX `bad allocation` process errors and four Windows resource errors under the sharded run. {oemer_result}
"""
        ledger.write_text(prefix + content + "\n", encoding="utf-8")
    print(DOC / "evidence_report_20261025.md")


if __name__ == "__main__":
    main()
