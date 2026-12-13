# 审稿问题与证据对应

本台账用于组织三位审稿人的统一回复。bdAh、NCN7 对应原始审稿文字；9PRF 当前依据用户提供的分析，不把分析中的实验建议逐字归为审稿人原话。所有路径相对于仓库根目录。

| 审稿人／问题 | 回复要点 | 实验证据 | 表述边界 |
| --- | --- | --- | --- |
| bdAh Q1：模块化基线 | 同输入、同投影的 Audiveris 比较已覆盖 Polish24、Debussy24；Debussy 全样本 +4.158，双方成功导出的19输入仍 +4.164 | `B1_ocr/` 原始 MXL、默认 OCR 依赖与执行状态；`B2/summary.csv`；`B8/bootstrap_summary.csv`；扩测 `X2/` | Polish 数值同表报告；优势具体对应 Debussy；共同导出子集为诊断，完整样本是主比较 |
| bdAh Q2：学习式关系组装 | 公开 MuNGLinker BaseConvnet 与规则解析器在同一关系标注、候选边上比较 | `X1/protocol.json`、`summary.csv`、`writer_bootstrap.csv` | 四类共享关系任务，GT 符号输入；不是完整原论文 benchmark，也不是更换整个目标域事件管线 |
| bdAh Q3：OLiMPiC 指标差异 | 三指标从同一 200 个输出复算；用联合属性配对与编辑计价的实测案例解释 | `B2/olimpic_official_*`；`B8/olimpic_marginal_content.csv`、`olimpic_metric_cases.json` | 官方 ZSS；区分绝对识别质量和相对排序；样例是按明确条件选出的诊断样例 |
| bdAh Q4：阈值敏感性 | 三阈值逐一 ±10%、±20%，13 配置完整报告；最大绝对变化 0.234 点 | `B4/summary.csv`、`per_item_results.json`；`Z0/figures/` | 原始默认值不变；仅适用于已测三阈值及局部范围 |
| bdAh Q5：SAM2 推理成本 | 相同后端开关 SAM2，6 个固定输入 ×2 配置 ×3 次真实运行；阶段时间、总时间与显存 | `B6/protocol.json`、`per_run.csv`、`summary.csv` | 模型常驻、预热排除；Polish 页面与 Debussy system crop 分开；不是缓存读取时间 |
| bdAh：Debussy 图表冲突 | 重新从 8.985 配置的同一批输出生成 joint/pitch/duration 数据 | `G0/submission_result_map.csv`；`Z0/debussy_attribute_recovery.csv` | 本地旧图 8.517 的原始来源保留；不称为未经验证的笔误 |
| 9PRF：技术贡献 | 以 staff-normalized 显式关系、可检查接口及跨编码事件评测的联合价值组织论证 | `prior_work_positioning_20261025.md`；B1、B3、B7、X1 | 不声称 graph assembly、DEIM 或 SAM2 单独首次提出；不声称已验证所有设计都带来独立增益 |
| 9PRF：关系模块隔离 | 同视觉输入下 no-relation/full/local-nearest 与各关系类型消融 | `B3/summary.csv` | local-nearest 为诊断；8.985 与 9.953 两种关系配置均可支持组装机制的作用，不能由此证明 full 最优 |
| 9PRF：SAM2／prompt 隔离 | 相同后端的 no-SAM2、box-only、staff residual；另拆单／双次后处理 | `B5/summary.csv`；B6 | 8.745→8.985 含后处理差异；8.914→8.985 才是本轮同后端开关对照；mask 质量未在目标数据上提供独立 GT 指标 |
| 9PRF：相关工作、公式和参数 | 8 项核验文献；将代码中的 staff-scaled 阈值、pixel floors、prompt 和冲突处理对应到参数表 | `B7/source_registry.json`；`verified_related_work_20261025.bib`；`A1/parameter_provenance.csv`；B4 | 尚未全文核验的细节不作确定性比较；固定 tiling 不表述为已实现自适应 zoom |
| NCN7 Q1：样本与选择 | Polish24 是完整公开 test split；Debussy 的确定抽样、491/37 候选池；OLiMPiC200 为 synthetic、13 score groups；13 新文档扩测 | `G0/evaluation_manifest.*`；`A1/*_identity.*`；`X2/evaluation_manifest.*` | 合并37个 Debussy systems 覆盖37文档，不能称全部491systems；不编造 scanned OLiMPiC 结果 |
| NCN7 Q2：比较控制 | 相同图像文件和共同事件投影；每模型训练、resize、输出及失败规则可查；B3固定前端，X1固定符号／候选边 | `A1/baseline_protocol.csv`、`model_identifiers.csv`；B1/B2/B3/X1 | Released checkpoints 的训练数据本来不同，协议披露和前端控制分别回答不同层次；不写成所有模型训练集相同 |
| NCN7 Q3：source-only 与 overlap | Detector 来源和重叠审计独立核验；辅助头端点依赖控制；历史参数来源逐项说明；新增文档按冻结配置推理 | `A1/overlap_audit.json`、`clef_roi_training_overlap.json`、`auxiliary_dependency_summary.json`、`parameter_provenance.csv`；X2 | 历史辅助头使用 Polish 目标图像，OLiMPiC 参数曾按目标分数选择；不能以新控制倒推历史全管线 source-only |
| NCN7 Q4：结构与域拆分 | Polish/Debussy 新增小节／onset 序列错误率；OLiMPiC 同200输入复算 SER、SERnotuplets、TEDn | `A2/structure_protocol.json`；`B2/summary.csv`、`olimpic_official_summary.csv` | 新结构指标不含 voice/staff identity；SERnotuplets 不是另一个样本集合 |
| NCN7 Q5：不确定性与阶段错误 | 10,000次配对计数 bootstrap；完整逐输入结果；X1关系GT评价及内容属性诊断 | `B8/`；`X1/per_page_counts.csv`、`writer_bootstrap.csv`；`Z0/debussy_attribute_recovery.csv` | MUSCIMA++关系指标来自独立标注任务；不能当作Debussy每阶段GT准确率；确定性单输入不虚构CI |

## 英文回复的共同开头

> The added experiments provide a direct test of RIGOR-OMR's contribution: inspectable event recovery through staff-normalized visual evidence and explicit relations. On the same 24 Debussy inputs and under the same event projection, RIGOR-OMR achieves 8.985 Event-F1 versus 4.827 for Audiveris, with a paired difference of +4.158 (95% document-bootstrap CI [2.196, 5.935]). On the 19 inputs where both systems produce parseable exports, the difference remains +4.164 [1.763, 6.240], showing that export failures alone do not account for the observed advantage. With visual inputs fixed, relation assembly raises Event-F1 from 4.196 to 8.985. Three independently perturbed relation thresholds change the score by at most 0.234 points over the tested ±20% range. We provide the full comparison tables, per-input outputs, and configuration records.

该开头以直接比较、关系干预和阈值稳健性建立贡献。学习式关系比较、运行成本和扩展覆盖的实测段落分别对应各位审稿人的具体问答。

关系机制的进一步证据可写为：

> Removing beam–stem relations preserves the 3,613-event output count but changes the number of correctly matched events from 269 to 208, a 2.037-point Event-F1 difference (95% paired CI [0.849, 3.250]). This fixed-visual-input intervention directly tests the role of relational binding in duration recovery.

## 可以直接采用的针对性段落

**bdAh：模块化基线。**

> We ran Audiveris 5.10.2 with its default English OCR dependency on all 48 original Polish and Debussy inputs, including every exported score segment and retaining execution failures in the denominator. On Debussy, the resulting Event-F1 is 4.827 versus 8.985 for RIGOR-OMR; the paired 95% confidence interval for the +4.158-point difference is [2.196, 5.935]. Restricting a separate diagnostic to the same 19 inputs with parseable exports from both systems gives 10.064 versus 5.900, a +4.164-point difference [1.763, 6.240]. Thus the observed advantage also holds within the common-export subset. The full-manifest comparison remains primary. On the complete Polish test split, the harmonized zero-time-grace projection gives Audiveris 52.199 and RIGOR-OMR 16.933 (52.243 and 17.083 under the historical projection). The harmonization leaves Debussy unchanged. These results identify Debussy as the setting supporting the modular-system advantage, and the complete table makes the dataset dependence explicit.

**bdAh：学习式关系对照。**

> We added a controlled relation benchmark on MUSCIMA++: identical ground-truth symbol boxes, binary images, and candidate edges for four shared relation families, with writer-disjoint 86/27/27-page train/validation/test splits. The rule parser also receives annotated staff geometry. RIGOR's deterministic assembly requires no edge-supervised fitting and achieves 87.841 micro-F1 (95% writer-bootstrap CI [86.107, 89.708]). The public MuNGLinker BaseConvnet, retrained on this schema with validation-only checkpoint selection, achieves 98.472. Per-family precision, recall and F1, all candidate predictions, and the fixed training protocol are provided. This comparison characterizes the assembly choices directly; the Debussy event-recovery evidence is evaluated separately with detected visual inputs.

**bdAh／NCN7：指标解释。**

> We recomputed all OLiMPiC metrics on the same 200 predictions using the official SER and original ZSS TEDn implementation. RIGOR-OMR obtains Event-F1/SER/TEDn of 8.786/74.421/61.342, versus 48.242/56.486/47.751 for Zeus. Event-F1 requires an exact joint pitch-duration match, whereas token and tree edits assign costs to individual notation differences. For instance, on `5654342_p1-s3`, RIGOR-OMR has lower Event-F1 than Zeus (2.564 vs. 13.333), but also lower SER (72.464 vs. 120.773) and TEDn (58.621 vs. 114.324). The reference/RIGOR/Zeus outputs contain 207/129/356 LMX tokens: extra predicted notation can increase edit cost even while recovering more complete events. We provide these outputs and the token-family diagnostics. SERnotuplets removes tuplet tokens from the same 200 examples; all 200 are synthetic systems from 13 source-score groups.

**9PRF：SAM2 的精确归因。**

> The new controls separate geometric refinement from reconstruction passes. With the two-pass reconstruction backend fixed, removing SAM2 gives 8.914 Event-F1, while the full configuration gives 8.985. The box-only and staff-residual configurations both reach 8.985 under that matched backend. We therefore center the mechanism evidence on explicit relation assembly and quantify SAM2 as a selectable refinement stage using measured end-to-end and per-stage cost. The historical 8.745-to-8.985 comparison combines refinement and reconstruction changes; the new table reports those factors separately.

**NCN7：组件来源与端点依赖。**

> We provide component-level provenance, checkpoint hashes, and the exact selection records. The detector is trained on DeepScores; our available-data audit finds no exact file/pixel matches or dHash candidates within the declared distance threshold between its 1,714 train/validation images and the 248 evaluated inputs. Historical target information did enter the auxiliary clef-ROI development and OLiMPiC configuration selection. The new 48-input dependency control removes all auxiliary clef-ROI symbols before relation consumption and reconstruction and preserves every event count. We distinguish this endpoint-dependency result from historical training provenance, and report the additional Debussy documents using the already frozen configuration.

这段回应回答了审稿人的直接事实问题；主线继续由模块化对照、关系机制和新文档迁移结果承担。不要把来源核查扩写成对整个工作的价值判断。

<!-- measured runtime and extension -->

## 完成运行后的补充回复段落

**bdAh Q5：实际成本。**

> We measured 36 fresh runs on six inputs selected before timing by image area (minimum, median, maximum within each dataset), with three repetitions per configuration. On an RTX 5070 Ti, the mean over the three Polish page probes is 31.60 s without SAM2 and 54.38 s with SAM2; for the three Debussy system-crop probes, it is 28.00 s and 95.08 s. SAM2 itself takes 17.56 s per Polish probe and 45.97 s per Debussy probe on average. Models are resident, warmups are excluded, GPU stages are synchronized, and intermediate/output writes are included. The matched Debussy accuracy control gives 8.914 without SAM2 and 8.985 with it. These measurements make refinement an explicit cost–accuracy choice; system crops are not reported as full pages.

**bdAh／NCN7：新增文档覆盖。**

> We froze one deterministically selected system from each of the 13 Debussy source documents absent from the original subset, then ran RIGOR-OMR and Audiveris with unchanged configurations. On these additional 13 inputs, their Event-F1 scores are 7.457 and 3.411, a paired difference of +4.046 points (95% document-bootstrap CI [0.901, 7.231]); on the combined 37 inputs they are 8.383 and 4.322. The combined paired difference is +4.061 points (95% CI [2.330, 5.746]). A separate diagnostic on the 26 combined inputs with parseable outputs from both systems gives 9.765 versus 5.959, a difference of +3.806 [1.540, 5.957]. The full-manifest results remain primary. This covers all 37 public source documents through 37 of the 491 systems. Original, additional, and combined results are reported separately, with all failures retained.

**bdAh／9PRF：规则与 learned 的成本边界。**

> On the shared MUSCIMA++ test pages, the deterministic relation builder has zero trainable parameters, requires no edge-supervised fitting, and takes 0.079 s/page on average (P95 0.128 s; peak RSS 0.858 GiB). The retrained MuNGLinker BaseConvnet has 28,865 trainable parameters, requires four shared edge-label families and 10 epochs, and takes 17.354 s/page on the RTX 5070 Ti (P95 30.104 s; peak CUDA reserved 3.379 GiB). The X1 wall time was 2863.8 s for training, checkpointing and test scoring together; a stage-specific training timer was not recorded. Because the two profiles use CPU rules and CUDA learned inference, we report these as measured resource profiles rather than a cross-device speed claim.

**bdAh：oemer baseline status.**

> We launched oemer 0.1.8 on the same Polish24/Debussy24 manifest with the same event projection and failure denominator. The run records the version, onnxruntime version, model hashes, native logs, timeout and per-input status in `B1_oemer/`; it attempted 48/48 inputs with status counts {'timeout': 15, 'runner_error': 4, 'process_error': 29}. CUDA provider initialization reports the missing `cublasLt64_13.dll`; the forced CPU fallback additionally produced ONNX `bad allocation` process errors and four Windows resource errors under the sharded run. All 48 inputs were attempted, but no parseable MusicXML was produced; we therefore report the complete failure breakdown and no oemer Event-F1.
