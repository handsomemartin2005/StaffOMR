# 三位审稿人的联合实验证据包

生成时间：2026-10-25T07:15:46.096925+00:00。用户确认的送审 Debussy Event-F1：**8.985**。

## Rebuttal 主线

**RIGOR-OMR 的主要实验价值是：在 Debussy 扫描输入上，显式关系组装支持可追溯的事件恢复，并在相同输入、相同事件投影下超过成熟的模块化系统 Audiveris。** 在固定的 Debussy24 上，8.985 对 4.827；配对差值 +4.158，95% 文档 bootstrap CI [2.196, 5.935]。固定视觉输入的关系实验给出 4.196→8.985，阈值局部扰动的最大绝对变化为 0.234 个百分点。回复先建立这条证据链，再分别交代结构恢复、SAM2 成本和组件来源。

下面按模块化比较、关系机制、稳健性及运行成本组织证据；每个数值均可追溯到逐输入输出与冻结配置。

新增13个来源文档的固定配置扩测得到 7.457 对 3.411；合并37个输入为 8.383 对 4.322，配对差值 +4.061，95% CI [2.330, 5.746]。37个输入分别来自全部37个公开来源文档；完整表保留原始、扩展与合并范围。

## 相同输入的完整比较

下表采用所有格式一致的零时间 grace-note 事件投影，并并列保留历史投影用于送审版本映射；数值均为百分数。Debussy 8.985 不变。失败输入进入总分母。Polish 是完整公开 test split 的 24 张页面图像；Debussy 是 24 个不同来源文档的 system crops；OLiMPiC200 全部为 synthetic，来自 13 个 score groups。

| 集合 | 方法 | N | Event-P | Event-R | Event-F1（统一grace） | 历史投影F1 | 小节／onset 序列错误率↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| polish | rigor | 24 | 18.569 | 15.562 | 16.933 | 17.083 | 95.868 |
| polish | smt | 24 | 2.724 | 5.859 | 3.719 | 3.731 | 100.000 |
| polish | zeus | 24 | 3.922 | 0.790 | 1.316 | 1.332 | 96.046 |
| polish | audiveris | 24 | 57.864 | 47.545 | 52.199 | 52.243 | 59.635 |
| debussy | rigor | 24 | 7.445 | 11.326 | 8.985 | 8.985 | 186.272 |
| debussy | smt | 24 | 1.277 | 5.432 | 2.068 | 2.068 | 99.326 |
| debussy | zeus | 24 | 7.463 | 8.126 | 7.781 | 7.781 | 123.638 |
| debussy | audiveris | 24 | 14.256 | 2.905 | 4.827 | 4.827 | 94.469 |
| olimpic | rigor | 200 | 10.005 | 7.832 | 8.786 | 8.786 | 92.068 |
| olimpic | smt | 200 | 2.566 | 31.184 | 4.742 | 4.742 | 100.000 |
| olimpic | zeus | 200 | 45.136 | 51.808 | 48.242 | 48.242 | 81.739 |


Polish 的 Audiveris 比较与 Debussy 比较同时提供；跨模块化系统的优势主张具体对应 Debussy。结构指标保留小节顺序、onset 和 pitch-duration event，不评价声部或 staff identity，也不命名为官方 SER/TEDn；插入错误可使其超过 100%。结构不可解析的输出按空结构、完整参考分母计分，内容评分单独计算。

事件投影附加核查统一了 grace-note 的时间定义：Polish 的 RIGOR/SMT/Zeus/Audiveris 分别为 16.933/3.719/1.316/52.199，排序保持一致；Debussy 与 OLiMPiC 不变。原投影与统一零时值投影分别命名，不混合或择高使用。对应 `A2/canonical_grace_*` 及 `B8/bootstrap_summary.csv`。

Audiveris 5.10.2 在补齐默认英文 OCR 模型后，对全部 48 个原始输入和 13 个新增输入独立重跑；主表采用该完整依赖环境。所有输出 MXL segments 均计入，所有失败保留在分母。先前缺少 OCR 语言数据的运行完整保存在 `B1/` 与 `X2/audiveris/`；两套环境的逐输入影响见 `B1_ocr/dependency_comparison_*`，语言模型 SHA256 与日志均可核查。

SMT 的原始 beKern 直接用于事件投影；OLiMPiC 修正后的内容 F1 为 4.742，199 个非空输出和 1 个空输出。其结构转换失败与内容有效性分别记录；191/200 次解码触及 4352-token 长度上限是独立记录的生成诊断。

## OLiMPiC：三个指标对应同一批输出

| 方法 | N | SER↓ | SER 去连音 token↓ | TEDn↓ |
| --- | --- | --- | --- | --- |
| rigor | 200 | 74.421 | 73.574 | 61.342 |
| zeus | 200 | 56.486 | 50.625 | 47.751 |
| smt | 200 | 99.966 | 99.965 | 99.934 |


SERnotuplets 是对同一 200 个样本删除 tuplet tokens 后评价，不能称为另一个“无连音样本集”。TEDn 全量采用官方原始 ZSS；试验性的替代优化器未用于此表。RIGOR 的 pitch-only/duration-only/joint Event-F1 分别为 24.032/42.286/8.786。Event-F1 要求音高与时值的完整配对相等；序列／树编辑则对部分结构和属性分别计价。

两个可检查案例按“TEDn 更低但 Event-F1 更低”的明确条件选择，来自 37 个排序不一致的输入，不声称代表总体：

| 输入 | RIGOR F1 | Zeus F1 | RIGOR SER | Zeus SER | RIGOR TEDn | Zeus TEDn |
| --- | --- | --- | --- | --- | --- | --- |
| olimpic/olimpic_test_00155_5654342_p1-s3 | 2.564 | 13.333 | 72.464 | 120.773 | 58.621 | 114.324 |
| olimpic/olimpic_test_00157_5654342_p2-s3 | 0.000 | 60.140 | 75.701 | 81.776 | 56.731 | 65.625 |


在 `00157_5654342_p2-s3`，参考含 6 个 A4 八分音符，而 RIGOR 输出含 2 个 A4 四分音符；相同音高并不产生相同事件配对。该输出的 joint F1 为 0，但序列仍保留了可由编辑距离部分计入的小节与记谱信息。`00155` 的参考/RIGOR/Zeus 分别含 207/129/356 个 LMX tokens，Zeus 的额外记谱与节奏 tokens 带来更多编辑成本，同时仍可匹配更多完整事件。原始 LMX、所有指标与 token-family 诊断见 `B8/olimpic_metric_cases.json` 和 `olimpic_case_token_families.csv`；过滤后的类别编辑数不相加冒充总体 SER。

## 关系机制与稳健性

| 关系变体 | N | Event-F1 | 小节／onset 错误率↓ |
| --- | --- | --- | --- |
| full | 24 | 8.985 | 186.272 |
| no_relation | 24 | 4.196 | 92.897 |
| local_nearest | 24 | 9.953 | 181.892 |
| remove_notehead_stem_attachment | 24 | 4.196 | 92.897 |
| remove_beam_stem_group | 24 | 6.947 | 177.709 |
| remove_ledger_line_notehead_attachment | 24 | 8.985 | 186.272 |
| remove_slur_tie_notehead_endpoints | 24 | 8.985 | 186.272 |


视觉检测与 mask 输入固定。完整关系模块相对 no-relation 的差值为 +4.788，95% CI [2.429, 7.397]；beam–stem 关系的对应差值为 +2.037，CI [0.849, 3.250]。后者保持 3,613 个输出事件，移除关系使正确匹配由 269 变为 208，提供了事件数量不变时的关系绑定证据。local-nearest 是本轮明确命名的几何诊断，其 9.953 结果保留在完整表中；它与 full 使用完全相同的冻结符号候选、关系类型集合、后处理、事件字段和失败分母，但只保留每个 notehead 的最近 stem 并按最近 beam 分配 stem。它减少了 notehead–stem/beam–stem 边（例如 test_0000 为 280/23→244/15），而 24 个输入的预测事件数和参考事件数保持相同；因此该结果应解释为不同 precision–recall trade-off 的诊断简化，不等同于已发表 conventional parser，也不能据此声称 full 规则解析器普遍最优。逐输入核查见 `B3/local_nearest_audit.json`。

三个阈值单独乘以 0.8、0.9、1.1、1.2，共 13 配置 × 24 输入；使用原始默认值作为主结果，没有从扫描中选择新的目标最优值。实际阈值变化、pixel floor 和关系边变化均保存。

| 阈值配置 | Event-F1 |
| --- | --- |
| full | 8.985 |
| note_stem_distance_scale_0.8 | 8.772 |
| note_stem_distance_scale_0.9 | 8.809 |
| note_stem_distance_scale_1.1 | 8.996 |
| note_stem_distance_scale_1.2 | 9.041 |
| note_stem_x_scale_0.8 | 8.985 |
| note_stem_x_scale_0.9 | 8.985 |
| note_stem_x_scale_1.1 | 8.985 |
| note_stem_x_scale_1.2 | 8.983 |
| beam_endpoint_scale_0.8 | 9.218 |
| beam_endpoint_scale_0.9 | 9.185 |
| beam_endpoint_scale_1.1 | 8.884 |
| beam_endpoint_scale_1.2 | 8.918 |


## SAM2 与后处理分离

| 配置 | N | Event-F1 |
| --- | --- | --- |
| full | 24 | 8.985 |
| no_sam2 | 24 | 8.914 |
| box_only_no_residual | 24 | 8.985 |
| box_only_same_residual | 24 | 8.985 |
| no_sam2_single_pass | 24 | 8.745 |
| box_only_single_pass | 24 | 8.684 |


同一两次组装后端：no-SAM2 为 8.914，完整配置为 8.985；box-only 加同一 residual 函数也为 8.985。新的因子控制将 SAM2 的端点效果与组装次数分别量化：历史 8.745→8.985 同时包含后处理变化，固定后端的 SAM2 对照则为 8.914→8.985。这使系统可以明确提供几何细化的开关选择，并用下述真实耗时说明其成本。


## 实际推理成本

| 集合 | 配置 | 独立输入 | 运行数 | 单位 | 平均秒数 | SAM2 秒数 | 峰值 CUDA GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| polish | no_sam2 | 3 | 9 | page_image | 31.595 | 0 | 0.369 |
| polish | with_sam2 | 3 | 9 | page_image | 54.380 | 17.555 | 0.601 |
| debussy | no_sam2 | 3 | 9 | system_crop | 28.002 | 0 | 0.369 |
| debussy | with_sam2 | 3 | 9 | system_crop | 95.081 | 45.971 | 0.601 |

模型常驻，预热排除，三次重复先按输入求均值，再对三个固定输入平均；包括真实图像读取、检测、细化、关系组装及输出写入。完整页与 system crop 分开报告，精度使用原 24-input 控制实验；测速探针精度另存 `per_input_summary.csv`，与冻结输出的逐项核对见 `probe_agreement.json`。两种配置均保留同一套已加载模型，显存数值不代表单独部署 no-SAM2 的最小占用。


SAM2 的 prompt 级 instrumentation（每次真实运行，P95 为 nearest-rank 运行级 P95；per-symbol 用同次输入的 detector symbol count 归一化）：

| 集合 | prompt | 运行数 | 平均秒数 | P95 秒数 | 平均秒／符号 | P95 秒／符号 | 峰值 CUDA GiB | 峰值 reserved GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| polish | box | 9 | 17.555 | 19.202 | 0.016 | 0.017 | 0.601 | 0.830 |
| debussy | box | 9 | 12.206 | 24.806 | 0.015 | 0.026 | 0.601 | 0.830 |
| debussy | staff | 9 | 33.765 | 53.379 | 0.047 | 0.056 | 0.601 | 0.830 |



## 学习式关系对照

| 关系 | 方法 | P | R | F1 |
| --- | --- | --- | --- | --- |
| all | rule | 88.694 | 87.005 | 87.841 |
| all | learned | 98.878 | 98.069 | 98.472 |
| note_stem | rule | 80.995 | 97.818 | 88.616 |
| note_stem | learned | 99.622 | 99.777 | 99.700 |
| note_beam | rule | 95.070 | 88.413 | 91.621 |
| note_beam | learned | 99.077 | 98.444 | 98.760 |
| note_ledger | rule | 97.984 | 88.101 | 92.780 |
| note_ledger | learned | 98.826 | 99.527 | 99.176 |
| note_slur_tie | rule | 97.563 | 57.653 | 72.477 |
| note_slur_tie | learned | 96.648 | 92.267 | 94.407 |

公开 MuNGLinker BaseConvnet 架构在共享四类关系上重训。writer-disjoint 86/27/27 页；同一 GT 符号框、类别、二值图像与候选边；规则另使用同一标注的 staff geometry。固定 10 epochs，以 validation loss 选择 epoch 7，阈值 0.5，test 不参与选择。全图论文指标不与本表直接比较；最终事件后端未替换为学习模型。writer-level CI 见 `X1/writer_bootstrap.csv`。


成本对照在同一 MUSCIMA++ writer-disjoint test pages上单独测量；rule 与 learned 的 profile 使用各自声明的执行设备，因此不把它写成跨设备的速度优越性。参数量、edge-label requirement 和 training requirement 如下：

| 组件 | 设备 | 可训练参数 | 平均秒／页 | P95 秒／页 | 峰值内存 GiB | 训练需求 | 关系标注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule relation builder | CPU | 0 | 0.079 | 0.128 | 0.858 | none | none |
| MuNGLinker BaseConvnet | cuda | 28865 | 17.354 | 30.104 | 3.379 | 10 epochs; recorded X1 wall 2863.8s (training+checkpoint+test; stage timer unavailable) | four shared edge families |



## 扩展文档覆盖

| 样本范围 | 方法 | N | Event-F1 | 小节／onset 错误率↓ |
| --- | --- | --- | --- | --- |
| extension13 | rigor | 13 | 7.457 | 206.289 |
| extension13 | audiveris | 13 | 3.411 | 97.141 |
| original24 | rigor | 24 | 8.985 | 186.272 |
| original24 | audiveris | 24 | 4.827 | 94.469 |
| combined37 | rigor | 37 | 8.383 | 193.694 |
| combined37 | audiveris | 37 | 4.322 | 95.460 |

新增输入来自原 24-subset 未覆盖的全部 13 个 document_id，每个文档按 folio/system_number/filename 排序取中位系统，推理前固定。共同图像处理与 RIGOR/Audiveris 设置保持固定。合并覆盖 37/37 来源文档、37/491 systems；不称为完整 491-system 测试。该扩测预先聚焦模块化系统比较，SMT/Zeus 保留在原完整主比较中。

| 范围 | RIGOR−Audiveris | 95% 下界 | 95% 上界 |
| --- | --- | --- | --- |
| extension13 | 4.046 | 0.901 | 7.231 |
| original24 | 4.158 | 2.196 | 5.935 |
| combined37 | 4.061 | 2.330 | 5.746 |

## 双方导出成功时的模块化比较

这项事后诊断使用双方均产生可解析输出的相同输入，直接检验主比较的差异是否仅由导出失败造成。可解析但空的输出仍保留；主表继续采用完整冻结样本。

| 样本来源 | 共同导出输入 | RIGOR F1 | Audiveris F1 | 差值 | 95% 下界 | 95% 上界 |
| --- | --- | --- | --- | --- | --- | --- |
| original24 | 19 | 10.064 | 5.900 | 4.164 | 1.763 | 6.240 |
| extension13 | 7 | 9.108 | 6.116 | 2.992 | -1.302 | 7.814 |
| combined37 | 26 | 9.765 | 5.959 | 3.806 | 1.540 | 5.957 |

## oemer 0.1.8 同输入尝试

oemer 使用与主比较相同的 Polish24/Debussy24 manifest、原始图像路径和统一事件投影/失败分母。运行协议固定为 oemer 0.1.8、`--without-deskew`、CPUExecutionProvider、180 秒/输入；当前运行状态为 `completed`，已尝试 48/48，状态计数为 `{'timeout': 15, 'runner_error': 4, 'process_error': 29}`。每个输入的 CUDA provider warning、timeout、native stdout/stderr 和 output hash 位于 `outputs/rebuttal_20261025/B1_oemer/raw/`，聚合失败原因见 `B1_oemer/failure_summary.json`。在当前机器上，CUDA provider 缺少 `cublasLt64_13.dll`；CPU fallback 进一步出现 ONNX `bad allocation` 进程错误和并行运行时的 WinError 1450 resource error。48/48 输入均已尝试，但没有可解析 MusicXML 输出，故不报告 oemer Event-F1；timeout、ONNX bad-allocation process error 和 runner resource error 均保留在失败分母中。



## 样本、来源与复现资料

- Polish24 经逐像素及 transcription 核验，正是公开完整 test split；train/val/test 为 83/10/24。Debussy 原 24-system 选择为确定排序后等间隔取样，候选池 491 systems、37 documents。OLiMPiC200 对应 synthetic test list 前 200 项；本地输入与 staged `zzsi/olimpic` 副本 200/200 文件相同，LMX 与官方 synthetic archive 200/200 相同；图像与 archive PNG 存在编码／重采样差别，不称为 archive 逐像素原图。
- DeepScores detector train+validation 1714 张图像与 248 个目标输入，无文件／像素完全相同项，无 256-bit dHash Hamming≤12 候选；可用 score-ID 无目标交集。审计覆盖 detector 数据及可用来源 ID，基础模型未知训练集不在可核查范围。
- Clef ROI 辅助头历史使用了 Polish test_0000–0004 的 54 个 pseudo-labelled crops。新增 48-input 控制在关系消费／重建前移除其全部符号输出，逐输入事件计数保持相同；该控制隔离端点依赖，不倒推历史训练完全 source-only。
- OLiMPiC crop classifier 为 source-trained，但现有日志记录了按目标评测选择 fusion/export 参数。参数表逐项记录这一来源，以及历史选择依据未能确认的规则。回复准确使用“source-trained detector”和新增固定配置迁移的证据；不能统一声称历史上所有组件与参数均 source-only。
- Bootstrap 使用固定 seed 20261025、10,000 次配对重采样并从计数重算 micro-F1；Polish 按页面、Debussy 按文档、OLiMPiC 按 13 个 score groups。单个确定性输入提供观测结果，不编造单项预测的 CI。

## Debussy 图表版本统一

当前本地属性图脚本绑定的旧路径包含 255 个匹配事件，对应 8.517；用户确认的送审配置经逐输入重建得到 269 个匹配事件，对应 8.985。`G0/submission_result_map.csv` 保存两条数值来源和 SHA256。以下属性数值从同一批 8.985 配置输出重新计算，供替换图表使用；不把差异未经核查地称为笔误。源论文正文与旧结果未被覆盖。

| 方法 | 投影 | F1 |
| --- | --- | --- |
| rigor | joint | 8.985 |
| rigor | pitch | 26.119 |
| rigor | duration | 34.937 |
| smt | joint | 2.068 |
| smt | pitch | 4.553 |
| smt | duration | 16.530 |
| zeus | joint | 7.781 |
| zeus | pitch | 20.318 |
| zeus | duration | 29.550 |
| audiveris | joint | 4.827 |
| audiveris | pitch | 16.579 |
| audiveris | duration | 15.810 |

## 任务状态

| ID | 状态 | 输出位置 |
| --- | --- | --- |
| G0 | completed | outputs/rebuttal_20261025/G0/ |
| A1 | audit_completed | outputs/rebuttal_20261025/A1/ |
| A2 | completed | outputs/rebuttal_20261025/A2/ |
| B1 | completed | outputs/rebuttal_20261025/B1/ |
| B1_ocr | completed | outputs/rebuttal_20261025/B1_ocr/ |
| B1_oemer | completed | outputs/rebuttal_20261025/B1_oemer/ |
| B2 | completed | outputs/rebuttal_20261025/B2/ |
| B3 | completed | outputs/rebuttal_20261025/B3/ |
| B4 | completed | outputs/rebuttal_20261025/B4/ |
| B5 | completed | outputs/rebuttal_20261025/B5/ |
| B6 | completed | outputs/rebuttal_20261025/B6/ |
| B7 | completed | outputs/rebuttal_20261025/B7/ |
| B8 | completed | outputs/rebuttal_20261025/B8/ |
| X1 | completed | outputs/rebuttal_20261025/X1/ |
| X2 | completed | outputs/rebuttal_20261025/X2/ |
| Z0 | completed | outputs/rebuttal_20261025/Z0/ |

全部路径相对于仓库根目录。每项原始输出、运行协议和逐输入结果位于 `outputs/rebuttal_20261025/`；本文件由 `tools/build_rebuttal_evidence.py` 从结果生成。相关工作定位见同目录 `prior_work_positioning_20261025.md`。
