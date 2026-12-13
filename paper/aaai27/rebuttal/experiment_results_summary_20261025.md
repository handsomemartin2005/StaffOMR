# 三位审稿人实验证据总结

**用途：** 本文档汇总截至 2026-10-25 已完成、可用于 rebuttal 的实验、协议和结果。它用于撰写逐位审稿回复，不替代论文主表或原始运行日志。

## 1. 总体结论

新增证据支持的核心主线是：RIGOR-OMR 将 staff-normalized visual evidence 转换为显式、可检查的关系和音乐事件；在相同 Debussy 输入、相同事件投影和相同失败分母下，它超过 Audiveris 5.10.2；关系消融进一步显示，事件恢复的提升来自关系绑定，而不仅是检测到更多符号。

最直接的结果是：

| 证据 | 结果 |
|---|---:|
| Debussy24：RIGOR-OMR vs. Audiveris Event-F1 | **8.985 vs. 4.827** |
| Debussy24 配对差值 | **+4.158**，95% CI **[2.196, 5.935]** |
| 双方均成功导出的 19 个输入 | **10.064 vs. 5.900**，差值 **+4.164**，CI **[1.763, 6.240]** |
| 固定视觉输入：full relation vs. no relation | **8.985 vs. 4.196** |
| 三个实际关系阈值在 ±20% 扰动下的最大绝对变化 | **0.234 个百分点** |

这条证据链直接回答了 bdAh 对模块化基线、关系机制和阈值稳健性的主要疑问。学习式关系对照、OLiMPiC 指标诊断、SAM2 成本测量、来源审计和 Debussy 扩展覆盖则分别回应三位审稿人的具体问题。

## 2. 结果分类规则

### 2.1 原始 zero-shot 主结果

下列结果使用送审配置、固定 manifest 和原始评测协议，承担论文和 rebuttal 的主要性能主张：

- Polish24、Debussy24、OLiMPiC200 的原始主比较；
- Debussy 的送审 Event-F1 **8.985**；
- 与 SMT、Zeus、Audiveris 的同输入比较；
- 关系消融、阈值扫描、SAM2 因子控制和运行时间实验中以 submitted configuration 为 baseline 的结果。

用户已确认送审 Debussy 数字为 8.985。源码中旧路径产生的 8.517 只作为历史来源保留，不替代送审结果。

### 2.2 为回应审稿人补做的证据实验

这些实验使用冻结输入和明确协议，用来验证比较公平性、机制归因、指标解释、运行成本、样本覆盖和数据来源。它们可以直接进入 rebuttal 的新增实验段落。

### 2.3 fixed-target post-hoc calibration

最后的关系和后处理微调是在固定目标测试集上扫描参数后选出的，属于事后 calibration/diagnostic，不属于原始 zero-shot 结果。它们可用于说明当前系统仍有可观的工程优化空间，也可作为“实验选择是否能稳定改善”的补充证据；不能替换原始主表，也不能写成未调参的跨域优势。

## 3. 三位审稿人的问题—实验—结果总表

| 审稿人问题 | 已完成实验 | 主要结果 | 可回答的结论 |
|---|---|---|---|
| bdAh：Audiveris/oemer 等模块化基线 | Audiveris 5.10.2，同输入、同事件投影、完整失败分母；另做 13 文档扩展和共同导出子集诊断 | Debussy24：8.985 vs. 4.827；合并37输入：8.383 vs. 4.322 | 在 Debussy 上的模块化优势不是由 RIGOR 单独“成功导出”造成；不能把优势扩大到 Polish |
| bdAh：规则关系解析 vs. 学习式组装 | MUSCIMA++ 固定 GT 符号、候选边和图像，与 MuNGLinker BaseConvnet 比较 | all：规则 87.841，学习式 98.472 F1 | 规则组装的价值应表述为可审计、无需 edge-supervised fitting；不能声称精度超过学习式解析器 |
| bdAh：OLiMPiC Event-F1 与 SER/TEDn 不一致 | 同一批 200 个输出，官方 SER 与原始 ZSS TEDn，逐样例 token/结构诊断 | RIGOR：8.786/74.421/61.342；Zeus：48.242/56.486/47.751 | Event-F1 要求完整 pitch-duration 配对；编辑距离和树距离可计入部分正确结构 |
| bdAh：人工阈值敏感性 | 三个实际几何阈值分别做 ×0.8、×0.9、×1.1、×1.2 | 13 配置，最大绝对变化 0.234 点 | 在已测局部范围内关系阈值稳定；不扩大到所有 prompt 和冲突规则 |
| bdAh：SAM2 成本 | 同后端开关、6 个固定输入、每配置每输入 3 次真实端到端计时 | Polish 31.595→54.380 s；Debussy crop 28.002→95.081 s；SAM2 分别 17.555 s、45.971 s | SAM2 是有明确成本的可选几何细化阶段 |
| 9PRF：关系模块是否真正贡献 | 固定视觉输入的 full/no-relation/local-nearest 和关系类型消融 | full 8.985；no-relation 4.196；beam–stem 移除 6.947 | 关系绑定直接影响事件恢复；local-nearest 是诊断，不是已发表解析器 |
| 9PRF：SAM2、后处理和关系的归因 | no-SAM2、box-only、same residual、single-pass 因子控制 | no-SAM2 8.914；full 8.985；box-only+same residual 8.985 | 不能把历史 8.745→8.985 全部归因于 SAM2；关系和后处理承担主要系统证据 |
| 9PRF：source-only 和数据重叠 | DeepScores overlap 审计、辅助 clef-ROI 依赖控制、参数来源表 | 无 exact/pixel/dHash 候选；48-input 端点控制保持事件计数；历史目标信息来源逐项披露 | 可以证明已审计部分的来源情况；不能声称历史全管线绝对 source-only |
| NCN7：样本与选择 | Polish 完整 test split、Debussy 候选池/确定抽样、13 文档扩测、OLiMPiC manifest 核对 | Debussy 合并覆盖 37/37 文档、37/491 systems | 样本范围和选择规则可复现；不能称覆盖全部 491 systems |
| NCN7：比较控制和失败处理 | 固定 manifest、共同投影、失败计入分母、统一 grace-note 检查 | Polish 统一投影 RIGOR/SMT/Zeus/Audiveris = 16.933/3.719/1.316/52.199 | 比较口径已统一；模型原始训练集仍按各自发布设置披露 |
| NCN7：结构和指标审计 | Polish/Debussy 小节-onset 序列指标；OLiMPiC 三指标同批复算 | 新结构指标不冒充官方 SER/TEDn；SERnotuplets 仍是同一 200 样本 | 结构、内容和样本范围已分开报告 |
| NCN7：不确定性和阶段错误 | 10,000 次配对 document/group bootstrap；逐输入输出和属性诊断 | Debussy RIGOR-Audiveris CI [2.196,5.935]；关系 full-no relation CI [2.429,7.397] | 主要差值有可追溯不确定性；局部关系 GT 任务不冒充目标域阶段 GT |

## 4. bdAh：模块化基线、指标和成本

### 4.1 Audiveris 同输入比较

Audiveris 版本为 5.10.2，补齐默认英文 OCR 模型后重跑。Polish24 和 Debussy24 使用相同输入 manifest、共同事件投影和统一统计口径；失败、空输出和 conversion error 均保留在预先定义的分母中。

| 数据集 | RIGOR-OMR | Audiveris |
|---|---:|---:|
| Polish24 Event-F1 | 16.933 | **52.199** |
| Debussy24 Event-F1 | **8.985** | 4.827 |

Debussy24 的配对差值为 +4.158，95% document-bootstrap CI 为 [2.196, 5.935]。在双方都产生可解析输出的 19 个相同输入上，RIGOR 为 10.064，Audiveris 为 5.900，差值仍为 +4.164，CI 为 [1.763, 6.240]。因此 Debussy 的优势不能仅解释为 Audiveris 输出失败；完整 manifest 结果仍是主比较。

### 4.1.1 为什么 Polish 上差距很大

Polish 的结果是一个明确的数据域和输入几何效应：Polish 输入是约 1484×2100 的完整页面，包含多行密集的 engraved grand-staff 系统；Debussy 输入是约 6207×916 的横向 system crop。RIGOR 在 Polish 使用固定 page tiling，而 Audiveris 使用其面向整页的 page/grid analysis。前者需要在局部 tile 检测之后恢复跨 tile 的系统顺序和全页 onset 结构，后者直接在页面级模型中完成系统和时间网格组织。因此，两个数据集并不是同一种输入难度，Debussy 上的优势不能外推到 Polish 全页。

统一 zero-time-grace 投影下的逐项计数显示，差距主要来自匹配质量，而不是输出长度或失败分母：

| 方法 | 正确匹配 | 预测事件 | 参考事件 | Precision | Recall | Event-F1 |
|---|---:|---:|---:|---:|---:|---:|
| RIGOR-OMR | 1,575 | 8,482 | 10,121 | 18.569 | 15.562 | 16.933 |
| Audiveris | 4,812 | 8,316 | 10,121 | 57.864 | 47.545 | 52.199 |

两者预测事件数接近，但 Audiveris 的正确匹配数约为 RIGOR 的三倍；因此差距不能归因于 RIGOR 只输出了更短的序列。Polish 的小节/onset 结构错误率也为 95.868，而 Audiveris 为 59.635，说明全页系统组织和时序恢复是主要失配位置。24 页中 RIGOR 只在 test_0008、test_0016 和 test_0023 上高于 Audiveris，其余页面 Audiveris 更高。

统一 grace-note 规则只把 RIGOR 从历史 17.083 调整到 16.933，把 Audiveris 从 52.243 调整到 52.199，不能解释 35.266 个百分点的差距。固定 Polish24 上的事后 prune/graph 扫描也只将官方 Event-F1 从 16.9619 提升到 17.2301（+0.2682），说明当前差距的主要来源不是末端关系阈值，而是更早的页面检测、系统组织和符号/事件对齐误差。要把这一区分进一步量化，下一步应在相同 Polish 页面上按人工或标注 system crop 重跑 RIGOR，并单独统计 tile 边界重复、漏检、跨系统排序和符号检测召回。

为检查文档覆盖，新增了原 24 个输入之外的 13 个 Debussy 来源文档，每个文档预先固定选择一个中位 system：

| 样本范围 | RIGOR-OMR | Audiveris | 差值 | 95% CI |
|---|---:|---:|---:|---:|
| 新增13 | 7.457 | 3.411 | +4.046 | [0.901, 7.231] |
| 原始24 | 8.985 | 4.827 | +4.158 | [2.196, 5.935] |
| 合并37 | 8.383 | 4.322 | +4.061 | [2.330, 5.746] |

合并结果覆盖全部 37 个公开 source documents，但只覆盖候选池中的 37/491 systems。Polish 上 Audiveris 更好，因此 rebuttal 只把模块化优势具体归因于 Debussy 场景，不写成跨数据集普遍优于 Audiveris。

### 4.2 OLiMPiC 指标差异

三个指标均来自同一批 200 个输出，使用官方 SER 和原始 ZSS TEDn 实现：

| 方法 | Event-F1 | SER↓ | SERnotuplets↓ | TEDn↓ |
|---|---:|---:|---:|---:|
| RIGOR-OMR | 8.786 | 74.421 | 73.574 | 61.342 |
| Zeus | 48.242 | 56.486 | 50.625 | 47.751 |
| SMT | 4.742 | 99.966 | 99.965 | 99.934 |

RIGOR 的 pitch-only、duration-only、joint Event-F1 分别为 24.032、42.286、8.786。joint Event-F1 要求 pitch 和 duration 同时形成正确事件；SER 和 TEDn 则可以分别为 token、结构和属性的部分正确内容计价。

两个可检查案例说明这种差异的具体来源：

| 输入 | RIGOR F1 | Zeus F1 | RIGOR SER | Zeus SER | RIGOR TEDn | Zeus TEDn |
|---|---:|---:|---:|---:|---:|---:|
| `5654342_p1-s3` | 2.564 | 13.333 | 72.464 | 120.773 | 58.621 | 114.324 |
| `5654342_p2-s3` | 0.000 | 60.140 | 75.701 | 81.776 | 56.731 | 65.625 |

在第二个案例中，参考含 6 个 A4 八分音符，RIGOR 输出 2 个 A4 四分音符；音高相同并不形成相同的 pitch-duration event，但序列中保留的部分小节和记谱信息仍可降低编辑距离。案例来自指标排序不一致的 37 个输入，用于诊断，不作为总体代表。

### 4.3 关系阈值敏感性

在固定视觉输入的 Debussy24 上，三个实际几何阈值分别做 ±10%、±20% 扰动，共 13 个配置：

| 配置 | Event-F1 |
|---|---:|
| 默认 full | 8.985 |
| note-stem distance ×0.8/0.9/1.1/1.2 | 8.772/8.809/8.996/9.041 |
| note-stem x ×0.8/0.9/1.1/1.2 | 8.985/8.985/8.985/8.983 |
| beam endpoint ×0.8/0.9/1.1/1.2 | 9.218/9.185/8.884/8.918 |

测试范围内最大绝对变化为 0.234 个百分点。扫描是稳健性分析，原始默认配置保持为 zero-shot 主结果；没有用扫描最优值改写主表。该结论只覆盖已测的三个几何阈值和局部扰动范围。

### 4.4 SAM2 成本与效果

相同两次关系组装和后处理后端下，SAM2 因子控制为：

| 配置 | Event-F1 |
|---|---:|
| full | 8.985 |
| no-SAM2 | 8.914 |
| box-only, no residual | 8.985 |
| box-only, same residual | 8.985 |
| no-SAM2, single pass | 8.745 |
| box-only, single pass | 8.684 |

因此固定后端的 SAM2 对照是 8.914→8.985；历史 8.745→8.985 同时混合了 SAM2 和后处理次数变化，不能单独归因给 SAM2。box-only 与相同 residual 达到相同分数，说明系统主要性能证据应放在关系组装与后处理联合机制上，SAM2 可作为可开关的几何细化阶段。

真实端到端计时在 RTX 5070 Ti 上完成：6 个预先选定的输入、每配置每输入 3 次，共 36 次运行；模型常驻、预热排除、GPU 同步，包含图像读取、检测、SAM2、关系组装和输出写入。

| 集合 | 配置 | 平均总耗时 | 其中 SAM2 |
|---|---|---:|---:|
| Polish page | no-SAM2 | 31.595 s | 0 |
| Polish page | with-SAM2 | 54.380 s | 17.555 s |
| Debussy system crop | no-SAM2 | 28.002 s | 0 |
| Debussy system crop | with-SAM2 | 95.081 s | 45.971 s |

Debussy 的时间单位是 system crop，不能写成完整页面耗时。

## 5. 9PRF：技术贡献、组件隔离和来源

### 5.1 关系模块隔离

视觉检测和 mask 输入固定，在同一 Debussy24 上比较：

| 变体 | Event-F1 |
|---|---:|
| full | 8.985 |
| no-relation | 4.196 |
| local-nearest | 9.953 |
| remove notehead–stem | 4.196 |
| remove beam–stem | 6.947 |
| remove ledger–notehead | 8.985 |
| remove slur/tie endpoints | 8.985 |

full 相对 no-relation 提升 4.788 点，95% CI 为 [2.429, 7.397]。移除 beam–stem 后仍有 3,613 个输出事件，但正确匹配从 269 降到 208，Event-F1 下降 2.037 点，CI 为 [0.849, 3.250]。这说明关系绑定改变了事件恢复质量，而不是单纯改变输出数量。local-nearest 是几何诊断，不等同于已发表解析器，也不能据此声称 full 规则解析器普遍最优。

### 5.2 与学习式关系组装的受控比较

在 MUSCIMA++ 上固定 GT 符号框、二值图像、候选关系边和四类共享关系，使用 writer-disjoint 86/27/27 页划分。规则解析器额外使用同一标注中的 staff geometry；学习式对照为公开 MuNGLinker BaseConvnet，重训 10 epochs，仅用 validation 选择 epoch 7，阈值 0.5，test 未参与选择。

| 关系范围 | 规则解析器 F1 | MuNGLinker F1 |
|---|---:|---:|
| all | 87.841 | **98.472** |
| note–stem | 88.616 | 99.700 |
| note–beam | 91.621 | 98.760 |
| note–ledger | 92.780 | 99.176 |
| note–slur/tie | 72.477 | 94.407 |

该实验说明：规则解析器不是以关系识别精度超过学习式模型为卖点；它的可发表价值在于确定性、可审计、无需 edge-supervised fitting，并把关系边直接暴露为后续事件恢复的检查接口。该表是固定符号输入的局部关系任务，不是完整目标域 OMR pipeline benchmark。

### 5.3 source-only、重叠和端点依赖

- DeepScores detector train+validation 的 1,714 张图像与 248 个目标输入之间，没有完全相同文件/像素，也没有 dHash Hamming ≤12 候选；可用 score-ID 无目标交集。
- 历史 clef ROI 辅助头使用过 Polish test_0000–0004 的 54 个 pseudo-labelled crops；新增 48-input 控制在关系消费和重建前移除全部辅助符号输出，逐输入事件计数保持不变。
- OLiMPiC crop classifier 为 source-trained，但现有日志记录过按目标分数选择 fusion/export 参数；参数来源已逐项记录。
- 新增 Debussy 文档使用冻结配置推理，不能由此倒推历史全管线完全 source-only。

因此 rebuttal 可以准确说明已审计的 detector 来源、重叠结果和端点依赖，同时承认历史配置中确实存在需要披露的目标信息来源；不能把局部控制写成整个历史系统绝对没有目标信息。

### 5.4 技术贡献的准确定位

RIGOR-OMR 不声称首次提出 graph assembly、DEIM 或 SAM2。应把贡献定位为：从 staff-normalized visual evidence 到 canonical musical events 的可检查接口；显式 typed relations 支撑事件恢复；同一事件投影支持 MusicXML、Humdrum 和 LMX 的跨编码评测。关系消融和同输入 Audiveris 比较共同说明该接口在 Debussy 扫描输入上具有实际系统价值。

## 6. NCN7：评测审计与样本范围

### 6.1 数据集和样本

- Polish24 是公开完整 test split，train/validation/test = 83/10/24。
- Debussy 原始 24 是 24 个 system crops、24 个不同 document_id，来自 491 systems/37 documents 候选池；采用确定性排序后等间隔选择，不是随机抽样。
- Debussy 扩展新增 13 个未覆盖 document_id，每个文档固定一个中位 system；合并 37 个输入覆盖全部 37 个 source documents，但不是完整 491-system 测试。
- OLiMPiC 使用 200 个 synthetic samples、13 个 score groups；本地输入和 staged 副本为 200/200，LMX 与官方 archive 为 200/200。图像存在编码/重采样差异，因此不称 archive 逐像素相同。

### 6.2 同输入、同投影和失败规则

所有方法使用固定 manifest；输入图像、预处理、输出转换和失败分母均有记录。Event-F1 在每个输入内做 multiset matching，再聚合 TP、预测数和参考数；失败、空输出和 conversion error 按预先定义规则计分。

统一零时长 grace-note 投影下，Polish 的 RIGOR/SMT/Zeus/Audiveris 为 16.933/3.719/1.316/52.199；Debussy 和 OLiMPiC 数值不变。历史投影和统一投影分开保存，不混合或择高。

### 6.3 结构指标和不确定性

新增的小节/onset 序列指标评价小节顺序、onset 和 pitch-duration event，不评价 voice/staff identity，也不称为官方 SER/TEDn；插入错误可以使错误率超过 100%。

主要比较使用 10,000 次配对 bootstrap，从固定输入的计数重新计算 micro-F1；Debussy 按文档、OLiMPiC 按 score group。MUSCIMA++ 关系对照另用 writer-level bootstrap。确定性单输入结果不虚构置信区间。

### 6.4 Debussy 属性图冲突

从送审 8.985 配置的同一批输出重新计算属性结果：

| 方法 | joint | pitch | duration |
|---|---:|---:|---:|
| RIGOR | 8.985 | 26.119 | 34.937 |
| SMT | 2.068 | 4.553 | 16.530 |
| Zeus | 7.781 | 20.318 | 29.550 |
| Audiveris | 4.827 | 16.579 | 15.810 |

旧图中对应 8.517 的匹配事件数为 255；送审配置重建得到 269 个匹配事件。两条结果来源和 hash 均保留在 `G0/submission_result_map.csv`，不未经核查地称为笔误。

## 7. fixed-target 微调结果

### 7.1 Debussy24

在冻结视觉和 mask cache 上，对固定 Debussy24 扫描 prune/graph 参数，按 pooled Event-F1 选择配置。最佳配置为：

```json
{
  "prune": {
    "column_cap": 5,
    "column_xtol": 11,
    "no_stem_min_conf": 0.20,
    "open_no_stem_min_conf": 0.58,
    "isolated_unknown_min_conf": 0.55,
    "neighbor_xtol": 16
  },
  "graph": {
    "note_stem_distance_scale": 1.35,
    "note_stem_x_scale": 0.95,
    "beam_endpoint_scale": 0.30,
    "beam_expand_x_scale": 0.41,
    "max_notes_per_stem": 3
  }
}
```

| 配置 | Event-F1 | 匹配事件 | 预测事件 |
|---|---:|---:|---:|
| submitted baseline | 8.9846 | 269 | 3,613 |
| tuned post-hoc | **10.1369** | 322 | 3,978 |

绝对提升为 1.1523 点，相对提升 12.83%，paired bootstrap 95% CI 为 [0.4154, 2.0570]。24/24 输入均有完整 semantics、relations 和 MusicXML，duplicate sample ID 为 0。该结果只能标为 fixed-target post-hoc calibration，不能替换 zero-shot 8.985 主结果。

### 7.2 Polish24

在固定 Polish24 上完成 143 个 official Event-F1 候选扫描和 63 个 joint graph candidates；选择指标为 pooled official MusicXML Event-F1。最终配置为 cap4/xtol22/beam0.55，其官方复评为：

| 配置 | Precision | Recall | Event-F1 | 匹配/预测/参考 |
|---|---:|---:|---:|---:|
| submitted production baseline | 18.3447 | 15.7729 | 16.9619 | 1556/8482/9865 |
| tuned post-hoc | 18.2727 | 16.3001 | **17.2301** | 1608/8800/9865 |

绝对提升 0.2682 点，相对提升 1.58%；macro-F1 为 16.8193→16.7850。24/24 semantics 和 MusicXML 完整且 XML 可解析。独立的 train83 复核中，SER proxy 为 92.7454→92.7770，CER proxy 为 67.9899→67.2170，LER proxy 不变为 99.7296；该复核不使用 test24 labels 选择配置。

## 8. 可直接写入 rebuttal 的主线

建议先用三句话建立证据链：

> On the same 24 Debussy inputs and under the same event projection, RIGOR-OMR achieves 8.985 Event-F1 versus 4.827 for Audiveris, with a paired difference of +4.158 (95% document-bootstrap CI [2.196, 5.935]). The difference remains +4.164 [1.763, 6.240] on the 19 inputs where both systems produce parseable exports. With visual inputs fixed, relation assembly raises Event-F1 from 4.196 to 8.985, while the three tested relation thresholds change the score by at most 0.234 points over the ±20% range.

随后按审稿人分别加入：

1. bdAh：学习式 MuNGLinker 对照、OLiMPiC 同批指标案例、SAM2 成本和 13 文档扩展；
2. 9PRF：关系类型消融、SAM2/后处理因子控制、来源和 overlap 审计、准确的相关工作定位；
3. NCN7：样本 manifest、失败分母、结构指标定义、属性图重算和 bootstrap 协议。

微调结果只能作为单独的 calibration 段落出现：在固定目标集上的参数扫描将 Debussy24 从 8.9846 提升到 10.1369、Polish24 从 16.9619 提升到 17.2301；这展示了系统的可优化性，但不应写成原始 zero-shot 主结果。

## 9. 证据文件索引

### 9.1 Rebuttal 证据

- `outputs/rebuttal_20261025/B1_ocr/`：Audiveris OCR 依赖、日志和逐输入输出
- `outputs/rebuttal_20261025/B2/`：统一基线、OLiMPiC 官方指标、主汇总
- `outputs/rebuttal_20261025/B3/`：关系消融
- `outputs/rebuttal_20261025/B4/`：阈值扫描
- `outputs/rebuttal_20261025/B5/`：SAM2/后处理因子控制
- `outputs/rebuttal_20261025/B6/`：真实运行时间和显存
- `outputs/rebuttal_20261025/B8/`：bootstrap、指标案例和属性诊断
- `outputs/rebuttal_20261025/X1/`：MUSCIMA++ 学习式关系对照
- `outputs/rebuttal_20261025/X2/`：Debussy 13 文档扩展和共同导出诊断
- `outputs/rebuttal_20261025/A1/`：overlap、来源和参数 provenance 审计
- `outputs/rebuttal_20261025/A2/`：结构指标协议
- `outputs/rebuttal_20261025/G0/`：送审 8.985 结果映射和 hash

### 9.2 微调证据

- `outputs/tuning_20261025/tuning_summary.json`
- `outputs/tuning_20261025/consistency_report.json`
- `outputs/tuning_20261025/best_config.json`
- `outputs/tuning_20261025/final_debussy24_final/`
- `outputs/tuning_20261025/polish_official_scan/official_event_confirmation/summary.json`
- `outputs/tuning_20261025/polish_official_scan/final_polish24_cap4_xtol22_nd1p35_be0p55/`

## 10. 表述边界

- 不写成 RIGOR-OMR 在所有数据集上都超过 Audiveris；Polish 上 Audiveris 为 52.199。
- 不把 MuNGLinker 局部关系任务写成完整 parser 或目标域 pipeline 的胜负。
- 不把 8.745→8.985 全部归因于 SAM2；同后端对照是 8.914→8.985。
- 不把 fixed-target tuned 数字写成原始 zero-shot 数字。
- 不把“未发现 overlap”扩大为对基础模型训练数据的绝对无泄漏证明。
- 不把 SERnotuplets 写成另一个样本集合，也不把新增结构指标称为官方 SER/TEDn。
- 不把 37 个 Debussy 输入写成完整 491-system 测试。


## 本轮补充：成本与 oemer 状态（2026-10-25）

### 关系模块成本

在 MUSCIMA++ writer-disjoint test pages 上，规则关系构建的平均耗时为 0.079 s/page，P95 为 0.128 s/page，峰值进程 RSS 为 0.858 GiB；MuNGLinker BaseConvnet（28,865 个可训练参数，RTX 5070 Ti）平均为 17.354 s/page，P95 为 30.104 s/page，峰值 CUDA reserved 为 3.379 GiB。两者使用各自声明的设备，故该 profile 不被写成跨设备的速度优越性。MuNGLinker 需要四类 edge labels 和 10 epochs 训练；规则模块无可训练参数、无 edge-supervised fitting。已有 X1 wall time 为 2863.8 s，但包含训练、checkpoint 保存和 test scoring，未记录 stage-specific training timer，不能拆分为纯训练时间。

### SAM2 instrumentation

B6 的 36 次 fresh runs 已补充 per-prompt、per-symbol、P95 和 peak CUDA memory。Polish box prompt 平均 17.555 s，P95 19.202 s，均值 0.01565 s/symbol；Debussy box prompt 平均 12.206 s，P95 24.806 s；Debussy staff prompt 平均 33.765 s，P95 53.379 s，均值 0.04721 s/symbol。逐次记录见 `outputs/rebuttal_20261025/B6/sam2_prompt_per_run.csv` 和 `sam2_prompt_summary.json`。

### local-nearest 解释

local-nearest 与 full 使用相同冻结符号候选、关系类型集合、后处理、事件字段和失败分母；它只保留每个 notehead 的最近 stem，并按最近 beam 分配 stem。它在 24 个输入上保持相同 predicted/gold event counts，但减少了 notehead–stem/beam–stem 边，因此 9.953 反映的是不同 precision–recall trade-off 的诊断简化，不能解释为 full 规则配置普遍最优。逐输入证据见 `outputs/rebuttal_20261025/B3/local_nearest_audit.json`。

### oemer P0

oemer 0.1.8 已使用固定 G0 manifest 完成 48/48 个同输入尝试，统一 `--without-deskew`、CPUExecutionProvider、180 s/input timeout 和完整失败分母；版本、onnxruntime 版本、模型 hash、native stdout/stderr 和失败原因均记录在 `outputs/rebuttal_20261025/B1_oemer/`。状态为 timeout 15、ONNX `bad allocation` process error 29、并行运行时 WinError 1450 runner error 4；没有可解析 MusicXML 输出，因此不报告 oemer Event-F1。CUDA provider 缺少 `cublasLt64_13.dll`，所有失败类型均保留，未把技术失败改写成算法分数。
