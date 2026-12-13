# ACL 投稿前实验判断（数据截至 2026-12-12）

## 一句话结论

**目前最稳的故事不是“全面 SOTA”，而是“零目标标注跨域识别 + 中等源数据预算下的音乐语法归纳偏置 + 可验证的目标域少样本适配”。**

实验闭环已跑通：主队列 365/365，446 个分数据集结果组、4,460 条页面级记录；额外 141/141 项手稿/坐标/扩展测试。固定测试集哈希、样本数、训练配置、逐图预测和重计分结果都有记录。[主报告](experiment_report.md) · [运行清单](runs/protocol.json) · [逐次结果](metrics.csv) · [逐页结果](pages.csv) · [全部对照](paired.csv)。

## 论文里能讲的结果

### 1. 240 条源谱系是当前最能支撑“数据效率”的点

这里的 240 指训练谱系/节选，源域不含目标库；不是 240 个符号，也不是 240 页全谱。四个印刷目标库各固定 10 个测试单位，目标标注与阈值选择均未使用。

| 四个印刷目标等权宏平均 | Grammar | 同架构去语法 | 基础网络 |
|---|---:|---:|---:|
| 120 源谱系 | 46.83 ± 1.15 | 43.08 ± 0.80 | 43.90 ± 0.86 |
| **240 源谱系** | **54.94 ± 1.44** | 48.13 ± 1.10 | 49.09 ± 0.79 |
| 480 源谱系 | 53.31 ± 3.07 | 45.71 ± 0.96 | 53.02 ± 1.09 |

同 480 相比，240 的源训练输入减少一半；平均坐标监督从约 31,736 降到 16,067。三个匹配种子的 240−480 宏分差为 **+0.60、+0.76、+3.54**；把四个目标库逐一排除后，三个种子的宏平均差都仍然为正。这支持一个有范围的结论：**当前四个印刷域、固定训练预算和当前架构下，240 个源谱系已达到或略超过 480 个。** 它不是普适的数据量定律；120→240 明显提升，不能说越少越好。

Grammar 与 `local` 使用同一训练清单、参数量、初始化、更新数和采样批次，只替换调号/谱号条件化的局部变音解码。240 条时 Grammar 宏平均高 **6.81 点**；每一个种子都胜过 dense 基础网络，宏差 **+6.28、+7.79、+3.49**。但在 480 条时 Grammar 与 dense 宏平均几乎相同（53.31 对 53.02），OLiMPiC 与 Koželuh 上 dense 反而更高。因此机制收益有条件，不应写成所有数据量/域上都有效。

### 2. “Zero-shot”准确地说是零目标域标注，不是模型从未训练

训练期间留出完整目标域，不从该域取训练/验证页、不在该域调阈值；来源数据仍有 120/240/480 个谱系，视觉编码器是通用 DINOv2-small 预训练并冻结，新训练的是任务头/事件网络。建议用 **zero-target-label cross-domain transfer**，避免无条件写 zero-shot。

240 源谱系、Grammar 的单库 Event-F1：OLiMPiC 53.50，GrandStaff-LMX 41.90，DoReMi 62.63，Koželuh 61.73。GrandStaff 单位是发布的单谱系节选；不能称 10 页整谱。

### 3. SOTA：目前不能声称全域、全指标的 SOTA

零目标标注的匹配源数据 Zeus 输出层适配，在 OLiMPiC 和 Koželuh 明显高于 Grammar：480 档 Zeus 为 **57.54 / 71.48**，Grammar 为 **47.60 / 61.56**。Grammar 在 GrandStaff 和 DoReMi 更高（**39.99 / 64.07** 对 Zeus **32.17 / 15.10**）。Zeus 拥有公开 OMR 预训练权重、训练目标层级不同，且其符号词汇对部分数据转换不完整；因此这既不是公平的“同训练”优劣定论，也不支持对所有域宣称 SOTA。

最严格、最支持本文机制的说法是：**在留一目标库的低资源协议中，Grammar 比同架构局部属性控制在四个印刷域均有优势；在 240 源谱系时，它还高于基础 EventNet 的四域等权宏平均。** 与公开系统的综合排名按数据集、监督协议和指标分别报告。

### 4. 少样本目标适配：OLiMPiC 上有正向复现，GrandStaff 暴露了失败边界

从同一 480 源谱系零目标标签模型起步，在 OLiMPiC 用 20 页标注后 Grammar 为 **59.77 ± 1.63**，50 页为 **62.54 ± 1.86**；只用源域继续训练的对照是 **46.71 ± 6.25**。更独立的 50 个其他作品测试上，Grammar 从零样本 **41.96 ± 2.30** 到 50 页 **51.47 ± 1.87**；相对“仅续训”对照的配对增益 **+9.66**，按 50 个作品簇重采样区间 **[+7.17,+12.33]**。这组结果是最好的 few-shot 证据。

相反，在 GrandStaff 上直接微调会把 Event-F1 从约 **40** 打到 **1–3**。训练标签坐标与真实图像存在横向错位迹象。冻结候选定位器、只用支持图与 XML 做顺序对齐后，50 个支持节选下回到 **41.47 ± 1.73**，相对原零样本约 **+1.48**；但测试只有两个底层奏鸣曲簇，区间不报，且没有确证优于零样本。应如实作为对齐敏感性/负结果，不能只呈现修复版。

### 5. 手写少样本是另一种协议

用 MUSCIMA++ 支持页适配，50 页时其自身 10 页测试为 **30.85 ± 0.32**，Debussy 目标仍为零标签、跨库测试为 **16.97 ± 2.50**。适配收益与源标签、作者/底谱隔离和同源训练不同于印刷实验，应单独报，不能并入印刷四域宏平均。

## 不可越过的结论边界

1. 主要指标是无序的（pitch, duration）事件多重集 F1，不检查音符先后、声部/小节结构；它是事件识别，不等同完整可编辑乐谱转写。
2. OLiMPiC 的 Grammar 480 Event-F1 为 47.60，但本地 LMX SER 为 **74.39%**，Zeus-source 的 SER 为 **55.16%**。所以即便事件 F1 较高，也不能称完整符号序列更准。GrandStaff 微调退化更直接说明了谱系对齐和坐标标注的重要性。
3. 所谓零目标标签测试面板已用于历史研发/版本选择，不能称全新盲测。额外 OLiMPiC-50 提供 50 个其他作品的独立分组复测，但也不是从未查看过的公开数据集。
4. `240 条更划算` 是当前方法、四个印刷域、当前输入筛选/转换和固定 1,200 更新预算中的实证观察；目前对手没有完整、同预训练、同标注、同预算的全套学习曲线。不能改写成“我们用更少数据击败所有系统”。
5. ACL 论文需把 Event-F1 与顺序/结构化输出缺口放在中心设计，而不是用视觉事件指标暗示完成了 score-to-symbol 序列闭环。现阶段适合主张低资源多模态结构化事件预测及其数据预算分析；如目标是完整 OMR，需要后续补足标准序列结构指标/输出机制。

## 推荐摘要级主张

> We study zero-target-label cross-domain score-event recognition under controlled source-data budgets. Across four print domains, an explicit notation-conditioned decoder improves over a matched local-attribute control, with the clearest macro-level result at 240 source systems. On OLiMPiC, target annotations improve transfer on both the fixed panel and an additional 50-work evaluation, whereas naive adaptation can fail under coordinate misalignment.

把 `score-event recognition` 保留在表述中；目前证据不支持完整 score transcription 或 universal SOTA。

## 复算与协议文件

- [主实验报告](experiment_report.md)、[数据预算宏表](budget_macro_summary.csv)、[按种子预算审计](budget_efficiency_by_seed.csv)
- [逐次指标和预测哈希](metrics.csv)、[逐页数值](pages.csv)、[配对差异](paired.csv)
- [外部模型分协议汇总](external_summary.csv)、[扩展 50-作品复测](supplement.csv)
- [GrandStaff 坐标对齐审计](coordinate_audit.json)、[支持集对齐复测](gs_diagnostic/)、[运行协议](runs/protocol.json)、[全部样本哈希清单](manifest.json)
