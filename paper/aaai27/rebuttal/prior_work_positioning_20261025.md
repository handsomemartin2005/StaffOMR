# 技术定位与已核验的相关工作

本轮 rebuttal 的核心表述：**RIGOR-OMR 以 staff-normalized 几何和显式类型关系，把视觉符号转为可追溯的音乐事件；统一事件投影使不同输出编码的系统可以在相同输入上比较。** 贡献由跨集合实验、固定视觉输入的关系消融和逐项可重算的评测共同支撑。

在 Debussy24 上，直接比较得到 Event-F1 8.985 对 Audiveris 4.827；配对文档 bootstrap 差值 +4.158，95% CI [2.196, 5.935]。共同成功导出的19个输入仍得到 10.064 对 5.900，说明观察到的优势并非仅由导出失败造成。关系启用使同一视觉输入的 Event-F1 从 4.196 达到 8.985。这组证据将贡献落实为显式关系支持的可审计事件恢复，并以同输入的模块化比较验证其实际价值。

| 相关工作 | 已核验的研究对象 | 与本研究的直接关系 | 回复中应突出什么 |
| --- | --- | --- | --- |
| [Learning Notation Graph Construction for Full-Pipeline Optical Music Recognition (2019)](https://doi.org/10.5281/zenodo.3527743) | 从符号 primitive 学习 notation graph；摘要同时报告 GT 符号与检测器输出结果 | 关系组装的直接学习式对照 | X1 使用公开 BaseConvnet，在相同 MUSCIMA++ 符号及四类候选关系上重训；报告自己的结果，不把论文的全图指标与四类关系指标直接相减 |
| [Toward a More Complete OMR Solution (2024)](https://arxiv.org/abs/2409.00316) | YOLOv8 检测及面向检测输出的监督式 notation assembly，MUSCIMA++ v2.0 | 说明已有工作研究检测误差传播及组装 | 用固定视觉输入 B3 回答关系模块对事件恢复的作用；X1 回答共享关系任务的学习式比较 |
| [A holistic approach for image-to-graph: application to optical music recognition (2022)](https://doi.org/10.1007/s10032-022-00417-4) | 图像直接预测顶点类别序列与成对边；手写乐谱片段 | 图结构恢复也存在端到端路线 | 说明 RIGOR 的 staff、符号、mask、关系与事件是可独立检查和替换的接口；避免泛称其他模型不可解释 |
| [Musigraph (2022)](https://doi.org/10.1007/978-3-031-21648-0_12) | Object detection 与 graph neural network 的 OMR 管线；标题、作者、出版信息已核验 | 不能把 detector + graph 的组合说成首次提出 | 区分学习式边预测与 RIGOR 的 staff-normalized 显式约束。当前资料不足以断言其全部训练条件或评价覆盖 |
| [Unsupervised Domain Adaptation for Document Analysis of Music Score Images (2021)](https://doi.org/10.5281/zenodo.5624454) | adversarial domain adaptation 与 Selectional Auto-Encoders；目标是图像信息层分离 | 跨域 document analysis 与事件恢复的任务层次不同 | 准确说明任务、输出和适配机制；不拿图像层指标与 Event-F1 比较 |
| [From Image to Music Language: A Two-Stage Structure Decoding Approach for Complex Polyphonic OMR (2026)](https://arxiv.org/abs/2604.20522) | 第二阶段结构解码，BeadSolver 的 topology recognition 与 probability-guided search；关注声部和小节时序 | 直接相关的符号／事件到乐谱结构路线 | 用新增结构指标明确事件恢复与声部／时序恢复的不同评价层次；无需把完整复调解码设为本轮主张 |
| [Transcoda (2026)](https://arxiv.org/abs/2605.10835) | 合成数据、规范化 **kern、grammar-based decoding 的端到端 zero-shot OMR | zero-shot OMR 的直接相关路线 | 与显式中间表示和跨编码事件评价对照；不要声称首个 zero-shot OMR，也不要把其 OMR-NED 与 Event-F1 作数值对比 |
| [Adaptive image zoom-in with bounding box transformation for UAV object detection (2026)](https://doi.org/10.1016/j.isprsjprs.2026.01.036) | UAV 检测的自适应 zoom-in；标题、作者、出版信息已核验 | 审稿人提出的密集小目标裁剪参照 | 当前使用固定切片；可讨论检测前端的另一设计选择，不声称已运行自适应 zoom 实验 |

建议用于 rebuttal 的英文定位：

> RIGOR-OMR provides an inspectable interface from staff-normalized visual evidence to canonical musical events. Typed attachments make note formation and rhythmic assembly explicit, while the shared event projection enables comparisons across MusicXML, Humdrum, and LMX outputs. The added experiments substantiate this design at two levels: controlled relation interventions with fixed visual inputs, and a same-input comparison against an established modular OMR system. On the 24 Debussy inputs, RIGOR-OMR achieves 8.985 Event-F1 versus 4.827 for Audiveris (paired difference +4.158; 95% document-bootstrap CI [2.196, 5.935]).

按问题分别补上学习式关系结果、Polish 结果和结构指标，完整表格一并提供。上述核心段落不用承担所有实验和所有训练历史的叙述。

核验记录：`outputs/rebuttal_20261025/B7/openalex_prior_art_00.json` 至 `05.json`；两篇 2026 arXiv 的官方摘要页记录为 `2604.20522.json`、`2605.10835.json`。机制比较采用已读摘要及本地公开代码；没有全文依据的训练细节不作确定性比较。
