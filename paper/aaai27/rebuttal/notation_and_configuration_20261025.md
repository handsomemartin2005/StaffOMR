# 记号与 8.985 配置说明

本说明为 rebuttal 附录提供可直接使用的定义，按实际代码和已复现的送审配置整理；不依赖当前本地 8.517 版本的正文描述。

## 定义

输入图像记为 $I\in\mathbb{R}^{H\times W\times C}$。第 $k$ 个 staff 的五条线坐标为 $\ell_{k,1},\ldots,\ell_{k,5}$，按垂直坐标排列；staff spacing 为

$$s_k=\operatorname{median}_{j=1,\ldots,4}(\ell_{k,j+1}-\ell_{k,j}).$$

检测集合为 $D=\{d_i\}_{i=1}^{N_D}$，其中 $d_i=(b_i,c_i,q_i)$，$b_i=(x_0,y_0,x_1,y_1)$ 是原图坐标的边界框，$c_i$ 是类别，$q_i$ 是检测置信度。分配的 staff index 与 spacing 存为符号属性；没有可靠 staff 时保留未分配状态。

可选细化输出二值 mask $M_i$。几何表示保留框、轮廓、骨架／端点、staff 属性和来源。关系图记为 $G=(V,E)$，节点对应符号；每个关系记录 $(u,r,T,\alpha,\eta)$：$u$ 为源节点、$r$ 为关系类型、$T$ 为目标节点列表、$\alpha$ 为规则评分、$\eta$ 为可检查的几何证据。一个 beam-group 关系可关联多个 stem，不把记录格式误写为所有关系都只有单一目标。规则评分不解释为已校准概率。

例如 note–stem 关联使用 endpoint-to-box distance、水平距离、vertical cover 与 side touch。实现的距离阈值为 $\max(8,1.35s_k)$，水平尺度为 $0.95s_k$；候选接受条件包含 endpoint distance 与 vertical-cover 分支的逻辑“或”，不能简化成两者必须同时满足。候选再按几何距离排序，每根 stem 最多保留 6 个 notehead。beam endpoint 阈值为 $\max(5,0.45s_k)$，beam box 同时按 $0.35s_k/0.55s_k$ 扩展。完整条件以 `tools/extract_symbol_shapes_v2_1.py::build_relations` 为准；B4 扰动这些实际参数，并记录 pixel floor 是否使扰动有效。

事件为 $e=(p,d)$。音高 $p=(\mathrm{step},\mathrm{alter},\mathrm{octave})$ 保留拼写与升降号，休止使用专用符号 $R$；时值 $d$ 是以四分音符为单位的有理数。事件集合使用 **multiset**，保留重复事件。补充评测统一所有格式的 grace 时间为零；历史投影单列用于送审数值映射。

对每个输入 $x$，参考和预测 multiset 分别为 $G_x,P_x$，匹配数

$$M_x=\sum_e\min\{\operatorname{count}_{G_x}(e),\operatorname{count}_{P_x}(e)\}.$$

主表 micro-F1 为

$$\mathrm{EventF1}=100\,\frac{2\sum_x M_x}{\sum_x|P_x|+\sum_x|G_x|}.$$

匹配在输入内部进行，再聚合计数；不同页面不互相抵消错误。失败预测的 $P_x$ 为空，参考 $G_x$ 仍在分母。Mean per-input F1 另记 macro-F1，不与上述 micro-F1 混称。

## 运行配置与论文描述的一致性

| 部分 | 本轮 8.985 配置及证据 |
| --- | --- |
| Debussy 图像 | 原始 system crop，灰度 autocontrast 1%，固定 gamma=3；同一处理用于所有比较系统。新增 13 输入使用同一 LUT，已与原图像预处理逐像素核验 |
| 检测器 | DEIM-D-FINE checkpoint0399；threshold 0.05、NMS 0.5、auto inference／resize、640 模型输入、1280 tiles、25% overlap、max detections 1000 |
| 视觉融合 | detector 优先；保留 rule barline/text_region；冻结 clef ROI 处理保持原配置；其端点依赖另由 A1 控制实验测量 |
| SAM2 | SAM2.1 Hiera-Tiny 冻结；box masks 构建基础几何，method-aligned staff-aware masks 提供 positive-contact safe residual |
| 重建 | balanced pruning → safe residual（权重 0.15）→ 再次 balanced pruning → semantics → MusicXML；这与只作一次重建的 8.745 no-SAM2 变体不同 |
| 同后端 no-SAM2 | 同一检测／融合／两次重建，使用 bbox fallback；Event-F1 8.914 |
| 导出 | 使用 semantics 声明的 divisions；每个 part 的首个实际 measure 写入属性，不要求 measure number=1 |

本地 `sections/methodology.tex` 已包含 DEIM、D-FINE、SAM2 引用和 $d_i=(b_i,c_i,q_i)$ 的定义，但其 box-only 默认描述对应另一版结果。回复与图表应以上表及 `G0/submission_result_map.csv` 为一致版本，不能直接把不同版本的段落拼在一起。

Debussy 的原始数据引用已从公开 dataset card 核验：Hugo Scheithauer, *Debussy OMR System-Level Dataset*, 2026，491 systems／101 pages／37 source documents，来自 BnF Gallica 的 Debussy 手写乐谱。其引用已加入 `verified_related_work_20261025.bib`。
