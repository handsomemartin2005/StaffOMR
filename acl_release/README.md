# ACL branch release snapshot

**Divisi 最新实验**　[结果与代码入口](results/divisi/README.md) · [主表](results/divisi/main.csv) · [标注预算](results/divisi/budget.csv) · [34 张实验表](results/divisi/tables.md)

这个目录保存当前 ACL 方向的可发布快照，包含最新实验汇总、审计文件、可编辑方法图和导出图。

## 已包含

- `results/` 中的 ACL 实验报告、汇总表、配对比较、协议和审计记录。
- `figures/omr/` 中的最新总图、workflow 图和各模块拆分图，保留 `.drawio` 可编辑源文件。
- 仓库根目录中的最新训练、推理、评测和审计代码，以及对应测试。

### EventNet 早期视觉分支实验

[实验报告](results/eventnet_improvement/README_zh.md) · [离线对照页面](results/eventnet_improvement/compare.html) · [网络、训练与补标公式](results/eventnet_improvement/METHOD_zh.md)

这组实验比较原 CNN、ConvNeXt-lite、注意力前后取均值、按属性分工及对调分工。结果按固定主测、完整测试与开发集分别列出，原标注和休止符补标分开计分。三份复核脚本可用随附的匿名计数重算表格。另附[英文一页摘要](results/eventnet_improvement/EventNet_brief.pdf)和[双栏 LaTeX 表格](results/eventnet_improvement/eventnet_table.tex)。

## 有意排除

- 原始数据集和谱面文件。
- 本地虚拟环境、依赖缓存和模型下载目录。
- 逐样本预测缓存、二进制训练检查点和大规模运行目录。

因此，`results/` 是可审阅的结果快照，完整逐样本运行缓存仍保留在本地工作区，没有上传到 GitHub。

## 当前结果口径

结果以 Event-F1 为主指标，要求音高和时值同时匹配，包含休止符，不要求输出顺序、声部和完整 MusicXML 结构。主测试和扩展测试分开报告。结果报告中的协议、样本清单和审计文件均随本快照保存。
