# oemer Polish24 安全复跑结果（2026-10-25）

## 结果

使用单进程顺序运行，固定输入为 Polish24。oemer 0.1.8 使用 CPUExecutionProvider，`batch_size=8`、`step_size=256`，并关闭 ONNX Runtime CPU memory arena 和 memory pattern。

| 方法 | 成功解析页数 | 失败页数 | full-manifest Event-F1 |
|---|---:|---:|---:|
| oemer safe run | 22/24 | 2 | **51.705** |
| Audiveris B1_ocr | 24/24 | 0 | **52.243** |

oemer 成功页面条件 Event-F1 为 **53.968**；按完整 24 页分母、将两页解析失败保留为零匹配后，Event-F1 为 **51.705**。因此在相同 Polish24 页面上，oemer 与 Audiveris 的 full-manifest 差距为 **0.538 个百分点**。

## 失败原因

- 原始并行批跑：15 页超时、24 页 ONNX Runtime `bad allocation`、4 页 WinError 1450 资源错误、5 页其他进程错误。
- 安全顺序批次：22 页成功。
- `test_0016)：oemer 预测出非法调号值 8，oemer 0.1.8 的 `Key` 枚举只支持 -6 到 6，MusicXML 构造阶段抛出 `ValueError: 8 is not a valid Key`。
- `test_0018)：推理阶段进程被资源问题终止，没有生成 MusicXML。

## 解释

oemer 之前“跑不通”的直接原因主要是资源调度：原 wrapper 的 batch size 64 与四路并行 shard 在 Windows CPU 环境下造成 ONNX Runtime 内存分配失败。降低 batch、串行运行后，22/24 页可以稳定输出合法 MusicXML。

这组结果可以作为 rebuttal 的模块化基线证据：在相同 Polish 全页输入上，oemer 的成功输出质量接近 Audiveris，但输出稳定性仍有两个失败页。失败页应按 full-manifest 规则保留在分母中，同时单独报告成功覆盖率；不能把失败隐藏成成功结果。

证据目录：`outputs/oemer_polish_safe_20261025/`；汇总：`outputs/oemer_polish_safe_20261025/event_f1_summary.json`。
