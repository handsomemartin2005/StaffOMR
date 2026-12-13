# 实验证据的重算入口

工作目录为仓库根目录。Python 环境：`.local-tools/rebuttal-venv/Scripts/python.exe`。模型和公共代码的版本／SHA256 位于 `A1/model_identifiers.csv`、`B7/source_registry.json`、各任务的 `protocol.json`；包版本见 `Z0/environment.json`。

## 已有输出的统计与报告重算

这些命令使用已经保存的预测、计时和关系测试结果，不重新训练或推理：

```powershell
.local-tools/rebuttal-venv/Scripts/python.exe tools/summarize_rebuttal_statistics.py
.local-tools/rebuttal-venv/Scripts/python.exe tools/audit_rebuttal_audiveris_ocr.py
.local-tools/rebuttal-venv/Scripts/python.exe tools/summarize_rebuttal_remaining.py
.local-tools/rebuttal-venv/Scripts/python.exe tools/build_rebuttal_evidence.py
.local-tools/rebuttal-venv/Scripts/python.exe tools/plot_rebuttal_evidence.py
.local-tools/rebuttal-venv/Scripts/python.exe tools/validate_rebuttal_package.py
```

最终验证要求 B6 的 36 次计时及 X2 的 13-input 扩测完成；未完成时应保留运行状态，不提前宣布检查通过。

## 从冻结原始预测重新计分

```powershell
.local-tools/rebuttal-venv/Scripts/python.exe tools/evaluate_rebuttal_predictions.py --include-audiveris --audiveris-job B1_ocr
.local-tools/rebuttal-venv/Scripts/python.exe tools/audit_rebuttal_structure.py
.local-tools/rebuttal-venv/Scripts/python.exe tools/audit_rebuttal_grace_policy.py
.local-tools/rebuttal-venv/Scripts/python.exe tools/evaluate_rebuttal_olimpic.py
```

按上述顺序执行，再运行统计与报告重算。结构审计使用原生 Humdrum spine clock，避免通用转换器丢弃 Polish gold events；grace 审计同时保留历史投影和各格式统一零时间的投影。OLiMPiC 的最终 TEDn 使用原始官方 ZSS；不要把早期 APTED pilot 文件当作最终结果。

## 各实验入口

| 任务 | 入口／协议 | 输出 |
| --- | --- | --- |
| 最终模块化基线 | `tools/run_rebuttal_audiveris.py --phase all --job B1_ocr --manifest-file outputs/rebuttal_20261025/B1_ocr/evaluation_manifest.json --tessdata .local-tools/audiveris/tessdata-4.1.0` | 61 项（原48＋新增13），补齐默认英文 OCR；早期 B1／X2/audiveris 运行保留作依赖对照 |
| 固定视觉输入的关系对照 | `tools/run_rebuttal_cached_ablation.py --job B3` | B3：7×24 项 |
| 关系阈值扫描 | 同脚本 `--job B4` | B4：13×24 项 |
| SAM2／后处理分离 | 同脚本 `--job B5` | B5：6×24 项 |
| 学习式关系模型 | `tools/run_rebuttal_munglinker.py --batch-size 64` | X1：固定 10 epochs，validation 选 checkpoint，27 页 test |
| 真实耗时 | `tools/run_rebuttal_timing.py --wait-for-experiments` | B6：6 输入×2配置×3次。模型载入、预热另存 |
| 新文档输入冻结 | `tools/prepare_rebuttal_extension.py` | X2 manifest；已存在时只核对 hash，不重新选样 |
| 新文档 Audiveris | 纳入上面的 B1_ocr 统一 61-input 运行 | B1_ocr/raw/debussy/extension_*；早期无 OCR 语言数据版本保留在 X2/audiveris |
| 新文档 RIGOR | `tools/run_rebuttal_timing.py --extension --wait-for-experiments` | X2/rigor：冻结配置的新鲜推理 |

重跑推理或训练前应将新运行放入独立目录，保留本轮已交付的结果与身份记录。`--resume` 专用于保留已完成的真实 B6 计时，并在重新预热后补齐缺失运行；它不把缓存预测读取当作推理。

## 运行依赖说明

Audiveris 的最终比较安装其默认英文 OCR 数据：官方 tessdata 4.1.0 `eng.traineddata`，通过子进程专用 `TESSDATA_PREFIX` 指定。主结果统一使用补齐依赖后的全部 61 次运行。`B1_ocr/dependency_comparison_*` 对照两套环境；`before_ocr/` 保存替换前的主表和逐输入计数，原始 MXL 与日志保留在各自目录。

固定管线的 scan-recovery 接口保存在原有 `tools_py311/traditional_omr_demo.pyc`。`rebuttal_staff_runtime.py` 恢复其中六个缺失入口，并验证当前源码与归档中共用的 63 个函数的字节码、常量和默认参数一致。两阶段运行的协议与恢复记录保存在 B6；前 12 次完成记录保留，失败的接口调用不计作完成测量或识别失败。此依赖要求 Python 3.11。

## 文件使用顺序

1. `evidence_report_20261025.md`：读结果、结论与适用范围。
2. `reviewer_evidence_ledger_20261025.md`：逐项组织审稿回复。
3. `prior_work_positioning_20261025.md`、`notation_and_configuration_20261025.md`：技术定位、引用和配置／记号。
4. `outputs/rebuttal_20261025/Z0/main_comparison.csv` 与各任务逐输入表：复核所有数值。
5. `G0/submission_result_map.csv`：区分用户确认的 8.985 送审配置与本地 8.517 历史分支。

当前正文、原始实验输出和历史版本保留。此目录的报告、回复材料和图表提供本轮统一证据；不得把本地 8.517 版本的配置描述直接拼入 8.985 回复。
