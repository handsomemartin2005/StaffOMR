# Divisi 实验结果

主表 CSV (`acl_release/results/divisi/main.csv`) · 标注预算 CSV (`acl_release/results/divisi/budget.csv`) · 全部 34 张表 (`acl_release/results/divisi/tables.md`) · 同视角对照 (`outputs/divisi_matched_views/report_zh.md`)

下表摘自稿件表 1、2 和 21。0、5、10 表示适配使用的目标域标注页数，测试页保持不变。Event-F1 以百分数表示，音高和时值须同时匹配，计入休止符。

| 测试集 | 测试页 | 参考事件 | CNN · 0 | CNN · 5 | CNN · 10 | Divisi · 0 | Divisi · 5 | Divisi · 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLiMPiC | 10 | 1,798 | 60.52 | 65.68 | 69.25 | 65.57 | 70.66 | 71.41 |
| OLiMPiC | 407 | 95,369 | 56.00 | 59.16 | 61.49 | 58.97 | 63.68 | 64.83 |
| DoReMi | 10 | 656 | 57.94 | 55.30 | 58.03 | 63.26 | 61.15 | 60.23 |
| Koželuh | 10 | 4,482 | 71.85 | 71.18 | 70.97 | 74.06 | 72.81 | 72.12 |

OLiMPiC 完整集含固定十页，共 100 部作品、1,493 个谱系。OLiMPiC 和 Debussy 按原页汇总全部可用谱系。GrandStaff-LMX 以单谱系节选计，见留一域测试 (`acl_release/results/divisi/tables/tab05_cross_dataset.tex`)和外部数据集 (`acl_release/results/divisi/tables/aux_domains.tex`)。

主表中的 Zeus 使用匹配训练预算，标注预算表中的 Zeus 使用公开权重。SMT 和 TrOMR 的原生 SER 单独列出 (`acl_release/results/divisi/tables/app_native_ser.tex`)。Divisi 的零样本和五页主结果分别使用四视角和单视角，谱头检索按最大相似度加权。重缩放权重的对照见表 19 (`acl_release/results/divisi/tables/abl_similarity.tex`)。

## 代码和复核

| 实验 | 入口 |
|---|---|
| 固定测试页与跨域划分 | 原页清单 (`outputs/ten_per_dataset/manifest.json`) · 跨域清单 (`outputs/acl_transfer/manifest.json`) · 支持集 (`outputs/acl_budget_01a2b129/plan.json`) |
| 训练与推理 | 双分支训练 (`tools/run_eventnet_dual.py`) · 混合适配 (`outputs/acl_budget_01a2b129/mixed.py`) · 推理 (`tools/eventnet_predict_dual.py`) · 谱头检索 (`tools/divisi_smax.py`) |
| 外部基线 | 序列模型 (`outputs/acl_groupA_01a2b129`) · 跨域训练 (`tools/run_divisi_external_folds.py`) · 检测器 (`tools/run_divisi_center_swaps.py`) |
| 分支与模块消融 | 评测 (`tools/eval_divisi_smax_ablations.py`) · 分组计数 (`outputs/divisi_smax_ablation/summary.json`) · 协议 (`outputs/divisi_smax_ablation/protocol.json`) |
| 固定位置识别 | 评分 (`tools/score_divisi_binding.py`) · 逐模型结果 (`outputs/acl_transfer/eventnet_dual/binding/fixed_scores.csv`) · 配对结果 (`outputs/acl_transfer/eventnet_dual/repeated_pitch_audit/pairs.csv`) |
| 同视角对照 | 评测 (`tools/eval_divisi_matched_views.py`) · 逐页计数 (`outputs/divisi_matched_views/pages.csv`) |

从仓库根目录运行以下命令，仅需 Python 3 标准库。

```sh
python acl_release/results/divisi/verify.py
```

脚本核对稿件表格和 CSV，并用随附的计数复算 OLiMPiC 分组结果及两库同视角结果。训练和完整推理另需原始数据、外部模型依赖及本地缓存。仓库只保留选定的脚本、清单、协议和统计结果。

原实验使用 Python 3.12、PyTorch 2.11 和 CUDA 12.8。运行涉及 LMX 的评测及模型测试时，将 OLiMPiC ICDAR24 工具放在仓库根目录下的 `.local-tools/olimpic-icdar24/`，或将它加入 `PYTHONPATH`。外部基线还需相应的 SMT、TrOMR、Zeus 或 Ultralytics 环境。脚本按相对路径读取清单及训练产物，请保留 `outputs/` 下的目录结构。
