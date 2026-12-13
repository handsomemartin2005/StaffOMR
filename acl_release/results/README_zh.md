# ACL 乐谱识别补实验：复现实验记录

本目录是 `tools/acl_*.py` 的独立运行目录。训练在进行时，`status.json`、`summary.csv` 和 `metrics.csv` 是上次复算的快照，不是实时进程状态。`complete=False` 不能当作三次重复的最终数字。`smoke/` 与 `pilot2/` 仅用于检查数据路径和分母。首轮 3 步调试触发了未遍历 480 条训练图的断言，正式 1200 步训练强制检查全部输入覆盖。

## 已冻结的问题与对照

1. 新领域零标注：印刷谱四折留一，另以四印刷域训练同一模型分别测试 MUSCIMA++ 和 Debussy。显式指定印刷或手稿的谱线预处理，不测试自动路由；没有任何目标验证页或阈值校准。事件网络从头初始化、共同使用冻结的通用 DINOv2-small 谱首特征，不加载旧的 OMR 最优权重。训练数据量按谱系计，120/240/480 条、源域均衡、严格嵌套，另计源验证；手稿实验同一权重在两库评测，不算两次训练。
2. 语法贡献：`grammar` 为 Phase-FiLM + sparse event interaction + 调号、谱号、变音联合解码，训练和推理局部输入同为对齐的 1× 谱表图；`local` 使用相同的权重初始化、参数、坐标、调号辅助监督与训练批次，只将语法先验和门控组合替换为局部变音分布。`dense` 为基础 EventNet，未使用辅助调号项。三者均 1200 次更新、每次 24 个局部图块；统一取最后一步权重，置信阈值只在末次源验证上选。训练种子 77141/77142/77143，源划分固定。核对采样序列摘要和逐页 TP/预测/参考计数。
3. 目标微调：同一个 480 条源域权重，每档单独重置。原样推理、仅继续源训练 120 步、用 1/5/10/20/50 个目标单位分别训练 120 步；保留原置信阈值。各次重复同时改变训练种子和支持集抽样顺序，不能将二者的方差分离。OLiMPiC 按完整原页且一页对应一部不同作品；GrandStaff-LMX 用和测试奏鸣曲隔离的第 3 奏鸣曲单谱系节选，去重复小节区间；MUSCIMA++ 隔离书写者与底谱，训练后还在 Debussy 测试——这是手写源迁移，Debussy 标注仍为零。DoReMi 和 Koželuh 的现有候选与测试作品重叠，不在两者上做少样本适配。
4. 外部强对照：使用相对目标域的 Zeus 公开权重。`Zeus-source` 与本方法使用相同源训练 ID 和源验证 ID，在公开模型之上只更新输出层，固定 1200 步，每次 1024 个 teacher-forcing token。OLiMPiC 目标使用 GrandStaff 公开权重，其余三个印刷目标使用 OLiMPiC 公开权重。`Zeus-public` 是另一个协议：相反谱库的发布权重直接推理或仅在同一目标支持集上更新输出层 120 步。其 0 档仅跑一次，不复制成三个种子。不能拿预训练经历、训练 FLOPs、坐标监督和 token 监督当作相同。源 LMX 往返事件不完全匹配，细节见 `zeus_source/labels.json`；支持集的未知词和触顶次数见 `metrics.csv`。
5. 数据及负结果：GrandStaff 原生图与 XML 横坐标有错位迹象，`coordinate_audit.json` 为训练侧符头位置墨迹检查，`gs_alignment_check.png` 为叠图。保留全量微调；单列事后诊断 `gs_diagnostic/`，在训练图上用源模型候选和 XML 顺序做两种位移权重一致的单调匹配，比较冻结定位分支时沿用原坐标和重对齐两种情况。检验冻结前后每个测试输入的预测坐标完全一致。DoReMi 训练缓存无可用的逐音谱号与调号时屏蔽缺失标签。来源于 XML/标注图的派生坐标不是人工逐点复核标注。
6. 复测：`replication/manifest.json` 另取 OLiMPiC 官方测试划分 50 个其他作品各一页、191 个谱系。用原阈值和模型直接推理，不混入主表。历史开发曾做过全库评估，不称为从未观察的盲测。

## 指标与数据

主面板每个数据集 10 个固定单位。主清单见 `../ten_per_dataset/manifest.json`，新增 DoReMi 和 Koželuh 按历史留域清单固定，后者逐页校验切片与原图。每条输入以书写 MIDI 音高（含休止）和精确时值的多重集匹配。OLiMPiC 34 条谱系共 1798 个可见参考事件、Debussy 44 条共 4121 个，先逐谱系计分再按原页求和；GrandStaff-LMX 10 个单谱系节选、884 个；DoReMi 10 页、656 个；Koželuh 60 条谱系合并各页预测后每页只比对一次，共 4482 个；MUSCIMA++ 10 页、1837 个，沿用项目复核参考。与旧版包含隐藏音符的 OLiMPiC 1815 事件口径分开。Event-F1 为合计后 200×匹配/(预测+参考)，不是页面 F1 平均。OLiMPiC 和 GrandStaff 另计 LMX token SER，越低越好。EventNet 输出通过项目内单小节多谱表适配器转换，转写不完整会受罚，不能用事件指标替代结构指标。空预测保留分母，转换失败单列。

## Windows 复现

从项目根目录运行；需已有历史输入缓存及本地公开权重。固定主清单与哈希见 `manifest.json`，代码及训练参数见 `runs/protocol.json`。原始 243 项，额外同预算 dense 适配 54 项、Zeus 源训练 36 项、Zeus 公开权重和目标适配 32 项，合计 365 项；另有冻结定位诊断 60 项和扩展页推理 81 项（初始 63 + dense 18），不重复计作独立训练。

```powershell
$py='.venv/Scripts/python.exe'
$tf='.local-tools/zeus-venv/Scripts/python.exe'
& $py tools/acl_cohorts.py
& $py tools/acl_coordinate_audit.py
& $py tests/test_acl_transfer.py -v
& $py tools/acl_transfer.py  # 或两个进程分别 --parts 2 --shard 0 和 --parts 2 --shard 1
& $py tools/acl_dense_extension.py
& $tf tools/acl_zeus.py
& $tf tools/acl_zeus_source.py
& $py tools/acl_gs_diagnostic.py
& $py tools/acl_replication.py --freeze
& $py tools/acl_replication.py
& $py tools/acl_replication_dense.py --freeze
& $py tools/acl_replication_dense.py
& $py tools/acl_rescore.py --strict --audit
& $py tools/acl_report.py --strict
```

扩展、诊断、复测脚本跳过尚无父权重的配置；待主队列完成后需要再次执行，确认各自计数为 54、60、81。`acl_rescore.py` 只复算主表，严格模式要求 365 项，不能替代扩展复测和坐标诊断审计。`acl_report.py` 另输出同种子预算配对的 `budget_macro_by_seed.csv`、`budget_macro_summary.csv`、`budget_efficiency_by_seed.csv`；120/240/480 的差异不以独立样本伪造置信区间。最终判断与可写/不可写主张见 `acl_claims_zh.md`。所有结果按分数据集、分协议报告，未预设提升或排名。
