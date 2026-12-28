"""Mirror the final ACL results in the Chinese experiment outline."""
import re
from report_divisi_ablations import R,SAVE,TAB,load
out=R/'paper/acl27_support'
def table(name,header):
    body=(TAB/f'{name}.tex').read_text(encoding='utf8').split(r'\midrule',1)[1].split(r'\bottomrule')[0]
    header=header.split('|')
    text=['| '+' | '.join(header)+' |','|'+':---|'*1+'---:|'*(len(header)-1)]
    for l in body.splitlines():
        if '&' not in l: continue
        l=re.sub(r'\\multirow\{\d+\}\{\*\}\{(.*?)\}(?= &)',r'\1',l)
        l=l.replace(r'\multicolumn{2}{c}{--}','见原生表 & 见原生表')
        l=l.replace('w/o SEI attention','关闭 SEI 注意力（同一检查点）')
        l=l.replace(r'Ko\v{z}eluh','Koželuh').replace(r'\na','—').replace(r'\\','').strip()
        l=re.sub(r'\\textbf\{([^{}]+)\}',r'**\1**',l)
        l=l.replace('w/o ','去掉 ').replace('Rescaled','重缩放').replace('Divisi (original labels)','Divisi（原标注）')
        assert len(l.split('&'))==len(header),l
        text.append('| '+l.replace('&','|')+' |')
    return '\n'.join(text)
def ablation(name):
    return table(name,'配置|固定 10 页 · 0|固定 10 页 · 5|完整 407 页 · 0|完整 407 页 · 5')
def module_section():
    summary=table('abl_modules','配置|0-shot Event-F1|5-shot Pitch-F1|5-shot Duration-F1|5-shot Event-F1')
    details=table('app_module_panels','子集|配置|0-Pitch|0-Duration|0-Event|5-Pitch|5-Duration|5-Event')
    summary=summary.replace('DPGL prior','DPGL 调号先验').replace('HVSM retrieval','HVSM 检索')
    details=details.replace('DPGL prior','DPGL 调号先验').replace('HVSM retrieval','HVSM 检索')
    return f"""#### [表 5](../acl27/tables/abl_modules.tex)　完整 407 页上的模块消融

{summary}

HVSM 与 DPGL 负责消解整行谱表的音高歧义，MAHS 与 SEI 则分别借助高分辨率局部细节与跨事件上下文改善联合识别。四个子集的分项指标见附录表 14。

**HVSM 与 DPGL 的全局音高推断。** 移除 HVSM 检索后，零样本与五页适配下的 Event-F1 分别下降 6.37 和 6.60 个百分点。五页适配下，Pitch-F1 下降 7.42 个百分点，Duration-F1 保持在 84.11，且全部 407 页的时值匹配数逐页不变。移除 DPGL 调号先验后，零样本与五页适配下的 Event-F1 分别下降 4.42 和 5.82 个百分点。五页适配下 Pitch-F1 下降 6.51 个百分点，远高于 Duration-F1 的 1.37 个百分点。HVSM 检索决定整行谱表音高解释的谱号与调号，DPGL 据此运用记谱规则消解局部音高歧义。

**局部细节与跨事件上下文。** MAHS 的作用在四个子集上均随适配而反转。完整测试集上，移除 MAHS 后零样本 Event-F1 反升 0.99 个百分点，五页适配后却下降 0.96 个百分点。适配后，MAHS 对 Duration-F1 的增益为 0.87 个百分点，约为对 Pitch-F1 增益 0.43 个百分点的两倍。高分辨率局部采样保留附点、符杠等细节，也会带入源域特有的排印纹理。目标域监督可能有助于模型将节奏结构与风格差异区分开来。

关闭 SEI 的跨事件注意力后，零样本与五页适配的 Event-F1 分别下降 1.74 和 1.35 个百分点。零样本下，四个子集的 Duration-F1 均有所提高。在模型权重与预测事件总数不变的条件下，完整测试集的时值匹配增加 479 个，音高匹配却减少 1,506 个，联合匹配减少 1,696 个。和弦与符杠提供的跨事件上下文有助于将每个时值与相应音高正确配对。

<details>
<summary>附录表 14　四个子集及完整测试集上的分项 F1</summary>

{details}

[附录表 14 源文件](../acl27/tables/app_module_panels.tex) · 主实验与表 4、表 5 的 Divisi 均按公式 3 使用最大相似度加权。

</details>"""

def inference_memory_table():
    # The outline stores inference measurements. The TeX resource table now describes training.
    original=(R/'paper/acl27_support/EXPERIMENT_OUTLINE_zh.md').read_text(encoding='utf8')
    return original.split('### 资源开销',1)[1].split('前四个百分比',1)[0].strip()

def main():
    audit=load(SAVE/'matched_results.json')
    assert len(audit['folds'])==4 and all(len(x)==6 for x in audit['folds'].values())
    assert set(load(SAVE/'detectors.json'))=={'EventNet','YOLO11n','RT-DETR-L'}
    text=f"""# Divisi 实验大纲和结果

[论文 PDF](../acl27/main.pdf) · [实验正文](../acl27/sections/experiments.tex) · [附录](../acl27/sections/appendix.tex) · [核对记录](EXPERIMENT_COMPLETION_AUDIT_zh.md)

## 4.1 实验设置

**数据集与视觉挑战。** [图 3](../acl27/figure/dataset_examples.pdf) 展示了三类识别难点。OLiMPiC 的密集复调和弦中，多个符头共用同一符干，模型需要将附点与各自的符头正确配对。DoReMi 中，区分十六分音符与三十二分音符需要分辨间距极小的多层符杠。Koželuh 的谱表附近还包含标注和声的罗马数字，检测器需要排除这些非音符文本的干扰。

**数据划分与监督。** 上述三个数据集与 GrandStaff-LMX 构成四域数据池。每折留出一个目标域，从其余三个域各抽取 160 个标注谱系。零样本与少样本设置共用 480 个源域谱系，前者不使用目标域标注，后者使用五页目标域标注进行适配。OLiMPiC 的适配页与测试页来自不同作品。DoReMi 与 Koželuh 的候选作品均出现在测试集中，因此按页划分，排除测试页及与测试页共享连续 20 个音符序列的候选页。

三个基准各固定十个测试页面。OLiMPiC 按原页汇总全部可用谱系，固定十页包含 34 个谱系，其完整测试集包含这十页，共 407 页、100 部作品、1,493 个谱系。GrandStaff-LMX 的测试单位为单谱系节选。匹配基线包括 Zeus、SMT、TrOMR 和复用 Divisi 属性头的 YOLO11n，另设单分支 CNN 作为内部对照。

**评测、训练与推理。** Event-F1 要求同一事件的 MIDI 音高与时值同时匹配，休止符以专用标记及其时值表示。SER 按参考 LMX 词元总数归一化编辑距离。模型以焦点损失学习事件定位，以加权交叉熵学习属性，冻结 DINOv2-S，使用 AdamW 和余弦学习率衰减。源域训练 1,200 步，初始学习率为 1.5 × 10⁻³。五页适配训练 120 步，初始学习率为 3.5 × 10⁻⁴，每批混合 6 个目标域切片与 18 个标注源域切片。Divisi 在零样本推理时融合四个平移视角的预测，五页适配后使用单视角推理。检索权重与先验融合的对照分别见附录 B.5 和 B.6。

## 4.2 主实验

### 三库零样本和五页适配

[表 1](../acl27/tables/main_targets.tex)　各数据集固定十页上的识别结果

{table('main_targets','数据集|模型|F1 · 0|F1 · 5|SER · 0|SER · 5|参数量 (M)')}

**低资源跨基准表现。** Divisi 仅使用 0.393M 个可训练参数，在全部六组低资源设置下均优于四个匹配基线。五页适配使 OLiMPiC 的 Event-F1 提升 5.09 个百分点，而在 DoReMi 与 Koželuh 上，零样本推理表现更好。与单分支 CNN 相比，Divisi 在三个基准上的零样本 Event-F1 提高了 2.21 至 5.32 个百分点。

**事件定位。** 在 OLiMPiC 固定十页上，零样本 Zeus 的输出在全部 34 个谱系上均达到长度上限。Divisi 直接预测音乐事件，两个分支都依赖准确的事件定位。在 1,798 个参考事件中，Divisi 正确匹配了 1,192 个，是使用相同属性头的 YOLO11n 所匹配的 571 个的两倍以上。

### 低资源识别

[表 2](../acl27/tables/tab03_zeus.tex)　OLiMPiC 完整 407 页测试集上的识别结果

{table('tab03_zeus','模型|F1 · 0|F1 · 5|SER · 0|SER · 5')}

**全量测试规模下的数据效率优势。** 在包含 95,369 个参考事件的完整测试集上，Divisi 使用的 480 个标注源域谱系仅相当于公开 Zeus 训练清单中 41,598 个条目的 1.15%。零样本 Divisi 的 Event-F1 达到 58.97，超过五页适配后的公开 Zeus 的 53.77。五页目标域标注为双方各增加 14 个谱系。适配后的 Divisi 共用 494 个谱系，相当于公开 Zeus 适配后 41,612 个谱系的 1.19%。Divisi 的 Event-F1 提升至 63.68，额外正确识别 4,942 个事件，误报减少 3,863 个。每个标注位置同时为两个属性分支提供定位依据，使模型学习不同视觉线索时仍能保持音高与时值的对应关系。

### 附录中的原生 SER

{table('app_native_ser','测试集（页数）|SMT · 0|SMT · 5|TrOMR · 0|TrOMR · 5')}

SMT 使用简化 kern 词元，TrOMR 使用节奏、音高和升降记号三元组。两者仅比较同一模型在两种预算下的变化。插入错误多时，SER 可超过 100%。

### 留一域测试

[表 3](../acl27/tables/tab05_cross_dataset.tex)　各目标域的零样本 Event-F1

{table('tab05_cross_dataset','目标域|参考数|Zeus|SMT|TrOMR|YOLO11n + Divisi|Single-branch CNN|Divisi')}

**留一域泛化与属性特定的归纳偏置。** Divisi 在全部四个留一域实验中均取得最高 Event-F1。在 GrandStaff-LMX 上，Divisi 分别领先单分支 CNN 和 YOLO11n + Divisi 1.30 与 16.11 个百分点。不同排印风格的乐谱遵循共同的记谱规则。给定谱号和调号，符头相对谱线的位置约束音高，符头形态和符杠则提供时值信息。即使目标域未参与训练，两个分支仍能利用这些跨域共性。

## 4.3 消融

### 视觉编码器与分支分工

[表 4](../acl27/tables/tab01_readout_comparison.tex)　五页适配后的视觉编码器与分支消融

{table('tab01_readout_comparison','模型|固定 10 页 Event-F1|完整 407 页 Pitch-F1|Duration-F1|Event-F1')}

**视觉编码器的非对称敏感性。** 在完整 407 页测试集上，五页适配后用 ConvNeXt-lite 替换单分支 CNN，Pitch-F1 仅下降 0.09 个百分点，Duration-F1 却从 81.03 降至 74.16，下降 6.87 个百分点。五线谱为音高识别提供了稳定的空间参照，时值识别则需要区分符头是否填充、符杠是否多了一层等细节。

**双分支解耦与异构建模。** 将单分支 CNN 拆为两个独立 CNN，Event-F1 从 59.16 提升至 62.40，而双分支 ConvNeXt-lite 仅为 56.50。Divisi 以 ConvNeXt-lite 识别音高，以 CNN 识别时值。与双分支 CNN 相比，Pitch-F1 仅相差 0.04 个百分点，Duration-F1 提升 1.70 个百分点，Event-F1 达到 63.68。在 SEI 前后分别尝试将两个分支的特征取平均，Event-F1 降至 57.58 和 60.85。这表明即使引入上下文，两类属性仍受益于各自独立的视觉表征。

**分支职责的不可互换性。** 保持参数量和检测结构不变，对调音高与时值分支的编码器后，Event-F1 从 63.68 降至 53.01，下降 10.67 个百分点，100 部测试作品的得分全部下降。Duration-F1 下降 13.51 个百分点，接近 Pitch-F1 降幅 2.77 个百分点的五倍。同时拥有两个编码器仍不足以保证识别效果，时值分支尤其需要保留 CNN 捕捉的细粒度视觉线索。固定检测结果后，Divisi 在完整测试集上对位置匹配音符的音高与时值联合准确率达到 64.30%，在八种模型中排名第一，见[附录 E](../acl27/sections/binding.tex)。

采用重缩放权重的分支对照见[附录分支表](../acl27/tables/app_branch_variants.tex)。

{module_section()}

### 检测器与编码器

检测器对照统一采用重缩放权重，使用相同的补标与适配方案，替换中心后保留 Divisi 属性头。另有[独立检测器的 200 谱系结果](../acl27/tables/app_detector_audit.tex)。

{ablation('abl_detectors')}

编码器组使用原标注的 32,924 个源位置和 755 个目标位置，五页阶段只用目标切片。各行与本组首行比较。

{ablation('abl_components')}

### 谱头读出与最大相似度

{table('abl_similarity','权重|固定 · 0|固定 · 5|开发 · 0|开发 · 5|完整 · 0|完整 · 5')}

表 19 中重缩放使用 clip((s_max − 0.42) / 0.38, 0, 1)。完整测试集零样本下，固定权重 1 得分最高，五页适配后重缩放得分最高。直接使用 s_max 时，Event-F1 与各自最优值相差 0.58 和 0.40 个百分点。常数 1 仍保留邻居投票。各配置独立加载同一预算的模型。50 页下的[谱头读出对照](../acl27/tables/abl_reader.tex)中，CNN–Transformer 替换循环层，得到 74.70 和 65.07。ViT–BiGRU 替换视觉编码器，保留双向 GRU，得到 74.19 和 63.82。

## 4.4 可视化分析

[图 4](../acl27/figure/cnn_divisi_ig_zoom.pdf) 通过积分梯度方法 [Sundararajan et al., 2017](https://proceedings.mlr.press/v70/sundararajan17a.html) 直观呈现了表 4 背后的视觉非对称性。面对同一音符，单分支 CNN 与 Divisi 在音高任务上均聚焦于符头及其所在谱线，准确识别出 E♭3。在时值任务上，单分支 CNN 的符头中心区域仍呈现正负响应交织的现象，模型将该音符误判为八分音符。相比自身的音高分支，Divisi 的时值分支对符头的依赖减弱，对符杠结构的关注增强，正确识别出十六分音符。

[表 6](../acl27/tables/tab06_attribution.tex) 量化了该案例中 Divisi 在关键区域的绝对归因占比，其余归因分布于周围谱线与邻近上下文。符头占据音高总归因的 42.3%，在时值任务中降至 14.1%。相反，上下符杠的归因占比分别由音高的 0.9% 与 0.2% 升至时值的 9.6% 与 2.3%，时值归因合计占比是音高的十倍以上。这一分化体现了异构双分支“音高看符头定位、时值看符杠结构”的解耦判别模式。两组遮挡实验进一步支持这一观察。在附录 C 的十个测试页面上，遮挡音符中心对音高分数的影响均大于遮挡邻近区域。遮挡符杠和符尾所在区域时，Divisi 的时值准确率从 90.53% 降至 78.11%，遮挡等面积背景时则为 87.21%，见[附录表 12](../acl27/tables/app_visual_interventions.tex)。

- [附录图 5](../acl27/figure/Pitch_Occlusion.pdf)展示局部遮挡实验。固定检测位置，逐一遮挡 7×7 像素区域，观察音高分数差的变化。
- [附录图 6](../acl27/figure/W_workflow.pdf)展示从谱头识别、切片、双分支特征提取到共享事件定位、解码和回映的完整流程。

## 附录资源与辅助实验

### 不同目标域标注量下的 Event-F1

{table('aux_budget','标注页数|OLiMPiC 10 页 Zeus|CNN|Divisi|OLiMPiC 407 页 Zeus|CNN|Divisi|DoReMi Zeus|CNN|Divisi|Koželuh Zeus|CNN|Divisi')}

本表使用公开 Zeus 权重。每组加粗同一标注量下 Event-F1 最高的模型。

### 资源开销

{inference_memory_table()}

前四个百分比均为 Divisi 相对公开 Zeus 的比例。每个数据集只测第一个固定输入的推理峰值张量显存。显存测量使用迁移至 PyTorch 的公开 Zeus，六个完整输出均与原始 TensorFlow 解码逐词元一致。末列以本地重训的 SMT 为分母。这些测量不能解释为训练显存或整库最大值。

{table('aux_domains','数据集|目标标注数|公开 Zeus|CNN|Divisi')}

MUSCIMA++ 的五页 Zeus 使用同一组符号标注生成的 16 段 LMX 来适配输出层。附录还列出目标标注预算、源域规模、源样本回放、休止符坐标恢复、视图数、节奏纠错和运行效率。
"""
    (out/'EXPERIMENT_OUTLINE_zh.md').write_text(text,encoding='utf8')
if __name__=='__main__':main()
