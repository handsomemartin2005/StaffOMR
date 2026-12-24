# EventNet 双路读出如何工作

[回到实验报告](README_zh.md) · [切换数据集面板和指标](compare.html) · [核对实验配置](protocol_summary.json)

这里记录实验版 EventNet 的实现。原版 `EventNet`、既有方法图、历史论文成绩各自保留。若要把这个变体画进方法图，最重要的变化是**同一组候选位置，分开读两组属性**。谱首的 CNN+BiGRU 是另一套网络，负责辨认谱号、调号，只在这里的 50 页 HVSM 实验中使用。

## 1　输入与两条视觉路

每张输入图对应一个谱系。检测谱线后拆出谱表，让中心线位于 $y=64$，线距为 8 像素。滑动截取 $128\times256$ 的灰度图块 $X$，相邻块水平步长为 192。符头在图中的纵向位置决定其在线上还是在线间。相邻两个自然音级相差 4 像素，恰好是输出网格的一格。

第一层共享一个无偏置 $5\times5$、步长 2 的卷积。令 $B$ 表示图块数，通道次序采用 NCHW。

$$
U=W_{5\times5}*_{2}X\in\mathbb R^{B\times16\times64\times128},
\qquad
P=f_{\rm modern}(U),\quad D=f_{\rm cnn}(U).
$$

$P,D$ 都是 $B\times40\times32\times64$。原版的局部视觉接口保持不变。两支的归一化和激活函数从第一层卷积之后分开。

- **音高支路**在 16、24、40 通道分别使用 2、2、1 个 ConvNeXt 风格残差块。16 到 24 用 $1\times1$ 投影，24 到 40 用步长 2 的 $3\times3$ 卷积下采样。单个残差块使用 $7\times7$ 深度卷积、按像素的通道归一化和两次逐点投影，隐层宽度为通道数的 3 倍。
- **时值支路**接原 CNN 的 BatchNorm 和 SiLU，再接 16 到 24、24 到 40 的两层 $3\times3$ 卷积。最后一层步长为 2，均带 BatchNorm 和 SiLU。

现代分支单个块可写成

$$
f(z)=z+\alpha\odot W_2\,\mathrm{GELU}\bigl(W_1\,\mathrm{LN}(\mathrm{DWConv}_{7\times7}(z))\bigr).
$$

$\alpha$ 是可训练的逐通道缩放，初值 $10^{-6}$。这里的 ConvNeXt-lite 也是卷积网络。实验比较的是两种卷积前端与属性分配方式。

## 2　共享位置编码、上下文和谱首信息

将 $P,D$ 沿批次维拼成 $2B$ 个图块，把同一组 DINOv2 谱首 token 复制给两路。以下算子在两路间共享权重。训练时，下游 BatchNorm 的统计量同时受两路影响。

**Phase-FiLM** 用网格行号 $r$ 计算相对中心线的谱线距离 $s=(4r-64)/8$。对每行生成一组缩放和平移系数。

$$
u_r=[s/8,\sin(2\pi s),\cos(2\pi s),\sin(\pi s),\cos(\pi s)],
\qquad
[\gamma_r,\beta_r]=\mathrm{MLP}_{5\to64\to80}(u_r).
$$

$$
G'_{r,c}=(1+\gamma_r)\odot G_{r,c}+\beta_r.
$$

末层使用零初始化，所以初始变换是恒等映射。40 通道的局部残差与 48 通道的下采样上下文拼接，后一项用双线性插值恢复空间尺寸。

$$
L=G'+f_{\rm local}(G'),\qquad V=[L\,\Vert\,\mathrm{up}(f_{\rm context}(L))]\in\mathbb R^{88\times32\times64}.
$$

**冻结的谱首编码器**截取谱表最左侧 160 像素，不足时补齐。图像反色、双线性缩放到 $140\times168$，按预训练均值和标准差归一化。DINOv2-small 去除 CLS 后得到 $10\times12$ 个 384 维 token，再平均池化成 $2\times4$，形成 $H\in\mathbb R^{8\times384}$。每个网格点从这 8 个 token 中读取谱首上下文。键和值共用投影 $M$。

$$
Q=W_q V,\quad M=W_m H,\qquad
A=\mathrm{softmax}_{\rm tokens}(QM^\top/\sqrt{32})M.
$$

拼接 $V$ 与 32 通道的 $A$，经过卷积融合为 80 通道。按原批次一分为二得到对齐的特征网格 $F^P,F^D$。**只有 $F^P$ 的热图用于定位和计算检测损失**。实现内部会批量计算再截取所需部分。

## 3　一个候选集合，两组属性

训练时根据标注坐标取样，将局部横纵坐标除以 4、取最近网格点并截断到边界。推理时沿每行做宽度 5 的极大值检测，保留热图概率大于 0.06 的候选。每个图块左右各裁去 8 格，重叠区域由相邻块的中心区域负责。最终阈值为 0.25。多视图时，先融合候选再应用最终阈值。

**MAHS** 从对齐的同一原图块提取 $16\times64\times128$ 的特征。对事件网格位置 $(c_i,r_i)$，在原图像素尺度取 15 个偏移。

$$
\Delta x\in\{-12,-6,0,6,12\},\qquad
\Delta y\in\{-6,0,6\}.
$$

原图到事件网格步长为 4，原图到细节网格步长为 2，因此细节图采样坐标是 $(2c_i+\Delta x/2,2r_i+\Delta y/2)$。双线性采样、零填充，展平后用 $240\to80$ 的投影与 SiLU 得到残差 $m_i$。同一位置在两路中共用这份残差。

$$
z_i^P=F^P_{r_i,c_i}+m_i,\qquad z_i^D=F^D_{r_i,c_i}+m_i.
$$

**SEI** 先将各事件投影到 80 维，再使用两层、每层 4 头的相对位置自注意力。每头维度为 20。不同图块分开计算注意力，同一图块中的事件相互读取。补齐位置不参与有效事件的读取。对头 $h$，

$$
a_{ij}^{(h)}=\mathrm{softmax}_{j}\left(
 \frac{q_i^{(h)}\cdot k_j^{(h)}}{\sqrt{20}}
 +b_x^{(h)}[\mathrm{clip}(c_i-c_j,-16,16)]
 +b_y^{(h)}[\mathrm{clip}(r_i-r_j,-8,8)]\right).
$$

表索引在实现中分别加 16 和 8 转为非负整数。拼接各头加权值，经过输出投影、残差和 LayerNorm，再通过 $80\to160\to80$ 的 GELU 前馈层、残差和 LayerNorm。两支调用同一个 SEI，各自在本支内部计算。令输出为 $h_i^P,h_i^D$。

**属性分工** 对共享分类矩阵按属性切片。$\mathcal D=\{\text{typ},\text{dots},\text{ratio},\text{grace}\}$ 是决定时值的四个字段。

$$
\ell_i^a=
\begin{cases}
W_a h_i^D+b_a & a\in\mathcal D,\\
W_a h_i^P+b_a & a\in\{\text{rest},\text{clef},\text{alter}\}.
\end{cases}
$$

调号由 $F^P$ 上的单独投影产生。休止符标志来自音高支路，休止多长仍由时值支路决定。两路共用首层、上下文算子及分类权重，两个任务都能更新共享参数。按任务分配的是前向读取路径，不能据此断言两路只学到了各自的音乐概念。

| 对照 | 热图 | 音高与休止 | 时值四字段 | SEI 读取 |
|---|---|---|---|---|
| `grammar` | 原 CNN | 原 CNN | 原 CNN | 一次 |
| `grammar_modern` | ConvNeXt-lite | ConvNeXt-lite | ConvNeXt-lite | 一次 |
| `shared` | 现代支路 | $(F^P+F^D)/2$ | 同左 | 一次 |
| `late_mean` | 现代支路 | $(h_i^P+h_i^D)/2$ | 同左 | 两次 |
| `dual` | 现代支路 | $F^P$ | $F^D$ | 两次 |
| `swap` | 现代支路 | $F^D$ | $F^P$ | 两次 |

早期均值对照在加入 MAHS 之前对网格取均值。对调对照保留现代支路定位，交换读属性的来源。四种双路结构参数量和初始化相同。训练后权重会各自变化，因此不同已训练模型之间的检测坐标可以不同。

### 保留两次注意力，取消属性分工

记 $S$ 为共享的 SEI 模块。表中 `shared` 让两个分支先汇合再做事件交互，`late_mean` 让它们各自完成事件交互再汇合。两者都由同一个向量决定全部属性。

$$
h_i^{\rm early}=S\!\left(\{(z_j^P+z_j^D)/2\}_j\right)_i,
\qquad
h_i^{\rm late}=\frac{S(\{z_j^P\}_j)_i+S(\{z_j^D\}_j)_i}{2}.
$$

两个分支使用同一份残差 $m_i$，因此先取网格均值再加细节，等价于上式左侧在 $z$ 上取均值。SEI 包含 softmax、LayerNorm 和 GELU，通常不满足线性条件，故早期和晚期均值的输出可以不同。分类器是仿射变换，对每个字段先算两次 logits 再平均，与用平均后的隐向量计算一次 logits 等价。

$$
\frac{(W_a h_i^P+b_a)+(W_a h_i^D+b_a)}{2}
= W_a h_i^{\rm late}+b_a.
$$

实现保留两次 MAHS 采样、两次 SEI 调用和两次属性线性投影。门控读取平均后的隐向量，调号投影读取平均网格，DPGL 的非线性操作都在平均之后执行。与分工版相比，参数量、两次注意力计算以及检测器的设计保持一致。网格加法和字段选择仍有运算差异，不能由此推断实际推理耗时完全相等。这个对照能回答只增加一次事件交互是否足以解释收益。

新增的晚期均值与对调分工各训练一套补标源模型，再从各自的源模型做一次联合补标的 5 页混合微调。每一阶段核对训练图块的采样序列，5 页阶段进一步核对标签、坐标和休止符出现次数。固定与原对照相同的 0.25 阈值，两套源模型末步的源验证也选中了这个阈值。对照具体见 [routing.csv](routing.csv) 和 [routing_paired.csv](routing_paired.csv)。

## 4　谱首检索、音高语法和时值

**VSM** 先取谱表前 120 像素、纵向 $[28,100)$ 的区域，用 $1\times19$ 水平形态学开运算估计并减去谱线，截取正值后再用 $5\times5$ 高斯核平滑。对谱号取横向 $[4,33)$，调号取 $[32,99)$。每个支持谱表使用第一个有效非休止事件对应的谱号和调号标签。对查询窗左右移动最多 3 像素，各自取最大余弦相似度。

$$
s_j=\max_{\delta=-3,\ldots,3}\langle\widehat{q_\delta},\widehat{r_j}\rangle,\quad
v=\mathrm{clip}\!\left(\frac{\max_j s_j-0.42}{0.38},0,1\right)
\sum_{j\in\mathrm{Top5}}\frac{\exp(32s_j)}{\sum_{t\in\mathrm{Top5}}\exp(32s_t)} e_{y_j}.
$$

$e_{y_j}$ 为独热向量。相似度低时，检索的影响较小。对谱号得到 $v^c$，调号得到 $v^k$。50 页 HVSM 使用同一批支持谱表训练的 CNN+BiGRU，分别把其读出与检索向量按 $0.5/0.5$ 融合。再把两种提示加到音高分支的 logits 上。

$$
\tilde\ell^c=\ell^c+3.5v^c,\qquad
\tilde\ell^k=\ell^k+5v^k.
$$

`raw` 设置没有上述外部提示，但仍有冻结 DINOv2 的谱首特征。一次检索结果供同一谱表的全部图块和视图共用。VSM 并不修改候选坐标或时值字段。

**DPGL** 将候选网格行 $r$ 和每个谱号的基准自然音级 $b_c$ 组合。当前线距为 8，最下方谱线在 $y=80$，相邻自然音级间隔 4 像素。

$$
n_c=b_c+\mathrm{round}((80-4r)/4),\qquad l_c=n_c\bmod7.
$$

设 $T_{l,k,a}$ 为调号 $k$ 下字母 $l$ 的默认升降记号独热表。$k$ 在 15 个调号之间取值，$a$ 在降两音到升两音的 5 档之间取值。令 $p_c,p_k$ 分别是加入谱首提示后的 softmax 分布。对 15 种可能调号做边缘化，再与局部升降记号分布混合。

$$
\pi(a\mid c,r)=\sum_k p_k(k)T_{l_c,k,a},\quad
g_i=\sigma(w_g^\top h_i^P+b_g),
$$

$$
p(c,a\mid i)=p_c(c)\bigl[g_i\,p_{\rm local}(a)+(1-g_i)\,\pi(a\mid c,r_i)\bigr].
$$

这是原有的变音门控。任务分工没有增加一个新的混合门。对调版本中，音高相关量改由 CNN 支路产生。实现中把括号内的值下限设为 $10^{-8}$ 后取对数，再加谱号对数概率。最后从 $9\times5$ 个联合类别中选择概率最大的组合。若休止标志为真，音高记作 `R`。

**时值** 以四分音符为 1。类型编号 $t$ 从六十四分音符的 0 到倍全音符的 7，四分音符对应 4。每个附点增加前一次增量的一半，$d$ 个附点的倍率为 $\sum_{j=0}^{d}2^{-j}=2-2^{-d}$。把实际音符数和正常音符数分别记为 $a,b$。装饰音标志为 $z$。

$$
\tau=(1-z)\,2^{t-4}(2-2^{-d})\,\frac{b}{a}.
$$

普通八分音符为 $1/2$，三连音八分音符为 $(1/2)(2/3)=1/3$。程序使用有理数保存精确时值。`3:2` 和 `6:4` 两种比例在计分时给出相同时值。

## 5　训练信号和控制变量

热图正格点组成 $Y$，热图概率为 $p=\sigma(\ell)$，$N$ 为图块批次的标注事件数。$U$ 仅标记与正位置水平相邻的负格点。对这类负格点，正常负样本权重降到 0.15。原实现使用 softplus 计算等价的稳定形式。

$$
\mathcal L_{\rm det}=-\frac{1}{\max(1,N)}\sum_j
\left[Y_j(1-p_j)^2\log p_j+(1-Y_j-0.85U_j)p_j^2\log(1-p_j)\right].
$$

每个有效字段分别求交叉熵。下面的 $L_{\rm pitch}$ 是谱号与升降记号的联合交叉熵，使用前一节的联合分布。训练时不加 VSM 检索提示。调号辅助监督只用于调号已知的非休止事件。缺失字段在该项损失中跳过。

$$
\begin{aligned}
\mathcal L={}&\mathcal L_{\rm det}+0.45L_{\rm rest}+L_{\rm typ}
 +0.50L_{\rm dots}+0.28L_{\rm ratio}\\
 &+0.80L_{\rm clef}+0.18L_{\rm grace}
 +0.70L_{\rm pitch}+0.25L_{\rm key}.
\end{aligned}
$$

现代支路和 CNN 支路沿用同一损失定义。局部升降记号通过联合音高项训练。AdamW 使用余弦退火到初始学习率的 $1/12$，梯度范数上限为 5。源训练初始学习率 0.0015，微调初始学习率 0.00035。

### 5 页标注的四种适配方式

每组使用同样的 14 个目标谱系，独立从对应架构的 480 条源权重出发，取第 120 步。所有组都用相同的目标 VSM 库。

| `training` | 每步进入网络的目标图块 | 每步进入网络的源图块 | 有标签损失的源图块 | 用途 |
|---|---:|---:|---:|---|
| `target_only` | 24 | 0 | 0 | 原始全目标微调 |
| `target_six` | 6 | 0 | 0 | 检查少看目标图块的效果，批量也随之变小 |
| `unlabeled_replay` | 6 | 18 | 0 | 保留源图像对 BatchNorm 的影响，只对目标位置计算损失 |
| `source_replay` | 6 | 18 | 18 | 每个源域各 6 个图块，保留全部监督 |

两种新增对照为 `target_six` 和 `unlabeled_replay`，覆盖原 CNN、双路均值和双路分工。由历史混合采样器生成完整批次，在裁切、形态变换、亮度和噪声增强之后再选出目标图块。只用 6 块时，先筛选目标数据并重新编号。保留 18 块源图像时，前向使用整批图像，属性只查询目标位置，检测热图也只索引目标图块，避免把整块源图当作负样本。

新增六次独立配置中的目标图块、谱首特征、位置和标签共用同一份哈希。对历史混合训练可核验整段采样索引哈希、初始权重和首批完整损失，后者相差小于 $10^{-5}$。历史日志没有保存每个增强后像素的逐步指纹。只看 6 块与混合训练的差还包含批量大小及归一化差异。对比两种 24 块的混合设置可以进一步观察源监督的作用。源图在最初 1,200 步都曾用于有监督训练，`unlabeled_replay` 仅表示微调阶段关掉源标签损失。

## 6　多视图、节奏校正和输出

**四视图** 在同一条归一化谱表左侧分别补 0、49、98、147 像素。每次复用同一谱首特征和谱首提示，解码后减去相应偏移。这样同一音符会落在滑动窗口中的不同位置。按纵坐标分组，每组先处理高分候选。把候选归到距离组内首个候选横坐标不超过 6 像素的最近簇，每簇每个视图最多投一票。不同高度的和弦音分开。簇 $C$ 中的事件标签与置信分数为

$$
(\hat p,\hat\tau)=\arg\max_{p,\tau}\sum_{i\in C}q_i\,\mathbf 1[(p_i,\tau_i)=(p,\tau)],
\qquad \hat q=\frac{\sum_{i\in C}q_i}{4}.
$$

$q_i$ 是检测概率。标签选择使用同标签票数的概率和，置信度使用簇中所有候选的概率和。缺失视图贡献零。代表事件取获胜标签中最先加入的候选。最后使用 $\hat q\ge 0.25$ 筛选。这里多读了同一张谱，训练数据和权重都不变。

**节奏校正器 RhythmContext** 是额外的 50 页实验，输入为四视图 HVSM 筛选后的事件。只考虑非休止、非装饰、无附点的八分音符，且原比例为普通或三连音等价比例。邻近事件按横坐标分组，组内与首个事件相差最多 6 像素。取当前起音及左右各 8 个起音，不足的部分补零。跨谱表坐标按宽度比例换算。

每个起音用 32 维表征。14 维来自本谱表，包括前后间隔、间隔比、是否位于边界、和弦大小、休止比例、音符类型、附点和高度等。另 18 维来自另一谱表的同步关系、左右间距及最近起音的符号特征。特征中不输入目标的三连音比例、最终时值、声部或参考匹配结果。训练使用支持集标注的几何与类别构造窗口，推理使用模型预测，因此识别错误仍会向后传播。

$$
z_t=\mathrm{SiLU}(W_{32\to40}x_t+b),\quad
h_t=[\overrightarrow{\mathrm{GRU}}(z)_t\,\Vert\,\overleftarrow{\mathrm{GRU}}(z)_t],\quad
p=\sigma(w^\top\mathrm{LN}(h_{9})+b').
$$

每向隐层 32 维，取 17 步序列的中心状态。投影和分类前分别有 0.15、0.25 的 dropout。训练时对非中心位置按 0.06 概率遮蔽，使用原始和三份扰动窗口。用二元交叉熵训练 750 步，每步 64 个样本，AdamW 学习率从 0.002 余弦退火到 0.0001，权重衰减 0.02，梯度范数上限 3。总计 15,721 个参数。

$$
\hat\tau=
\begin{cases}
1/2 & p<0.25,\\
1/3 & p>0.75,\\
\tau & 0.25\le p\le 0.75.
\end{cases}
$$

只允许普通与三连音八分音符互换。事件顺序、数量、音高、坐标与置信度保持不变。开发集判据要求事件 F1 同时超过未校正和只撤销两组，$1/3$ 拍命中数至少保持原水平，且不含该时值的页面上误报数下降。

**输出** 按谱系导出事件列表和单小节 MusicXML。`events.json` 的每条事件以 `[confidence, pitch, duration, staff, x, y, attributes]` 保存。`staff` 从 0 开始，坐标基于归一化后的谱表图。`attributes` 按 `[rest, typ, dots, ratio, alter, clef, grace]` 排列。MusicXML 适配器将谱表编号转换为从 1 开始。未恢复真实的小节和声部划分时，事件正确也会产生序列编辑错误。

### 可选的合批推理

两个分支在同一组位置上取相同 MAHS 残差，所以可以只采样一次。将两套事件在批次维拼起来，为第二套事件的组号加上原组数。SEI 仍是两套互相隔离的注意力，使用同一次 GPU 调用。输出属性按原路由拆回。`PackedDualEventNet` 只在无梯度推理时走这条路径，训练仍走原实现。权重文件完全共用。性能和等价性范围见[实验报告](README_zh.md)。

## 7　训练时漏掉的休止符

### 为什么模型可能把休止符认成背景

训练时既需要 MusicXML 给出“这是什么”，也要把它放回输入图的某个格点。原有的横坐标映射用到小节宽度 $w_m$、事件的 `default-x` 字段 $a_i$ 和归一化谱表图的宽度 $W$。按小节顺序累加得到

$$
x_i=\frac{\sum_{m<m_i}w_m+a_i}{\sum_m w_m}(W-1)+0.56\times 8.
$$

原转换函数遇到缺失的 $a_i$ 就跳过。测试时这些可见休止符依然会计入参考答案。以 5 页训练谱为例，58 个可见休止符的坐标全部缺失。若它附近没有标注，热图就把这个区域作为普通负样本。设该格点预测为 $p$，忽略整批归一化和邻域权重，原损失项为 $-p^2\log(1-p)$，恢复中心后为 $-(1-p)^2\log p$。两者对 logit 的导数分别为

$$
\partial_\ell L_- =p^3-2p^2(1-p)\log(1-p)>0,\qquad
\partial_\ell L_+ =-(1-p)^3+2p(1-p)^2\log p<0 .
$$

因此，对同一个格点做梯度下降，原监督会压低候选分数，补回标注会提高分数。实际训练还改变了邻近格点的权重、整批事件数、属性监督和注意力候选，不能用这一个梯度项预测最终涨幅。

### 在训练图上恢复位置

1. **建立对应关系。** 在临时 MusicXML 中给事件按顺序分配唯一颜色，本地 MuseScore 输出 PDF。通过 PDF 文字的 RGB 反查事件序号和谱表，排除隐藏事件、缺失字形和无法确定真实时值的记录。重排版的 PDF 只用于定位，训练仍使用原图。GrandStaff-LMX 中一条节选未能渲染，保留该输入的原标签。
2. **用相邻符头估计坐标。** 对同谱表的同一组谱线，利用可定位的符头建立 PDF 横坐标 $u$ 和输入横坐标 $x$ 的锚点。休止符中心在相邻锚点之间时做线性插值。超出范围时按最近锚点 $(u_a,x_a)$ 外推 $x_a+8(u-u_a)/s$，其中 $s$ 为 PDF 里的谱线间距。纵向中心估计为 $64+8(v-v_{\rm mid})/s$。
3. **在原图核实。** 将重渲染的局部字形模板 $T$ 归一化到线距 8，在估计位置附近横向约 $\pm30$、纵向约 $\pm16$ 像素内，用去均值的归一化相关检索图块 $I_q$。

$$
\rho(q)=\frac{\langle I_q-\bar I_q,T-\bar T\rangle}
 {\lVert I_q-\bar I_q\rVert_2\lVert T-\bar T\rVert_2}.
$$

   OLiMPiC 取峰值至少 0.64，GrandStaff-LMX 另要求保留四位小数后的得分至少 0.80。遮掉峰值左右各 4、上下各 3 个位置后，原峰值须比剩余峰值高至少 0.05。只收录时值与 XML 的 `duration/divisions` 一致的事件。跳过已占用的谱表网格和原训练中没有标注的谱表。

4. **检查字形。** 以候选为中心取宽 20、高 32 的窗口 $C_i$，减去长度为 13 的水平形态学开运算结果并截去负值。按时值类型保留中间 14 列和中心上下各 $h_t$ 行。十六分、八分、四分、二分休止符分别取 $h_t=12,9,15,5$。令 $\phi_i$ 为裁切结果，构造归一化向量 $u_i$，用同类的其他候选检验它。

$$
u_i=\frac{\phi_i}{\max(\lVert\phi_i\rVert_2,10^{-7})},\quad
v_i=\sum_{j\ne i,\ t_j=t_i}u_j,\quad
s_i=\frac{u_i^\top v_i}{\max(\lVert v_i\rVert_2,10^{-7})}.
$$

   保留 $s_i\ge0.80$ 的候选，缺少同类参照时跳过。每档独立计算。5 页模型只用本档 14 个谱系的候选，零样本实验只用源库字形。模板相关和形状筛查都可能错，记录的是实际用于训练的估计位置数。

5. **处理 DoReMi 自带的框。** 有原生休止符框时直接使用框中心。原标注缺少谱表编号时按归一化纵向距离分配到最近谱表。只有每个谱表、每类时值的框数与可见 XML 数量一致才补标。若同类事件的附点或连音比不一致，相应字段用 $-1$ 跳过损失。Koželuh 的已有标签全部保留。
6. **保持训练输入不变。** 向原数组尾部追加 $[x,y,1,t,d,r,-1,-1,99,0]$。新增的休止符参与检测、休止分类、可用的时值字段和非装饰音监督。升降记号、谱号和调号损失不接收它们。保留原始 NPZ、谱表顺序、裁切采样索引、VSM 检索库及 CNN+BiGRU 权重。实际的采样哈希与模型哈希见 [rest_protocol.json](rest_protocol.json)。

### 三种对照

| 记录 | 源模型 | 微调时的源谱例 | 微调时的目标谱例 |
|---|---|---|---|
| `original` | 原标签 | 依原配方，混合时用原标签 | 原标签 |
| 零样本 `repaired` | 增加 910 处休止符位置 | 无微调 | 无 |
| 5 或 50 页 `repaired` | 原标签 | 混合训练保留原标签，仅目标训练不读源谱 | 增加 46 或 629 处休止符位置 |
| 5 页混合 `joint` | 增加 910 处休止符位置 | 同样增加 910 处 | 增加 46 处 |

对单个谱系分别统计带音高音符和休止符的时值匹配数。写成 $M=M_N+M_R$、$D_N=P_N+G_N$、$D_R=P_R+G_R$，其中 $P,G$ 分别为输出和参考数。报告分数按整个面板合并整数计数再计算。

$$
F_1=\frac{200(M_N+M_R)}{D_N+D_R}
=\frac{D_N}{D_N+D_R}F_{1,N}+\frac{D_R}{D_N+D_R}F_{1,R}.
$$

休止符没有音高，匹配仍要求同一谱系内的有理数时值完全相同。每个预测最多匹配一次。模型之间输出数量也会变，所以只看命中数差无法推出总 F1 的变化。

## 8　代码与结果索引

下列路径相对项目根目录。独立结果包里的三份复核脚本使用 Python 标准库和随附的匿名计数。重做网络训练和推理还依赖原工程、数据、历史缓存及模型权重。

| 内容 | 代码入口 |
|---|---|
| 输入、候选、MAHS、SEI、语法和损失 | `tools/staff_query_data.py`、`tools/staff_query_model.py` |
| 直接替换与窗口注意力 | `tools/eventnet_modern.py`、`tools/eventnet_window.py`、`tools/run_eventnet_modern_pilot.py` |
| 双路、均值对照、交换属性 | `tools/eventnet_dual.py`、`tools/eventnet_dual_control.py`、`tools/eventnet_attribute_swap.py` |
| 保留两次 SEI 的对照 | `tools/eventnet_late_mean.py`、`tools/eventnet_routing_fit.py`、`tools/eventnet_routing_eval.py` |
| 同源训练和分面板推理 | `tools/run_eventnet_dual.py`、`tools/evaluate_eventnet_dual.py`、`tools/eventnet_matched_views.py` |
| VSM、HVSM、四视图 | `tools/acl_ol_memory.py`、`tools/acl_ol_header_fusion.py`、`tools/acl_ol_shift_consensus.py` |
| 低标注混合、开发集、四视图、源标签对照 | `tools/eventnet_source_replay.py`、`tools/eventnet_replay_controls.py`、`tools/eventnet_replay_dev.py`、`tools/eventnet_five_views.py`、`tools/eventnet_target_exposure.py` |
| 节奏校正 | `tools/eventnet_rhythm_context.py`、`tools/eventnet_context_check.py`、`tools/apply_eventnet_context.py` |
| 可选推理与合批检查 | `tools/eventnet_predict_dual.py`、`tools/eventnet_packed.py`、`tools/verify_eventnet_packed.py` |
| 跨库与第三方模型 | `tools/eventnet_dual_domains.py`、`tools/eventnet_dual_fixed.py`、`tools/eventnet_dual_zeus.py` |
| 导出和本地复核 | `tools/export_eventnet_improvement.py`、`tools/render_eventnet_comparison.py`、[recount.py](recount.py) |
| 休止符位置恢复 | `tools/eventnet_rest_support.py`、`tools/eventnet_source_rests.py`、`tools/align_source_rests.py` |
| 分开训练与评测 | `tools/eventnet_source_rest_fit.py`、`tools/eventnet_source_rest_eval.py`、`tools/eventnet_rest_fit.py`、`tools/eventnet_rest_eval.py` |
| 两边同时补标与单图识别 | `tools/eventnet_joint_rests.py`、`tools/eventnet_predict_repaired.py` |
| 休止符计数导出与复核 | `tools/export_eventnet_rest.py`、[recount_rests.py](recount_rests.py) |
| 分工与晚期均值的计数导出和复核 | `tools/export_eventnet_routing.py`、[recount_routing.py](recount_routing.py) |
| 交互页、英文一页摘要与排版表 | `tools/render_eventnet_comparison.py`、`tools/check_eventnet_comparison.py`、`tools/build_eventnet_brief.py` |
