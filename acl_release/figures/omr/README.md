# 从五线谱图像到音符事件｜神经符号 OMR 方法图详解

**对应图**　(a) Overall Neuro-Symbolic OMR Framework · HVSM / SEI / MAHS / DPGL 版
**实现基准**　StaffOMR，`ACL` 分支，`0ff3620`。本文按 `acl_transfer.build('grammar', seed)` 和 OLiMPiC 谱首融合实验解释。以这个版本为准，其他实验开关另行标注。

![总图，左侧为输入与特征提取，中部为谱首记忆和候选建模，右侧为音高与时值解码](A_OMR_Full_v2.png)

## 0　读图时先抓住一个问题

同一个黑色符头落在最下面一条线上，在常见高音谱号下是 E4，在常见低音谱号下是 G2。若谱首有三个降号，且局部没有其他变化，高音谱表上的那个 E 通常要读作 E♭。局部图像可以告诉我们符头在哪里，却缺少决定音高的部分条件。这张图的主线，就是让**位置、谱首和局部记号在一个可训练的概率模型里相遇**。

识别对象是乐谱中的可见事件。每个事件要回答四个问题。它在哪里？它是音符还是休止符？若是音符，写的是什么音高？它持续多久？一张图中多个事件可以同时发生，相同音高和时值也可以出现多次。输出保留重复项。

### 0.1　只拿到这份 Markdown 时怎样还原整张图

```text
原页或已裁好的谱系图像 I
  └─ 找五线谱 → 按谱表归一化 S，保留整条谱表的左端
       ├─ 谱首 128×160 → 冻结 DINOv2-S → 8 个谱首 token H ──────┐
       ├─ 图块 128×256 → CNN + 谱线相位调制 → 局部与粗尺度特征 ─┴→ Cross-Attn
       │                                                        ↓
       │                                             80 通道融合特征 F
       │                                              ├─ 热图 → 候选坐标
       │                                              ├─ 在候选坐标取事件向量 e
       │                                              └─ 在同一坐标取调号分数 k
       ├─ 同一图块 → 浅层 CNN → 以候选为锚采 15 点 → 80 维局部残差 ─┐
       │                                                         ↓
       │                                  e + 局部残差 → SEI 两层 → 事件向量 z
       │                                               ├─ 谱号、局部变音、门值
       │                                               └─ 休止、类型、附点、连音、装饰音
       └─ 同一谱表左端 → HVSM ─┬─ CNN + BiGRU → 学习式证据
                              └─ 支持库分区检索 → 相似度加权票
                                       ↓ 两路分别融合谱号证据和调号证据
                         加到 EventNet 的谱号分数和调号分数上
                                       ↓
               DPGL：纵坐标 + 候选谱号 → 音名字母 → 查调号规则 → 与局部变音混合
                                       ↓
                       联合音高 + 时值 + 休止状态 → 事件列表 → MusicXML / LMX
```

**阅读路线**　§1–2 建立坐标与监督。§3–5 从输入得到候选。§6–7 解释蓝、绿模块。§8 解释紫色模块。§9–10 解释黄色与灰色模块。§11–13 展开反向传播、训练、推理和评测。§14 跟踪一次实际预测。§15–16 解释可选改进、消融和源码入口。文末附可直接给讲解者的提问提纲。图片为辅助材料，单独阅读本文也具备所需定义。

### 0.2　图中的箭头与代码约定

| 图中元素 | 按当前执行路径阅读 | 容易误解的细节 |
|---|---|---|
| 左侧三条线 | 同一条规范化谱表派生不同输入 | 先得到谱表几何，再截谱首和图块。HVSM 的 Query Header 与 DINO 共享来源，裁剪尺寸不同 |
| 雪花、火焰 | 雪花表示主任务期间冻结。火焰表示该模块有可训练部分 | EventNet 和谱首读头分阶段训练，检索库靠存储构建 |
| `High-Res Extraction` | 当前 `aligned_native=True` 让浅支路用同一个 1× 图块，特征步长为 2，主网为 4 | 细网格的空间采样密度更高。此配置没有额外读取 2× 原始扫描图 |
| 蓝色 MAHS、绿色 SEI 和圆圈 C | 图例 C 表示拼接。执行时先浅层卷积，再局部采样、展平、投影，与候选逐元素相加，之后进 SEI | 实际有拼接的地方包括多尺度视觉特征、视觉与谱首上下文、注意力多头。MAHS/SEI 接口是 80 维残差 |
| `EventNet Clef & Key Logits` | 谱号来自 SEI 更新后的事件向量。调号来自融合图上的单独卷积头，在候选位置读取 | 图上合并画成一条线，两者来源不同 |
| 紫色 Fusion、白色加号、黄色 Gate | 依次是两路谱首证据融合、修正原始 logits、局部变音与规则先验混合 | 黄色门由模型学习。另做过的 HVSM 置信度门是可选实验，两者不共用参数 |
| 灰色框与右下角损失 | 当前 EventNet 共享一组 80→41 卷积属性头预测 rest/type/dots/ratio/alter/clef/grace，并有一个独立 key head；没有额外的自回归、measure-state 或独立 Rhythm RNN head。MusicXML 由程序导出。训练对热图和多个属性计算损失 | 图中三个损失是概括。§11 给出精确权重与掩码。XML 文本没有回传梯度 |

## 1　符号、单位与维度

统一按 `batch × channel × height × width` 写图像张量。序列用 `batch × length × channel`。下文大多用行向量写投影，代码里的 `Linear` 权重按输出维在前存储，数学式相当于使用它的转置。图像索引先行后列，几何坐标先横后纵。

| 记号 | 含义和取值 |
|---|---|
| $I,S,X$ | 输入灰度图、规范化整条谱表、网络图块。$S$ 的高为 128，宽 $W$ 可变 |
| $B,N,N_b$ | 当前图块批量、所有图块的候选总数、第 $b$ 块中的候选数 |
| $x,y$ | 谱表像素位置，右为正、下为正。$u,r$ 分别为步长 4 网格的列、行 |
| $H,F,U$ | 冻结谱首记忆、融合特征图、浅层细网格特征图 |
| $e_i,z_i$ | 第 $i$ 个候选的初始向量和 SEI 之后的向量，均为 80 维 |
| $c,k,a$ | 谱号类别索引 0…8，带符号调号 −7…7，变音位移 −2…2。数组下标分别为 $c,k+7,a+2$ |
| $t,d,j,g$ | 基本时值类别、附点数、连音比类别、装饰音标志。$g_i^{\rm loc}$ 专指 DPGL 的连续门值 |
| $\ell,o,P,D$ | 音名字母索引、八度、书写音高、以四分音符为 1 的有理数时值 |
| staff / system / page | 一组五条线 / 同一行共同演奏的一个或多个谱表 / 含若干谱系的原页。单个 system 可以有高、低音两个 staff |

核心张量形状可以沿下表逐项检查。$N$ 包括推理时尚未做最终置信度筛选的峰。

| 环节 | 形状 | 维度的来源 |
|---|---|---|
| 图块与谱首记忆 | `B×1×128×256`，`B×8×384` | 同一谱表切出的各块复用其谱首 |
| 主干 / 粗尺度 | `B×40×32×64`，`B×48×16×32` | 分别缩小 4 倍和 8 倍 |
| 多尺度 / 交叉注意力 | `B×88×32×64`，`B×2048×8` | 40+48 个通道，2048 个位置各看 8 个记忆向量 |
| 融合 / 热图 | `B×80×32×64`，`B×32×64` | 120 通道卷积压缩到 80，再投影为 1 |
| MAHS | `B×16×64×128 → N×16×15 → N×240 → N×80` | 浅层特征、15 点采样、展平、投影 |
| SEI | `N×80 → B×Nmax×80 → N×80` | 每块内部填充、注意力、还原顺序 |
| 事件属性 / 调号 / 门 | `N×41`，`N×15`，`N×1` | 41 为七个属性头的总宽度，另有调号和门 |
| DPGL | `N×7×5 → N×9×5 → N×45` | 先按字母，再按谱号取条件分布，最后展平联合类别 |

### 1.1　基础算子和概率记号

对分数向量 $v$，定义 $\sigma(x)=1/(1+e^{-x})$，$\operatorname{SiLU}(x)=x\sigma(x)$，$\operatorname{GELU}(x)=x\Phi(x)$，其中 $\Phi$ 是标准正态分布函数。softmax 将分数转成和为 1 的概率。减去最大值可以防止指数溢出，共同因子在分子分母中抵消。

$$
p_i=\frac{\exp(v_i-m)}{\sum_j\exp(v_j-m)},\quad m=\max_j v_j,\qquad
\log p_i=v_i-\log\sum_j e^{v_j}.
$$

从商法则得到 $\partial p_i/\partial v_j=p_i(\mathbf 1[i=j]-p_j)$。真实类为 $y$ 时，交叉熵 $-\log p_y$ 对 $v_j$ 的梯度为 $p_j-\mathbf 1[j=y]$。后文的分类头、检索投票和注意力都用到归一化，三者分别沿类别、邻居和键的位置求和。

## 2　输入与监督如何进入同一个坐标系

### 2.1　从灰度图中定位谱表

`staff_query_data.strips` 读入 8 位灰度图 $G$。通常取墨迹强度 $I=255-G$，使空白接近 0。打开纸色校正且灰度第 75 百分位低于 245 时，用标准差 8 的高斯模糊估计纸色，取下式并转为八位整数。

$$
I=\operatorname{clip}\big(3.6\,[\operatorname{GaussianBlur}_{8}(G)-G-6],0,255\big).
$$

一条水平谱线在很多列上都有墨迹。把横向宽度 $W_0$ 积分压缩成行剖面 $h(y)=\sum_x I(y,x)/(255W_0)$。候选峰的最小间距为 3 像素，最低峰高为 $\max(0.035,\min(0.25,0.22\max h))$。枚举上、下峰 $y_t,y_b$，要求 $18<y_b-y_t<180$。五条线之间有四个间隔，所以

$$
s=\frac{y_b-y_t}{4},\quad q_j=y_t+js,\quad
l_j=\arg\min_{l\in\mathcal P}|l-q_j|,\quad j=0,\ldots,4.
$$

$\mathcal P$ 是全部峰位置。若五个 $l_j$ 有重复或归一化残差 $\rho=\max_j|l_j-q_j|/s>0.22$，丢弃。其余候选的分数为

$$
A=\min_j h(l_j)+\frac{1}{2}\operatorname{mean}_j h(l_j)-0.65\rho.
$$

最弱线项抑制只包含一两条强横线的组合，平均项偏好整体显著的谱表，最后一项惩罚不等距。按分数降序做不重叠选择，候选上下各延展一个自身线距后须避开已选组。选出第一组后，分数低于 $\max(0.075,0.17A_{\max})$ 时停止。最后按从上到下排序。若没有合法的五线组，定位返回空列表。

### 2.2　仿射规范化与逆变换

在五条线上取逐列墨迹均值，用宽 41 的水平盒滤波平滑。取超过 $\max(35,0.5\max h_x)$ 的首、末列 $L,R$，没有命中则退回整行宽度。用 $m=\operatorname{mean}(l_0,\ldots,l_4)$ 表示中线估计。令 $\alpha=8/s$，就能把实测线距 $s$ 统一到 8 像素。为了让左边界去到 0、中线去到 64，求解平移量得到

$$
\begin{bmatrix}x\\y\end{bmatrix}=
\begin{bmatrix}\alpha&0&-\alpha L\\0&\alpha&64-\alpha m\end{bmatrix}
\begin{bmatrix}x_0\\y_0\\1\end{bmatrix},\qquad
W=\max(32,\operatorname{round}((R-L)\alpha)+1).
$$

输出高度固定为 128。名义五线纵坐标依次为 48、56、64、72、80。对应图块之外的原图位置可由 $x_0=L+x/\alpha$ 与 $y_0=m+(y-64)/\alpha$ 恢复。OLiMPiC 扩展路径使用 `strips(image, True, False, True)`，最后一个参数表示返回几何量。若另开 `track_lines`，每隔 32 列在局部宽约 57 的窗口内寻找 −7 至 +7 像素的最佳垂直偏移，以五线行强度之和减 $2|\delta|$ 打分，插值得 $\delta(x)$。此时逆变换的纵坐标分子改为 $y+\delta(x)-64$。

### 2.3　从 MusicXML 派生训练标签

以下描述 OLiMPiC 支持样本的 `derive(..., visible_only=True)`。预测时从图像获得候选，参考 XML 只用于训练或事后计分。不同来源的坐标缓存有各自的数据适配程序。

1. 读第一个 part 的小节宽度 $w_m$ 与谱表数量。宽度总和非正或谱表数量与图像检测不一致时，这条生成路径返回空标签。没有 `default-x`、不可见、超界或时值类型未知的对象会跳过。
2. 依据 `divisions`、`duration`、`backup`、`forward` 维护音乐时间。和弦中的音继承和弦起点，装饰音不推进游标。按各声部回退后的实际起点选择该谱表上最后生效的谱号，跨小节继承。第一、第二谱表默认底线编号为 30、18。
3. 用从 C 开始的七音级编号 $n=7o+\ell$。参考音 G4、F3、C4 的编号为 32、24、28。谱号所在的第 $l$ 线从底部起数，离底线有 $2(l-1)$ 个线间半步。加上八度标记 $v$ 得底线编号 $b= n_{\rm ref}-2(l-1)+7v$。
4. 设当前音在第 $m$ 小节内的排版坐标为 $x_{\rm xml}$，则

$$
x=\frac{\sum_{j<m}w_j+x_{\rm xml}}{\sum_j w_j}(W-1)+0.56\cdot8,
\qquad y=80-4(n-b).
$$

横向偏置 4.48 像素是实现中的校正量。纵向每高一个音级就上移半个线距。休止符取 `display-step` 与 `display-octave` 的显示位置，缺省用 $b+4$，即中线。变音改变半音值，但不改变同音名字母的纵坐标。

每行原始标签是 `[x,y,rest,type,dots,ratio,alter_index,base,key,grace]`。`alter_index` 是 XML 的实际变音值加 2 后截到 0…4。`base` 保存底线编号，`key` 保存有符号五度数。训练时才改成类别索引。无效类别用 −1 屏蔽，未知调号也可能先以 99 作哨兵。休止符的变音字段占位为 2，其联合音高损失被屏蔽。

## 3　谱首编码：冻结 DINOv2-S 与八个记忆 token

> **三种谱首裁剪不可混淆。** DINO 用顶部 128×160 零填充画布；读头用 `[16:112, :128]`（96×128）；VSM 描述符从 `[28:100, :120]` 取 72×120 后滤线。它们对应不同目标：dense visual context、CNN+BiGRU 分类、纹理检索。

图中的雪花表示主任务训练过程中，谱首编码器不反向传播，不从随机初始化重新学视觉表示。源码 `Headers` 读取本机缓存的 `facebook/dinov2-small` Transformer，最后隐层宽度 384、12 个 Transformer block、6 个注意力头、patch size 14。图块主干和谱首编码器是两条用途不同的视觉路径：主干定位每个音符；谱首编码告诉主干和解码器符号语境。

### 3.1　输入方向、缩放与归一化

`staff_query_model.header` 建立 $128\times160$ 的零填充画布，复制规范化谱表最左侧至多 160 列。空白填充在 ink 图中是 0。DINO 输入再取 $1-I$，所以底色是白、墨迹是黑，和自然图片的亮度方向相同。双线性缩放到 $140\times168$。DINO 每 patch 有 $14\times14$ 像素，所以恰好得到 $10\times12=120$ 个 patch token，另有一个 CLS token。三通道标准化为

$$
\tilde x_{cuv}=\frac{x_{cuv}-\mu_c}{\sigma_c},\quad
\boldsymbol\mu=(.485,.456,.406),\quad
\boldsymbol\sigma=(.229,.224,.225).
$$

### 3.2　patch token 到 $H\in\mathbb R^{8\times384}$

移除 CLS，恢复 patch 网格 $T\in\mathbb R^{10\times12\times384}$。把 token 维移到通道维，执行自适应平均池化至 $2\times4$，每个格子平均覆盖原 patch 网格上的局部区域。于是

$$
H=\operatorname{reshape}_{8\times384}
\left[\operatorname{AdaptiveAvgPool}_{2\times4}(T)\right].
$$

8 个记忆 token 保留相对粗粒度的二维谱首位置，不把整个 header 压成一个平均向量。主 EventNet 做 cross-attention 时每个空间位置有 8 个可读记忆格子。HSV M 的 CNN+BiGRU reader 使用不同裁剪和处理；**不要把它的灰度画布与 DINO 画布混成同一个预处理**。DINO header 是 $128\times160\to140\times168$；BiGRU crop 是 `im[16:112, :128]`，即放入零填充 $96\times128$ 画布；训练时再施加小幅 affine augmentation。

## 4　EventNet 图像主干与谱相位调制

目标为同时估计符头/事件位置和事件属性的轻量卷积网络。当前 grammar 配置打开 `phase_film=True, sparse_events=True, pitch_grammar=True, aligned_native=True`，关闭 `anisotropic, causal_scan, style_film, staff_context, rhythm_residual`。

### 4.1　二维小卷积和多尺度特征

主路径图块 $X\in\mathbb R^{B\times1\times128\times256}$。通用层 `layer(c_1,c_2,k,s,d)` 的定义是无 bias 卷积、BatchNorm、SiLU，卷积 padding 为 $\lfloor k/2\rfloor d$：

$$
\operatorname{layer}(x)=\operatorname{SiLU}(\operatorname{BN}(W*x)).
$$

卷积输出尺寸按下式计算（高度和宽度分别套用）：

$$
L_{out}=\left\lfloor\frac{L_{in}+2p-d(k-1)-1}{s}+1\right\rfloor.
$$

其中 $p$ 为 padding、$d$ 为 dilation、$k$ 为核宽/高、$s$ 为 stride。第一层 $k=5,p=2,s=2$ 将 128×256 变 64×128；第三层 $k=3,p=1,s=2$ 将 64×128 变 32×64。于是三段 `visual` 把宽高各缩小两次：

$$
1\times128\times256\to16\times64\times128\to24\times64\times128
\to40\times32\times64.
$$

第一层卷积核 $5\times5$、步长 2；中间层 $3\times3$、步长 1；第三层 $3\times3$、步长 2。即主要特征格每格覆盖 $4\times4$ 规范化像素。若 $X_{0}$ 表示 40 通道输出，局部支路有三次 40 通道卷积，其中一层膨胀率为 2。残差式定义为

$$
G=X_0+\operatorname{LocalCNN}(X_0),
$$

然后另一路以 $3\times3$、步长 2 的卷积降为 $48\times16\times32$，接两个 48 通道膨胀率 2 卷积，取较宽上下文。双线性插值回 $32\times64$ 后拼接：

$$
V=\operatorname{Concat}(G,\operatorname{Up}(C))
\in\mathbb R^{B\times88\times32\times64}.
$$

这里 $V$ 同时包含本地笔画与较大邻域形状，通道为 $40+48=88$。插值只改变网格密度，不学习参数。

### 4.2　Phase-FiLM：用规范化谱位直接调制特征

只把像素位置当作额外输入通道，会要求后续卷积自己学“同一图形出现在不同谱位时怎么改变音高”。Phase-FiLM 在局部卷积前为每一特征行构造连续音位坐标。行索引 $r=0,\ldots,31$ 对应主干的步长 4 网格，图像的五线中线是像素 $y=64$，标准线距是 8。源码中

$$
u_r=\frac{4r-64}{8},\qquad
\phi_r=\left[\frac{u_r}{8},\sin(2\pi u_r),\cos(2\pi u_r),
\sin(\pi u_r),\cos(\pi u_r)\right].
$$

将 $u_r$ 视为按五线线距量出的相对垂直位置。五个坐标分量通过共享 MLP 变换：

$$
[\gamma_r,\beta_r]=W_2\,\operatorname{SiLU}(W_1\phi_r+b_1)+b_2,
\quad W_1:5\to64,\quad W_2:64\to80,
$$

并拆成两个 40 维向量。逐行、逐通道施加特征仿射变换：

$$
G_{bcrx}=G^{(0)}_{bcrx}(1+\gamma_{rc})+\beta_{rc}.
$$

$W_2,b_2$ 零初始化，所以刚初始化时 $\gamma=\beta=0$，该模块从恒等变换开始；这避免随机位置调制破坏已经可用的纹理特征。随着梯度更新，特定谱位可选择放大、衰减、平移对应通道的响应。$\sin(\pi u_r)$ 与 $\sin(2\pi u_r)$ 两个周期同时提供线位和线/间交替的相位线索。

注意：当前开关虽然在主干启用了 `phase_film`，**这份跨域训练表未提供 Phase-FiLM 单独有/无的配对消融**。可精确说“模型包含此结构”，暂不能说它独自造成多少分数提升。`style_film` 也存在于类中，但当前 `grammar` arm 关闭它。

## 5　冻结谱首记忆与 Cross-Attn 细节

主干特征的 2048 个空间位置各自查询 8 个 header token。数学上是 cross-attention，不是两条特征图直接拼接，也不是一个全局 CLS 分类器。源码用同一个经线性层投影的谱首表示兼作 key 与 value。

对位置 $p=(r,x)$：

$$
q_p=W_q V_p+b_q\in\mathbb R^{32},\qquad
m_j=W_mH_j+b_m\in\mathbb R^{32},\quad j=1,\ldots,8,
$$

$$
a_{pj}=\frac{q_p^\top m_j}{\sqrt{32}},\quad
\alpha_{pj}=\frac{e^{a_{pj}}}{\sum_{t=1}^8e^{a_{pt}}},\quad
c_p=\sum_{j=1}^8\alpha_{pj}m_j.
$$

缩放因子是维度 $d_k$ 的平方根。若每个 $q,m$ 分量零均值、方差约 1，点积有 32 项、方差约 32；除以 $\sqrt{32}$ 使分数标准差接近 1，避免 softmax 过早饱和。导数为

$$
\frac{\partial\alpha_{pj}}{\partial a_{pt}}=\alpha_{pj}(\mathbf1[j=t]-\alpha_{pt}),
$$

故更相关记忆获得更大读取权重，误差信号也会回传至 $W_q,W_m$ 以及非冻结的 EventNet 特征。DINO 本身没有梯度。

若不开 Phase-FiLM，源码还会将从 −1 到 +1 的纵坐标 $s_r$ 作为第 121 通道：

$$
F=\operatorname{layer}_{120\to80}([V;c;s]).
$$

当前打开 Phase-FiLM，位置已进入特征调制，因此 $s$ 通道省略：

$$
F=\operatorname{layer}_{120\to80}([V;c])\in\mathbb R^{B\times80\times32\times64}.
$$

输出 $F$ 既作为检测热图来源，也作为后续候选位置特征来源。它不仅把 header “拼在网络旁边”：谱首记忆被按空间位置逐点读取。

## 6　热图、候选音符和训练时困难负例

### 6.1　位置输出与离散候选

$1\times1$ 卷积给每个网格位置一个检测 logit：

$$
z_{brx}=w_{\rm heat}^{\top}F_{b,:,r,x}+b_{\rm heat},\qquad
p_{brx}=\sigma(z_{brx}).
$$

bias 初始化为 −3，因而初始背景概率低。推理阶段从 $p$ 中保留水平方向宽 5 网格（20 px）的局部极大值并要求 $p>0.06$；每个 256 px tile 两端各 8 个网格（32 px）关闭，以避免卷积填充边界伪峰。最终阈值另为 $t=0.25$：**0.06 是生成候选的低门槛，0.25 是最终接纳事件的阈值，两者用途不同**。训练验证在离散集合 $\{.08,.12,.18,.25,.35,.45,.55,.65,.75\}$ 选阈值；该 OLiMPiC 协议三个种子选出的阈值均为 .25。目标适配时沿用源验证选出的阈值。

tile 宽 256，主干 stride 4 得 64 列。相邻 tile 起点差 $256-64=192$ px，左侧补 32 px。映回整行的候选横坐标为

$$
x_{\rm staff}=192k+4u-32,
$$

其中 $k$ 为 tile 编号、$u$ 为 tile 内列。丢弃越过整行边界的候选。

### 6.2　热图正负损失的来由

把真值符头中心落到唯一网格位置，构造 $y_{brx}\in\{0,1\}$。两种误差都很重要：正样本很少，普通二分类交叉熵容易让大量空白占主导；附近的网格又可能由于离散化与标注误差接近真实中心。因此采用聚焦因子 $(1-p)^2$ 或 $p^2$，并对真实中心左右一个 cell 的邻格降低负样本惩罚。

$$
n_{brx}=\operatorname{MaxPool}_{1\times3}(y)_{brx}-y_{brx},\qquad
w^-_{brx}=1-y_{brx}-0.85n_{brx}.
$$

对单个预测，正样本项是 $L^+=-(1-p)^2\log p$，负样本项是 $L^-=-w^-p^2\log(1-p)$。softplus 恒等式 $\operatorname{softplus}(-z)=-\log\sigma(z)$、$\operatorname{softplus}(z)=-\log(1-\sigma(z))$ 给出数值稳定的源码写法：

$$
L_{\rm heat}=\frac{1}{\max(1,N_+)}\sum_{b,r,x}
\left[\operatorname{softplus}(-z)(1-p)^2y+
\operatorname{softplus}(z)p^2(1-y-0.85n)\right],
\quad N_+=\sum y.
$$

用 $dp/dz=p(1-p)$ 可得正类 logit 梯度：

$$
\frac{dL^+}{dz}=-(1-p)^2[(1-p)-2p\log p],
$$

负类梯度为

$$
\frac{dL^-}{dz}=w^-p^2[p-2(1-p)\log(1-p)].
$$

困难正例和困难负例具有较大损失；已经容易的背景位置被平方因子压低。相邻格只把负惩罚乘 0.15，并不另建额外正标签。

### 6.3　候选向量监督和困难负例

训练标签位置作为候选查询。推理只用检测峰。在开启 `staff_context` 的其他实验中，代码还会把高置信、非局部峰、远离真值的最多 32 个负候选放入关系模块作上下文；但**当前 ACL grammar arm 的 `staff_context=False`**，不要把那段可选 hard-negative 机制写成本实验一定执行的路径。

当前训练的属性前向把真值坐标 `idx` 传给 `event_attributes`，所以每一条带标注的真值事件都有确定特征。batch 随机从谱表条目抽样，每步 24 个 256 px 图块；随机模糊（概率 .35，$\sigma\in[.25,.85]$）、形态膨胀/腐蚀（概率 .2）、亮度乘数 [.65,1.25] 和标准差 .025 的高斯噪声做输入增强。局部音符坐标按四倍网格下采样和图块起点平移映射。

## 7　MAHS：以预测符头为锚的局部高密度采样

MAHS 展开为 **Musically-Anchored Sampling**。锚点是当前候选坐标，不是手工给整张图画的固定网格。目标是补回 stride 4 特征格中易丢失的符头边缘笔画，同时限制计算在已找到的事件附近。

### 7.1　同一输入上的 stride-2 浅层细网格

grammar arm 将同一个规范化图块 $X$ 送入单层浅 CNN，卷积核 $3\times3$、stride 2、输出 16 通道并做 BN+SiLU：

$$
U=\operatorname{SiLU}(\operatorname{BN}(\operatorname{Conv}_{3,\;s=2}(X)))
\in\mathbb R^{B\times16\times64\times128}.
$$

U 的空间格每 2 个输入像素一步；主干 F 每 4 个输入像素一步。因此两者有同一规范化坐标但采样密度不同。图中 “High-Res” 是**特征格分辨率更密的示意**。在当前这批权重中 `aligned_native=True`，传进 native stem 的是同一张 128×256 训练/推理图块，**不是另外裁一张未经下采样的 2×扫描图**。如果启用 `original_staff_pixels`，原图 residual 才是另一种配置，本图所列 ACL OLiMPiC 主结果没有打开它。

### 7.2　15 个锚定点、双线性插值与投影

事件网格坐标为 $(u_i,r_i)$。定义横向五点、纵向三点：

$$
\Delta_x\in\{-12,-6,0,6,12\},\quad
\Delta_y\in\{-6,0,6\},\quad \mathcal G=\Delta_x\times\Delta_y.
$$

二者单位是**输入规范化像素**，不是特征格。转成 stride-2 特征图坐标：

$$
\xi_{i,ab}=2u_i+\frac{\Delta_{x,a}}2,\qquad
\eta_{i,ab}=2r_i+\frac{\Delta_{y,b}}2.
$$

以图特征尺寸 $W_U,H_U$ 归一化至 `grid_sample` 的 $[-1,1]$ 坐标：

$$
g^x=\frac{2\xi}{W_U-1}-1,\qquad
g^y=\frac{2\eta}{H_U-1}-1.
$$

四个相邻网格特征按双线性系数组合，边界外补零，得到 $v_{i,ab}\in\mathbb R^{16}$。按固定 y-major 顺序串接 15 个向量，再作线性投影和 SiLU：

$$
s_i=W_s[v_{i,ab}]_{15\times16}+b_s\in\mathbb R^{80},\qquad
f_i^{(0)}=F_{b_i,:,r_i,u_i}+s_i.
$$

$W_s$ 为 $80\times240$，且权重、bias 均零初始化。新分支在初始时 $s_i=0$，不会一开始随机扰乱预训练/已有主干表征；学出有效笔画模板后，它才成为非零残差。这是一种跨分辨率的锚定特征采样，不是用 MAHS 自己预测新的候选坐标。

对左侧那个高分辨率图例，可把 15 点想作 3 行 5 列：中间点在候选中心，其他点取局部符头轮廓。训练监督仍通过候选分类的交叉熵回传到浅 CNN 与投影层；采样坐标不学习。

## 8　SEI：每个 tile 内候选事件的稀疏自注意力

**Sparse Event Self-Attention** 只对已经提议出的候选事件建注意力序列，背景中成千上万无关像素不进入事件 Q/K/V。它不是整页旋律 Transformer，也不直接读五线谱小节顺序。当前 grammar arm 的 `SparseEventInteraction(channels=80, heads=4, depth=2)`：每头宽度 20，两层，tile 内逐组处理。对同一个 tile 中的候选数 $N_b$，按 batch 打包到 $N_{\max}$ 并以零向量填充，保存有效位掩码。

### 8.1　四头 QKV 与相对位置偏置

线性映射先给每个候选一个 80 维输入，再生成 $Q,K,V$：

$$
[q_i,k_i,v_i]=W_{qkv}f_i+b_{qkv}\in\mathbb R^{3\cdot80},
$$

reshape 成 4 个头，每头 $d_h=80/4=20$。对于 query 事件 $i$ 与 key 事件 $j$，源码把水平差截到 $[-16,16]$ 个主网格 cell、垂直差截到 $[-8,8]$ cell，用可学习 embedding 各自给每头一个 scalar：

$$
\delta^x_{ij}=\operatorname{clip}(u_i-u_j,-16,16),\qquad
\delta^y_{ij}=\operatorname{clip}(r_i-r_j,-8,8),
$$

$$
b^h_{ij}=E^x_h[\delta^x_{ij}+16]+E^y_h[\delta^y_{ij}+8],
$$

$$
a^h_{ij}=\frac{(q_i^h)^\top k_j^h}{\sqrt{20}}+b^h_{ij},\quad
\alpha^h_{ij}=\operatorname{softmax}_{j\in\text{valid}}(a^h_{ij}),\quad
o_i^h=\sum_{j\in\text{valid}}\alpha^h_{ij}v_j^h.
$$

偏置不是说“水平越近必须越注意”，而是让模型从训练数据学习每种相对位移是否常有帮助。当前配置 `confidence=None`，所以**图里的 SEI 注意力不把候选检测置信度额外加进 logits**；另一个 staff-context 实验会加 $\log\max(c_j,.06)$，不是这次默认路径。padding key 被赋 $-\infty$，softmax 为其给零权重。打包时首个占位槽固定置有效位，以避免全空行对 softmax 做非法归一化；在真实预测块中仍有候选事件。

### 8.2　残差、LayerNorm 与 FFN

四头输出拼为 80 维，经输出投影 $W_o$，先做注意力残差和 LayerNorm，再通过扩维 FFN 和第二个残差：

$$
\tilde f_i=\operatorname{LN}_1(f_i+W_o[o_i^1;\ldots;o_i^4]),
$$

$$
\operatorname{FFN}(x)=W_2\,\operatorname{GELU}(W_1x+b_1)+b_2,
\quad W_1:80\to160,\quad W_2:160\to80,
$$

$$
f_i'=\operatorname{LN}_2(\tilde f_i+\operatorname{FFN}(\tilde f_i)).
$$

第二层将 $f'$ 重复以上过程，得到 $z_i\in\mathbb R^{80}$。把它还原到候选原顺序。关系上下文可以让视觉上相似的笔画在相对位置帮助分类，分类头由 $z_i$ 而不是 $F$ 的单像素向量产生。

> **图示对照**　绿色模块画成从 Event Heatmap 得到 Candidate Tokens，再形成 Q/K/V。就数学模块而言没错；但代码实现是在真值监督位置或推理峰值位置取得 MAHS 特征，然后做 SEI。它是每个 256 px tile 的候选集合，并非整页所有 staff 放入同一个注意力层。当前图中两个模块的箭头为总览，实际本配置的数据依赖是 MAHS → SEI → 属性头；检测热图确定候选坐标。

## 9　七个属性头与音高的离散化

经过 SEI，每条候选产生 41 个原始分数：

$$
2_{\rm rest}+8_{\rm type}+4_{\rm dots}+11_{\rm ratio}
+5_{\rm alter}+9_{\rm clef}+2_{\rm grace}=41.
$$

每组分别 softmax，得到休止符、本体类型、附点、连音比、半音变音、谱号、装饰音的类别概率或 logits。它们并非所有类别都有语义上相等概率：例如附点类别仅覆盖 0–3；ratio 的 11 个值来自实现表 `RATIOS`，不是连续回归。调号头额外从融合图 $F$ 上用 $1\times1$ 卷积得到 15 个五度数 logit，不由 SEI 输出。

常用编码为：

| 变量 | 类索引 → 含义 |
|---|---|
| clef | 0…8 → `CLEF_BASES=[30,18,24,22,37,11,23,25,26]`，分别映射底线 E4、G2、F3、D3、E5、G1、E3、G3、A3；它编码谱号与高/低八度变体，不是直接按谱号名字排列的标签 |
| key | 0…14 → $k=-7,\ldots,0,\ldots,+7$ 个五度。负数为降号调，正数为升号调 |
| alter | 0…4 → $a=-2,-1,0,+1,+2$ 个半音 |
| letter | $\ell=0\ldots6$ → C,D,E,F,G,A,B |
| ratio | index into `RATIOS=[(1,1),(3,2),(5,4),(6,4),(7,4),(9,8),(17,16),(2,3),(4,3),(7,8),(5,6)]` |
| type | 0…7 → 64 分、32 分、16 分、8 分、四分、二分、全音符、double whole (breve) |

## 10　DPGL：可微音高语法先验和联合音高分布

### 10.1　从行坐标到谱内音名

图像点 $y$ 向下增加。五线线距经归一化为 8 px，每隔半条线间距 4 px 变一个 diatonic step。在高度 128、中心中线 $MID=64$、半线距 $SPACE/2=4$ 下

$$
s(y)=\operatorname{round}\left(\frac{64+16-y}{4}\right)=\operatorname{round}\frac{80-y}{4}.
$$

当 $y=80$（底线）时 $s=0$；向上一个线/间隔就递增。选中候选谱号 $c$ 的底线基值 $b_c$ 后

$$
n=b_c+s(y),\qquad \ell=n\bmod7,\qquad o=\left\lfloor\frac n7\right\rfloor.
$$

将音名序列 C,D,E,F,G,A,B 周期循环，即把 staff 的纵坐标变成**自然音的字母和八度**。谱号是必要条件，因为同一个 $s(y)$ 在高音与低音谱号下对应不同 $n$。改变半音升降符号不会改变其自然音名字母。

### 10.2　由五度数构造硬编码 key-signature 查表

十二平均律中，调号可由 signed fifths $k$ 标识。源码的 $7\times15$ 整数表 $T_{\ell k}$ 初始化为 0。升号按 F,C,G,D,A,E,B 顺序：从 C 大调加第 $j$ 个升号时，令相应字母 $T_{\ell, k}=+1$ 对所有 $k\ge j$。降号按 B,E,A,D,G,C,F 顺序，令 $T_{\ell,k}=-1$ 对所有 $k\le-j$。不存在重升重降，未改字母的类是 0。

小节内顺序推导例：$k=+3$ 表示按顺序改变 F、C、G，$k=-4$ 表示改变 B、E、A、D。先把整数变为类别向量

$$
S_{\ell,k,a}=\mathbf1[a=T_{\ell k}+2],\qquad a\in\{-2,-1,0,1,2\}.
$$

于是 $S$ 的某一字母和调号列恰有一个为 1。虽然表的基础规则是固定的，只要 15 个调号 logit 可训练，且后续损失对调号概率求导，它对网络仍是可微的数据通路；对离散查表 $T$ 本身不求梯度。

### 10.3　对不确定调号取期望

EventNet 对候选 $i$ 的 key logits $q_i\in\mathbb R^{15}$ 变成 $P(k|F_i)=\operatorname{softmax}(q_i)$。由全概率公式，当前音名字母的调号升降先验是

$$
\pi_{i\ell a}=P(a|\ell,q_i)=\sum_{k=-7}^{7}P(k|q_i)S_{\ell k a}.
$$

代入 $S$，也可写成“模型给每个调号可能性 × 若处于该调号这一字母应当取的变音类”的加权和。若 key 置信度集中，这几乎是一条确定先验；若 key 模糊，则是多种调号效果的混合。此运算是代码 `einsum("nk,lka->nla", ...)`。

### 10.4　融合局部变音 $P_{loc}$ 和调号先验 $P_{key}$

事件向量经变音头得到 5 类局部分布

$$
P_{loc}(a|e_i)=\operatorname{softmax}(W_{loc}z_i+b_{loc})_a,
$$

可学习 scalar gate 为

$$
g_i^{loc}=\sigma(w_g^\top z_i+b_g)\in(0,1).
$$

先用高音或低音谱号及 y 位置确定字母 $\ell_i$，再按两种证据的**概率线性混合**：

$$
P(a|e_i,\ell_i,k_i)=g_i^{loc}P_{loc}(a|e_i)
+(1-g_i^{loc})\pi_{i,\ell_i,a}.
$$

$g\to1$ 时信任图像中的局部升降记号；$g\to0$ 时服从调号。它是逐事件可学习的 gate，但输出不是硬开关，允许保留不确定性。当前训练使局部符号清晰度、符头附近特征与谱线关系参与预测。HVSM 在调号 logit 上再加一条谱首证据，和这里的 $g^{loc}$ 是两级不同融合，不能混为一谈。

将谱号分布 $P(c|e_i)$ 和每个谱号会导出的变音分布合成 $9\times5=45$ 个联合类别：

$$
P(c,a|e_i,y,H)=P(c|e_i)P(a|e_i,\ell(c,y),k_i).
$$

该条件分解表达了结构假设：谱号和 y 定字母，调号与局部记号再定实际半音。把相乘改为 log 分数相加：

$$
\log P(c,a|\cdot)=\log\operatorname{softmax}(u_i)_c+
\log\max(P(a|\cdot),10^{-8}),
$$

所以 CE 可直接优化 clef 视觉预测、key 预测、gate、local alteration 和表格连接处的可训练头。Top-1 pitch 取展平 45 类 argmax，恢复 $c^*=\lfloor j/5\rfloor$、$a^*=(j\bmod5)-2$。无序别名被排除，无法表示半音值超出该 5 类范围的情况。

### 10.5　DPGL 的假设、能力边界

图中 “Differentiable” 指概率流与任务损失端到端可导：CE 梯度经过乘积的对数形式回到视觉 logits 和 gate；不是梯度穿越 `argmax` 输出 MusicXML。调号规则仅建模 15 种 standard fifths、每字母最多一个普通升/降记号。局部变音独立按事件预测，没有实现完整的 measure-scoped accidental state（同一小节某音临时升降持续有效）、跨小节调号变化状态机、自然号记号渲染位置或重升重降词法恢复。图可描述“pitch grammar prior”，不应说它是完整音乐理论引擎。

## 11　时值、休止符和 XML 生成

音符候选的类型 $t$ 决定不含附点、不含连音修正的四分音符单位：

$$
B(t)=2^{t-4}.
$$

例如 $t=4$ 四分音符 $B=1$，$t=3$ 八分音符 $B=1/2$，$t=6$ 全音符 $B=4$。$d$ 个附点增加 $1/2+1/4+\cdots+1/2^d$ 倍原长度。等比数列求和为 $\sum_{j=1}^d2^{-j}=1-2^{-d}$，因此附点因子

$$
A(d)=1+\sum_{j=1}^d2^{-j}=2-2^{-d}.
$$

ratio 类 `(actual,normal)=(a,b)` 表示在 $a$ 个记谱单位的时间内实际奏 $b$ 个同类单位，因此长度乘 $b/a$。总时值

$$
D_{quarter}=2^{t-4}(2-2^{-d})\frac ba.
$$

$D$ 用 `Fraction` 有理数存储，减少小数取整导致的相邻时值混淆。若 grace 标记为 1，源码输出 0 时值，并加 XML grace 标签；若 `rest=1` 则输出休止符，不合成 pitch 字符。

`score_xml` 先按 staff 建 parts，按 $x$ 排序，以参考事件时值分母的最小公倍数设 divisions，并生成单小节 MusicXML。横坐标相差小于 4 px 时加 chord tag，代表近似同一 onset；音乐位置用图像横向排序而非完整节奏状态。随后转换成对齐评测使用的 LMX 文本。

**重要：这不是可靠的最终排版/MusicXML 完整重建器。** 当前导出每谱表仅建立一个小节，声部/小节线、拍号内的严格时间推进、连线/束线结构没有完全恢复。Event-F1 只比对 pitch-duration event multiset：不要求顺序、声部、节拍或小节一致。图中的 `$\mathcal L_{dur}$` 表示时值分类任务，不等于论文已完成完整乐谱顺序模型。

## 12　HVSM：两条互补谱首证据

图中的紫色框名为 **Hybrid Visual Signature Memory**。实现由两条互补分支产生谱号和调号证据：

1. **可学习 reader：CNN+BiGRU。** 扫描谱表左端，用上下文预测谱号和调号；
2. **VSM：非参数视觉记忆检索。** 从带标签支持谱首中找图像近邻，按相似度投票。

两支只校正谱号、调号 logits，不改 event heatmap、候选坐标、时值或 rest 分类。DINOv2 仍负责主 EventNet 的 header-token 跨注意力；VSM/BiGRU 是辅助 branch，不替换 DINO。

### 12.1　可学习 CNN+BiGRU header reader

输入由同一规范化谱表另取左侧 `im[16:112, :128]`。每个支撑谱表选最靠左的第一个有效非休止符，以其 MusicXML 解析出的 clef 和 fifths 作为 header label。每 seed 有 364、361、363 个训练 crop。网络包含：

$$
1\times96\times128\xrightarrow{3\times(3\times3,s=2)}
48\times12\times16\xrightarrow{\text{pool height to }6}
16\text{ 个 }288\text{-维序列向量}.
$$

确切的三层 channel 为 $1\to16\to32\to48$，每层 stride2、GroupNorm、SiLU。重采样高度至 6、保留宽 16，于是每个横坐标时间步拼 $48\times6=288$ 个值。BiGRU hidden 48、双向：

$$
r_t=\sigma(W_{ir}x_t+W_{hr}h_{t-1}+b_{ir}+b_{hr}),
\quad z_t=\sigma(W_{iz}x_t+W_{hz}h_{t-1}+b_{iz}+b_{hz}),
$$

$$
n_t=\tanh(W_{in}x_t+b_{in}+r_t\odot(W_{hn}h_{t-1}+b_{hn})),
\quad h_t=(1-z_t)\odot n_t+z_t\odot h_{t-1}.
$$

反向 GRU 同理从右至左。连接两个方向得到每步 96 维 $z_t=[\overrightarrow h_t;\overleftarrow h_t]$。对有效宽度的时间步求均值 $\bar z$，然后输出：clef Linear96→9，调号符号 Linear96→3、数量 Linear96→8。调号 $k$ 的 log probability 为

$$
\log P_{R}(k)=\log P_{R}(\operatorname{sgn}k)+
\log P_{R}(|k|),\qquad k=-7,\ldots,+7.
$$

即 reader 假定 sign/count 两输出头条件独立。KeyNet 中保留位置头和注意力头，但在这项训练里冻结，read 函数只使用 clef、sign、count 结果。共享特征网络里实际可训练参数为 118,148。每次从头拟合 500 步，batch 32，AdamW lr=.002、weight decay=.01，cosine 最低 .0001、梯度范数裁剪5。随机仿射轻度改变 scale、位移。只对 clef、调号正负与数量求分类损失。

### 12.2　VSM descriptor 与相似检索的推导

VSM 使用支持谱表首部标注，不训练新 encoder。每条 $128\times W$ 规范化谱表取上部像素 `im[28:100, :120]`，缩放到 [0,1]。以高 $1$、宽 $19$ 形态学 opening 估计长水平谱线，再相减取正部，随后 GaussianBlur $5\times5,\sigma=.85$：

$$
D(I)=\operatorname{Gauss}_{5,.85}
\left[\max\left(\frac{I[28:100,0:120]}{255}-
\operatorname{Open}_{1\times19}\left(\frac{I[28:100,0:120]}{255}\right),0\right)\right].
$$

长水平墨迹可被 opening 留下再减去，较短的谱号笔画和调号图案相对保留。只从有效且有音符的支持谱表读取最左边第一颗有效音符作为示范标签，记录同一 $D(I)$ 加 clef 与 key。示例不把音符音高本身作为检索分类目标。

对谱号子图范围列 $4:33$，对调号子图列 $32:99$，分别展平并 L2 归一化：

$$
\hat d=\frac{d}{\max(\lVert d\rVert_2,\epsilon)}.
$$

对查询 $q$ 和支持样本 $j$，允许整体横移 $s\in\{-3,-2,\ldots,3\}$ 像素，余弦相似度取最佳对齐：

$$
s_{qj}=\max_{s=-3}^{3}\langle\hat D_q^{(s)},\hat D_j\rangle.
$$

选 $s_{qj}$ 最大的 top-5，按 softmax temperature 1/32 加权投票。若类别 $v_j$，则未缩放类别概率

$$
\bar p_q(c)=\sum_{j\in\operatorname{Top5}(q)}
\frac{\exp(32s_{qj})}{\sum_{t\in\operatorname{Top5}(q)}\exp(32s_{qt})}\mathbf1[v_j=c].
$$

低相似 query 需要能够不相信记忆。最大相似度对应的可靠度

$$
r_q=\operatorname{clip}\left(\frac{\max_j s_{qj}-.42}{.38},0,1\right),\qquad
m_q(c)=r_q\bar p_q(c).
$$

最大相似度不超过 .42 时整条 vote 为 0，达 .80 时饱和至 1。谱号与调号用不同子图、不同 label 分别检索。这不是学习出来的 embedding，不使用梯度；它依赖这批图像原有的字体、裁切与已标注标签。

### 12.3　HVSM 两路相加在哪个空间里

VSM 产生非负 class vote $m_c,m_k$，reader 产生 $P_R(c),P_R(k)$。`mean` 方案令两路各乘 0.5，`sum` 方案各乘1：

$$
v_c=\lambda_m m_c+\lambda_rP_R(c),\qquad
v_k=\lambda_m m_k+\lambda_rP_R(k).
$$

基准对照 `mean`: $\lambda_m=\lambda_r=.5$；`sum`: 二者都为1。对 EventNet 原始 logit 作加性校正：

$$
\tilde u_c=u_c+3.5v_c,\qquad
\tilde u_k=u_k+5v_k.
$$

这是 logit 空间的 heuristic evidence injection。它不先将 $v$ 取对数，也没有校准到严格的 Bayes log-likelihood，所以不要把 3.5、5 或 `sum` 说成理想概率乘法。经过 `softmax` 后再进 DPGL。图中 Fusion 节点画一枚两路汇合图标，实质是对两个类别分数向量按同类别相加，不是 MoE 网络内部的可学习 soft gating。

### 12.4　可选同页调号共享（后续实验，不在总图原始基准内）

后续对照在 sum 方案后加同页 leave-one-out 共享。设一页有 $S$ 个谱表，先对谱表 $i$ 的调号 vote $v_i$ 除 2 计算 top-1 与 top-2 margin，并把 margin 当成可靠度 $w_i\in[0,.5]$：

$$
w_i=\max(0,\operatorname{top1}(v_i/2)-\operatorname{top2}(v_i/2)).
$$

对每个目标谱表留掉它自己，用同页其他谱表构造逐页软先验：

$$
v_{-i}=\frac{\sum_{j\ne i}w_jv_j}{\sum_{j\ne i}w_j+10^{-6}}.
$$

$\rho_i$ 为 $v_{-i}/2$ 的 top-two margin。若本谱表和 peer top class 不同，$\alpha_i=\rho_i(1-w_i)^2$；若相同，$\alpha_i=\rho_i(1-.5w_i)$。再做线性共享：

$$
v_i^{page}=(1-\alpha_i)v_i+\alpha_i v_{-i}.
$$

若两个读头明显冲突且本地证据有信心，$(1-w_i)^2$ 会减少错误覆盖；一致时保留温和的同页强化。所有项都来自预测，没有在推理时读参考 XML。它可读作一个结构化工作流先验，但目前为看过旧测试后的探索分支，不应并入未经区别的“主图结果”。

## 13　训练目标：多任务学习的完整定义

设事件监督集合为 $\mathcal E$，其中 heatmap 正中心数 $N_+=|\mathcal E|$。对各有效 ground-truth 事件 $i$，属性 CE 使用该事件的 logits。无效标签如 unknown class = −1 会被 mask，避免将哨兵误认为类别。

### 13.1　七类权重

对 rest、type、dots、ratio、alter、clef、grace 依序乘以

$$
(\lambda_{rest},\lambda_{type},\lambda_{dots},\lambda_{ratio},
\lambda_{alter},\lambda_{clef},\lambda_{grace})
=(.45,1,.5,.28,.7,.8,.18).
$$

交叉熵 $\operatorname{CE}(v,y)=-\log\operatorname{softmax}(v)_y$。普通加权和为

$$
L_{attr}=.45L_{rest}+1L_{type}+.5L_{dots}+.28L_{ratio}+
.7L_{alter}+.8L_{clef}+.18L_{grace}.
$$

在 grammar arm 里，普通 alter CE 被跳过，因为模型将 alteration 放入 joint pitch head；rest 不当成 pitch target。若 $y_i^{rest}=0$ 且 clef/alter 均有效，目标联合类为 $j_i=5c_i+a_i$，其中代码 `alter` 标签 $a_i$ 是 $-2..+2$ 的偏置索引 0…4；

$$
L_{pitch}=\operatorname{CE}(\operatorname{vec}(\log P(c,a|e_i)),j_i),\quad
L_{key}=\operatorname{CE}(q_i,k_i+7).
$$

### 13.2　总损失与为什么要有多个监督信号

源码精确总和为

$$
L=L_{heat}+L_{rest}(.45)+L_{type}+L_{dots}(.5)+L_{ratio}(.28)
+L_{clef}(.8)+L_{grace}(.18)+.7L_{pitch}+.25L_{key},
$$

其中 $L_{alter}(.7)$ 不另列，因为此分支已由 $L_{pitch}$ 联合监督。若 key/clef/pitch 标签无效或事件是休止符，相应的该项被屏蔽。局部变音通过联合 pitch 学到；key head 仍有 .25 系数的直接标签监督，所以它不需要等最终音高误差间接反推调号。$L_{heat}$ 使定位召回可学，属性 CE 使音符内容可学。两类目标共享视觉表征，损失梯度相加。

### 13.3　交叉熵梯度的读法

对类别 logits $v_j$ 和真值 one-hot $y_j$，

$$
\frac{\partial L_{CE}}{\partial v_j}=\operatorname{softmax}(v)_j-y_j.
$$

若真类概率偏小，真类 logit 收到负梯度而被梯度下降提高；概率过高的错类收到正梯度而降低。联合 pitch CE 在 45 类上一样计算，因此梯度可穿过调号期望、key softmax、sigmoid gate、局部 alteration logits 与 clef logits。固定查表矩阵 $S$ 不更新，但其输入 key 分布会更新。

## 14　完整训练协议：源码训练、目标适配、HVSM 读头

### 14.1　印刷域源码模型

当前五域迁移实验按目标域轮换来源。以 OLiMPiC 目标为例，语法 grammar arm 由 GrandStaff-LMX、DoReMi、Koželuh 各 160 个 source lineages 共 480 个带坐标监督的谱表图块示例组成，不含 OLiMPiC 目标图。另用 19 个 source validation lineages 选择检测 threshold。冻结 DINO 特征做离线 embedding。主 EventNet 从该架构随机初始化训练：1200 更新、batch24，AdamW 初始 lr .0015，cosine 最低 lr=.0015/12，梯度范数裁剪 5，末期 checkpoint 与 source-selected threshold 被记录。源增强见 §6.3。

Grammar/Local arm 使用相同几何网络、同样 pitch/key heads 和数据顺序。差异在 pitch 解码：grammar 使用 clef-conditioned key-signature prior；`Independent.pitch_distribution` 对照忽略 key，在音高上只用谱号和局部 alteration。`dense` 是不带 phase FiLM / sparse event / grammar 配置的基础 EventNet 对照。Grammar vs Local 是推断/目标归纳偏置 ablation，不是一个部分冻结、一个换大模型。

### 14.2　少样本目标适配

OLiMPiC 的 50-page protocol 选择随机种子锁定的 50 部支撑作品，训练资料中每 seed 有 184–186 个可用 staff lineages。严格按作品隔离主测试与支持页。同一个 seed 从冻结 480-source grammar checkpoint 出发，接续 720 更新，不更新/重选来源阈值：

$$
\theta^{(0)}=\theta_{source},\qquad
\theta^{(t+1)}=\operatorname{AdamW}(\theta^{(t)},L_{target},\eta=.00035).
$$

Cosine scheduler 最低 $\eta/12$、batch24。训练流按三个 seed 固定。全程总数 720 个 optimizer steps；不是 720 个不同训练例，也不是不同模型训练 720 个 epoch。

### 14.3　读头训练和 VSM 支持记忆

对同一 seed 的 target support pages：VSM 不反向训练，把有效 staff crop、首个有效事件的谱号/调号作为向量库；CNN+BiGRU read head 从随机初始化独立训练 500 updates，batch32。主 EventNet 参数、DINO、支持样本坐标均不与读头端到端联合更新。推理时，在同一个 query staff header 上同时运行检索和 read head，再以 mean/sum 方式校正谱号与调号 logits。每次训练 reader 平均只用数百个 header 标签样本，不能称为 zero-shot；主 EventNet target stage 还使用了 50 pages 的全部可用事件标签。**HVSM 结果应报实际支持页数与 branch fit。**

### 14.4　零目标标注设置另列

zero-shot 行仅允许用源域 480-source store 建 VSM 库，不用目标域标注训练 CNN+BiGRU，不把目标 truth 的 header label 纳入 VSM。该设置下若实验报告只有 VSM，不应把 50-page HVSM 的 learned reader 分数搬来一起叫零标注结果。

## 15　从规范化谱表到最终 event list：推理顺序

```text
for each detected staff strip:
    normalize to height 128 and preserve the left header
    encode left DINO header -> 8 x 384 tokens
    create overlapping width-256 tiles, stride 192, 32-px context pad
    EventNet visual + phase FiLM + multiscale + header cross-attention -> F, heatmap
    detect local maxima; remove tile-edge and low-confidence points
    for every candidate coordinate:
        bilinear sample 15 stride-2 local features -> 80-d residual
    pack candidates within each tile -> 2-layer / 4-head SEI
    read event attrs, clef logits, key logits and local-gate logits
    VSM retrieval + CNN-BiGRU scores -> add header evidence to clef/key logits
    softmax clef and key, apply DPGL letter/key/local mixture -> joint pitch
    argmax joint pitch and duration classes; filter detections by selected t=.25
    convert to exact pitch string + Fraction duration
    optionally merge four shifted evaluations (separate inference extension)
    export simplified MusicXML / LMX for score and event comparison
```

顺序上，“候选坐标确定前不做 attribute decode”是要点。图中绿色 attention 与局部采样似乎平行出现，是总览简画。当前 grammar 前向顺序如下：融合 $F$ 得热图峰坐标 → 在这些坐标取主干事件向量 → MAHS 局部残差 → SEI → 各属性输出。调号 key logits 另从 $F$ 同候选坐标位置读取。HVSM 用 query header 与 labeled header memory 在同一 staff 上算一次，结果加到该 staff 所有候选所用的 clef/key logits。

测试 pipeline 每张谱表切成多个 tile。峰置信度来自 `sigmoid(z)`。类别取 argmax，不作 beam search。事件先各自生成独立 pitch/duration，随后按 staff 和 $x$ 排序导出。Confidence threshold 只决定要保留哪些对象，不把低置信度事件作为软音符写出。

## 16　实际候选：一个 E♭4 如何走完整条路

下面数值来自固定 OLiMPiC 图块的一次 GPU trace；为帮助看公式而选一个候选，不是总体指标或外部对照。seed 77141，query staff 的 candidate row $r=20$（像素 $y=4r=80$）、列映回横坐标 $x=100$、heat confidence $0.732723$，高于最终阈值 0.25。

1. **位置**　$y=80$ 正好为五线谱底线。归一化跨度给出

   $$s(y)=\frac{80-80}{4}=0.$$

2. **谱号**　EventNet clef 类 0 对应 `CLEF_BASES[0]=30`。据此 $n=30+0=30$，$\ell=30\bmod7=2$，字母顺序 C,D,E… 的 index 2 是 E；$o=\lfloor30/7\rfloor=4$。所以自然音名为 E4。

3. **调号**　此 header reader 与 VSM 的 key top 类均对应 $k=-3$，即三降。$k=-3$ 使 B、E、A 三字母各有一降，故 E 的 prior 几乎全部落在 $a=-1$。key prior 此处提供音乐规则，不决定几何位置。

4. **局部与 gate**　SEI 后的局部变音 softmax `[.0002,.5514,.4329,.0146,.0009]` 类顺序 $[-2,-1,0,+1,+2]$。门值 $g=.046981$，即 reader/图像给的局部变音支路低权，先验约高于局部线索。

5. **HVSM 加性校正**　该 query retrieval clef vote 的 top 类为0，reader clef top 类为4；key 两路 top 类均为三降。对 `sum`，每类向量取 $m+p_R$，再分别以 3.5、5 系数加回 EventNet logits。虽然两路 clef reader 不完全一致，图像 EventNet 主 logit 此候选的 clef class0 为 .9981，因此联合 pitch 最大类依然使用 class0。

6. **DPGL 变音混合**　key 表在 E、$k=-3$ 处有确定降号，于是 $P_{key}(a=-1)\approx.9997$。代入

   $$P(a=-1)\approx.046981\cdot.5514+(1-.046981)\cdot.9997\approx.9785.$$

   因而联合 top-1 为谱号0、变音−1；串成 `E-1@4`（显示为 E♭4）。trace 中 joint pitch top probability .9784，与上式四舍五入相符。

7. **时值**　类型 index4=quarter，dots0，ratio index0=(1,1)，非 grace：

   $$D=2^{4-4}(2-2^0)\frac11=1\text{ quarter}.$$

   最终 event 是 `(E♭4, 1 quarter)`。它能说明图中的数据依赖，不代表随机测试用例中一定预测正确。

## 17　Shifted-view consensus：图外的推理时 TTA

为减轻候选正好靠近卷积 tile 边界的现象，另有 test-time 实验把每条谱表分别左侧 padding 0、49、98、147 像素，再各跑四次 EventNet，把预测坐标减回偏移量。相同谱表行、横向差不超过 6 px，且每个视图最多取一条的 detections 被贪心合成；按 `(pitch,duration)` 对每个视图 confidence 投票，输出置信度是 vote confidence 总和除以4。它不训练任何权重、不添加标签，也**不属于这张 HVSM 架构图**；代价大约是该 EventNet 部分多运行四遍。

可按评测配置呈现量级：HVSM mean 50-work panel 四视图 Event-F1 65.51；sum 为 66.38；额外同页 key-share + sum 为66.86。它们都是多次看过的开发面板。30-work development pull 后置采样并非盲测，候选算法也是后看到旧分数再选；只作探索性佐证。

## 18　评测指标：不能把 Event-F1 当成整谱准确率

对每个谱系事件预测 $P$ 和参考 $R$，转成含重复项的 `(written pitch, exact Fraction duration)` multiset。音高和时值须**同时相等**才算匹配；休止符也作为 pitch=`R` 纳入，输出次序不参与匹配。令 $M$ 为多重集合交集的元素数：

$$
P=\sum_i1,\quad R=\sum_j1,\quad
M=\sum_{e}\min(\operatorname{count}_{pred}(e),\operatorname{count}_{gold}(e)),
$$

$$
\operatorname{Precision}=M/P,\quad \operatorname{Recall}=M/R,\quad
F_1=\frac{2PR}{P+R}=\frac{2M}{P+R}.
$$

表格写百分数时乘 100。指标不检查横向顺序、voice、bar line、staff assignment 的音乐正确性、stem/beam/tuplet 版式；声音无关。因 $P,R$ 可大于 $M$，错误多预测和漏预测都会惩罚。pitch-only F1 与 duration-only F1 是边际统计，不能单独代表 joint event success。

| 本地 OLiMPiC panel | 独立页/谱系/参考事件 | HFSM 配置 | Zeus 对照 | 怎么描述 |
|---|---|---|---|---|
| 固定主测 | 10 页、34 系谱、1,798 refs | HVSM 50-page adapted、3 seeds | Zeus output layer 720 steps | 已用于版本开发；非 blind holdout |
| 扩展测 | 另外 50 works、191 系谱、12,976 refs | 同上 | 同一 Zeus 720-step protocol | 覆盖另一些作品，但项目期间已评估 |
| 独立抽取开发子集 | 官方 dev split 里抽 30 works、116 系谱、7,160 refs | 旧权重的 post-hoc HVSM 对照 | 非统一官方榜单比较 | 已检查与 support/test 作品和谱段哈希隔离；算法未预注册 |

本地一轮实验结果与 720-step Zeus 输出头对照并不推出 universal SOTA；Zeus 同域训练 checkpoint 属于完全不同 protocol。本 README 为理解算法，不替代 `acl_claims_zh.md` 和各 protocol 文件的结论边界。

## 19　当前图与实现的精确差异

| 图上的画法 | 当前代码、对应口径 | 应避免的误讲 |
|---|---|---|
| EventNet CNN 直接给候选 tokens | heatmap 的局部峰确定坐标，再从融合特征采事件属性 | SEI 不会凭空生成一个音乐事件 |
| MAHS 与 SEI 像两路并联、末端相加 | 当前顺序：stride-2 取样 residual 加到事件向量，再进 SEI；是逐事件相加，不是把两个 80 维向量 concat | 图的 C/⊕ 符号位置不够精确，需看代码路径 |
| “High-Res Extraction” 从高分辨率原谱支路 | 本配置为共享规范化 tile、stride2浅 CNN vs stride4主特征 | 不要说本实验两倍原始扫描分辨率已喂入 MAHS |
| HVSM 一个一般融合器 | 基准是人工设定 0.5/1 线性系数；并无针对字母/调号学习 fusion network | 不要将每条线都描述为可微端到端 gating |
| Gate 一枚图标 | DPGL local-alteration gate 是可训练 sigmoid；VSM 相似度可靠度为固定分段线性；post-hoc HVSM confidence gate 是另一条失败/未胜实验 | 三种门控不是同一门 |
| rhythm head → XML | 多类别属性推理后导出单小节兼容格式 | 不要说网络回归了完整全曲 MusicXML 或已恢复多小节/声部结构 |
| $L_{joint}=L_{det}+\lambda_1L_{pitch}+\lambda_2L_{dur}$ | 概念总览；代码在 pitch/CE 项内还有 rest、type、dots、ratio、clef、grace、key 与具体权重 | 引用精确 objective 时用 §13 |
| 图称 HVSM / 此 README 的核心数值 | `tools/acl_ol_header_fusion` 首次测试固定 VSM+reader；后续 `sum_page`、四视图 TTA 为单独追加推理变体 | 后续最好分表报 method version，不能把 post-hoc 数值回写成原图 baseline |

## 20　容量、可训练参数与特征冻结

在 `build('grammar',77141)` 实际统计的 EventNet 有约 **357,442** parameters（全网内不含外部 DINO encoder 参数）。其 80 维事件特征为关系编码的接口。冻结 DINOv2-S 提供通用视觉 patch 特征；header projection、EventNet 视觉主干、Phase-FiLM、Cross-Attn、heat head、SEI、key/clef/alter 等在 source 与 target adaptation 训练。

HVSM reader 总有 129,691 个 head 参数，训练时冻结 position/head-attention 后有 118,148 个可训练参数。VSM 没有可学习权重。**0 个新增 HVSM 融合网络参数**：多视图权重由固定系数指定。已有的 DPGL local gate 是网络内可训练模块，别与 VSM-HVSM 融合系数混用。

## 21　模块一句话机理与边界总结

| Acronym | 完整名 | 读入 | 主要算子 | 输出 | 可解释作用 |
|---|---|---|---|---|---|
| EventNet | Event prediction network（项目内名） | staff tile、header memory | CNN + Phase-FiLM + header cross-attn + heatmap | candidate coordinate 与融合特征 | 定位潜在符头 |
| HVSM | Hybrid Visual Signature Memory | query header、标注支持库、读头结果 | DINO主记忆另一路，CNN+BiGRU与分区近邻投票融合 | clef/key evidence | 用少量相似谱首补标题式记谱线索 |
| MAHS | Musically-Anchored Sampling | 候选位置、stride-2 特征图 | 15 点 bilinear grid sample、240→80 投影残差 | 细节事件向量 | 以事件为锚补局部笔画 |
| SEI | Sparse Event Self-Attention | 候选事件及 $(x,y)$ | 2 层、4 头 QKV + 相对偏置 + FFN | contextualized 80-d event | 让同 tile 候选互相校正属性 |
| DPGL | Differentiable Pitch-Grammar Layer | clef、纵坐标、key logits、local accidental logits | 调号查表期望 + 逐事件 sigmoid mixture | $P(c,a)$ 45 类 joint pitch | 用标准记谱规律减少冲突组合 |
| Rhythm / State Head | Rhythm & Musical State Head（图中概括标签） | 当前配置实际为 SEI 后共享属性投影中的 rest/type/dots/ratio/grace | 分类别 softmax + 有理数解码 | 每候选 duration / rest | grammar arm 没有独立的节拍状态 RNN 或自回归 measure decoder；时值事件不等于整谱结构恢复 |

## 22　建议直接贴给网页讲解器的教学提示词

> 请以本 README 的章节顺序教我，不要一次把全文缩写成摘要。每轮先讲一个可以口头复述的小节：先解释输入/张量形状和符号，再推导公式，之后用“E♭4 在 y=80、三降号”实际例子复算，最后给我一个两到三题的小问题检查我理解。请严格标明示意图、当前执行配置、未启用可选分支与 post-hoc 探索实验；不要说 VSM/HVSM 是端到端新网络或把 joint Event-F1 说成全谱准确率。如果图和代码不一致，以 README 的源码对照表与当前仓库 commit 为基准。读完 VSM、MAHS、SEI、DPGL 后，把四个模块连成同一候选音符从输入图像到 XML event 的数据流。

## 23　源码索引（本 README 对应仓库根为 Staff）

| 机制 | 源码入口 | 建议阅读次序 |
|---|---|---|
| 图像归一化、谱线定位、MusicXML 坐标标签 | [`tools/staff_query_data.py`](../../../tools/staff_query_data.py)：`locate`, `strips`, `derive` | 先读 `SPACE/MID/HEIGHT`, 再读 `derive` 的游标和坐标 |
| DINO header 编码 | [`tools/staff_query_model.py`](../../../tools/staff_query_model.py)：`Headers`, `header` | 看 128×160 canvas、140×168 resize、12×384 patch reshape、2×4 pooling |
| EventNet 和前向传播 | 同[文件](../../../tools/staff_query_model.py)：`EventNet.__init__`, `EventNet.forward` | 看开关，然后跟视觉张量尺寸走一次 |
| cross-attn / Phase-FiLM | 同 [`forward`](../../../tools/staff_query_model.py) | 看 query-memory softmax 与 phase gamma/beta |
| candidate event vectors / MAHS | [`sample_native_features`, `event_attributes`](../../../tools/staff_query_model.py) | 看 indices [batch,row,col] 与 stride2/stride4 映射 |
| SEI | [`SparseEventInteraction`](../../../tools/staff_query_model.py) | 看偏置张量与 padding mask，再看两层残差 |
| DPGL | [`signature_alter`, `pitch_distribution`, `attrs_to_event`](../../../tools/staff_query_model.py) | 查 `CLEF_BASES`, `RATIOS`, `LETTERS`，做 §16 数值例 |
| 训练损失与增强 | [`training_batch`, `loss_for`](../../../tools/staff_query_model.py) | 将标签槽位和七个 DIM 顺序逐个对上 |
| 源/目标训练、评测组分 | [`tools/acl_cohorts.py`](../../../tools/acl_cohorts.py), [`tools/acl_transfer.py`](../../../tools/acl_transfer.py) | 先确认 manifest、来源、更新步数与 threshold |
| VSM 与 logit 接入 | [`tools/acl_ol_memory.py`](../../../tools/acl_ol_memory.py): `descriptor`, `retrieve`, `Context` | 复现分区、相似度、top-5 和 logit addition |
| CNN+BiGRU HVSM reader | [`tools/staff_full_header.py`](../../../tools/staff_full_header.py), [`tools/acl_ol_header_fusion.py`](../../../tools/acl_ol_header_fusion.py) | 看 96×128、BiGRU、sign/count 独立假设与 fit loss |
| 同页 key-share（后续变体） | [`tools/hvsm_gate.py`](../../../tools/hvsm_gate.py): `share_keys`; [`tools/acl_ol_hvsm_sum_page.py`](../../../tools/acl_ol_hvsm_sum_page.py) | 按 leave-one-out 公式检查未用 gold |
| 四视图推理（图外 TTA） | [`tools/acl_ol_shift_consensus.py`](../../../tools/acl_ol_shift_consensus.py): `SHIFT`, `combine` | 确认没有优化器/梯度，理解匹配阈值和 confidence 除4 |
| MusicXML / LMX 输出与评分 | [`tools/staff_query_evaluate.py`](../../../tools/staff_query_evaluate.py), [`tools/staff_query_lmx.py`](../../../tools/staff_query_lmx.py), [`tools/acl_score_zeus_replication.py`](../../../tools/acl_score_zeus_replication.py) | 先看单位限制，再区别 event F1 和 sequence error |

## 24　参考结果快照与版本纪律

以仓库里 `acl_release/results/ol_adapt_v2_report_zh.md`、`acl_release/results/header_fusion_report_zh.md` 与 `acl_release/results/hvsm_gate/report_zh.md` 为具体数值来源。报告分别对应 HVSM 之前、首次 CNN+BiGRU fusion 和后续探索阶段；不能横向混合不同训练预算、不同推理分支、同一批数据后续选出的配置。

- 第一版 header fusion 的 500-step read head：固定主测上 VSM 74.81、CNN+BiGRU 74.32、等权 75.11、加法74.34；扩展测试分别64.29、64.66、64.74、65.62。等权未解决主测不确定性；addition 为事后探索。
- VSM＋grammar 720 adaptation 的旧扩展报告分59.05→64.29；事件指标不等于序列恢复。
- 后续四视图、多 seed、同页共享来自进一步运行；简单 sum+page-share 额外30作品均值仅有小幅提高，仍是后置开发证据。
- 门控是分开的实验方向。置信 margin gate 没有胜过固定加权，不能作为成功创新点。
- 预训练 DINO 来自 ImageNet 类通用视觉模型；本文训练谱例数量比不等于算力、人时或总预训练数据量。
- 所有可编辑源图在同目录 `Individual/*.drawio` 和总图 `.drawio`。本 README 解释到代码为止，不等价于对每一张插图都声明当前主实验启用所有可选模块。

---

**教学使用注意**：如果学习者问“图上的公式是不是正文推导”，请从 §0.2 版本表判断。实现里固定的调号表是先验结构，不是可训练 embedding；该任务没有跑端到端的 MusicXML differentiable renderer。若问题是“为什么某模块有效”，只能引用当前有对应消融的数据，其余标为架构机理假设或后续待测。
