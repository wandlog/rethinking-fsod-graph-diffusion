
# Rethinking Graph Diffusion in Training-Free FSOD

> **有时候，把一个精致的后处理模块删掉，模型在某些领域反而变得更准、更快——前提是你先对齐了组件之间的接口。**

这是一个关于 **Training-Free Few-Shot Object Detection（免训练少样本目标检测）** 的小研究笔记与实验归档。

在典型的视觉基础模型拼接范式（如 FSOD-VFM：**Proposal Generator + SAM 2 + DINOv2**）中，最后一步通常会引入 **30 步的 Proposal 图扩散（Graph Diffusion）** 来抑制碎片化的冗余框。这个小项目最初源于一个很朴素的怀疑：

> 当冻结的提框器和冻结的视觉表征已经各自给出信号时，我们是否充分利用了「提框置信度 $p$ 与语义相似度 $q$ 」二者蕴含的信息？UPN或者类似通用提框网络的阈值高低是否已经包含了画面主体的判断以至于我们无需利用后续的图扩散压低碎片分数？

实测结果相当反直觉——**直接用分数校准替换 30 步图扩散，利用一个标量幂次校准** $S_i = p_i^\beta q_i$：

- **CD-FSOD 六域均值**（UPN + Encoder 引导 + DINOv2-L w/ reg）：1-shot **+1.92**、5-shot **+1.85**、10-shot **+1.48** nAP；换到完全不同的提框器 **PF-RPN**（5-shot），依然比图扩散高 **+1.10** nAP（六域均值达到 **36.103**）。
- **留出的 COCO val2017（4,340 张、20 类、5-shot）**：先在 500 张 `train2017` 上锁定 $\beta$ 后再一次性评测，引导版 UPN 提升 **+8.99 nAP**（38.88 → 47.88），原生 UPN 提升 **+8.65 nAP**（38.83 → 47.48），PF-RPN 提升 **+2.75 nAP**（36.95 → 39.70）。
- **评分后处理耗时**（RTX 4090 实测）：从 `5.06–10.64 ms/img` 降到 **`~0.05 ms/img`**（**103×–218×** 加速），增量显存从 `~0.85 MiB` 降到 **`0.0015 MiB`**（**557×–605×** 降低）。

下面记录一下实验过程的发现和思考。

---

## 思考一：图扩散贡献了什么？

图扩散的出发点是真实存在的：同一个物体可能被提出很多碎片框（局部部件、松散大框），单靠 DINOv2 语义相似度，这些框的分数可能都很高。通过 mask 覆盖关系建图、迭代衰减，可以压掉一部分碎片。

但这里藏着一个**问题**：

> **「压掉互相包含的碎片 mask」 ≠ 「依据定位质量（high-IoU）进行候选框排序」。**

mask 的空间覆盖关系和提框置信度顺序，是定位精度的一部分。在框、mask、特征、support 原型**完全锁定不变**的 matched 对照里，把图扩散换成幂次校准，最明显的变化是**严格定位指标 AP75 的大幅跃升**：

![AP50 vs AP75 difference between power calibration and graph diffusion](figures/mechanism_AP50_AP75.png)

几个拆解性的对照可以解释这个现象：

1. **AP50 与 AP75 的差值**
   - 在 CD-FSOD 5-shot（引导版 UPN + reg）上，去掉图扩散后，六域均值 **AP75 涨了 +3.062**（95% CI `[2.351, 3.517]`），而 **AP50 只微涨 +0.621**（CI `[-0.239, 1.214]`）。
   - 更极端的反差出现在 **COCO 留出集上的 PF-RPN**：去掉图扩散后，**AP50 反而下降了 -1.380**（`[-2.763, -0.258]`），但 **AP75 暴涨 +4.184**（`[2.690, 5.056]`），最终使得 nAP 净增 **+2.747**。如果只看 AP50，图扩散会更强——但实际上它破坏了高 IoU 框的排序。
2. **不只是低样本分类噪声导致的**
   - **Shot 探测（ArTaxOr）**：从 1-shot 到 5-shot 再到 10-shot，校准评分对图扩散的优势几乎不变（**+3.09 / +3.19 / +3.14** nAP）。增加样本量并没有抹平这个缺口。
   - **单类控制实验（DeepFish）**：DeepFish 只有一个前景类别，不存在「跨类别误判」。即便如此，UPN 在 1/5/10-shot 下去掉图扩散仍然稳定提升 **+0.92 / +2.13 / +2.07** nAP。
3. **支持集不确定性与骨干表征会改变这个权衡**
   - 图是在**类别分配之后**建的，因此 1-shot 阶段不稳定的原型不仅影响单个框的语义分，还会改变哪些框被放进同一张图里互相抑制。UODD 和 Clipart1k 的增益确实随 shot 增加而收窄（1-shot `+4.43 / +4.22` → 10-shot `+3.00 / +3.13`），DIOR 甚至在 5/10-shot 时反转为图扩散占优。
   - 换更强的特征骨干（DINOv2-L 从 `no-reg` 升级到 `with registers`）：在幂次校准下六域均值提升 **+1.133 nAP**，但在图扩散下只释放出 **+0.310 nAP**。特征越干净，关系型后处理的边际收益越低。

---

## 思考二：标量 $\beta$ 是对数空间的动态范围对齐

去掉图扩散后，剩下的融合公式简单到只有一行：

$$
\hat{c}_i = \arg\max_c \cos(z_i, u_c), \qquad q_i = \max\{\cos(z_i, u_{\hat{c}_i}), 0\}
$$

$$
S_i = p_i^{\beta} q_i \iff \log \frac{S_i}{S_j} = \beta \log \frac{p_i}{p_j} + \log \frac{q_i}{q_j} \qquad (\beta > 0)
$$

看到这一步容易认为「加 $\beta$ 提升了提框器的质量」，实则不然。

因为 $p \mapsto p^\beta$（$\beta > 0$）是严格单调递增函数，它**完全不会改变**提框置信度 $p$ 自身的排序，也**不可能把前景/背景 AUROC 提高**。它唯一在做的事情，是调节两个异构模型输出在对数空间里的**有效动态范围（effective log-range）**：

$$
D_p = \log Q_{0.90}(p) - \log Q_{0.10}(p), \qquad D_{p^\beta} = \beta D_p
$$

当 $p$ 和 $q$ 来自两个完全独立预训练的模型时（Dino,UPN），直接写 $p \cdot q$（即隐式假设 $\beta=1$）其实是一个毫无根据的强假设——两者在对数尺度上的波动幅度可能差了一个数量级。

### 跨提框器迁移

最初在 UPN 上找到 $\beta=0.50$ 很好用，于是把 $\beta=0.50$ 直接套到另一个提框器 **PF-RPN** 上，结果 **CD-FSOD 5-shot 直接崩到了 `30.208` nAP**（比 PF-RPN 的图扩散 `35.008` 低了近 5 个点）。

把两个提框器的原始分数直方图画出来，答案显而易见：

![Proposal score histograms across six domains](figures/proposal_score_histograms.png)

![Foreground vs background proposal score distributions](figures/proposal_score_foreground_background.png)

PF-RPN 的候选框分数全挤在 `0.36–0.44` 一条极窄的缝里！顺着代码去审计评测所用版本的 PF-RPN（`both` 分支），发现它的 centerness 分支在 forward 和输出路径里**各过了一次 sigmoid**，再和分类置信度求平均：

$$
p_{\mathrm{PF}} = \frac{\max_j \sigma(z_{\mathrm{cls}, j}) + \sigma(\sigma(z_{\mathrm{ctr}}))}{2} \ge 0.25
$$

这个双 sigmoid 叠加均值带来了一个下界（`0.25`）和非线性压缩：在六个域上，UPN 的中心对数跨度 $D_p$ 是 PF-RPN 的 **7.86×–16.18×**。

这就解释了一切：
- 对 PF-RPN 用 $\beta=0.50$，相当于把本来就窄了 10 倍的提框信号再压扁一半，几乎完全丢掉 objectness 信息。
- **真正可迁移的不是某一个神奇数字（如 0.50），而是「按提框器架构在源域做一次标定」。**
- 仅用 **500 张 COCO `train2017`** 图片做一次 搜索（$\beta \in \{0, 0.25, \dots, 3.00\}$），就锁定了 $\beta_{\mathrm{UPN}} = 0.50$ 与 $\beta_{\mathrm{PF}} = 1.75$(最优)。train2017本来就是UPN和PF-rpn的训练数据，相当于只充分利用了训练数据。不碰任何目标域标签直接迁移到 CD-FSOD 六域：
  - 引导版 UPN（reg）算出最佳$\beta$ 为0.5；
  - PF-RPN（reg）达到 **36.103 nAP**，且在 $\beta \in [1.50, 2.50]$ 之间非常平坦。

> **原因总结**：UPN和PF-PRN的激活函数层数不同使得分数分布的压缩程度不同，与DINO对齐时的幂次也不同。

---

## 思考三：改上游选框，保留下游打分头

把图扩散拿掉之后，另一个瓶颈自然浮出了水面：如果提框器在 Encoder 阶段根本没把目标选进 Top-100，后面不管怎么调 $\beta$ 都救不回来。

我尝试了一个完全免训练的轻量改动（记为方向 $A$）：用少样本支持集在 **UPN Encoder 特征空间**里算一个带收缩正则的线性判别方向：

$$
A_c = \left(\Sigma_b + \rho \frac{\operatorname{tr}(\Sigma_b)}{d} I\right)^{-1}(\mu_c - \mu_b), \qquad \rho = 0.30
$$

然后把原生 coarse prompt $h$ 和支持方向 $A_c$ 按 80/20 混合：

$$
\tilde{h}_c = \operatorname{normalize}(0.8 \bar{h} + 0.2 \bar{A}_c)
$$

这里最关键的设计是为了保留原来的分数分布，只改动Encoder，而对打分的Decoder不改动：

- **Encoder 选框阶段**：用 $\tilde{h}_c$ 挑选 Top-900 进入 Decoder，扩大与支持类别相关的有效候选；
- **Decoder 打分阶段**：**原封不动保留原生 coarse prompt 和原始尺度**。

为什么要守住这个边界？因为一旦替换了 Decoder 的点积打分向量，置信度的范数和分布都会漂移，刚刚定好的 $\beta$ 接口就会失效。拆开「候选选择（Encoder）」与「置信度打分（Decoder）」后，引导版 UPN 在 COCO `train2017` 上的最优点依然精准落在同一个 $\beta = 0.50$。

更有意思的是 **2×2 交互实验**暴露出来的现象（表见下文）：
- 在**图扩散**下，上游 Encoder 引导几乎「看不出效果」（CD-FSOD no-reg `+0.071`、CD-FSOD reg `+0.184`、COCO `+0.051` nAP）；
- 换成**幂次校准**后，完全同一套上游提框改动，增益立刻放大了 **1.9×–7.8×**（CD-FSOD no-reg `+0.237`、CD-FSOD reg `+0.347 [0.237, 0.470]`、COCO `+0.398 [0.272, 0.474]`）。


---

## 思考四：什么时候图扩散依然更强

这个小项目并未说明「图扩散永远没用」。相反，在某些SAM模型更加占优的数据集中，图扩散依据SAM提供的高质量掩码依然可以获得较好的nAP：

| 失败 / 图扩散占优的场景 | 幂次校准 vs 图扩散 (Δ nAP) | 线索（提框分数 AUROC，IoU ≥ 0.5） |
| --- | ---: | --- |
| **UPN · NEU-DET**（1 / 5 / 10-shot） | `-1.270` / `-0.667` / `-0.559` | UPN 自身前景区分度极弱（AUROC = `0.560`） |
| **UPN · DIOR**（5 / 10-shot） | `-1.712` / `-1.890` | 遥感密集同类目标；样本增多后图结构收益上升 |
| **PF-RPN · DeepFish**（5-shot） | `-2.156` | PF-RPN 在该域 AUROC 仅 `0.642`（同期 UPN 为 `0.845`） |

结论很显然：
- **幂次校准只能放大或缩小「已有信号」的话语权，不能无中生有。** 当某个提框器在特定域上的 objectness 本身近乎随机（如 UPN 在工业表面缺陷 NEU-DET 上 AUROC 仅 0.560，或 PF-RPN 在水下鱼类 DeepFish 上仅 0.642），单纯调大或调小 $\beta$ 都修不好它原本错误的排序，此时基于 mask 关系的图抑制反而可能提供额外约束。

---

## 核心实验数据速览

默认配置：Encoder `80% coarse + 20% A` 选 Top-900，Decoder 原生 coarse 打分，下游 `DINOv2-L with registers`；UPN 固定 $\beta=0.50$，PF-RPN 固定 $\beta=1.75$；图扩散对照为 30 步、$\alpha=0.3$、$\lambda=0.5$。

### 1. CD-FSOD 六域均值（匹配候选框对照）

| 配置 | Shot | 固定 $\beta$ nAP | 图扩散 nAP | $\Delta$ nAP [配对 95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Steered UPN (`A`) + Reg | 1-shot | **27.350** | 25.427 | **+1.923** `[1.385, 2.401]` |
| Steered UPN (`A`) + Reg | 5-shot | **34.040** | 32.189 | **+1.851** `[1.297, 2.210]` |
| Steered UPN (`A`) + Reg | 10-shot | **34.365** | 32.882 | **+1.482** `[0.986, 1.905]` |
| Native UPN + Reg | 5-shot | **33.693** | 32.005 | +1.688 |
| Steered UPN (`A`) + No-reg | 5-shot | **32.907** | 31.880 | +1.027 |
| PF-RPN + Reg ($\beta=1.75$) | 5-shot | **36.103** | 35.008 | **+1.095**（vs Steered UPN: `+2.063 [1.510, 2.670]`） |
| *对照：PF-RPN 误用 $\beta=0.50$* | *5-shot* | *30.208* | *35.008* | *-4.800（架构尺度失配反例）* |

### 2. 独立 COCO val2017 留出集（4,340 张 · 20 类 · 5-shot）

$\beta$ 仅在 500 张 `train2017` 上锁定（完全未触碰 `val2017`）：

| 提框器 | 固定 $\beta$ | 固定 $\beta$ nAP | 图扩散 nAP | $\Delta$ nAP [配对 95% CI] | $\Delta$ AP50 / $\Delta$ AP75 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native UPN | 0.50 | **47.477** | 38.832 | **+8.645** `[7.549, 9.309]` | `+8.366` / `+10.227` |
| Steered UPN (`A`) | 0.50 | **47.875** | 38.883 | **+8.992** `[7.789, 9.648]` | `+8.690` / `+10.644` |
| PF-RPN | 1.75 | **39.700** | 36.954 | **+2.747** `[1.592, 3.454]` | **`-1.380`** / **`+4.184`** |

### 3. 上游提框引导 × 下游评分规则（2×2 交互）

| 评测集 / 骨干 | Native + Graph | `A` + Graph | Native + Power | `A` + Power | 交互项 $I$ | 上游增益放大倍数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CD-FSOD / No-reg | 31.809 | 31.880 (`+0.071`) | 32.670 | 32.907 (`+0.237`) | `+0.166` | **3.35×** |
| CD-FSOD / Reg | 32.005 | 32.189 (`+0.184`) | 33.693 | 34.040 (`+0.347`) | `+0.163` | **1.88×** |
| COCO Holdout / Reg | 38.832 | 38.883 (`+0.051`) | 47.477 | 47.875 (`+0.398`) | `+0.347` | **7.82×** |

### 4. 评分后处理阶段效率

| 指标 | 固定 $\beta=0.50$ | 30 步图扩散 | 改善倍数 |
| --- | ---: | ---: | ---: |
| 单图延迟中位数（6 域范围） | **0.0486 – 0.0519 ms** | 5.058 – 10.639 ms | **102.5× – 217.7×** |
| 峰值增量显存（6 域范围） | **0.001465 MiB** | 0.816 – 0.886 MiB | **557× – 605×** |

---

## 还没完全想透的问题（Open Questions）

继续顺着这个小项目往下挖，我觉得有三个问题最有意思：

1. **受控输出头干预**：如果固定 PF-RPN 的所有候选框与特征，只把 centerness 里的「双 sigmoid」改成单 sigmoid，它的最优 $\beta$ 会不会自然回到 UPN（0.5） 附近？这能把相关性变成直接因果验证。
2. **何时应该自动切回图扩散？** 我们已经看到 NEU-DET、DIOR（5/10-shot）、PF-RPN DeepFish 是图扩散更强的区域。有没有办法只用推理时的无监督统计量（或 support 集上的提框可靠性估计）做自适应路由，而不是一刀切？
3. **边级诊断（Edge-level autopsy）**：聚合指标（AP75 下降）告诉我们图扩散伤了精确定位排序，但还没定位到具体是**哪一类有向 mask 覆盖边**把紧框压低了。做一次可视化与边级归因会非常直观。

---

## 代码与仓库结构

核心逻辑本身非常简单（评分阶段就是一行幂次相乘，Encoder 引导就是一个收缩协方差线性判别方向），目前 **`code/` 目录暂时空着**，后续从本地评测流水线剥离清理后再补上。

所有原始实验表格、标定清单、留出集清单、配对 Bootstrap 重采样日志和可视化图表已经完整归档：

```text
.
├── README.md                  # 本思考笔记与结果总览
├── code/                      # 核心代码（逻辑极简，暂空 TBD）
├── figures/                   # 机制对比图与提框分数分布图（PNG / PDF / SVG）
└── results/                   # 完整可核验的实验数据与审计记录（详见 results/README.md）
    ├── tables/                # CD-FSOD / COCO 留出集 / 2x2 消融 / 效率 / 分数统计主表
    ├── calibration/           # 500 张 train2017 标定清单、beta 锁文件与 4,340 张留出集清单
    ├── bootstrap/             # 1,000 次按图配对重采样置信区间汇总与原始日志
    └── exploratory/           # 独立存放的早期 pilot 扫参与各域 beta 敏感度回放
```

详细的数据文件索引见 [results/README.md](results/README.md)。

---

## References

- **FSOD-VFM**: Chen-Bin Feng et al., *FSOD-VFM: Few-Shot Object Detection with Vision Foundation Models and Graph Diffusion*, ICLR 2026. ([arXiv:2602.03137](https://arxiv.org/abs/2602.03137))
- **UPN (ChatRex)**: Qing Jiang et al., *ChatRex: Taming Multimodal LLM for Joint Perception and Understanding*, 2024. ([arXiv:2411.18363](https://arxiv.org/abs/2411.18363))
- **PF-RPN**: Qihong Tang et al., *Prompt-Free Universal Region Proposal Network*, CVPR 2026. ([arXiv:2603.17554](https://arxiv.org/abs/2603.17554))
- **CD-FSOD**: Wuti Xiong, *CD-FSOD: A Benchmark for Cross-domain Few-shot Object Detection*, ICASSP 2023. ([arXiv:2210.05311](https://arxiv.org/abs/2210.05311))
- **DINOv2 & Registers**: Oquab et al., TMLR 2024 ([arXiv:2304.07193](https://arxiv.org/abs/2304.07193)); Darcet et al., ICLR 2024 ([arXiv:2309.16588](https://arxiv.org/abs/2309.16588))
- **SAM 2**: Nikhila Ravi et al., *SAM 2: Segment Anything in Images and Videos*, ICLR 2025. ([arXiv:2408.00714](https://arxiv.org/abs/2408.00714))
