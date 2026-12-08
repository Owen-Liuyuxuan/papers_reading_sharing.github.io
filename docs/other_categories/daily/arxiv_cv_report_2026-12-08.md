time: 20261208

# Arxiv Computer Vision Papers - 2026-12-08

## Executive Summary

## 执行摘要

2026 年 12 月 8 日的 10 篇论文共同指向一个趋势：视觉与语言模型正从离线识别走向具备空间、动作和持续感知能力的机器人系统。研究重点不再只是提高单项预测分数，而是让表示保留可操作的几何信息，让规划与执行能利用接触和反馈，并用更细致的基准暴露组合泛化中的失败。

### 主要进展

- **几何与空间表示更受重视。** *On Approximating Universal Representations with Local Orthogonal Atlases* 将跨模态对齐建模为局部几何匹配，在 ScanNet++ 配对检索中将低于 0.5 米召回率提升至 81.4%，并以低条件数保持映射稳定。*Despa* 则通过深度锚定位置编码缓解视觉语言模型的深度与尺度信息丢失，在 SpaBench 上优于匹配数据量的直接微调。室内占据论文 *STAROcc* 针对家具与墙地结构相邻时的语义混淆，报告占据 IoU、语义 mIoU 均有提升，同时降低结构吸引率。
- **具身系统开始整合记忆、触觉与主动感知。** *Self-Refining Scene Memory toward Open-World Robot Autonomy* 把对象记忆更新和不确定性驱动的视点选择结合起来，既有仿真评测，也报告了覆盖 400 余平方米、经历 22 次场景变化的真实室内运行结果。*TouchWAM* 统一触觉、手部动作和视频表示，并用预测触觉误差触发动作修正；真实机器人十项任务平均成功率为 60.1%。*Hear the Contact* 利用接触声音补充人手动作重定向，在仿真点击与轻敲任务中将接触率从 13% 提高到 91%，展示了音频作为接触反馈信号的潜力。
- **规划学习与评测更强调可组合性和诊断性。** *Learning First-Order Symbolic Visual World Models for Multi-Skill Robot Manipulation* 从视觉轨迹和技能标识中归纳符号算子，在未见物体布局上取得 99.0% 有效计划率，并解决全部 72 个 Pocket Trap 任务；但证据限于仿真。*Robo3DSG* 显示，策略在常见空间任务上接近饱和，面对关系组合变化时成功率仍只有 2.7%–25.2%，并将目标选择与关系执行错误拆开测量。*Reducing the Sample Complexity of Sampling-based Control via Horizon Splitting* 从理论上分析分段搜索如何缓解长时域采样的样本增长，并在多个仿真控制任务中观察到收益；其理论条件与实际 MPPI 实现并不完全一致。
- **数据质量和部署约束成为方法的一部分。** *UAVLM* 将多种无人机与交通数据整理为规则增强的视觉语言数据集，规则提高了结构通过率，但小目标定位和密集计数仍有明显不足；边缘模型结果来自单一设备。总体上，本文献显示数据校验、传感器格式统一和资源画像正在与模型设计共同决定系统价值。

### 值得优先阅读全文

1. **面向空间表示与机器人迁移：** *On Approximating Universal Representations with Local Orthogonal Atlases*。其几何诊断、映射构造和多传感器扩展提供了较完整的方法链，适合关注跨模型或跨传感器表示迁移的读者；阅读时可重点核查校准成本及真实部署复现条件。
2. **面向长期自主运行：** *Self-Refining Scene Memory toward Open-World Robot Autonomy*。该工作把对象生命周期、记忆修正与主动观察纳入统一闭环，并提供真实室内证据，适合研究长期场景理解与主动感知的读者。
3. **面向触觉灵巧操作：** *TouchWAM*。其统一表示和预测触觉反馈机制，以及与 OpenWAM 的对照，适合关注跨本体数据扩展和接触控制的读者；变形物与跨来源力值校准仍是开放问题。
4. **面向 VLA 空间能力评测：** *Robo3DSG*。它揭示常规任务成功率难以代表关系级泛化，并提供分解错误来源的评测协议，适合设计空间 grounding 训练与测试的研究者。
5. **面向视觉语言模型几何能力：** *Despa*。深度信息进入位置编码的做法值得关注，尤其适合研究度量空间问答的读者；当前结果仍主要是离线评测。

### 新兴方向

这组论文呈现出三条值得持续跟踪的路线：以深度、局部几何或结构边界约束视觉表示；把触觉、声音和主动视点选择接入预测式闭环；以及通过符号算子、关系级基准和分段控制，提升组合泛化与长时域决策的可诊断性。下一阶段的关键证据将来自动态、多传感器和真实部署评测，特别是传感器不确定性、闭环收益与跨场景泛化能否同时得到验证。

---

## Table of Contents

1. [On Approximating Universal Representations with Local Orthogonal Atlases](#2612.09518v1)
2. [Learning First-Order Symbolic Visual World Models for Multi-Skill Robot Manipulation](#2612.09464v1)
3. [Self-Refining Scene Memory toward Open-World Robot Autonomy](#2612.09451v1)
4. [TouchWAM: Unification Unlocks Scale for Tactile Dexterous World Action Models](#2612.09653v1)
5. [STAROcc: Structural Semantic Attraction-Resistant Modeling for Indoor Open-Vocabulary Occupancy Prediction](#2612.09356v1)
6. [Robo3DSG: Benchmarking Spatial Understanding in Vision-Language-Action Models](#2612.09378v1)
7. [Hear the Contact: Retargeting Human Hand Motion and Sound to a Dexterous Robot Hand with an Acoustic World Model](#2612.09437v1)
8. [Despa: Resolving Spatial Collapse in VLMs via Depth-Grounded Geometry](#2612.09691v1)
9. [UAVLM: A Large-Scale Rule-Augmented UAV Vision-Language Dataset and Edge-Deployable Model Family](#2612.09508v1)
10. [Reducing the Sample Complexity of Sampling-based Control via Horizon Splitting](#2612.09522v1)

---

## Papers

<a id='2612.09518v1'></a>
## [On Approximating Universal Representations with Local Orthogonal Atlases](https://arxiv.org/abs/2612.09518v1)

**Authors:** Alex Junho Lee

**Published:** 2026-12-06

**Categories:** cs.CV, cs.LG, cs.RO

**Abstract:**

Independently trained vision, 3D, event, and handcrafted encoders often capture compatible semantics of the same physical world, yet aligning their frozen descriptors via one global metric-preserving map routinely fails. We show that across curved manifolds, post-hoc metric alignment is generally local under two obstructions. First, scalar mismatch ($ΔS \neq 0$) forbids smooth global state-preserving isometry, while 2-slice curvature mismatch ($Δκ\neq 0$) scales relative-holonomy radius as $|Δκ|^{-1/2}$. We separate this curvature mismatch from linear stretch via tangent-subspace Relative Polar Holonomy. Second, physical observation null-spaces collapse distinct states onto indistinguishable measurements, imposing an encoder-invariant information ceiling. Within these bounds, we construct coordinate-free spherical atlases pairing local rotations (Latent-SO) with a parameter-free polar midpoint (Latent-PG) that preserves non-collapsing null-space conditioning and single-dot-product retrieval. Curvature-guided layer selection, split-conformal sizing, and Sinkhorn-EM bootstrapping further address curved layers, chart budgets, and unpaired scenes. Experiments across analytic manifolds, 11 foundation models, indoor 6-DoF ScanNet++, and multi-sensor outdoor and 2D city-grid benchmarks verify the curvature scaling laws and demonstrate accurate cross-modal retrieval, stable hub inversion, and effective off-route outlier suppression without target coordinates.

### 论文解读
#### 摘要翻译
独立训练的视觉、三维、事件和手工特征编码器，往往描述同一物理世界，却很难用单个全局保距映射对齐。论文指出两类上限：特征曲面的曲率差使全局等距对齐产生不可避免的失真，传感器观测的零空间则会让不同状态变得不可区分。作者据此构造球面局部图册，用局部旋转及极分解中点实现稳定对齐，并结合曲率选层、共形图册定尺和无配对自举，在多个视觉与机器人数据集上验证。

#### 方法动机分析
全局 Procrustes、白化和 CCA 主要处理整体旋转或一阶尺度差，难以吸收随位置变化的内禀曲率。局部神经适配器虽灵活，却可能在未观测方向塌缩，反演条件差。作者假设物理状态构成至少二维的平滑连续流形，冻结编码器在相关局部仍保留可匹配语义；若输入传感器本身抹去信息，则必须引入互补观测。

#### 方法设计详解
输入是两个冻结编码器的特征，先 L2 归一化并用校准数据做 top-K PCA，映射到单位球面。二维探测网格上的相对极全纯率用于分离曲率差和切向伸缩，选择低全纯率层；split-conformal 校准再给出图册预算 M。随后按目标嵌入球面上的 Voronoi 区域拟合局部变换：LATENT-SO 将局部旋转收缩至全局 Procrustes 先验，保持单位条件数；LATENT-PG 则对带旋转先验的岭回归矩阵 W 做 SVD，构造 T(γ)=UΣ^γVᵀ。γ=1/2 时兼顾伸缩补偿和可逆性，条件数是 W 的平方根，且共同未观测方向不塌缩。数据库向量离线乘以 T^{-T}，在线查询仍只需一次内积。没有密集配对时，Sinkhorn-EM 逐级细化从 1、4、16 到 M 个图册，可选用 FGW 引入关系结构；多个传感器也可分别对齐到共享枢纽。ViT 特征的有限差分需先平滑并裁边，以抑制 patch 边界和填充伪影。文中探测用 σ=1.25 平滑、边界裁去 4 个单元；户外评估取 K=128，1 核 Ryzen 9 5900XT CPU 在线推理延迟约 0.019 ms/query。

#### 方法对比分析
相比全局 CCA 或 Procrustes，图册可跟随位置变化的旋转漂移；相比无约束局部仿射，它把未观测方向锚定到正交先验，反演更稳定；相比 MLP，变换闭式求解且数据库可预变换，这是本文的主要创新。代价是需要局部覆盖、校准数据或足够好的自举先验，且默认状态结构平滑连续。

#### 实验分析（精简版）
论文覆盖解析曲面、11 个视觉基础模型、ScanNet++、户外多传感器路线和 Seoul/Toronto 街景网格。ScanNet++ 的 224 组 6-DoF 配对上，LATENT-PG 在 <0.5 m 召回率为 81.4%，高于 LATENT-SO 的 75.1%；条件数为 5.0，而局部仿射为 5,910。城市实验中 Seoul/Toronto 的离路线误报由局部仿射的 6.9%/18.6% 降至 PG 的 1.3%/2.3%，增加门控后为 0.1%/1.1%。证据范围广但来自单篇预印本；夜间物理信息缺失仍无法通过静态映射恢复。

#### 实用指南
文中未给出代码链接或明确开源承诺。复现需冻结编码器、建立校准配对或自举池、统一 PCA 维数 K，并重点复核探测网格、平滑裁边、局部带宽及图册数。向机器人迁移时，可用于相机、LiDAR、事件与传统描述子的离线地图对齐；部署前须按空间不相交路线评估，防止校准邻近造成记忆效应。无配对迁移依赖初始化质量，动态环境下可能需要在线更新。

#### 总结
曲率不同就局部对齐

1. 冻结编码器特征并投到单位球面。
2. 探测相对曲率，选层并确定图册数。
3. 拟合带正交先验的局部旋转或极分解中点。
4. 数据库离线变换，在线内积检索；需要时用 OT 自举或多传感器枢纽融合。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.09518v1)
- [arXiv](https://arxiv.org/abs/2612.09518v1)

---

<a id='2612.09464v1'></a>
## [Learning First-Order Symbolic Visual World Models for Multi-Skill Robot Manipulation](https://arxiv.org/abs/2612.09464v1)

**Authors:** Abhiroop Ajith, Constantinos Chamzas

**Published:** 2026-12-06

**Categories:** cs.RO

**Abstract:**

First-order symbolic world models enable robots to plan over long horizons and generalize to scenes with more objects, but existing methods typically assume predefined object states or skills with explicit object arguments. We present a framework that learns first-order STRIPS world models directly from RGB-D transitions and opaque skill IDs, without ground-truth object masks, poses, or skill-to-object bindings. From interaction data, our method discovers object masks, encodes each object into discrete codes that separate what changes under a skill from what stays fixed, and uses CP-SAT to learn object predicates, lifted operators, and the conditions identifying which object each skill affects. In preliminary MuJoCo experiments with 34 prehensile and non-prehensile skills, models trained only on 3-object scenes generalize zero-shot to 66 unseen 4-6 object tasks directly from start and goal images, including non-monotonic pick-and-push rearrangements. Across three seeds, our framework finds valid plans for 99.0% (196/198) of tasks and achieves 87.4% (173/198) open-loop execution success.

### 论文解读
#### 摘要翻译
本文提出从机器人RGB-D交互转移与不透明技能编号中，直接学习一阶STRIPS视觉世界模型。方法不需要真值对象掩码、位姿或技能到对象的绑定：先发现对象，再把对象编码为区分技能变化与稳定属性的离散码，最后用CP-SAT学习对象谓词、提升技能算子及目标绑定条件。MuJoCo实验使用34种抓取、放置和推动技能；仅用三物体场景训练，在未见的4–6物体任务上实现零样本规划。

#### 方法动机分析
单一场景符号难以适应物体数量变化；现有一阶规划方法通常需要预先分好的对象状态，或要求技能明确接收对象参数。作者的假设是，若固定视角RGB-D转移能提供稳定的对象线索，且一个技能至多改变一个对象，就能从交互中共同恢复对象表示、符号规则和作用对象。

#### 方法设计详解
输入是相邻RGB-D图像与离散技能ID，输出是从起始图像到目标图像的技能计划。
1. 对象发现：利用固定相机的背景差异，并结合颜色、深度及预训练DINOv2特征形成对象掩码；模块训练后冻结。
2. 离散编码：共享编码器把每个掩码经有限标量量化（FSQ）映射为动态码和不变码。动态码记录技能引发的变化；不变码保存对象身份/外观线索。
3. 动态学习：技能条件的集合预测器预测受影响对象及其后续码，以匈牙利匹配处理无序对象；EMA教师稳定训练，逆向模型从转移预测技能ID。
4. 不变学习：同一物体移动前后的视图由VICReg拉近，同帧不同物体用间隔损失区分；编码器固定后将数据转成离散对象转移。
5. 符号归纳：CP-SAT学习动态码对应的可变谓词、不变码对应的静态谓词，为技能学习唯一目标对象的选择条件，并拟合STRIPS增删效果。适用性、后继一致性和未执行技能作为软约束；再把相同符号状态合并，归并可共享条件与效果的技能。
6. 规划：起点和目标图像分别转换为对象符号状态，再用广度优先搜索找最短技能序列。训练集为160个三物体episode、共4592条转移，使用34种技能；推理阶段对离散符号状态执行广度优先搜索。

#### 方法对比分析
相较整场景单符号模型，谓词按对象实例化，因而可扩展物体数量；相较依赖对象输入参数的技能学习，它从不透明技能ID中学习目标绑定。其核心贡献是联合恢复视觉对象、对象级可变/静态属性和提升算子，再交给经典搜索。适合技能离散且单次主要作用于单个实体的长时序重排任务；多物体同时作用或相机不断移动时，现有假设可能不成立。

#### 实验分析（精简版）
在MuJoCo UR16e数字孪生、三个随机种子的198个未见4–6物体任务上，完整BFS找到196个有效计划（99.0%），开环执行成功173个（87.4%）。作为搜索对照，贪心法解决30/198，禁止移动已到目标物体的单调BFS解决124/198；完整方法解决72/72个Pocket Trap。仍有低层抓取/推动失败，且两项规划失败来自目标与起点对同一物体产生不一致不变码。证据是仿真结果，尚无真实机器人验证，也没有与其他学习世界模型的直接比较。

#### 实用指南
论文未提供代码或真实机器人复现结果。复现需实现固定相机对象发现、FSQ双码编码、CP-SAT软约束归纳及BFS，并复现34技能数字孪生和三种子协议。作者报告40个训练episode时，完整流程转移准确率94.0%、规划成功率96.5%；数据再减少时视觉编码先成为瓶颈。迁移到实体操作可加入闭环执行与失败后重规划；迁移到自动驾驶可借鉴实体级事件和技能条件抽取，但需要扩展为多主体联合变化及不确定状态模型。

#### 总结
核心思想：从视觉交互中归纳对象级技能规则
1. RGB-D转移发现对象掩码。
2. FSQ把每个对象编码为动态码与不变码。
3. CP-SAT恢复谓词、技能目标和提升算子。
4. 将起点、目标图像符号化后用BFS规划。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.09464v1)
- [arXiv](https://arxiv.org/abs/2612.09464v1)

---

<a id='2612.09451v1'></a>
## [Self-Refining Scene Memory toward Open-World Robot Autonomy](https://arxiv.org/abs/2612.09451v1)

**Authors:** Mingjie Zhang, Tengkai Zhuang, Xinlu Yan, Chengkai Wu, Guiyong Zheng, Jinni Zhou, Jie Mei, Jun Ma, Boyu Zhou

**Published:** 2026-12-06

**Categories:** cs.RO

**Abstract:**

Persistent scene memory that organizes spatial and semantic knowledge is fundamental to long-term robot autonomy. However, existing scene memories largely rely on passive observations, with limited ability to actively resolve their own knowledge gaps. We present SMART (Self-refining Memory for Autonomous RoboTs), a closed-loop framework for autonomous construction, maintenance, and refinement of open-vocabulary scene memory. SMART uses a 3D object--region graph and extracts discriminative instance descriptors through mask-conditioned attentive readout of a single full-image encoding. It maintains reliable object memories through context-debiased association, fragment merging, and evidence-based lifecycle updates, while organizing functional regions using reliable multi-view semantics. To actively refine its memory, SMART jointly selects viewpoints to observe unexplored space, visually unobserved surfaces, and uncertain objects, organizing observations through its evolving region structure. On Replica and ScanNet, SMART improves object-memory panoptic quality over the strongest baselines by 39.2% and 131.1%, respectively, achieving up to 4.3$\times$ the throughput of the fastest baseline. In closed-loop exploration, SMART achieves the highest mean memory quality while traveling 11.7% less than the shortest-distance baseline. Real-world experiments demonstrate autonomous acquisition of 380 objects across nine functional regions in over 400 m$^2$ of unknown space. During a separate one-hour mission involving 22 object-level changes, SMART continuously updates the same memory without resets, achieving 95.1% success across 184 navigation tasks.

### 论文解读

#### 摘要翻译

SMART提出一种能自我修补的开放词汇场景记忆。机器人持续记录空间、物体及功能区域关系，并根据未知空间、未观察表面和不确定对象安排观察。论文在Replica、ScanNet和MP3D评估记忆质量，并用移动机器人验证大空间建图、开放式分区和动态跟踪。

#### 方法动机分析

现有场景记忆通常把观测融合进地图，却很少主动判断“还缺什么证据”。覆盖完整不代表身份可靠：遮挡和视角变化会造成碎片，背景语义会误导匹配，对象消失后旧条目仍可能被导航使用。SMART假设存在信念、视角差异和区域结构能转成感知目标，使记忆参与规划并据新观测修正。

#### 方法设计详解

系统输入为RGB-D相机与LiDAR数据，输出增量空间地图、开放词汇对象记忆及功能区域图。RGB图像分别交给YOLOE-PF和SigLIP2：前者生成实例掩码，后者只编码一次整幅图像；掩码投影到图像patch后，引导MAP注意力聚合对象特征。深度将掩码反投影到三维，DBSCAN和体素下采样得到对象几何。这样避免对每个物体裁剪重复编码，同时保留实例级描述。

对象记忆保存体素、融合描述、视角原型、存在log-odds和生命周期。关联时削弱全局/区域共现上下文，再结合几何重叠和特征相似度。长期争夺相同体素或反复竞争同一观测的条目可触发合并，并经历史、特征和共现检查。命中增加存在信念；仅可见且未遮挡时的缺失才降低信念。

区域记忆先在自由空间拓扑中寻找通行瓶颈，再依据多视角语义分布形成区域。低置信语义边界更容易切开，从而支持没有墙体隔开的开放空间功能分区。主动感知将需求分为未知空间frontier、激光已建图但相机未观察的表面、存在或身份不确定的对象。系统生成可达视点及其可见性矩阵，用词典序set-cover先减少视点数量，再优化移动代价；之后先安排跨区域次序，再在当前区域内替换成覆盖足够、路径更省的观察点。每次只执行当前首个目标，收到新数据后维护记忆并重规划。

#### 方法对比分析

传统frontier探索侧重空间覆盖，语义探索常用栅格信息增益；SMART还针对对象记忆不确定性，并联合覆盖需求。它共享整图编码、按掩码读出对象特征；set-cover在路线排序前去掉重复视点。本质区别和创新贡献是让持久记忆诊断、主动感知与区域路线在同一闭环，适合长期室内导航与找物。

#### 实验分析（精简版）

固定观测按时间顺序处理Replica 8个、ScanNet 5个场景，对比ConceptGraphs、HOV-SG和DualMap。对象PQ分别为0.3617、0.3139，较最强基线提高39.2%、131.1%；吞吐8.64/12.04 FPS，为最快基线的4.2/4.3倍。七个未知场景探索中，记忆质量领先且路程少11.7%。实机在400余平方米确认380个对象、九个区域；一小时任务中184次导航成功175次（95.1%）。实机硬件较强，效果依赖上游检测、深度和定位。

#### 实用指南

论文未说明代码发布。复现需配置YOLOE-PF、SigLIP2、RGB-D几何和自由空间拓扑，并调节关联、生命周期及视点参数。基准使用RTX 3090 Ti；实机用RTX 5090 Laptop、Fast-FoundationStereo和FAST-LIO2，速度上限0.30 m/s。迁移时应核对视场、遮挡判断和维护/规划延迟。

#### 总结

核心思想：让记忆主动寻找缺失证据。

1. 共享整图特征并按实例掩码读出对象描述和几何。
2. 用去偏关联、碎片合并和存在信念维护对象记忆。
3. 融合多视角语义，组织开放空间中的功能区域。
4. 将空间与对象不确定性转成联合视点覆盖任务。
5. 执行观察、更新记忆并持续重规划。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.09451v1)
- [arXiv](https://arxiv.org/abs/2612.09451v1)

---

<a id='2612.09653v1'></a>
## [TouchWAM: Unification Unlocks Scale for Tactile Dexterous World Action Models](https://arxiv.org/abs/2612.09653v1)

**Authors:** Jianyi Zhou, Yunhao Li, Jiangbo Pei, Feiyang Hong, Maosheng Sun, Kai Tang, Junyu Qu, Daoxuan Zhang, Yujie Wei, Yongjue Cen, Xushi Wang, Weisheng Dai, Ziteng Gao, Kaiyu Hu, Weili Guan, Shuo Yang

**Published:** 2026-12-06

**Categories:** cs.RO

**Abstract:**

Large language and multimodal foundation models have achieved broad generalization by scaling on abundant internet data in unified formats, motivating similar efforts in robotic manipulation. Scaling tactile dexterous manipulation, however, faces a compounded bottleneck: real-robot dexterous and tactile data are costly and scarce, while existing datasets are fragmented across robot embodiments, multi-fingered hands and incompatible tactile sensors. We introduce TouchWAM, a predictive-and-reactive tactile dexterous world action model built on unified cross-embodiment protocols and visual tactile estimation from egocentric human video. Three unified formats standardize the data: a unified tactile latent over tactile images, deformation maps and force signals on shared regions; unified hand slots aligning diverse hands with those regions; and a unified arm frame for delta end-effector motion. A visual tactile estimator predicts palmar contact and intensity from sensorless human video in the same latent, so touch scales with video volume. TouchWAM adds a tactile flow stream to a video-action diffusion backbone to predict future video, actions and tactile latents; a tactile reflex corrects ongoing actions and replans early when measured and predicted touch differ. Pre-trained on 8,048 hours of unified data, TouchWAM outperforms the strongest vision-language-action and world action model baselines on four simulation benchmarks: HandsOn Core-50 (43.0% vs. 29.1%), Bench2Dex (69.3% vs. 65.4%), UniVTAC (93.0% vs. 90.3%) and DexJoCo (80.4% vs. 65.3%). On HandsOn Core-50 and Bench2Dex, it also surpasses robot-use agents based on frontier foundation models. On ten real-world tasks, it reaches 60.1% success (vs. 45.8%). Ablations confirm data scaling, cross-hand/sensor transfer, and gains from touch and the reflex. We release data, checkpoints, infrastructure, format specifications and the encoder.

### 论文解读

#### 摘要翻译

触觉灵巧操作难以靠扩大数据规模获益：真实触觉演示稀少，手型、传感器和动作坐标又不兼容。TouchWAM提出统一触觉潜变量、解剖手指槽位和手臂动作坐标，并从无传感器的人类第一人称视频估计触觉。它以视频—动作扩散模型为主干，增加触觉流联合预测未来画面、动作和触觉，再用反射器在执行中发现偏差、修正动作并提前重规划。模型使用8,048小时数据，在四个仿真基准和十项实机任务上优于相应基线。

#### 方法动机分析

多指手关节编号、方向、传感器读数和机械臂坐标缺少共同语义，直接拼接会造成矛盾监督；触觉数据也难以在每种硬件上独立积累。作者假设先统一接触位置、关节动作和臂端运动语义，便能让零散机器人数据与人类视频共享模型知识。

#### 方法设计详解

输入→编码→生成→纠偏构成完整pipeline：触觉侧定义67个身体区域，将触觉图像、形变图和力信号经共享编码器变为每区每帧四个潜变量；编码器用掩码预测和共享物理量读出训练。人类视频端由DINOv3提取图像特征，结合逐帧MANO手网格预测掌面接触概率和相对强度，再编码到相同区域空间。手部动作映射到24个解剖关节槽位，未驱动关节由掩码排除；手臂动作是当前末端位姿的相对增量，并统一为前、左、上坐标。TouchWAM采用30层视频DiT与动作DiT，每层联合注意力交流，每五层插入一个256维触觉流块，联合预测视频、32步动作和未来触觉，训练采用flow matching。推理用10步去噪，通常执行动作块前16步；预测与实测触觉差异超阈值时，反射器修正剩余动作并触发重规划。

#### 方法对比分析

相较只扩展视觉动作的WAM，TouchWAM增加可选触觉预测流，避免触觉区域扩大主干序列。相较为各传感器配置独立前端的策略，它用共享区域地址与物理读出建立跨传感器对应；且同时支持触觉图像、形变图和力信号。核心贡献是让可检查的数据格式连接规模化预训练与快速接触反馈。

#### 实验分析（精简版）

论文评估四个仿真套件及十项实机任务。HandsOn Core-50成功率为43.0%，高于OpenWAM的29.1%；十项实机任务平均为60.1%，OpenWAM为45.8%。Bench2Dex使用触觉为69.3%，移除触觉为63.9%；跨形变传感器与压力手套的力和位置读出相关性分别为0.99与1.00。局限是无演示任务Transfer-16总成功率仅1.1%，变形物任务仍未解决；视频估计的相对强度不是校准力。

#### 实用指南

论文发布数据、检查规范、编码器、模型和基础设施。复现应核对数据源、时间对齐、槽位符号、坐标系和逐条轨迹质量。预训练配置为128张A800、BF16、ZeRO-2、全局batch 6,144、AdamW学习率1e-4；实机推理目标频率30 Hz。迁移新手型需建立解剖槽位并微调；新传感器需注册区域与归一化统计。预测偏差触发重规划可迁移到其他任务，但需按传感器、动力学和控制频率重新验证。

#### 总结

核心思想：统一表示后扩展触觉经验

1. 对齐传感器、关节槽位与动作坐标。
2. 用机器人触觉和人类视频共同训练预测模型。
3. 依据触觉偏差修正动作并提前重规划。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.09653v1)
- [arXiv](https://arxiv.org/abs/2612.09653v1)

---

<a id='2612.09356v1'></a>
## [STAROcc: Structural Semantic Attraction-Resistant Modeling for Indoor Open-Vocabulary Occupancy Prediction](https://arxiv.org/abs/2612.09356v1)

**Authors:** Hang Li, Zhiwei Xu, Xianda Li, Zhenning Shi, Panlong Tan, Tao Li

**Published:** 2026-12-06

**Categories:** cs.CV

**Abstract:**

Open-vocabulary 3D occupancy prediction enables embodied robots to perceive navigable space and diverse object semantics. Under geometry-only supervision, Gaussian-based methods learn dense occupancy from binary occupancy labels while transferring semantics from pretrained vision-language models. However, semantic predictions of objects adjacent to walls and floors are systematically biased toward these structural surfaces, a directional failure termed structural semantic attraction. To address this problem, we propose STAROcc. Semantic-Anchored Gaussian Expansion constructs asymmetric ray-wise geometric support on both sides of the estimated surface while preserving image-aligned semantic centers, improving robustness to monocular depth uncertainty. Multi-view Attraction-aware Semantic Calibration exploits multi-view consistency and region-level evidence to recalibrate structurally biased Gaussian responses during training. Finally, the Contrastive Set-Valued Taxonomy Decoder improves fine-grained semantic coverage and inter-class discrimination through contrastively selected semantic support sets. Extensive experiments on the Mini and Full scales of the Occ-ScanNet benchmark demonstrate the effectiveness of STAROcc without voxel-wise 3D semantic supervision. STAROcc achieves $62.29$ occupancy IoU and $25.23$ semantic mIoU on the Occ-ScanNet dataset, while substantially reducing the structural attraction rate from 55.61% to 39.32%. Quantitative zero-shot evaluation on the ReplicaOcc dataset further demonstrates improved semantic prediction for several unseen categories. Code will be released at https://github.com/Leooncode/STAROcc.

### 论文解读

#### 摘要翻译
室内机器人需要同时知道哪里可通行、空间里是什么物体。现有开放词汇占据方法可以借助预训练视觉语言模型获得语义，却会把靠墙、靠地面的家具等物体误判成墙或地面。作者称此现象为“结构语义吸引”，并提出STAROcc：用非对称射线扩展缓解单目深度误差，用多视角证据校准被结构类别吸引的语义，再以细粒度语义集合改进类别区分。在无需体素级三维语义训练标签时，该方法提升Occ-ScanNet结果，并降低结构吸引率。

#### 方法动机分析
问题的关键在于错误有方向且集中于物体与墙地边界。作者统计显示，距离结构边界1个体素时，非结构类别被预测为墙/地面的比例为61.2%，反向错误只有15.2%。他们假设深度误差会让Gaussian越过边界，邻近结构会污染图像语义，而单一文本原型难覆盖“家具”这类宽泛概念。于是方法分别处理几何定位、语义证据和类别解码。

#### 方法设计详解
输入一张RGB图像，系统估计深度、提取视觉语言特征，并沿相机射线初始化Gaussian，再聚合成体素占据和语言特征，最后为占据体素预测开放词汇类别。
1. **SAGE几何与语义双中心。** 在每条射线上，模型复用已有网络预测可扩展跨度，为几何支持同时向表面前后扩展；前向较短、后向较长，以照顾深度高估和物体内部/遮挡区域。每个Gaussian的几何中心随扩展移动，语义中心仍留在原来的图像对齐深度假设上，避免把物体语义一起推到墙面。
2. **MASC多视角校准。** 训练时将Gaussian投影到邻近有位姿的图像，检查可见性并收集两种非结构证据：中心周边五点的Trident特征，以及SAM区域内的平均特征。只有当前响应偏向墙/地面而两类证据都稳定支持非结构类别时，才用排序损失压低结构分数。校准在训练进度30%至40%间逐渐启用；推理只需单张图像。
3. **CSTD集合式解码。** 从训练图像中的冻结语义响应收集细粒度概念，再按目标类相似度与竞争类别相似度的差值筛选、去冗余，每类最多保留八个概念。把这些概念与原类别文本原型组成支持集，用尺寸归一化log-mean-exp计算类别分数；没有支持集的新类别仍可退回单原型匹配。

#### 方法对比分析
相较LegoOcc等单侧射线扩展与单原型解码，STAROcc把几何覆盖和语义位置拆开，并把结构混淆作为训练时可选择校准的对象。相较依赖额外三维语义监督的方法，它只用占据、深度和图像语义特征训练；SAGE和CSTD不增加训练目标，MASC也不增加推理分支。适合室内单目场景中墙地边界密集、物体语义易混淆的任务。

#### 实验分析（精简版）
在Full Occ-ScanNet上，STAROcc的占据IoU为62.29、语义mIoU为25.23；LegoOcc分别为59.50和21.05。结构吸引率由55.61%降至39.32%。ReplicaOcc上作者用Occ-ScanNet模型直接测试十个新类别，均报告相对提升，但若干新类绝对IoU仍很低。测试以室内扫描为主；论文也指出强背光、反射与发光显示器会造成几何和语义边界错误。

#### 实用指南
论文给出实现设定：输入缩放至480×640，深度先验使用Depth Anything V2 ViT-B，语义特征使用冻结Trident CLIP ViT-B/16；SAGE设K=8、前向比例ρ=0.15、最大跨度5米。Full训练10个epoch，Mini训练20个epoch，使用4张RTX A6000，batch size为每GPU 2，初始学习率2×10⁻⁴。单张RTX 4090、batch 1的推理为20.57 FPS；代码计划开源。迁移到移动机器人或自动驾驶可借鉴“边界距离分桶+定向混淆率”诊断，并以时序或多传感器证据替代邻视角证据，但动态物体和道路场景须重新验证。

#### 总结
核心思想：几何扩展与语义对齐分开
1. 单图像提深度、语义并生成射线Gaussian。
2. SAGE扩展几何支持，同时固定语义中心。
3. MASC以多视角和区域证据修正结构偏置。
4. CSTD用细粒度语义集合解码占据类别。
5. 输出开放词汇占据图，并用SAR检查边界混淆。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.09356v1)
- [arXiv](https://arxiv.org/abs/2612.09356v1)

---

<a id='2612.09378v1'></a>
## [Robo3DSG: Benchmarking Spatial Understanding in Vision-Language-Action Models](https://arxiv.org/abs/2612.09378v1)

**Authors:** Huy Hoang Nguyen, Truong Thanh Nguyen, Doanh Le Thien, Pham Tri Quang, Daniel Sonntag, Minh Nhat Vu, Duy Minh Ho Nguyen, Vien Anh Ngo, Ngan Le

**Published:** 2026-12-06

**Categories:** cs.RO, cs.CV

**Abstract:**

A vision-language-action model (VLA) that succeeds 99% of the time on LIBERO-Spatial can still fail to tell the correct object when visually identical objects are rearranged. Current benchmarks cannot expose this, because they score whether a task finished, and cannot distinguish between errors in selecting the intended object based on its spatial relation and errors in achieving the requested relation. We introduce Robo3DSG (Robot 3D Scene Graph), a dataset and benchmark that measures spatial understanding at the level of the relation. The dataset contains 38k demonstrations over 400 relation cells, of which 132 are held out, and spans a single arm and a bimanual humanoid. Four evaluation levels compose changes along four dimensions: visual, semantic, object-anchor distance, and spatial configuration. Every layout, demonstration step, and evaluated rollout carries a hierarchical 3D scene graph whose layers run from the task to the objects and the end effector, and whose edges store the measured value of every relation. We define spatial understanding as relational binding, metric acuity, and relational production, and measure each with its robustness under composition. Our experiments suggest that current VLAs remain limited in grounding spatial instructions in metric geometry and updating object selection when relations change.

### 论文解读
#### 摘要翻译
视觉—语言—动作模型即使在LIBERO-Spatial上接近满分，也可能无法在多个外观相同的物体中选出指令指定者。现有基准只看任务是否完成，难以区分关系目标选错与动作执行失败。Robo3DSG提出含38,098条示范、400个关系单元（132个留出）的数据集和基准，覆盖Franka机械臂与GR1人形机器人。它用逐步更新的层级3D场景图记录任务、物体和末端执行器间的度量关系，并从关系绑定、距离敏锐度和关系生成三个方面衡量空间理解。

#### 方法动机分析
核心驱动力是把“碰巧完成”与“依据空间语言完成”区分开。相同碗/罐让关系词和锚点成为目标身份的关键线索；但纯成功率无法说明策略是否遵循指令，也不能分开选错与放置不准。作者假设可将空间理解转化为关系级观测：先检查参照关系选物，再检查目标关系是否达成，并测量整个过程中物体间的几何关系。

#### 方法设计详解
任务由两部分组成：从三个外观相同的候选物中选出满足“在锚点右侧”等参照关系者，再把它放到相对另一锚点的目标关系区域。层级3D场景图含任务、锚点区、位置、物体和末端执行器等节点；空间边记录三维偏移、中心距离和物体足迹间隙，交互边记录抓取、持有和目标关系。整体pipeline是“图像/指令/机器人状态输入→关系目标解析→候选物选择→关系约束放置→场景图评分”。图结构模块负责把任务、锚点区、物体和末端执行器关联；关系测量模块输出三维偏移、中心距离与足迹间隙；评分模块核验抓取、目标关系和非目标扰动。图每步以20Hz更新。训练数据集含38,098条Franka与GR1成功示范，策略微调后再评估，推理输入仍只有图像、语言和机器人状态。
基准施加四类变化：视觉外观（背景、光照、杂物）、语义表达（同义改写、关系翻转）、候选物与锚点间距、空间配置（加入相同候选或移动锚点）。难度由训练布局上的seen、单因素增强L1–L3，以及组合变化medium/hard构成。RSR为选择正确、最终满足放置关系且未扰动受保护物体的rollout比例；另行报告选择率和正确选择后的放置率，用于归因。

#### 方法对比分析
LIBERO及其扩展主要以任务成功或视觉/语言鲁棒性为核心；空间问答数据集检验关系理解，却没有闭环操纵。Robo3DSG把测量单位推进到“某个目标—锚点关系”，以连续几何边和时序场景图同时覆盖选物、操作与结果。它的贡献是基准和标注/评分体系，能回答错误发生在哪一步，不是新策略模型。其关系标签依赖仿真状态，和实机视觉估计存在差距。

#### 实验分析（精简版）
Franka上11种策略的LIBERO-Spatial成功率达97.3%–99.6%，但Robo3DSG训练后的hard关系成功率只有2.7%–25.2%，显示接近满分的旧基准不足以代表关系变化下的泛化。七种策略中，“nearest”都是最难选择的关系；π0.5在nearest错误中68.9%选到了相对错误锚点仍满足关系的物体，高于随机错误选择的51.3%。结果来自仿真、单训练种子、且策略训练预算不等；GR1与Franka环境和控制不同，跨具身差异不能单独归因于机器人形态。

#### 实用指南
作者提供两具身示范、场景图、评分与评估流程，可用于关系级VLA基准测试或场景图辅助监督。复现需保留候选选择和放置阶段的独立标签，并按起始关系、末端目标、非目标扰动分别计分；原协议Franka每检查点6,000次、GR1为5,700次rollout。可迁移到实机的关键是以跟踪/重建获得对象几何，并显式处理遮挡与测量不确定性。当前论文没有实机结果，因此模拟器标签精度不能视为实机验证。

#### 总结
核心思想：把空间理解落实为关系级操纵测量
1. 用相同候选和明确锚点构造选取—放置任务。
2. 记录逐步3D场景图与测量关系。
3. 改变外观、措辞、距离、配置并逐级组合。
4. 分别评估选物、放置和场景保护，定位泛化缺口。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.09378v1)
- [arXiv](https://arxiv.org/abs/2612.09378v1)

---

<a id='2612.09437v1'></a>
## [Hear the Contact: Retargeting Human Hand Motion and Sound to a Dexterous Robot Hand with an Acoustic World Model](https://arxiv.org/abs/2612.09437v1)

**Authors:** Ruochen Hou, Dennis W. Hong

**Published:** 2026-12-06

**Categories:** cs.RO

**Abstract:**

Manipulation research asks robots to move objects. In skills such as the tapping, knocking and scratching of ASMR, the object stays in place and the outcome is the sound the hand makes on it. Retargeting such a skill to a robot hand by motion alone fails: a robot hand of different size moves like the human hand but touches with the wrong part, at the wrong time, or not at all, and the stationary object reveals none of it. The missing contact information is in the sound. Every contact makes the object vibrate, so one microphone captures contact information from anywhere on the hand, including the nails and the finger joints, where tactile sensors do not reach and cameras blur the contact. We propose to retarget with two references at once, the motion of the human hand and the sound it made: the robot hand moves as the human hand does and must produce the same sound, so the sound corrects the contacts that motion alone gets wrong. To predict the sound of a robot contact, we learn an acoustic world model from human demonstrations. It takes a hand-independent description of the contact and a short sound signature of the object, so it transfers to the robot hand, and to a new object after a few taps. A planner then finds arm and hand motion that follows the demonstration and whose predicted sound matches the recording, first by gradient-based planning, then by MPPI. In simulation, on 630 clicks and taps of test demonstrations, a robot that follows the hand motion alone touches the object in time for 13% of them; with the recorded sound as a second reference it does so for 91%, and its contacts sound like the demonstration. In a hardware experiment involving 48 nail clicks across three objects, following the hand motion alone produces only 2 clicks, whereas the gradient-based plan produces 40. After MPPI refinement, the robot produces all 48 clicks, 47 of them with the correct nail contact.

### 论文解读
#### 摘要翻译
本文研究机器人如何学习在人类手部动作之外，还复现指甲点击、敲击等接触声音。作者提出声学世界模型，利用人类示范训练，再把预测声音接入机器人动作规划。在630次仿真点击和轻敲中，运动单独重定向的接触率为13%，加入声音信息后升至91%；真实机器人完成48次点击，其中47次由指甲正确接触。
#### 方法动机分析
这类任务的物体保持静止，操作结果是手与物体接触时产生的声音，跟踪物体运动因此无法监督成功与否。仅拟合手部姿态也不够：人手与机器人手的尺寸、指甲和速度不同，几毫米误差就可能错过物体或用错部位。相机容易被手指遮挡，指甲和关节又难布置触觉传感器。作者假设接触振动能由一个麦克风捕获，可补充几何运动对时刻、接触部位及力度的约束。
#### 方法设计详解
流程从双目视频、物体模型及48 kHz录音开始。视觉系统恢复手指关键点及物体位姿；对每根手指计算与物体表面的三段间隙、闭合速度、滑动速度和指甲/皮肤相对位置，作为跨手型共享的接触描述。声音被转换成40个频带的对数功率，每个视频帧有4个8.3 ms时间片。每个物体只需少量敲击就可获得频带能量分布、衰减和模态声纹。模型以每指最近8帧接触描述和物体声纹为输入，输出模态激励与冲击/擦划噪声谱；模态累积体现物体的振铃，接触描述决定激励强弱。模型先用ObjectFolder 2.0合成碰撞预训练，再以31分钟录音训练，并按20秒片段划分验证集和测试集。

规划器把声音响度上升检测出的时刻作为接触时序，视觉提供演示中接触的手指部位和物体位置。联合目标包括：跟随演示运动、让预测声音接近录音、在指定时刻让指定部位接触指定位置，以及满足关节和碰撞约束。7自由度手臂与17自由度手部共同做400步梯度优化。随后MPPI在物理仿真中处理伺服和碰撞误差，每轮采样256条未来12帧动作，执行加权解的前2帧后再规划。
#### 方法对比分析
几何重定向拟合姿态，物理方法追踪物体运动；本文将声学预测纳入规划，形成跨手型接触监督。时刻表提供接触时间，声谱误差约束接触声。相比指尖触觉，麦克风覆盖指甲和指关节；相比视觉，它不易受遮挡。新物体需敲击采集声纹。
#### 实验分析（精简版）
仿真评估包含630次点击/轻敲及43次敲击。630次任务中，运动参考经精炼后仅13%发生接触，加入声音时序后为90%，再加入声谱误差为91%，79%接触部位正确；声谱误差还将响度相关由0.35提高到0.60。真实机器人在三个物体上的48次点击中，运动单独得到2次，梯度规划40次，MPPI后48次，47次使用正确指甲部位。六种未见物体中，箱子、书本和平板的精炼接触率为76%，两只陶瓷杯仅31%和12%。主要局限是擦划复现不完整、真实硬件只有一段点击序列，噪声鲁棒性和跨人泛化尚未验证。
#### 实用指南
论文未提供代码或模型发布信息。复现需具备双目手部与物体跟踪、音视频时间同步、每种对象的短音频校准、手部正向运动学及接触几何模型，并实现可微声学预测与物理仿真MPPI。报告的部署硬件为7自由度机械臂和带指甲的17自由度ORCA手；控制与音频特征按30 Hz视频帧对齐，声学时间分辨率为8.3 ms。迁移到其他灵巧手时，需重建接触几何和关节约束，并重新评估麦克风位置、噪声、材料差异及动作速度。较适合接触声音清晰、物体静止的敲击任务。
#### 总结
核心思想：用声音监督手部接触
1. 采集人手运动、物体几何和接触录音。
2. 提取手型无关接触描述及对象声纹，预测接触声音。
3. 联合运动、声谱和接触时序做梯度规划。
4. 用物理仿真中的MPPI修正真实碰撞与伺服误差。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.09437v1)
- [arXiv](https://arxiv.org/abs/2612.09437v1)

---

<a id='2612.09691v1'></a>
## [Despa: Resolving Spatial Collapse in VLMs via Depth-Grounded Geometry](https://arxiv.org/abs/2612.09691v1)

**Authors:** Yujing Lou, Pingyi Chen, Shen Cao, Lubin Fan, Yue Wu, Lizhuang Ma, Jieping Ye

**Published:** 2026-12-06

**Categories:** cs.CV, cs.AI

**Abstract:**

Vision-Language Models (VLMs) excel at open-world 2D perception but struggle with precise metric spatial reasoning, a key requirement for applications like autonomous driving, navigation, and embodied intelligence. We identify this as a structural limitation: images are 2D projections of the 3D world, inherently suffering from projective ambiguity, while VLM components favor semantic understanding and rely on 2D positional bias, leading to Spatial Collapse. To address this, we propose Despa, a Depth-grounded spatial VLMs that injects depth-based geometric information via Geometric Positional Embedding (GPE) and Depth-aware Rotational Positional Embedding (DoPE). To expose masked limitations in current benchmarks, we construct SpaDataset (1.7M QA pairs) and SpaBench (2,051 QAs), to our knowledge the largest fine-grained training corpus and benchmark suite for metric spatial reasoning. They cover three difficulty levels and ten sub-tasks across diverse settings. The fine-tuned Despa-4B model consistently outperforms general-purpose, closed-source, and specialized VLMs on SpaBench by 27.9% over Qwen3-VL-235B-A22B and 31.1% over GPT-5.2, generalizes to MSMU (66.3%), RefSpatial-U (42.4%), and the multi-frame VSI-Bench (66.0%), and consistently lifts LLaVA-1.5, Qwen2.5-VL, and Qwen3-VL backbones, achieving the performance with only a 4B model.

### 论文解读

#### 摘要翻译

本文认为，视觉语言模型（VLM）擅长开放场景的二维语义理解，却难以准确估计距离、尺度等度量空间量，根源在于视觉 token 和位置编码都以二维为主。作者提出 Despa，将深度几何注入 token 表征和旋转位置编码，并构建含 170 万训练问答的 SpaDataset 与 2,051 题的 SpaBench。4B 模型在该基准上达到 61.8%，并在多个空间数据集上验证迁移能力。

#### 方法动机分析

图像投影会丢失深度，语义训练又鼓励视觉编码器忽略尺度变化；与此同时，常见多模态 RoPE 只编码时间和图像平面坐标。因此，遮挡边界两侧的 patch 即使相距很远，也可能被注意力视作邻居。作者的假设是，若在 token 内容中加入度量锚点，并让注意力相位感知深度，就能减少模型从二维线索猜测三维关系的负担。

#### 方法设计详解

输入图像先经视觉编码器形成 patch token，同时由深度估计器产生深度图；深度池化到 patch 网格后，经过正余弦位置映射并残差加到视觉 token，这一模块称为几何位置嵌入（GPE）。视频场景采用跨帧联合深度与相机参数，把像素反投影到共享世界坐标，形成世界坐标嵌入（WPE），让不同帧中的同一物理位置有一致锚点。第二个模块 DoPE 在 decoder 自注意力中修改少量 RoPE 频带：选择低频、原本空间信息较弱的通道编码 log-depth，其余通道和文本位置维持原状。由此，GPE 让 token 携带“我在多远处”的信息，DoPE 让注意力能够比较两个 token 的深度差。默认实验以 Qwen3-VL-4B-Instruct 为主干，使用离线 Depth Anything 3 计算深度；训练约 24 个 A100 GPU 小时，单卡 batch size 为 1，学习率从 1e-5 衰减到 1e-6。

#### 方法对比分析

已有路线常依赖 3D 点云编码器、视频多视角线索或把深度图作为额外视觉输入。Despa 的区别在于沿用现有 VLM 主干，分别改造视觉 token 的输入接口与注意力的旋转位置接口；与仅做空间 QA 微调相比，它直接改变模型表示几何关系的方式。GPE 和 DoPE 分别针对 token 几何丢失与平面位置偏置，因而可组合使用，也适配 1D、分块及交错式 RoPE。

#### 实验分析（精简版）

SpaBench 覆盖十类度量任务。Despa-4B 平均准确率为 61.8%，同数据训练的 Direct SFT 为 56.1%，Qwen3-VL-235B-A22B 为 33.9%。消融中 GPE 与 DoPE 合用在 SpaBench/VSI-Bench 得到 61.8/66.0，高于 Direct SFT 的 56.1/62.4。作者还报告了 MSMU 66.3%、RefSpatial-U 42.4%、VSI-Bench 66.0%。这些结果支持深度注入的效用；评测主要是作者整理的问答数据，论文未充分说明跨来源去重和模板泄漏检查，也未验证闭环机器人或车辆表现。

#### 实用指南

复现需先准备与图像/视频对齐的深度及相机参数，再按 patch 网格池化；视频 WPE 要用跨帧一致的位姿。作者以 Depth Anything 3 离线预计算深度，可在训练时避免重复估计。迁移至机器人时，可将深度锚点换成标定后的立体或 LiDAR 几何，并验证坐标系、尺度误差和域偏移；论文承认当前单图与视频几何接口尚未统一。附录称数据源有五个但只列出四项，数据来源信息需要进一步核实。

#### 总结

核心思想：让 VLM 的 token 与注意力都看见深度。

1. 图像或视频提取视觉 patch，并估计深度与相机几何。
2. GPE 将深度或世界坐标编码进视觉 token。
3. DoPE 用少量 RoPE 频带表达深度差，再由模型回答度量问题。
4. 以十类空间任务评测，并检查不同主干和数据集上的迁移。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.09691v1)
- [arXiv](https://arxiv.org/abs/2612.09691v1)

---

<a id='2612.09508v1'></a>
## [UAVLM: A Large-Scale Rule-Augmented UAV Vision-Language Dataset and Edge-Deployable Model Family](https://arxiv.org/abs/2612.09508v1)

**Authors:** Ahmed Elhagry, Salwa K. Al Khatib, Abdalla Swikir

**Published:** 2026-12-06

**Categories:** cs.CV

**Abstract:**

Reliable UAV vision-language systems must ground small objects, obey machine-checkable output grammars, and run within on-board compute limits. We present UAVLM, a rule-augmented dataset and edge-deployable model family that harmonizes VisDrone, UAVDT, and UA-DETRAC into 189K conversations and 1.1M QA turns across six grounded tasks. Deterministic geometry, ontology, and policy checks constrain model-generated supervision so that every released reference is machine-verified, while symmetric cross-model judging, calibration and agreement diagnostics, a twelve-model compact-judge stress test, and a stratified human audit expose failures a single aggregate score would hide. On a held-out, image-disjoint split, rule augmentation yields double-digit gains in both mean judge score and structural pass and cuts judge-parser failures roughly fourfold in both judge directions, leaving residual error perceptual rather than syntactic. Fine-tuning three sub-5B backbones into the UAVLM-Edge family adds a further $\sim$20 points over their zero-shot checkpoints, and quantized deployment on a 16GB Jetson Xavier NX shows no variant dominating quality, latency, and memory at once. UAVLM gives a reproducible path from auditable dataset construction to measured on-board UAV VLM deployment.

### 论文解读
#### 摘要翻译
UAVLM 将 VisDrone、UAVDT、UA-DETRAC 整理为 18.9 万条六任务对话和约 113.6 万个问答，并用几何、本体与策略规则验证模型生成的监督文本。作者进一步微调三个小于 5B 参数的视觉语言模型，在 Jetson Xavier NX 上量化部署。规则增强提高了结构有效性和跨模型评分；边缘模型则展示质量、速度、内存间的取舍。

#### 方法动机分析
无人机视角下目标小且密集，流畅回答仍可能漏数、错框、使用无效标签。单一语言评分看不出这些问题。论文假设可由标注确定的几何、类别和对象清单应由确定性规则保证，VLM 主要负责语言表达；评测则把结构合法性和感知正确性分开。

#### 方法设计详解
输入是三种交通无人机数据集及目标框。首先统一九类对象本体，清理无效框和重复记录；再从框位置、面积与分类器派生颜色、距离、九宫格方位和状态。固定模板为每幅图构造 identify、refer、grounding、classify、count、general 六种问答。Qwen2.5-VL-32B生成表述后，规则检查框坐标、类别别名、人物属性抑制和描述对象覆盖；可唯一修复的错误会被修正，其余最多重生成三次。规则增强文本随后作为小模型训练目标。质量评估结合 IoU、准确率、精确匹配、METEOR、结构通过率、双向 VLM 裁判及人工抽查。

#### 方法对比分析
核心创新是把确定性规则和交叉裁判并入监督构造与评估。相较仅用 VLM 自评或单一准确率，该方案将输出语法和语义质量拆开，并交叉更换生成器与裁判以暴露配对偏差。规则不能替代视觉理解，但能消除确定性的格式与本体错误。相较纯云端 VLM，UAVLM-Edge 关注实机资源画像；模型选择取决于响应速度、吞吐或内存余量。

#### 实验分析（精简版）
图像隔离测试中，规则使双向平均裁判分由 57.8% 升至 70.6%，结构通过率由 85.6% 升至 96.5%，裁判解析失败由 8.25% 降至 2.15%。但 refer 虽有 96.8% 结构通过率，IoU 仍为 0.612；count 精确率为 64.7%，说明正确格式不等于看准。Jetson Xavier NX 16GB、20W、64-token 设置下，微调模型比对应零样本版本高 19.0–21.7 点；Edge1 得分 86.1%，Edge3 吞吐 9.30 token/s，Edge2 平均内存最低 7.22 GiB。证据限于三个数据集的离线测试和一台设备，未验证真实飞行闭环。

#### 实用指南
微调使用分层 60,000 张图像、三轮训练，测试集为 18,929 张图像且与训练图像隔离。部署画像使用 llama.cpp 顺序推理及 64-token 上限。复现时需保留源标注许可边界、复现本体/规则和分层划分，并分别报告准确性、结构通过率与峰值内存。论文提供数据构造脚本与规则测试说明；建议在目标平台重新测尾延迟、并发负载及长尾行人表现，再迁入实时感知链路。

#### 总结
核心思想：规则保证格式，模型负责感知表达。

1. 汇合三类无人机交通图像并统一标签。
2. 从目标框构造六任务问答。
3. 用规则修复或剔除不合格监督。
4. 微调小模型并在 Jetson 上权衡质量、速度和内存。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.09508v1)
- [arXiv](https://arxiv.org/abs/2612.09508v1)

---

<a id='2612.09522v1'></a>
## [Reducing the Sample Complexity of Sampling-based Control via Horizon Splitting](https://arxiv.org/abs/2612.09522v1)

**Authors:** Alex Beaudin, Yasin Sonmez, Hanna Krasowski, Murat Arcak

**Published:** 2026-12-06

**Categories:** cs.RO, eess.SY

**Abstract:**

Sampling-based methods such as MPPI, CMA-ES, and CEM are gaining traction for computing optimal control trajectories in robotics. We present sample complexity analysis, showing that zeroth-order methods require a number of samples exponential in the planning horizon, limiting their applicability to long-horizon tasks. Motivated by this analysis, we propose a rigorous horizon splitting algorithm to reduce the required sample complexity by sequentially solving sub-problems. Validation on an optimal linear quadratic regulator (LQR) problem substantiates our theoretical predictions, and we show that our sample complexity bounds also model settings with no access to ground truth optimal solutions. On five robotics benchmarks, horizon splitting led to lower costs, especially over longer horizons, and typically outperformed the best sampling-based control setting without horizon splitting.

### 论文解读
#### 摘要翻译
采样式控制通过生成大量动作序列并比较 rollout 成本，已用于 MPPI、CEM 等机器人控制方法，但长时域下命中优质完整序列所需样本会快速增长。本文分析了这种样本复杂度，并提出 Horizon Splitting：利用近似终端代价，在中间时点筛选有希望的控制前缀，再从其末端状态继续采样。作者以可知最优解的 LQR 仿真验证理论，并在五个机器人仿真任务上观察到长时域分段的收益。

#### 方法动机分析
对逐时刻独立采样而言，一条完整轨迹要在许多时刻都接近最优，整体命中概率会连乘下降。因此，即使单步搜索尚可，直接采样长序列也会迅速变难。作者假设能用终端代价 Φ 近似真实 cost-to-go V，且误差有已知上界 Δ；由此把连续长轨迹拆为若干子时域，先找可能优良的前缀，再扩展它们。

#### 方法设计详解
输入为初始状态、总时域 T、分段数 K、每段采样数 N、内层采样优化器及近似终端代价。算法先将 T 均分为 K 段（余数分配到前段），在每个端点执行：调用原优化器从当前候选端点状态生成本段动作；把此前缀累计阶段成本与 Φ(端点) 相加；找到当前最小成本 Cmin，仅保留成本不超过 Cmin+2Δ 的样本；在保留集合中均匀有放回抽取 N 个前缀及端点状态，交给下一段。如此逐段滚动，最终得到完整时域控制序列。理论中，时间因子化采样让每段命中概率可以分别分析；若终端代价误差有界，筛选可减少后续扩展的无效前缀。其理想化主定理给出额外条件下约随 T/K 指数增长的复杂度，而不分段时随 T 指数增长。实际试验还显示 LQR 使用 T=12 个 0.25 秒控制 knot；样本数在 2⁹、2¹¹、2¹³ 等量级变化。

#### 方法对比分析
CEM、PS、MPPI 等改变的是如何在整段动作上采样和更新分布；Horizon Splitting 改变搜索的时间组织方式，理论上可作为这些优化器的外层策略。与一般粒子规划相比，它用明确的 2Δ 成本带筛选，并能接入通用内层优化器；与 multiple shooting 不同，它沿动力学向前保留可行前缀，不显式求解段间连续性约束。适合有较可信终端代价、长时域且逐时刻采样成本明显的任务。理论的主要条件包括时间因子化采样、代价的局部正则性和终端误差界；MPPI 最终执行分布均值，严格说不满足理论随机返回样本的条件。

#### 实验分析（精简版）
LQR 试验以精确最优控制序列为参照，改变终端代价噪声 Δ，统计样本轨迹是否进入最优序列邻域，理论曲线能拟合不同分段数下的成功率变化。五项 MuJoCo/Hydrax 任务中，四项最佳分段成本低于默认采样基线；Walker 的 MPPI 成本由 2.72±0.21 降至 2.21±0.11，约降低 19%（每项平均 5 次评估）。Humanoid stand-up 的成本并未降低，但躯干高度达到 0.71 米的回合比例为 90%，无分段 MPPI 则没有回合超过 0.60 米。结果支持仿真中的样本效率和任务行为改善，尚未证明真实机器人收益；分段也不保证每项成本都下降。

#### 实用指南
文章使用 Hydrax/MuJoCo 示例参数，没有提供明确代码发布链接。复现时需关注控制 knot 长度、总执行时长、分段数 K、采样数 N、终端代价误差 Δ 和内层优化器；作者的基准将每配置评估 5 次，并尽量固定 episode 时长及 knot 长度。迁移到机器人 MPC 前，先离线测量 Φ 对真实 cost-to-go 的误差，校准 2Δ 筛选带，再比较相同总样本预算下的成本、任务成功率与耗时。若动力学随机或模型误差大，论文当前确定性理论不能直接保证安全前缀不会被误删。

#### 总结
分段筛选减少长时域无效采样

1. 从当前状态对一段时域生成控制候选并评估。
2. 用累计成本加终端代价保留 2Δ 带内前缀。
3. 重采样前缀，从其端点继续扩展直到总时域结束。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.09522v1)
- [arXiv](https://arxiv.org/abs/2612.09522v1)

---

