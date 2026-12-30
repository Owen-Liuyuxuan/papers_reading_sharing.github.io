time: 20261230

# Arxiv Computer Vision Papers - 2026-12-30

## Executive Summary

## 执行摘要

这组论文呈现出两个突出方向：**具身智能正从单纯改进策略转向建设可复用的数据、世界模型与评测基础**；**自动驾驶和机器人感知则在把几何、物理约束与不确定性直接纳入模型**。研究目标也从静态识别扩展到长时预测、闭环控制和真实环境适应。

### 主要进展

具身智能论文集中探索如何让视觉预测真正服务动作。Mochi 2 将因果视频预测与机器人动作解码结合，尝试用统一模型连接模拟和控制；Hi-AM 选择预测未来语义特征而非生成像素，以较紧凑的模型支持少步动作生成。Inverse Forcing 则增加从未来状态重建当前状态的训练目标，报告了多项分布外测试收益，但效果并非对所有环境都一致。

数据与评测基础设施同样受到重视。RoboFlywheel 把数据质量治理、筛选和混合配方纳入可追溯流程，显示多源预训练能改善仿真任务表现。BEHAVIOR Humanoid 提供大规模人形移动操作基准和全身示范，帮助研究者更系统地测量长时程协调能力；其结果也显示，当前策略在复杂任务和域外场景仍有明显困难。Paidex 通过细粒度交互描述连接语言与双手动作，并以任务进度筛选成功片段，瞄准多阶段灵巧操作中的指令遵循问题。

自动驾驶感知与定位方向强调**显式几何推理**。CRISP-SLAM针对长程单目定位中的转角系统偏差，将旋转共识、动态点剔除和闭环自标定纳入联合估计；GeoAct构造可供下游规划查询的时空几何记忆；VeroDepth则逐像素维护深度候选，并用雷达距离证据更新其概率。三者分别从定位、场景表示和多传感器深度估计切入，体现出从隐式特征融合走向可检验几何结构的趋势。

WaterCraft 将类似思路扩展到水面机器人：从推进器指令与船体运动残差推断流体扰动，再用于航迹控制。它提示研究者，机器人感知可以利用自身与环境交互的结果补足外部传感器的不足。

### 值得优先关注的论文

- **Mochi 2**：适合关注世界模型与机器人控制结合的读者。其视频预测、动作解码和少步蒸馏构成了较完整的技术路线；不过实机尝试次数有限，仍需更多独立验证。
- **RoboFlywheel**：适合研究机器人数据集、预训练和数据混合的读者。论文把数据选择过程变成可复现的实验变量，对后续比较研究有较强参考价值。
- **CRISP-SLAM**：适合视觉里程计和自动驾驶定位研究者。旋转偏差校正与闭环触发标定的设计，直接针对长距离漂移来源。
- **Hi-AM**：适合关注实时具身模型的读者。用语义特征预测替代像素生成，并将训练与部署计算拆分，兼顾模型效率和控制表现。
- **Inverse Forcing**：方法改动相对直接，且覆盖多种模型与任务，可用于理解“逆向重建目标是否改善泛化”；应同时留意其在部分基准上的负向结果。
- **VeroDepth 与 GeoAct**：适合研究多模态几何感知的读者。前者提供雷达使用情况的干预检验，后者分析几何监督对规划迁移的影响及其取舍。

### 新兴研究方向

近期值得跟进的方向包括：用因果预测或语义未来支撑实时动作生成；通过逆向任务、进度评估和局部语言监督改善分布外泛化；把数据筛选、混合配方和评测条件作为可追溯研究对象；以及将几何、物理扰动和不确定性显式接入感知与控制。整体上，论文已从单项指标展示转向更重视闭环任务、消融分析和部署效率，但真实环境试验规模、跨平台迁移和独立复现仍是判断实际价值时需要重点核对的证据。

---

## Table of Contents

1. [Mochi 2: Scaling Next-Frame Prediction for Generalist Robot Intelligence](#2612.44398v1)
2. [RoboFlywheel: Towards a Data-Centric Foundation for Embodied AI](#2612.44705v1)
3. [CRISP-SLAM: Calibration-Free Rotation-Consistent Feed-Forward-Guided Monocular SLAM for Kilometer-Scale Driving](#2612.44390v1)
4. [Hi-AM: Efficient World-Action Modeling for Humanoid Loco-Manipulation](#2612.44425v1)
5. [Inverse Forcing for World Action Modeling](#2612.44619v1)
6. [WaterCraft: Proprioceptive Fluid-Field Inference Enables Autonomous Marine Navigation](#2612.44639v1)
7. [Paidex: Dense Interaction Caption is All You Need](#2612.44304v1)
8. [GeoAct: Queryable Geometric Representations for Autonomous Driving](#2612.44652v1)
9. [VeroDepth: From Feature Fusion to Multi-Scale Belief Verification for Radar-Camera Depth Estimation](#2612.45033v1)
10. [BEHAVIOR Humanoid: A Large-scale Loco-manipulation Simulation Benchmark for Whole-body Intelligence](#2612.44088v1)

---

## Papers

<a id='2612.44398v1'></a>
## [Mochi 2: Scaling Next-Frame Prediction for Generalist Robot Intelligence](https://arxiv.org/abs/2612.44398v1)

**Authors:**  Genmo Team

**Published:** 2026-12-28

**Categories:** cs.RO, cs.AI, cs.CV, cs.LG

**Abstract:**

World models promise scalable robot learning by predicting how actions change the physical world, but frontier video generators distort unfamiliar robot embodiments, lose consistency across synchronized camera views, lack action and state interfaces, and remain too slow for real-time control. We show that scaling causal next-frame prediction yields a generalist world model for simulation and emergent zero-shot robot control. We introduce Mochi 2, a 45-billion-parameter sparse mixture-of-experts model trained on video that includes egocentric and robot video and covers more than 70 human and robot embodiments. We train it with a pure next-frame objective on action-free video and synchronized robot trajectories, using structured language to specify behavior. Mochi 2 simulates supplied action trajectories or decodes robot commands directly from backbone features with a lightweight inverse-dynamics action head, without rendering pixels. We propose distribution-matching self-distillation (DMSD), a joint alignment and distillation objective that transfers privileged teacher conditioning into a few-step student for real-time inference. Mochi 2 ranks first among nine frontier video models on WorldJudge, a blind pairwise benchmark for bimanual robot manipulation. It tracks held-out YAM trajectories with 1.2 cm median end-effector error after two minutes of self-forced simulation. On MolmoSpaces, Mochi 2 is the top end-to-end robot policy at 59.6% zero-shot success, 10 points above the next learned policy and 20.6 points above the best world action model on the leaderboard. It also controls bimanual YAM and Unitree G1 robots zero-shot across more than 70 physical tasks, without target-task demonstrations or task- or embodiment-specific fine-tuning. Mochi 2 marks a zero-shot moment for robotics: scaled next-frame prediction provides a foundation for generalist robot simulation and control.

### 论文解读
#### 摘要翻译
机器人世界模型希望从观察中预测动作会怎样改变物体和环境。Mochi 2 将因果下一帧视频预测扩展到45B稀疏专家模型，以无动作视频和同步机器人轨迹共同学习；它既能按给定动作模拟，也能从视频特征直接解码机器人命令。作者提出分布匹配自蒸馏，把拥有额外训练信息的教师行为迁移给少步学生。论文报告其在视频物理一致性、仿真和实机任务上表现较强。

#### 方法动机分析
行为克隆通常依赖带动作标签的机器人示范，采集成本高且命令接口随机器人变化。视频生成数据虽广，却易扭曲陌生机器人、破坏多视角一致性，且缺少动作接口、采样较慢。论文的核心假设是，物体、接触、运动和本体知识能通过因果视频预测共享学习，再用统一动作表示和轻量头接入控制。无动作视频扩大经验来源，动作轨迹则连接预测与执行。

#### 方法设计详解
输入是相机历史、结构化语言，以及可选的机器人状态和动作；同步视角被标准化并联合编码。时空VAE将视频压成潜变量块，块内双向注意、块间因果注意，模型只用过去预测未来，并以KV缓存保存历史。训练依次进行首帧条件生成、长上下文因果预测和少步蒸馏。流匹配将干净潜变量与高斯噪声按 zσ=(1−σ)z+σε 混合，学习回到干净视频的速度。

DMSD让教师看到更细的人工标注、上下文或动作，学生只接收执行时可用条件；两者共享视觉场景，通过反向KL分布匹配把教师行为传给学生。蒸馏后的学生用3–8次模型评估生成。给定动作时，骨干预测画面和本体状态，形成模拟器；没有未来动作时，动作头从同一骨干特征直接输出规范末端位姿或本体关节命令，不需渲染RGB。值头另估任务进度和完成。结构化提示按任务、阶段、策略和下一步组织，可随执行调整。控制可等待预测、滚动重规划或与执行重叠。

#### 方法对比分析
与只学习动作映射的策略相比，Mochi 2 同时保留可视化未来和动作接口，因而能做轨迹回放、反事实模拟及想象中的策略改进；与单纯视频生成相比，它利用同步相机、规范动作通道和冻结特征动作头连接到机器人。创新重点是把因果预测作为预训练基础，并通过DMSD降低条件丰富度与部署条件间的差距。迁移依赖动作标定、相机同步和本体运动学，并非换机器人即免适配。

#### 实验分析（精简版）
MolmoSpaces的9个仿真套件共8,915次评估，Mochi 2等权成功率为59.59%，比下一位学习型策略高10.09个百分点；控制器用滚动时域，并在每次评估前获得图像条件的结构化提示。另有YAM和Unitree G1实机任务报告，但每项最多两次尝试。WorldJudge的盲评比较覆盖20个多视角任务与9个视频模型。评估覆盖较广，但均由作者组织，尚无独立复制；提示和设备也会影响结果。

#### 实用指南
论文仅列项目和演示页面，未说明代码、权重及完整训练配置的获取方式；完整复现成本高。推理经蒸馏后需3–8次模型评估；作者在4张B200上报告443毫秒p50，测量含GPU推理和机器人到云端传输。迁移到新机械臂需同步相机与动作时间戳、验证运动学、映射规范动作并重测失败率。用于自动驾驶的多视角预测只是研究设想，文中未验证车辆控制或道路安全。

#### 总结
核心思想：因果预测连接模拟与控制
1. 汇集视频与机器人轨迹，按因果顺序预测潜在块。
2. 结合提示与动作条件预测未来，再解码动作和进度。
3. 少步蒸馏后闭环重规划，用于仿真、控制和想象训练。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.44398v1)
- [arXiv](https://arxiv.org/abs/2612.44398v1)

---

<a id='2612.44705v1'></a>
## [RoboFlywheel: Towards a Data-Centric Foundation for Embodied AI](https://arxiv.org/abs/2612.44705v1)

**Authors:** Bo Zhao, Chaojian Li, Cong Yan, Ding Pan, Feiran Wu, Gen Li, Hao Zhao, Haoxiao Wang, Hu Wei, Jiancheng Zhu, Jiarui Guo, Jiawei Weng, Jingrun Du, Junhao Chen, Lan Yang, Minghu Wu, Qianhang Luo, Qianli Zhang, Saining Zhang, Tao Lin, Tong Zhu, Weiyi Lin, Wentao Lu, Wentian Shen, Yanpeng Liu, Yifan Jin, Yuanbo Lyu, Yuqian Fu, Yuxin Du, Zenan Meng, Zewei Ye, Zihao Nan, Zile Zhong, Zimeng Zeng

**Published:** 2026-12-28

**Categories:** cs.RO

**Abstract:**

As embodied intelligence cycles through new model architectures and training paradigms, one question remains fundamental: what makes embodied data effective? We present RoboFlywheel, an open, reproducible, and continuously evolving data-centric foundation for embodied AI research. It aggregates over 156,500 hours of multi-source embodied data, including 11,179.94 hours of exclusive data contributed by eight leading industry partners, and characterizes its diversity across embodiments, tasks, scenes, skills, and collection modalities. A modular processing framework standardizes action representations, cleans trajectories, attaches semantic annotations, scores quality, and composes filtering and mixing policies under a "govern once, mix many" principle, complemented by large-scale simulation assets and cross-engine infrastructure for controllable data generation. To turn data decisions into measurable outcomes, we pair this corpus with a proxy-model evaluation pipeline built on a 4B vision-language-action policy, trained under a unified protocol and evaluated on simulation benchmarks. Systematic ablations across scale, quality, diversity, processing, and mixing show complementary gains, and the end-to-end pipeline composes these data choices into a competitive proxy policy. By releasing the data, tooling, experiments, and findings, RoboFlywheel shifts embodied data work from ad-hoc craft toward cumulative empirical science.

### 论文解读
#### 摘要翻译
具身智能不断更换模型和训练范式，但决定策略能学到什么的基础仍是数据。RoboFlywheel 汇集多来源机器人、人类视频和仿真数据，提供统一处理、质量评估、语义标注、筛选与混合流程，并用代理策略和仿真基准检验数据选择的效果。作者希望把依赖经验的数据准备转成可积累、可比较的实证研究。

#### 方法动机分析
现有数据常有三类难题：清洗顺序、阈值和采样权重不透明，导致结果难复现；不同机器人对坐标系、夹爪参考点和动作标签定义不同；某种数据筛选在静态任务有效，遇到动态变化却可能失效。论文的核心假设是：先把数据测量与训练集选择拆开并留痕，再在固定训练预算和明确测试条件下比较混合策略，才可能积累可迁移的数据规律。

#### 方法设计详解
输入包括真实机器人示范、第一视角人类视频、UMI 与仿真记录。首先把每臂的状态和目标统一为 TCP 位置、工具姿态四元数及夹爪闭合量；将法兰姿态换算到抓取中心后计算相对动作，并核验坐标、相机镜像、时间和命令—观测对应。随后，Govern 执行记录完整性、图像/视频、轨迹质量和语义标注算子，将 episode 分数与标签写入 Catalog。Mix 查询 Catalog，按阈值、留存比例、随机种子和来源权重生成 manifest；训练模块编码指定字段和视角。治理与混合解耦，使改阈值可重选数据，改权重可复用样本库，并用 receipt 追踪每个决定。

仿真侧以 MuJoCo、Isaac Sim、Genesis 为后端，通过 SceneIR、Adapter、SceneGraph 统一场景、控制接口和关系约束，支持跨引擎生成与闭环评估。对于没有机器人动作标签的人类视频，跟踪 16×16 场景点阵未来 50 帧，以三次 B 样条表达运动；机器人动作头只用机器人数据，人类和机器人数据共同训练四层轨迹专家。主代理 RFW-Baseline-4B 使用 Qwen3.5-4B，单臂微调 50,000 步、RoboTwin 微调 100,000 步。

#### 方法对比分析
相较于只发布清洗后的数据集或只提出新策略，RoboFlywheel把表征对齐、质量测量、数据筛选、采样比例和下游结果放在一条可追溯流程中。其主要贡献是研究基础设施与系统化数据消融，辅以多引擎仿真和人类视频的运动监督。适合来源异构、需要重复比较清洗与混合方案的机器人学习；不能把某个配方的优势直接视为所有任务都成立。

#### 实验分析（精简版）
在 30 个机器人数据集预训练后，RFW-Baseline-4B 在 LIBERO-MAX 平均成功率为 76.78%，同一模型直接用下游示范微调为 54.66%，提升 22.12 个百分点；评测含基础与动态仿真场景。另有 PiperX 碗堆叠实机研究，针对失败补充仿真数据后，R10 与 R50 两种设置均达到 77.8% 聚合成功率。主实验仍以仿真基准为主，主要数据集中于 DROID 和 Franka，且单训练种子不足以估计方差。

#### 实用指南
报告称项目将开放数据、工具与实验，并给出 YAML 配方样例；但文中没有列明许可证、固定发布版本和完整复现命令，使用前应核对发布包。复现时先检查每个来源的坐标、TCP/夹爪含义与时间戳，再分别记录治理阈值、留存比例和采样权重；保持训练步数及下游示范一致，并把目标环境变化纳入验证。迁移到灵巧手需重新定义接触参考点，自动驾驶迁移则需重做车辆动作语义和道路安全评测。

#### 总结
核心思想：让数据决策可复现可验证
1. 统一机器人动作含义并记录源数据质量。
2. 通过可追溯配方选择、筛选和混合多源数据。
3. 在明确预算与基准上训练评测，再按失败修订数据。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.44705v1)
- [arXiv](https://arxiv.org/abs/2612.44705v1)

---

<a id='2612.44390v1'></a>
## [CRISP-SLAM: Calibration-Free Rotation-Consistent Feed-Forward-Guided Monocular SLAM for Kilometer-Scale Driving](https://arxiv.org/abs/2612.44390v1)

**Authors:** Guoqing Chen, Lingtong Zhong, Long Zhuang, Binbin Li

**Published:** 2026-12-28

**Categories:** cs.RO

**Abstract:**

Feed-forward visual geometry foundation models enable monocular localization without camera calibration, yet still accumulate substantial trajectory drift over kilometer-scale driving routes. Across large-scale driving scenarios, orientation errors dominate this drift and contain a systematic rotational bias whereby predicted turns consistently under- or over-shoot true heading changes. Multi-view geometric estimation exhibits negligible bias under accurate intrinsics, but camera intrinsics are unknown and dense moving traffic severely degrades epipolar estimation. This paper presents CRISP-SLAM, a calibration-free, rotation-consistent monocular SLAM framework that constrains feed-forward visual geometry priors with multi-view geometric observations. Network depth first filters moving-vehicle tracks that violate static-scene parallax; dense geometric, static geometric, and neural rotation streams are then fused via median consensus to suppress traffic-induced outliers. A unified factor graph jointly optimizes keyframe poses, metric scales, shared camera intrinsics, and systematic network rotation bias. Because focal-length error and systematic rotational bias are locally coupled under planar motion, camera intrinsics are refined only when loop closures provide sufficient global geometric information. Evaluated across about 160 km of public benchmarks and real-world driving routes without prior calibration, CRISP-SLAM surpasses state-of-the-art geometric and feed-forward SLAM methods, reaching 2.17 m mean RMSE on KITTI and 8.62 m on KITTI-360--69% and 74% lower than the strongest competing baselines--while reducing geometric-mean error by 54% over the strongest baseline on 11 real-world driving routes.

### 论文解读

#### 摘要翻译

前馈视觉几何模型可以从未标定的单目视频估计位姿和深度，但行驶数公里后仍会出现明显轨迹漂移。论文指出，漂移的重要来源是转角预测存在系统性欠转或过转；同时，路上并行车辆会干扰多视几何，而未知焦距又会造成与转角偏差相似的误差。CRISP-SLAM 将网络几何先验、深度引导的静态点筛选、多路旋转共识和闭环感知的联合自标定结合，在约 160 km 的基准与真实道路数据上改善长程定位。

#### 方法动机分析

常规几何 SLAM 依赖准确内参，密集交通还可能让特征跟踪锁定到同向车辆；前馈模型无需标定，却会把稳定的转向偏差一路积累。随机误差能靠冗余观测平均，系统误差则会跟随累计转弯扩散。作者还发现焦距误差与网络转角增益在开环平面行驶中难以区分，盲目更新内参可能把网络偏差吸收到焦距里。核心假设是用一个全程转角增益描述主要系统偏差，以网络深度检验静态视差，并等到闭环提供额外几何信息后再细化内参。

#### 方法设计详解

输入是未标定的单目驾驶视频。冻结的 π4 在 20 帧窗口、步长 17 上输出局部位姿、深度、视线和尺度，关键帧每隔 5 帧采样。两个轻量辅助模块离线训练，分别稳定跨窗口尺度与高速运动；内参初值由预测视线拟合。随后系统跟踪间隔为 5、10、20 帧的特征，用网络运动和深度预测静态点应有的视差，超出噪声阈值的点作为动态点剔除，无需语义分割。全点几何、静态点几何和对齐后的网络转角形成三路信号，利用静态几何趋势校正并取中值，以压制交通或深度误差造成的单路尖峰。后端因子图共同估计关键帧姿态、逐步尺度、共享内参和网络转角增益；另以尺度平滑和四视图步长比约束尺度。回环由 VLAD 检索、双视图 PnP 验证。只有当回环信息足以超过内参先验时才更新内参，从而避免焦距吸收系统转角偏差；在线时前端持续传播位姿，后端异步更新。

#### 方法对比分析

相较需要预标定的几何 SLAM，CRISP-SLAM 用网络视线初始化内参，并将标定与轨迹联合优化；相较单纯串接前馈窗口，它显式估计系统转角增益；相较语义动态掩码，它依据深度和静态视差筛点，不依赖类别标签。它的关键贡献是把转角偏差、交通几何异常和焦距可观测性放进同一估计过程。适合长距离、转向变化充分且有机会形成闭环的单目驾驶路线；少转弯、少闭环的开环路线仍难可靠拆分焦距与增益。

#### 实验分析（精简版）

在轨迹经全局 Sim(3) 对齐后的三维位置 RMSE 上，KITTI 11 段平均为 2.17 m，较 VGGT-Long++ 的 7.11 m 低 69%；KITTI-360 9 段为 8.62 m，较 DPV-SLAM++ 的 33.68 m 低 74%。11 条自采路线中 9 条误差最低，VBR 四条路线误差为 1.03–1.72 m。消融中，KITTI-360 仅链式网络位姿及尺度约束为 138.49 m，加入旋转共识后降至 13.47 m。系统在 RTX 4090 上报告 27.2 fps、峰值显存 6.1 GB。结果涵盖公开基准与有 RTK-GNSS/INS 真值的自采路线；作者也指出绝对尺度稳定、直路标定观测不足和反向闭环仍待改进。

#### 实用指南

复现需要 π4 官方预训练权重；尺度头在 180 个 nuScenes 场景、三个视场设置上离线训练，稳定模块也使用外部驾驶数据。运行采用 20 帧窗口、17 帧步长和每 5 帧关键帧；RTX 4090、13 个 CPU 核上推理为 27.2 fps，峰值 GPU 显存 6.1 GB。论文没有明确说明代码是否公开。迁移到移动机器人时，可尝试沿用静态视差筛选与闭环信息门控；这是合理的工程方向，论文没有提供机器人实测。

#### 总结

核心思想：转向纠偏与闭环校准

1. 网络估计局部几何并初始化尺度和内参。
2. 用深度筛动态点，融合三路转角。
3. 因子图联合估计轨迹、尺度与偏差，闭环足够时再更新内参。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.44390v1)
- [arXiv](https://arxiv.org/abs/2612.44390v1)

---

<a id='2612.44425v1'></a>
## [Hi-AM: Efficient World-Action Modeling for Humanoid Loco-Manipulation](https://arxiv.org/abs/2612.44425v1)

**Authors:** Zhaowei Lu, Ziluo Ding, Xin Deng, Ming Yang, Weicong Liang, Siyu Chen, Fengchen Du, Jingming Wu, Hao Ji, Dongping Li, Yibo Peng, Rongkun Sun, Lulu Tang, Zhiyuan Xu, Jian Tang

**Published:** 2026-12-28

**Categories:** cs.RO

**Abstract:**

World--action models (WAMs) guide robot control by jointly predicting visual dynamics and actions, but their large video-generation backbones limit real-time onboard deployment, and existing efficient WAMs may trade robustness for speed. We present \textbf{Hi-AM}, a compact WAM for humanoid loco-manipulation that rethinks how world dynamics are represented, modeled, and leveraged for action generation. Hi-AM predicts the future in the semantic feature space of a frozen visual encoder rather than in video-VAE latents, so that its backbone can focus on temporal dynamics. A deep, narrow DiT backbone models these dynamics, while a shallow, wide DDT head handles high-dimensional velocity prediction and is discarded at inference. Dual improved mean flows (iMF) enable single-pass future conditioning and few-step action generation, and action-centric visual token reweighting, supervised by the action loss alone, lets the action branch emphasize visual tokens relevant to the instruction and robot state. With \textbf{0.9B parameters} and no video-generation or embodied pretraining, Hi-AM achieves 68.1\% on the perturbed LIBERO-Plus benchmark with 2-step action denoising, outperforming the 6B Fast-WAM (53.8\%), compact WAMs (58.3\%, 25.3\%), and the 6B pretrained OpenWAM-$α$ (67.7\%). It also outperforms compact WAMs on the SIMPLE humanoid benchmark and achieves 85\% and 70\% success across two real-world bipedal humanoid task suites with onboard inference. Furthermore, when paired with multi-source embodied pretraining and training-only spatial supervision, Hi-AM lifts LIBERO-Plus performance to 82.2\% at the same 0.9B footprint, showing that a compact WAM can retain strong scalability alongside efficiency.

### 论文解读

#### 摘要翻译
Hi-AM 面向人形机器人移动操作，提出一种约 0.9B 参数的世界—动作模型。它在冻结视觉编码器的语义特征空间预测未来，而非生成可重建视频；通过窄而深的 DiT、仅训练时使用的宽速度头、双改进平均流和动作相关视觉重加权，兼顾推理效率与分布外鲁棒性。模型从头训练时在 LIBERO-Plus 达到 68.52%（4-NFE），少步动作去噪和多源具身预训练还能进一步提升表现；论文也报告了板载双足机器人任务结果。

#### 方法动机分析
大规模世界—动作模型依赖视频生成骨干，参数和延迟不利于机器人实时运行；压缩既有模型虽能提速，却可能把重建导向的表示和分布外脆弱性一起保留下来。作者据此提出两个假设：控制只需可用的未来语义变化，不必还原逼真像素；让动作关注与指令、状态有关的视觉区域，可减少背景纹理等偶然线索造成的过拟合。

#### 方法设计详解
输入是当前图像、多视角视觉 token、本体状态和语言指令，输出是未来语义特征与一段动作。冻结的 DINOv3-L 负责感知；视频分支用深而窄的 DiT 建模时间变化，训练时再接一个浅而宽的 DDT 头回归高维特征速度。动作分支读取视频骨干的一次前向计算所缓存的隐藏状态，因而部署时可丢弃宽头。双改进平均流（iMF）让视频分支用从噪声到终点的整段平均速度完成一次未来条件预测；动作分支沿时间区间平均速度迭代 2 或 4 步，降低少步采样的离散误差。每个联合注意力层另有轻量 token scorer，以指令、本体状态和动作流时间估计视觉 token 权重，把权重加到注意力 logit；固定锚点保留全局场景信息，scorer 仅由动作损失训练。大多数设置预测 32 步动作，部署模型约 0.9B 参数。

#### 方法对比分析
Hi-AM 的创新贡献在于重新选择预测表示并拆分训练与部署分工，而非把大型视频生成模型直接缩小。与视频 VAE 方案相比，冻结语义特征让骨干集中学习时序；训练期宽头缓解高维速度回归困难，推理时又不承担其开销。与硬剪枝相比，连续重加权保留所有 token 与梯度。iMF 同时服务单次未来条件和少步动作生成。该方案适合需要紧凑视觉预测、闭环操作和有限板载算力的任务；它不以生成可观看视频为目标。

#### 实验分析（精简版）
在 LIBERO-Plus 上，从头训练的 Hi-AM 以 4-NFE 得到 68.52%，高于 6B Fast-WAM 的 53.82% 和 Light-WAM 的 58.30%；同一 RTX 5090 测试下延迟为 95.78 毫秒。降至 2-NFE 后延迟 70.36 毫秒、成功率 68.14%。四源具身预训练后，2-NFE 的 LIBERO-Plus 为 82.16%，RoboTwin 随机化设置成功率从 8.00% 提至 42.50%。板载人形机器人的全身控制任务为 34/40 次成功，另四项解耦移动操作为 28/40；每项仅 10 次试验。极端视角变化仍是薄弱点，作者报告 61°–75° 旋转下成功率约 25%。

#### 实用指南
多数从头训练配置用 8 张 H100、AdamW、1.5×10⁻⁴ 至 1×10⁻⁶ 的余弦学习率，批量约 240–256；预训练使用四类机器人数据和训练期空间监督。复现时应固定相机视角、动作/状态归一化、控制接口及 NFE，并分开记录基准延迟与 Jetson 优化部署延迟。论文首页列出项目主页，但正文未明确说明代码仓库是否公开。迁移到其他机器人时，还需验证新相机视角、末端执行器和本体状态编码；跨平台泛化尚未由本文实验确认。

#### 总结
核心思想：语义未来驱动少步动作
1. 编码当前视觉、指令与机器人状态。
2. 单次预测未来语义特征并缓存骨干状态。
3. 按任务重加权视觉 token，少步生成动作块。
4. 用实体机器人与扰动基准检查鲁棒性和延迟。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.44425v1)
- [arXiv](https://arxiv.org/abs/2612.44425v1)

---

<a id='2612.44619v1'></a>
## [Inverse Forcing for World Action Modeling](https://arxiv.org/abs/2612.44619v1)

**Authors:** Lihong Lin, Kaining Ying, Guanglu Wan, Jie Hu, Henghui Ding

**Published:** 2026-12-28

**Categories:** cs.RO, cs.AI, cs.CV

**Abstract:**

World Action Models (WAMs) unify visual prediction and robotic control by jointly modeling future observations and actions. However, accurate forward prediction can rely on statistical patterns in demonstrations that are sufficient to reproduce familiar trajectories without capturing the physical processes underlying the observed changes. We introduce Inverse Forcing (IF), a simple and broadly applicable training principle that promotes representations grounded in real-world dynamics. IF trains a WAM to denoise its current observation using its own predicted future observations and actions as context. Learning to predict the future and reconstruct the present from the same trajectories encourages the model to capture physical regularities that explain both the evolution of an interaction and the conditions from which it originated. IF integrates seamlessly into diverse WAM architectures and enriches supervision from existing trajectories, with minimal training overhead and no inference-time overhead. Across five WAMs (OpenWAM-$α$, Motus, VPP2, Fast-WAM, and LingBot-VA) spanning diverse architectures and observation-action formulations, IF consistently improves generalization and task performance in simulation and real-world manipulation through post-training alone. Across our main out-of-distribution evaluations, IF achieves substantial gains in success rates over the corresponding baselines with only a modest increase in training FLOPs.

### 论文解读

#### 摘要翻译
世界动作模型把未来画面预测与机器人动作生成联合起来，但在演示数据上预测准确，可能只是学会了常见场景和动作的统计搭配。本文提出逆向强迫（IF）：模型在预测未来画面和动作之外，还要根据未来信息重建当前观测。作者在五种模型及仿真、实体操作任务中报告了泛化收益，训练开销小，推理流程不变。

#### 方法动机分析
机器人演示常重复相似场景、动作和结果，模型因此可能依赖数据集中的捷径；换物体、视角或初始状态后，这些联系会变化。作者希望训练目标让动力学规律同时解释“之后会怎样”和“之前是什么”，从而提升分布外表现。核心假设是，共享表示若同时服务正向预测和反向重建，单靠表面相关性就较难兼顾两项任务；这是一种归纳偏置，实验并未直接证明模型获得了因果或完整物理理解。

#### 方法设计详解
输入是当前观测、任务条件，以及真实或模型生成的未来观测与动作。模型原有的世界动作损失继续预测未来；IF 再把当前观测编码成潜变量并加入高强度噪声，要求同一网络利用未来潜变量、动作和任务条件去噪还原当前状态。逆向输入不含干净的当前观测，损失只作用于当前视觉位置，并与原目标按权重相加。自生成未来作为固定上下文使用：停止梯度穿过未来采样，但重建分支仍更新共享参数。为避免模型只匹配相邻帧，方法遮住一段近未来画面，保留远期画面、时间位置和完整动作序列；当前状态由远期结果与中间动作共同解释。注意力掩码按骨干原有信息流调整，因此不必统一改造成同一架构。IF 只在后训练阶段启用，推理仍走原模型路径。

#### 方法对比分析
与只监督未来画面和动作的基线相比，IF 增加从未来返回当前的重建约束；与直接使用近邻未来做视觉匹配相比，它让当前状态依赖更远的结果和跨区间动作。它复用原数据、视觉头和模型参数，不要求增加部署时计算。适用前提是模型有可对齐的视觉状态、动作序列和可用的未来上下文；效果仍受具体骨干的信息流和任务分布影响。

#### 实验分析（精简版）
RoboTwin 2.0 只用干净演示训练、随机场景测试时，OpenWAM-α 成功率由 48.8% 升至 56.6%，提高 7.8 个百分点，干净场景维持 87.9%，训练 FLOPs 为基线的 1.05 倍。LIBERO-Plus 总成功率由 67.3% 升至 81.9%。实体机器人三项任务的 OOD 平均成功率为 8.3%，无 IF 为 0%；每任务每条件 20 次，且只测了 OpenWAM-α。收益并非处处成立，例如 RoboCasa 中 OpenWAM-α 有所下降，因此结果支持总体趋势而非普遍保证。

#### 实用指南
论文列出 GitHub 代码与模型资源。默认每步以 0.2 概率启用 IF，逆向 batch 为训练 batch 的四分之一，当前潜变量噪声取 0.7–1.0，生成上下文用 4 步采样并停止梯度；实验每次使用 16 张 H100。复现时需按骨干实现注意力屏蔽与未来编码，尤其处理 VPP2 的两阶段流程。迁移到自动驾驶可作为待验证方向：用未来画面和控制序列辅助恢复当前状态，但论文没有驾驶证据，也未解决长时预测误差和传感器对齐问题。

#### 总结
核心思想：用未来重建现在
1. 从当前观测预测后续画面和动作。
2. 遮住近未来画面，留下远期状态与完整动作。
3. 加噪当前状态并反向去噪，与前向目标共同训练。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.44619v1)
- [arXiv](https://arxiv.org/abs/2612.44619v1)

---

<a id='2612.44639v1'></a>
## [WaterCraft: Proprioceptive Fluid-Field Inference Enables Autonomous Marine Navigation](https://arxiv.org/abs/2612.44639v1)

**Authors:** Runwei Guan, Di Tian, Xiaoyu Sun, Shaofeng Liang, Xiaolou Sun, Francis Liang, Yixuan Pan, Hongqing Lu, Zixu Han, Hongyi Li, Fengyu Luo, Xiaobin Li, Zhongliang Guo, Dongming Wu, Daizong Liu, Shanliang Yao, Xiaohui Zhu, Ryan Wen Liu, Liye Zhang, Chun Pong Lau, Henghui Ding, Xiangyu Yue, Hui Xiong

**Published:** 2026-12-28

**Categories:** cs.RO

**Abstract:**

Autonomous surface vessels support environmental monitoring and maritime operations, yet reliable autonomy at the air-water interface remains elusive. Whereas terrestrial and vision-language policies assume a rigid no-slip ground, underactuated vessels drift across unseen currents, wind and waves amid glare, darkness and fog, leaving real-time control without flow sensors unresolved. Here we show that a vessel can infer effective currents and residual wind-wave wrenches directly from thrust-to-motion residuals for autonomous marine navigation. WaterCraft integrates degradation-aware perception, timescale-separated physical memory and proprioceptive fluid inference to decouple calm-water intent from drift compensation under closed-loop reinforcement learning. We introduce USVDrive, a dual-domain benchmark of 17,181 simulated and real-world trajectories, on which WaterCraft outperforms real-time driving, vision-language, latent-action and modular baselines across all task regimes. On real-waterway recordings lacking flow or depth sensors, including multi-vessel encounters, WaterCraft transfers zero-shot, whereas ablating fluid inference raises trajectory error by 147%. Frontier cloud models generalize visually yet fail stabilization owing to uncalibrated propulsion and multi-second latencies, whereas WaterCraft learns emergent up-current crabbing in storm cross-flows and runs in 12 to 16 ms on an embedded Jetson AGX Orin 64GB module. These findings show that autonomy in deformable media requires coupling perception and control to fluid physics rather than scaling rigid-ground models alone.

### 论文解读

#### 摘要翻译
WaterCraft研究无流速传感器的水面自主航行：船体从推进器指令到实际运动的偏差，能够揭示看不见的水流和风浪扰动。作者构建包含仿真与实船记录的USVDrive，并把抗眩光感知、流体估计、物理记忆和闭环控制结合。方法在多种模拟海况及遥控采集的真实水道轨迹上优于所比较的策略，且在嵌入式设备上达到实时推理速度。

#### 方法动机分析
陆地车辆通常行驶在固定地面，车头方向与运动方向较接近；欠驱动船则会被横流持续推偏，甚至需要船头迎流、船体斜向通过。海面反光、雾和船身摇摆又会让视觉与深度失真。只根据图像预测航点，或把陆地驾驶模型直接搬来，难以判断推进器在当前流场中产生了什么效果。论文的核心假设是：短时间内，推进器指令与船体实际速度、侧滑和转向之间的残差，含有足够信息来估计有效流体扰动，并能帮助控制器区分任务意图和漂移修正。

#### 方法设计详解
输入包括语言指令、RGB图像、激光雷达、IMU、船体速度和左右推进器状态。首先按横摇与纵摇角把雷达点云校正到重力对齐坐标，再依据亮度、眩光、深度有效率和传感器可用状态，对模态及图像局部区域加权。HydroFieldObserver读取1.6秒本体历史，估计水平流速、风浪合扰动及不确定度；训练时模拟流速计有一半概率被屏蔽，并加入船舶动力学一致性约束，实船推理不需要流速计。HydroMemory将扰动旋转到地固坐标，以不同时间尺度保留持续水流、岸边地标并快速淡化阵风；眩光或黑屏时拒绝低可信观测，场景记忆补足短暂视觉缺口。控制器把8个基础动作轨迹按艇体运动和流场变形，选择合适原语后交给四层DiT，用两步无白噪声流桥生成未来16步、共1.6秒的推力和航点。训练先做监督学习，再在3自由度Fossen数字孪生中用闭环MSDS目标进行ReinFlow-GRPO微调；基础模型训练学习率为2×10⁻⁴，控制循环目标为10 Hz。

#### 方法对比分析
模仿学习和VLA基线主要从观察直接回归动作，陆地驾驶模型采用静态平面及近零侧滑假设，扩散策略则从随机噪声开始生成动作。WaterCraft显式推断流体扰动，并把估计量同时用于轨迹原语形变和名义控制之外的补偿分支；它还用对横流航行友好的航道目标，避免把迎流偏航误判成错误。该设计适合存在持续漂移、推进器受环境影响且光学观测偶尔退化的欠驱动平台。

#### 实验分析（精简版）
在37,585个模拟海况外推闭环窗口中，WaterCraft-Base的风暴MSDS为0.7478；ReinFlow-GRPO版本为0.7589。更直接的实测消融是：1,185个实湖测试窗口上，完整模型ADE为0.309米，去掉流场观察器后升至0.764米，增加147%。论文还报告10次第二水道多船遭遇和6.4秒眩光黑屏测试。限制在于闭环策略评估依赖平面数字孪生；实船轨迹由岸上操作员遥控采集，尚未展示开放水域自主驾驶。

#### 实用指南
复现需要同步图像、雷达、IMU、速度和推进器日志，标定艇体坐标与执行器响应，并按轨迹隔离训练、验证和跨场景测试。关键设定包括1.6秒本体历史、16步动作块、10 Hz控制目标及模拟流速计随机屏蔽。论文称USVDrive、数字孪生参数和代码将在发表后公开，当前不应视为已发布。迁移到其他机器人时，可借鉴残差推断外扰和按时间尺度管理物理记忆的结构，但需要重新辨识动力学与安全指标。

#### 总结
核心思想：从船体响应反推流场
1. 校正雷达并筛选可信视觉与传感器输入。
2. 从推进指令和运动残差估计流、水扰动及不确定度。
3. 以物理记忆补足短暂遮挡，并用流场变形动作原语生成平滑控制。
4. 在闭环动力学评估中优化安全、进度与推力平顺。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.44639v1)
- [arXiv](https://arxiv.org/abs/2612.44639v1)

---

<a id='2612.44304v1'></a>
## [Paidex: Dense Interaction Caption is All You Need](https://arxiv.org/abs/2612.44304v1)

**Authors:**  Primotion Team, Shiyi Liang, Xinpan Meng, Tong Lin, Haisen He, Yifan Bai, Zihao Liu, Siyi Lang, Yiming Mao, Zhijie Kang, Chi Zhang, Chunsen Huang, Hanqi Zhang, Gangcheng Zhang, Xinyuan Chang, Zhiheng Ma

**Published:** 2026-12-28

**Categories:** cs.RO

**Abstract:**

What limits the scalability of dexterous manipulation pretraining from egocentric human demonstrations? A single task description can span many hand movements, allowing a policy to predict actions from visual cues alone. More videos may reinforce these shortcuts and limit generalization. We introduce Paidex, a vision-language-action model pretrained on approximately 200,000 hours of egocentric human demonstrations. We align hand trajectories with automatically generated Dense Interaction Captions describing the scene and each hand's actions and targets. These captions distinguish actions within a scene and link similar skills across scenes. To help preserve the backbone's vision-language capabilities, we extend next-token prediction to discrete actions and jointly train a continuous action expert via flow matching. Our progress model, Yuheng, guides reinforcement learning by scoring how much each action segment advances the task. Paidex achieves 50.3% success on HandsOn Core-50 versus 43.0% for TouchWAM. On DexJoCo-X Training v1, Paidex averages 70.67% success across seven hands versus 41.62% for Being-H0.5 with FAAS. On Bench2Dex, Paidex earns a composite score of 72.32 and achieves 61.62% success in the Full setting, comparable to the 61.54% reported for GPT-6 Astra with in-context learning and a $10\times$ execution budget. Across six real-world tasks, Paidex averages 28.3% success with 10 demonstrations per task, compared with 10.0% for $π_{0.5}$ with 50. After fine-tuning on 50 demonstrations per task and reinforcement learning on autonomous and expert-corrected rollouts, Paidex reaches 66.7%, 56.7 percentage points above the same $π_{0.5}$ baseline.

### 论文解读

#### 摘要翻译
Paidex 从约 20 万小时第一人称人类操作视频中预训练灵巧操作策略。作者指出，单一任务指令会覆盖多种手部动作，策略可能凭视觉线索猜动作而忽略指令。论文用描述场景、双手动作与目标的密集交互文本对齐手部轨迹，联合训练离散动作预测和连续动作生成；机器人后训练再用进度模型识别真正推进任务的动作片段。作者在仿真、多种机械手和六项真实任务中评估方法。

#### 方法动机分析
长任务指令没有说明每一时刻由哪只手接触哪个物体。若动作总与某种画面布局同时出现，策略就能靠视觉相关性拟合示范，却无法在布局不变、目标改变时切换。作者假设，将语言细化到局部交互能区分同一场景中的不同意图，也能把跨场景的同类技能联系起来；动作 token 监督则帮助模型学会“该选哪种动作”。

#### 方法设计详解
输入是第一人称图像、任务指令、局部交互描述和双手状态。数据先筛查跟踪、几何和运动异常，再在动作、目标或接触变化时切段；字幕记录场景、每只手的职责、接触目标和结束状态，并与观察时正在进行的交互对齐。手关键点统一到观察时刻的相机坐标系，头部运动单独预测以减少转头造成的表观位移。

视觉语言骨干接收图像、文本和手状态。四个冻结的 RVQ 编码器分别表示双手腕部和手指动作；骨干先预测腕部 token，再预测手指 token。连续动作专家读取图像、语言和状态特征，通过 flow matching 从噪声生成腕部、手指及头部轨迹，不读取目标动作 token。联合损失为连续流匹配加 0.01 倍有效动作 token 的平均交叉熵。消融设置使用 Paidex-4B、3,000 小时示范、训练步数 15,000 步并覆盖一轮数据；完整预训练规模约 20 万小时。

机器人 SFT 后，Yuheng 根据当前观测与成功示范关键帧估算进度和不确定性。方法比较动作片段前后的不确定性校正进度，只从成功 rollout 中保留达到收益阈值的片段，并按收益加权更新策略；评分在线下完成，不增加部署计算。配对指令测试固定图像、手状态和采样噪声，只换手或目标，检查两次预测是否都遵从请求。

#### 方法对比分析
相较任务级描述，密集文本补足每只手做什么、接触何物及状态如何变化，重点提升按语言选动作的可靠性。相较单独 flow matching，离散动作预测给骨干直接监督；推理时仍由连续专家生成轨迹。相较只用终止成功奖励，Yuheng 在成功轨迹内部按局部进度分配信用。方法适用于多阶段、双手或多目标操作，尤其是画面线索可能与指令意图冲突的任务。

#### 实验分析（精简版）
EgoDex 配对测试中，密集描述的手选择和目标选择通过率为 55.34% 和 25.57%，任务级描述为 13.17% 和 10.47%；目标选择仍不稳定。六项真实任务每项评估十次，使用 50 条示范/任务时，Paidex SFT 平均成功率为 53.3%，π0.5 为 10.0%；加入自主 rollout 与专家纠正后的进度引导 RL 达 66.7%。真实试验次数有限，且 RL 同时引入了新经验。

#### 实用指南
正文列出 Project、Code 和 Hugging Face 入口字样，但没有可核验地址，无法确认代码或权重是否公开。复现需还原轨迹筛选、交互切段、字幕对齐、坐标变换和成对评测；训练数据含私有 EgoScale 集合，完整复现可能受数据访问限制。跨机械手迁移需适配坐标、动作空间和执行器；进度后训练还需可靠关键帧及成功判据。

#### 总结
核心思想：用局部语言监督对齐动作选择

1. 筛选人类手部视频并按交互变化切段。
2. 对齐双手描述，联合学习动作选择和连续轨迹。
3. 按任务进度筛选并加权机器人动作片段。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.44304v1)
- [arXiv](https://arxiv.org/abs/2612.44304v1)

---

<a id='2612.44652v1'></a>
## [GeoAct: Queryable Geometric Representations for Autonomous Driving](https://arxiv.org/abs/2612.44652v1)

**Authors:** Hai Yang, Anqing Jiang, Wenliang Su, Yang Chen, Huiting Wang, Shuo Wang, Yuwen Heng, Nan Li, Hao Sun

**Published:** 2026-12-28

**Categories:** cs.CV, cs.RO

**Abstract:**

Driving stacks need scene geometry that is metric at inference time and that downstream modules can read without re-running a reconstruction. We present GeoAct, a calibration-aware encoder that turns multi-camera image histories into one shared geometric memory. The memory is read in two ways: densely, by a DPT-style head predicting per-pixel metric depth and point maps, and sparsely, by a point query asking where the surface seen at a pixel and time lies at a requested time. The encoder has about 100M parameters and is trained from projected LiDAR and monocular pseudo-labels, without distilling a large 3D model. On the NAVSIM/OpenScene test split it reaches 0.1093 AbsRel with no test-time scale alignment, more accurate than GeoX even with a per-scene oracle scale. Behind a frozen encoder, a trained adapter and DrivoR-based planner reach 91.78 PDMS, above a frozen GeoX memory under the same planner budget (90.83). Controlled continuations from one checkpoint reveal a trade-off: dropping dense supervision improves observed-motion prediction and degrades current-frame geometry. Under our frozen-transfer protocol, these two variants show no detectable planning difference.

### 论文解读

#### 摘要翻译
自动驾驶系统需要能以真实尺度表达场景、追踪时间变化，并供不同下游模块直接查询的几何记忆。GeoAct将多相机历史和车辆标定信息编码为共享表示，用稠密深度与点图、稀疏时空点查询两种读出共同训练；随后冻结编码器，把记忆适配到规划器。实验显示其无需测试时尺度拟合也能获得较准的深度，规划迁移有提升，但监督目标间存在取舍。

#### 方法动机分析
许多图像重建模型要用测试场景真值校正尺度，驾驶规划特征又未必显式接受几何质量检验。车辆已有相机内外参和自车位姿，因此作者假设可把这些条件编码进表示，让模型直接输出米制几何，并让稠密场景恢复与像素级运动查询共享特征。研究重点还包括：几何更好是否会传到规划得分，而非只看感知指标。

#### 方法设计详解
输入最近4帧、8个相机视角的288×512图像。DINOv3-S/16生成图像patch token，叠加位置、相机、时间和由相机标定及自车历史计算的Plücker射线。12阶段编码器交替处理单图内关系、跨时间同格点关系和同一时刻的跨相机关系，输出共享几何记忆。DPT式稠密头从多个中间层预测每个视角的深度与三维点图；监督结合约覆盖约一成像素的投影LiDAR和MoGe-2伪标签，伪标签先在训练图像上按LiDAR尺度重锚定，并加入深度梯度与表面法向约束。另一条8层查询头读取相机、像素、源时刻、目标时刻、射线和局部RGB，独立查询共享记忆，输出ego坐标中的点位置及位移。运动目标由标注框刚体变换构造，框只造监督、不作为网络输入。两头联合优化，另以同点一致性和跨视角重投影把预测联系起来。规划时冻结编码器，每相机用16个学习查询压缩记忆为128个scene tokens，再由DrivoR式模块提出和评分轨迹，几何头不参与规划前向计算。

#### 方法对比分析
相较只做稠密重建的驾驶几何模型，GeoAct加入时空点查询并测量两种监督的交互；它沿用D4RT的查询接口，贡献重点在已标定驾驶场景的目标生成、共同训练及规划迁移。相较需要测试尺度对齐的无位姿重建，GeoAct直接报告米制结果，但使用了标定和自车位姿，信息条件不同。适合需要可复用几何表征的多相机驾驶感知与规划研究。

#### 实验分析（精简版）
NAVSIM/OpenScene测试包含1961个场景和136条日志。GeoAct在不做测试尺度拟合时达到0.1093 AbsRel；GeoX使用逐场景oracle尺度后为0.1462，但两者输入和尺度协议不同。冻结编码器后，同一规划预算下GeoAct得91.78 PDMS，GeoX为90.83；GeoAct使用4帧、8相机，GeoX仅1帧、4相机，不能把差距单独归因于表征。移除稠密分支使移动点EPE由5.565降至5.236米，却使查询深度AbsRel由0.1125升至0.1156。N1与D0规划分数91.78和91.87的区间跨零，说明该协议未检出差异，不代表几何无关。实验为单训练seed，且规划是非反应式评估。

#### 实用指南
复现时需准备多相机图像、内外参、自车位姿、投影LiDAR和标注框；论文主消融从共享初始化继续训练12000步、全局batch 64，规划适配训练20轮、全局batch 256并取末轮权重。规划路径在一张A100上对4帧×8相机输入测得191.6毫秒，但属于特定GPU计时条件。文中未说明代码是否公开；迁移到移动机器人还需验证标定误差、遮挡和非刚体目标。

#### 总结
核心思想：让校准几何记忆连接感知与规划
1. 多相机历史与标定射线编码成共享记忆。
2. 稠密几何和时空点查询共同监督记忆。
3. 冻结后压缩为场景token，交给规划器评分轨迹。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.44652v1)
- [arXiv](https://arxiv.org/abs/2612.44652v1)

---

<a id='2612.45033v1'></a>
## [VeroDepth: From Feature Fusion to Multi-Scale Belief Verification for Radar-Camera Depth Estimation](https://arxiv.org/abs/2612.45033v1)

**Authors:** Yanzhang Ren, Tomoaki Ohtsuki

**Published:** 2026-12-28

**Categories:** cs.CV

**Abstract:**

A radar return can give an accurate distance to a vehicle yet project onto the background above its roof. A depth model must then decide which pixels adopt the measured depth and which keep a more distant alternative. Fusing radar into image features leaves this decision implicit, and accuracy alone does not reveal whether the model makes it. We test this by shuffling the measured ranges among the returns of a scan. The error of SemoDepth, a recent state-of-the-art model, changes by less than 0.1%. We propose VeroDepth, in which each pixel maintains a distribution over candidate depths, its belief, and radar evidence revises this distribution directly, a step we call verification. Pixels in the same image column can respond differently to the same return, and the belief passes to finer scales, where image detail separates surfaces within a coarse cell. VeroDepth depends on where each range was measured: the same shuffle raises its mean absolute error (MAE) by 7.2-18.5%. Relative to a matched camera-only model, VeroDepth lowers MAE at 80 m by 4.0-9.9% on nuScenes, ZJU-4DRadarCam and View-of-Delft, whereas adding the same scans to the decoder as rasters changes it by less than 1%. Among the compared methods, none of which takes monocular depth predictions as input, VeroDepth and the compact VeroDepth-Lite have the lowest MAE on all three datasets. On nuScenes at 80 m, VeroDepth lowers MAE by 32.9% relative to SemoDepth. Lite runs 1.8-3.2 times as fast as the full model with less than 1.6% change in MAE at 80 m.

### 论文解读

#### 摘要翻译
雷达能准确测距，却可能把车辆距离投到车顶上方的背景。VeroDepth让每个像素保留多个深度候选，并用雷达直接调整候选的概率，再把完整分布传到更细尺度。三套数据上，打乱雷达距离与位置的配对会使其误差明显上升；这说明模型确实利用了量测位置。

#### 方法动机分析
相机有稠密纹理但缺少绝对尺度，雷达有量程却稀疏，且投影到图像后的垂直位置不够可靠。只把雷达融入图像特征，会让“哪些像素该采纳近距离、哪些应保留远背景”成为隐式决定，最终精度也不能证明模型使用了距离和位置的对应关系。论文据此提出两个动机：保留边界处互相竞争的深度假设；通过固定位置、置换距离的干预，检验模型是否依赖正确配对。

#### 方法设计详解
输入是 RGB、相机内参和一帧雷达扫描。ResNet-34 编码图像，解码器在每个像素维护 128 个对数深度候选，范围为 0.5–120 米。雷达返回被编码并放入“深度×图像列”网格，视觉概率则按相机几何投到同一网格；按列比较可利用雷达距离而不假定其行坐标准确。网格卷积网络提取候选证据，每个像素再用自身图像特征形成 query，与列内深度键交互，得到逐像素校正。模型在 stride 16 和 8 两级把校正加到 log 概率上并归一化，因此同一回波可以让车身像素偏向近深度，让车顶上方的背景像素偏向远深度。每级将完整概率分布上采样并结合更细图像特征，避免仅传均值而丢掉多表面可能性；信念也反馈给解码器。Full 在全分辨率预测深度残差；Lite 在 stride 4 预测残差和邻域凸上采样权重。两者由 LiDAR 监督端到端训练。

#### 方法对比分析
关联法通常为雷达点寻找匹配像素，特征融合则通过注意力或调制间接影响深度。VeroDepth把更新对象改为每像素的深度分布，并在各尺度重新验证；像素共享同列雷达线索，但能按各自视觉特征作不同更新。与同骨干的相机-only、雷达栅格融合、列共享更新和网格特征融合相比，它在三套数据上的 MAE/RMSE 均最低，适合需要保留遮挡边缘多种深度解释的雷达相机感知。

#### 实验分析（精简版）
三个数据集按 50、70、80 米上限评估，并以稀疏单扫 LiDAR 计算逐帧平均 MAE/RMSE；nuScenes 报告 5,869 帧验证集，ZJU-4DRadarCam 与 View-of-Delft 分别报告 4,097 和 2,247 帧测试集。nuScenes 80 米 MAE 为 862.5 毫米，较 SemoDepth 的 1284.6 毫米低 32.9%；固定视觉骨干和训练协议的控制实验中，相对相机-only 的 MAE 降幅为 4.0%–9.9%。置换回波距离与固定位置的配对后，VeroDepth MAE 增加 7.2%–18.5%，而 SemoDepth 变化低于 0.1%。外部完整系统基线的训练数据和评估协议并非完全一致，因此需结合匹配控制实验理解归因。

#### 实用指南
论文称两种模型代码已公开，数据由 nuScenes、ZJU-4DRadarCam 和 View-of-Delft 按各自条款提供。复现需准备相机内参、对齐的单帧雷达和 LiDAR 标签；训练使用 AdamW、BF16、余弦学习率调度，有效 batch size 为 12 或 16。推理速度是在 RTX 4090、batch size 1 测得：Lite 为完整模型的 1.8–3.2 倍速，80 米 MAE 变化不足 1.6%。迁移到其他机器人需先验证传感器标定、时间同步和目标硬件性能；文中没有闭环部署结论。

#### 总结
核心思想：雷达逐像素验证深度信念
1. 图像为每个像素生成多个候选深度。
2. 雷达按列提供距离证据，像素分别更新候选概率。
3. 完整信念逐级传递，由细节特征继续区分表面。
4. 解码并输出稠密度量深度。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.45033v1)
- [arXiv](https://arxiv.org/abs/2612.45033v1)

---

<a id='2612.44088v1'></a>
## [BEHAVIOR Humanoid: A Large-scale Loco-manipulation Simulation Benchmark for Whole-body Intelligence](https://arxiv.org/abs/2612.44088v1)

**Authors:** Pengyu Mo, Po-Yun Cheng, Chao-Chin Cheng, Yu-Wei Lin, Junying Wang, Evans Han, Peter Xu, Shaofeng Yin, Yue Wang, Ruohan Zhang, C. Karen Liu, Yanjie Ze, Jiajun Wu

**Published:** 2026-12-28

**Categories:** cs.RO

**Abstract:**

Many everyday tasks in human environments require coordinated whole-body motion of legs and hands. Humanoid robots are well suited to these tasks because their embodiment fits spaces and objects designed for humans. Humanoid policies are evolving rapidly, but progress on whole-body tasks is challenging to measure without a common benchmark. Simulation has become a standard tool for benchmarking robot policies at scale, yet existing large-scale benchmarks mainly target tabletop arms and wheeled mobile manipulators. The few humanoid benchmarks cover only a handful of simple tasks with limited locomotion diversity, decouple upper- and lower-body control, or lack human whole-body demonstrations. We introduce BEHAVIOR Humanoid, a large-scale simulation benchmark for humanoid loco-manipulation and whole-body intelligence. It contains 50 multi-stage daily tasks across five scenes, each defined in the BEHAVIOR Humanoid Domain Definition Language (BHDDL) with configurable domain randomization. To support training and fine-tuning whole-body policies, we also provide 200 demonstrations per task, about 160.5 hours, collected by teleoperation using the SONIC whole-body controller. Evaluating state-of-the-art visuomotor policies, we find that training on demonstrations from many tasks raises mean success for every model over single-task training, yet the best policy completes only about a third of its trials. Tasks that combine whole-body coordination with long-horizon execution thus remain largely unsolved for current visuomotor policies, and these policies are especially fragile under unseen objects, textures, and lighting and in sim-to-real transfer. Agentic policies built on GPT-6.3 Astra with SONIC also rarely succeed. The datasets and source code are available on the project website: http://behavior-humanoid.stanford.edu/

### 论文解读

#### 摘要翻译
日常人类环境要求人形机器人协调双腿与双手完成多阶段操作。本文提出 BEHAVIOR Humanoid：五类场景中的50项任务、可配置随机化规则，以及每项200条遥操作示范，总计1万条、约161小时。多任务训练提高了各类视觉策略的平均成功率，但最佳策略仍只完成约三分之一试次；长时程全身任务、域外变化和真实迁移依旧困难。

#### 方法动机分析
现有大规模机器人基准集中在桌面臂或轮式移动操作，人形基准则常见任务少、腿部控制不足或没有全身遥操作示范，难以衡量行走与双手操作的联合能力。作者的核心判断是：若任务目标、演示动作和策略执行共用全身控制接口，并按顺序记录阶段，就能以同一套环境比较不同策略，也能看见“抓到了但没有用好”这类中间失败。

#### 方法设计详解
环境以 Unitree G1 为对象，MuJoCo 负责1 kHz物理与接触仿真，Isaac Sim 渲染视觉，SONIC 在50 Hz把动作 token 解码为关节目标。操作者通过头显遥控，系统记录全身动作 token、机器人与物体状态、相机图像和阶段进度；策略再从视觉与本体状态预测同一种动作表示。默认输入为头部相机和两只腕部相机的224×224图像及48维状态，输出为含64维全身 token、双手目标和颈部目标的80维动作。任务由 BHDDL 描述：子谓词约束物体相对位置，逻辑析取采样成组初始布局，seq 将目标写成有序阶段；阶段完成后保留进度，扫描、翻面、摇匀等事件也能被记录。策略按单任务或同场景十任务联合模仿训练，评估每项任务进行20个随机试次。

#### 方法对比分析
贡献集中在可复用的基准设施：50项日常任务覆盖超市、办公室、餐厅、住宅和仓库；10,000条示范与统一 SONIC 动作接口支持策略训练；BHDDL 同时表达受控随机化和阶段顺序。相比只检查最终状态的任务描述，它能为过程事件计分。论文没有提出新的策略架构，价值在于给全身策略提供更系统的比较对象和失败诊断场景。

#### 实验分析（精简版）
四种视觉策略在30项任务、三个场景上比较，每模型每任务20次。Xiaomi-Robotics-1 多任务平均成功率为32.2%，高于 π0.5 的26.7%；在15项单任务对比中，联合训练使两者分别从14.3%升至33.3%、从16.3%升至31.7%。全身协调叠加长时程的任务最难。七项域外任务上，两者成功率分别降至10.7%和3.6%。真实机器人只测三项任务、每项最多十次，只有篮筐拾放出现少量完整成功，不能据此推断广泛迁移能力。

#### 实用指南
作者说明项目网站提供数据与源码。复现时需对齐 G1、SONIC、MuJoCo/Isaac Sim 接口、BHDDL 阶段谓词和随机化设置；域外 Problem 1 资产未公开。附录中的 π0.5 配方为20个单任务 epoch、全局 batch 640、峰值学习率3.91×10⁻⁵、50步预测；论文报告训练约23,700 H200 GPU小时，复现成本较高。迁移到其他移动操作机器人可借鉴阶段指标，但要重设控制接口；自动驾驶只能借鉴分阶段评估思路，论文没有验证车辆迁移。

#### 总结
核心思想：用有序全身任务检验人形策略
1. 在五类场景定义多阶段任务与随机布局。
2. 通过 SONIC 遥操作收集全身示范并训练策略。
3. 按阶段、域外变化和真实试验评估完成能力。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.44088v1)
- [arXiv](https://arxiv.org/abs/2612.44088v1)

---

