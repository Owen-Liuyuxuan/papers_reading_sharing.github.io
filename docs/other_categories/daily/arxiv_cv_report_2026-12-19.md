time: 20261219

# Arxiv Computer Vision Papers - 2026-12-19

## Executive Summary

## 计算机视觉与具身智能论文摘要（2026年12月19日）

这组论文集中体现了一个趋势：研究者正把视觉模型从“生成或识别画面”推进到“预测状态、支持行动并经受闭环检验”。世界模型、机器人操作与自动驾驶是主要应用方向；与此同时，基准建设、传感器数据质量和推理效率也成为重要研究问题。

### 主要主题

- **世界模型走向可测量、可控制。** WorldAtlas统一评测跨视角持续性、动态、控制和长程记忆；WAMology则通过大规模消融分析世界动作模型的设计因素。两者都强调，画面逼真或常规基准高分不足以证明模型理解了环境变化。
- **机器人操作关注实时闭环与持续学习。** SwiftWAM用滚动的多时域计划提高操作频率；DexLoop将机器人端经验采集与云端策略训练异步衔接；Metamorphysics则通过物理仿真和数字孪生预演、跟踪接触任务。
- **驾驶与导航评测更加重视安全和长尾事件。** ClearDrive将静态几何安全检查与动态场景预测分开；RAC-Nav同时评测抵达、避碰和空间规则；Tail2Drive通过社区可扩展的罕见场景检验闭环驾驶。
- **数据与推理基础设施也在被重新审视。** LiDAR研究发现，部分公开数据集存在会导致轨迹弯曲的仰角偏差；DARC则利用在线误差反馈减少视频世界模型的神经网络调用。

### 值得关注的论文

- **WAMology**提供了较系统的设计分析：在困难的零样本迁移任务中，未来视频预测损失和预训练对表现影响显著，而动作耦合结构更多影响计算量与延迟。它的统一实验有助于把模型改进归因到具体设计。
- **ClearDrive**针对视觉线索可能干扰安全规划的问题，设置独立的 LiDAR 静态风险通路。在 NAVSIM 离线评测和制动灯扰动测试中取得较好的碰撞与规划结果，展示了多模态系统中隔离安全约束的思路。
- **RAC-Nav**揭示了抵达率与安全导航表现之间的差距，并测试了高层模型思考期间运行的快速安全层。它提供了评估动态人群导航的一套联合指标与闭环框架。
- **LiDAR 仰角误差研究**提醒读者，算法比较可能受到输入数据系统误差影响。其利用加速度计估计修正量，并在留出序列上验证，具有直接的数据审查价值。
- **DARC**在不重新训练模型的情况下，用实测预测误差调整缓存刷新时机；论文报告了多模型、多基准和边缘 GPU 上的加速结果，适合关注生成效率的读者。

### 新兴方向

跨视角、跨时间的世界一致性正在成为视觉生成模型的新评测重点；机器人研究则把实时控制、历史记忆和异步学习纳入同一系统。另一条共同方向是让安全或几何约束拥有更独立、可诊断的作用路径，并通过长尾场景、扰动测试和数据质量检查暴露常规平均指标掩盖的问题。推理加速也开始采用运行时反馈控制，但其对长序列或真实闭环任务的可靠性仍需进一步验证。

### 建议优先阅读

若关注**世界模型与机器人策略设计**，优先读 WAMology 和 SwiftWAM；若关注**安全驾驶与导航**，读 ClearDrive、RAC-Nav 和 Tail2Drive；若关注**数据集可靠性或部署效率**，读 LiDAR 仰角误差研究与 DARC。Metamorphysics 和 DexLoop适合进一步了解物理仿真、数字孪生及边云协同训练。

整体而言，这些结果提供了有价值的基准、系统设计和诊断方法；多数实机证据仍受任务范围、试验规模或仿真条件限制，阅读实验结论时应结合各论文报告的验证边界。

---

## Table of Contents

1. [WorldAtlas: A Unified Large-Scale Benchmark for World Generation toward World Intelligence](#2612.29238v1)
2. [SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation](#2612.29342v1)
3. [End-to-End Driving via Decoupled Camera-LiDAR World Modeling](#2612.28093v1)
4. [The Bend Is in the Data: LiDAR Beam Elevation Errors in Six Public Datasets, Estimated from Gravity](#2612.28101v1)
5. [RAC-Nav: Benchmarking and Improving Social Robot Navigation in Dynamic Human Environments](#2612.28726v1)
6. [Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics](#2612.29337v1)
7. [WAMology: What Matters in World Action Modeling](#2612.29375v1)
8. [Tail2Drive: A Collaborative Benchmark for Long-Tail Driving](#2612.29206v1)
9. [Accelerating Video World Models at the Edge via Defect-Adaptive Reanchoring](#2612.29444v1)
10. [DexLoop: A Scalable, Generalizable, Asynchronous Learning System for Real-World Robot Post-Training](#2612.29272v1)

---

## Papers

<a id='2612.29238v1'></a>
## [WorldAtlas: A Unified Large-Scale Benchmark for World Generation toward World Intelligence](https://arxiv.org/abs/2612.29238v1)

**Authors:** Juanxi Tian, Jiadong Hou, Xin Lin, Baiang Li, Boxue Yang, Hanqing Wang, Zhenhao Zhang, Haitian Zheng, Zhifei Zhang, Truong Nguyen, Jianfei Yang, Yeying Jin, Ming-Hsuan Yang, Felix Heide, Wei Xiong, Enze Xie, Wanhua Li

**Published:** 2026-12-17

**Categories:** cs.CV

**Abstract:**

World generation aims to synthesize persistent worlds whose states endure across viewpoints and time, evolve under physically plausible dynamics, and respond faithfully to camera and action control. Yet video synthesis, camera-conditioned video generation, explicit 3D and 4D generation, and interactive world models are evaluated with different tasks, interfaces, and metrics, obscuring whether visual quality reflects a consistent world. We present WorldAtlas, a unified benchmark with 5,000 core image-conditioned world specifications, 960 duration-specific memory inputs, and 4,961 evaluator-side reference videos. A shared next-state protocol maps each specification to a model's native interface, records unsupported controls, and evaluates all outputs as videos, enabling capability-level comparison across paradigms. WorldAtlas measures generative quality, spatiotemporal consistency, physical plausibility, and controllability, with additional long-horizon revisitation tests for memory. We audit metrics for discriminative power, robustness, redundancy, and agreement with human judgments, and introduce complementary measures where existing metrics leave gaps. Across 44 models/variants and 113 leaderboard runs, we find a recurring tension between perceptual fidelity and world consistency: strong visual quality often accompanies weak camera control or implausible dynamics. Interactive rollouts can remain locally smooth while losing action fidelity and scene recoverability. Among 19 models evaluated at both 30 and 60 seconds, strict action accuracy decreases for 18 and rendering recovery for 17. WorldAtlas reframes progress toward world intelligence as reconciling open-ended generation with the physical and causal constraints of a persistent world.

### 论文解读

#### 摘要翻译
世界生成旨在合成一个能跨视角和时间保持状态、遵循合理动态并响应相机与动作控制的持久世界。现有视频、相机控制、三维/四维生成和交互模型采用不同任务与指标，难以比较。WorldAtlas 以统一的下一状态协议评测这些范式，包含 5,000 个核心规格、960 个记忆输入和 4,961 条仅供评估器使用的参考视频。作者测试 44 个模型或变体，发现高画质常伴随控制薄弱或动态不可信，长序列的动作执行与场景恢复也会退化。

#### 方法动机分析
逐帧逼真不代表画面来自同一场景：视角变化可能改写物体，流畅运动也可能具有错误时间尺度，局部动作正确更不保证完成闭环。现有基准往往绑定一种表示、短时任务或单项能力。作者假设不同内部表示的系统可统一输出视频，再用预先指定的视角变化、状态转移和干预结果检验世界是否持续一致。

#### 方法设计详解
输入到输出的流程如下：每项任务由当前观察 C、下一状态描述 N、布局与控制 L 组成。L 提供相机轨迹、文字相机指令及可选动作；模型专属适配器把同一目标编码为位姿、文字或动作，并记录不支持项与替代条件。视频模型直接生成视频，显式三维/四维场景沿指定路径渲染，所有结果进入共同观察空间。

静态任务移动相机但保持世界不变，检查跨视角的几何、身份与外观；动态任务固定相机，评估自主演化或事件驱动的变化；交互任务执行控制指令。指标分为生成质量、时空一致性、物理合理性和可控性，并另测长程记忆。记忆评测沿闭合相机路径运行 30 或 60 秒，先判断是否离开并返回，再分别衡量点云重叠、回访画面、几何闭合、外观恢复和衰减。指标经区分力、鲁棒性、冗余性与人类判断筛选；接口不支持目标控制时则记录代理条件。

#### 方法对比分析
与只看画质或单项物理表现的短片基准相比，WorldAtlas 将视频、显式 3D/4D 和交互系统放入共同评测空间，并并列检查重访、动态、控制和记忆。贡献是任务集与诊断协议，不是新生成器。它适合比较能力剖面；总体均分受指标权重影响，不能单独代表世界智能。

#### 实验分析（精简版）
200 名标注者完成 7,500 次盲选，五项能力的一致度为 0.643–0.827，高于 0.500 随机基线。静态、动态推理评测分别覆盖每模型 3,372 和 1,628 个输入，长序列每时长 480 个。在共同接受 30 秒与 60 秒测试的 19 个模型中，严格动作准确率有 18/19 下降，渲染恢复有 17/19 下降，平滑度变化中位数为 −0.02；两个时长使用不同输入集，因此这是描述性比较。视频估计器只是物理与记忆的代理，回访相似度还可能来自未完成闭环的近邻帧。

#### 实用指南
论文列出项目页和 GitHub 代码仓库，并报告各模型的推理步数、分辨率、帧率与控制接口，没有统一训练配方。复现需固定参考集、估计器及归一化锚点，记录条件替代和覆盖率，并将回返门与场景恢复分开。迁移到机器人或自动驾驶是研究推断：可借鉴闭环重访和动作后果评测，但须加入真实传感器标定、状态真值和实体平台测试；本文不提供部署证据。

#### 总结
核心思想：用状态变化检验世界

1. 给定图像、下一状态和控制条件。
2. 适配不同系统并统一输出视频。
3. 分项评估质量、持续性、物理性与控制。
4. 闭环重访，检查场景能否恢复。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29238v1)
- [arXiv](https://arxiv.org/abs/2612.29238v1)

---

<a id='2612.29342v1'></a>
## [SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation](https://arxiv.org/abs/2612.29342v1)

**Authors:** Hao Chen, Guodong Lv, Kewei Zhang, Wenbo Huang, Yintianrun Zhang, Daquan Zhou

**Published:** 2026-12-17

**Categories:** cs.RO, cs.AI

**Abstract:**

While robot-use agents (RUAs) generalize broadly across tasks but run slowly, world-action models (WAMs) are better suited for fast, domain-specific execution. Yet recent WAMs rely on multi-billion-parameter pretrained video or vision-language backbones, incurring heavy inference latency that hinders high-frequency closed-loop control on consumer GPUs. To find the most efficient form of a WAM, we present SwiftWAM (and its low-latency asynchronous variant SwiftWAM-Async), a minimal latent flow-matching WAM trained from scratch on frozen compact visual features. At each step, SwiftWAM advances dense near-term and sparse far-horizon slots with a single rolling denoising step and passes only the near-term plan to a language-blind inverse dynamics model (IDM), while natively supporting feature canonicalization and full-episode memory. On RoboTwin 2.0 C2R, SwiftWAM outperforms matched from-scratch baselines across clean, 2D-augmented, and same-trajectory 3D re-rendered protocols, reaching 78.7% average and surpassing several multi-billion pretrained models (including $π_{0.5}$ fine-tuned on the same 3D re-rendered data). Across the LIBERO family, a 0.85B SwiftWAM outperforms all standard-trained pretrained models on natural-language paraphrasing without paraphrase augmentation (80.7%), matches or surpasses the 12.4B Fast-WAM across visual perturbation, relayout, and paraphrase suites, and reaches 97.1% on LIBERO-Para with SwiftWAM-Async. With full-episode history, a 55M-WM SwiftWAM reaches 66.4% on MIKASA-Robo-VLA hidden-cue tasks, outperforming the memory-augmented MME-VLA baseline (21.0%). Deployed on a single RTX 4090, a 0.63B SwiftWAM-Async runs closed-loop at 15-30 Hz, smoothly completing long-horizon manipulation tasks.

### 论文解读：SwiftWAM让机器人世界模型滚动起来
#### 摘要翻译
通用机器人策略覆盖任务广，却可能难以高频闭环运行；专用世界动作模型更适合快速操作，但常依赖庞大的预训练骨干。SwiftWAM从紧凑冻结视觉特征出发训练，并提出异步版本。它滚动维护近期与远期动作预测，再将近期计划交给逆动力学模型转换为动作。作者在多种仿真基准和有限的真实机器人任务中评估了该方案。
#### 方法动机分析
机器人既要及时处理接触和运动，又要保留稍远的任务意图。每一步都重新生成完整长序列会增加延迟，只观察眼前则容易失去目标。SwiftWAM的核心假设是：近期计划需要密集预测，远期目标可用稀疏状态持续维护；将计划更新和动作解码分开，可以兼顾时域跨度与执行速度。若环境突变，异步缓存也可能变旧，因此更新时机是系统设计的关键。
#### 方法设计详解
视觉输入被编码为冻结的DINOv2-S或DINOv3-S特征，文本指令单独编码。流匹配世界动作模型维护一串潜变量槽，每轮只推进一次预测：近期槽较密，远期槽较疏。语言盲的逆动力学模型只读取近期计划并输出动作，避免高层模型重复承担低层解码。异步版本让计划更新与动作执行重叠，并用缓存和特征去重减少重复计算；完整回合历史则用于需要回忆先前线索的任务。推理部署测得RTX 4090上15–30Hz闭环速度，包含FP8、TensorRT和去重等系统优化。
#### 方法对比分析
相较依赖大型预训练骨干的世界动作模型，SwiftWAM关注紧凑特征和较低更新开销；相较一次性生成长动作序列，它持续滚动保存远近计划。模块分工是其主要贡献：高层模型预测行动相关状态，近期逆动力学模块负责执行。适合对控制频率敏感的操作任务，但模块之间需要处理计划过期、感知变化和目标切换。
#### 实验分析（精简版）
RoboTwin 2.0同轨迹三维重渲染协议中，SwiftWAM平均成功率为78.73%，匹配数据设置下π0.5为63.83%。完整历史模型在MIKASA隐藏线索任务达到66.4%，对照为21.0%。实体双臂共进行69次试验，多个操作任务的成功率并不相同。主要基准采用单训练种子，真实评估也只涵盖有限任务，结果支持可行性，尚不能保证跨场景稳定提升。
#### 实用指南
迁移时先测视觉编码、计划更新和低层执行各自的延迟，再检查缓存何时失效。应明确模型计算与FP8、TensorRT等部署优化的贡献，并在多个随机种子、真实传感器和接触条件下测成功率、延迟分布及安全边界。若任务依赖历史线索，可单独比较有无完整回合记忆。论文展示了实现方向，具体适配还需在目标机器人上验证。
#### 总结
核心思想：滚动预测与近期解码
1. 编码图像和语言条件。
2. 更新近密远疏的动作相关计划。
3. 解码近期动作并异步执行。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29342v1)
- [arXiv](https://arxiv.org/abs/2612.29342v1)

---

<a id='2612.28093v1'></a>
## [End-to-End Driving via Decoupled Camera-LiDAR World Modeling](https://arxiv.org/abs/2612.28093v1)

**Authors:** Mengxu Ma

**Published:** 2026-12-17

**Categories:** cs.CV

**Abstract:**

Even with 3D LiDAR, end-to-end driving models can fail when minor 2D visual cues such as brake lights are obscured. Across 118 unseen traffic queues, dimming only the lead brake lights (0.24% of front-camera pixels) drops camera-LiDAR planning scores (PDMS) by 13.6 to 36.8 points despite untouched LiDAR and intact current-frame detection. Single-frame LiDAR lacks velocity cues and pushes training onto brake lights, while tight fusion lets those 2D cues override 3D geometry in future scene representations. We propose ClearDrive, which decouples camera-LiDAR world modeling into a training-time dynamic occupancy head over a 4-frame shared-BEV planner (removed at inference) and an isolated camera-free 4-frame LiDAR branch that holds stationary obstacles fixed across visual degradation. On NAVSIM (ResNet-34), ClearDrive reaches 89.68 PDMS with 36.8% fewer collisions than WoTE and ranks first across unfiltered city driving logs (85.54 PDMS). Across dimmed brake lights, naturally unlit queues, camera blackout, and rain-snow noise, ClearDrive consistently outperforms strong fusion, diffusion, reinforcement learning, and world-model baselines.

### 论文解读

#### 摘要翻译
即使车辆装有三维LiDAR，端到端驾驶仍可能被很小的视觉线索牵着走。作者发现，把前车制动灯变暗会让多种相机-LiDAR规划器误判停车队列；提出ClearDrive，将未来动态场景学习与静态几何安全检查分开。在NAVSIM和多种视觉、传感器扰动下，方法降低了碰撞并保持规划分数。

#### 方法动机分析
相机能提供灯光、天气和驾驶意图，LiDAR能提供几何，但早期融合可能令网络把偶然相关的二维外观当成未来运动依据。制动灯变暗仅影响约0.24%的前视图像像素，现有模型仍显著退化；当前帧检测却依旧完整，问题出在未来障碍表征逐渐消失。作者据此假设：应让动态预测继续利用多模态信息，同时让静态障碍安全约束有一条相机无法改写的独立通路。

#### 方法设计详解
输入是多视角图像、过去至当前的4帧对齐LiDAR和车辆状态。共享编码器把图像与点云变成BEV特征；规划器评估256个轨迹锚点，沿每条轨迹采样局部BEV信息，经两层交叉注意力细化航点，并预测碰撞、可行驶区、进度、碰撞时间和舒适度分数。并行的静态分支只读取4帧LiDAR，输出当前静态障碍概率图；它既不接收图像，也不与多模态编码器共享权重。推理时在每条候选的车身九点足迹上采样障碍风险，沿未来航点汇总，再乘法降低碰撞和碰撞时间分数，使静态受阻轨迹更难胜出。

训练时再加入三种配合：随机相机丢弃和图像退化，降低外观依赖；辅助占用头预测未来0.5至4秒动态障碍与越界区域，把运动信息写入共享BEV特征后在推理时移除；hard-negative损失重点区分安全与危险轨迹。静态分支保持相机梯度隔离。作者在103,288个NAVSIM训练场景上训练30轮、batch size为96，图像骨干为ImageNet初始化的ResNet-34；推理时移除辅助占用头。

#### 方法对比分析
与把静态和动态未来都交给同一融合世界模型的方案不同，ClearDrive将静态几何风险放在独立LiDAR通路，以有界的单向乘法惩罚调整既有轨迹分数；动态占用只在训练时辅助共享表征，不需逐轨迹展开未来世界。与单纯将静态检测器外挂到既有模型相比，它还通过相机丢弃、未来占用监督和危险样本训练减弱基础分数的视觉偏差。因而它适合关注停车队列、弱光和视觉退化的多传感器规划；高速动态交互仍需单独建模。

#### 实验分析（精简版）
在NAVSIM官方navtest的12,146帧统一评估中，ClearDrive取得89.68 PDMS、120次碰撞；WoTE为87.80、190次碰撞，ClearDrive碰撞数减少36.8%。在118个未见队列、制动灯变暗测试中，ClearDrive为82.43 PDMS，WoTE为33.95；未过滤城市日志上ClearDrive达到85.54。结果还覆盖黑屏、LiDAR丢点、雨雪、自然低光和未见视觉扰动，并报告三随机种子及组件消融。证据均来自NAVSIM离线数据；文中动态横穿车辆案例仍会失败，不能据此推断实车闭环安全。

#### 实用指南
复现需保留四帧时序和自车坐标对齐，严格隔离相机无关静态分支，并按车辆足迹和完整轨迹时域计算风险；只检查当前帧会漏掉末段碰撞。作者报告的设置为30轮、batch size 96和AdamW，图像骨干使用ImageNet权重，其余模块从头训练。论文表示将在发表后提供代码、权重和队列基准；目前不应把这项承诺当作已经开放。迁移到机器人可借鉴“独立几何安全通路”，但动态障碍和闭环行为需另行验证。

#### 总结
核心思想：让视觉不能抹去静态几何

1. 四帧LiDAR与多视角图像共同编码，生成候选驾驶轨迹。
2. 训练期学习未来动态占用，推理期保留独立LiDAR静态图。
3. 用静态风险单向压低危险轨迹分数，再选取安全候选。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.28093v1)
- [arXiv](https://arxiv.org/abs/2612.28093v1)

---

<a id='2612.28101v1'></a>
## [The Bend Is in the Data: LiDAR Beam Elevation Errors in Six Public Datasets, Estimated from Gravity](https://arxiv.org/abs/2612.28101v1)

**Authors:** Jose Luis Blanco-Claraco

**Published:** 2026-12-17

**Categories:** cs.RO, cs.CV

**Abstract:**

Public datasets are fundamental for LiDAR and LiDAR-inertial odometry research, and their sensor calibration is taken as correct. Running five open-source methods under one protocol, we find that on most datasets the trajectory of every method bends against gravity: its tilt grows linearly with distance, a bowl or dome of a few tenths of a degree per 100 m whose sign follows the LiDAR unit, not the method. The published point clouds behave as if every beam elevation were off by a constant of the unit, 0.075 to 0.24 deg, which makes flat ground look like a shallow cone. We propose a method that measures the bend against the datasets' own accelerometers, without a ground-truth trajectory, and estimate each LiDAR unit's correction as the elevation offset that cancels it. The five methods, with a wide range of sensitivities to the offset, cancel the bend within 0.02 deg of their median (except one method on two units), and held-out sequences confirm the corrections within 0.02 deg on six of seven units. On KITTI's raw recordings, five methods null at 0.185 to 0.203 deg and held-out sequences at 0.200, while earlier work applies corrections of 0.205 to 0.22 deg. On held-out sequences with a level reference, the correction reduces the bend on 116 of 118 method-sequence pairs, lowers the absolute position error by more than 3% on 90 of 119 (raising it on 9), and halves the vertical error. We release the corrections and an open-source tool that writes corrected recordings.

### 论文解读

#### 摘要翻译
公开LiDAR数据集常被视作标定无误，然而五种开源里程计在多数数据集上都出现相对重力逐渐倾斜的轨迹，方向随具体雷达单元而变。作者提出利用记录自带加速度计，无需真实轨迹，估计能抵消弯曲的统一仰角剂量。七个单元中，六个的留出序列核验与估计相差不超过0.02度；KITTI原始数据估出约0.202度。修正后，多数留出结果的弯曲和垂直误差降低，并公开修正值及数据改写工具。

#### 方法动机分析
基准评测默认输入标定正确，点云系统误差便可能被误判为算法漂移。固定倾斜可被轨迹对齐吸收，随路程增长的倾斜却会形成垂直误差；闭环重访也未必暴露它。作者假设：若偏差来自输入，同一雷达的不同方法虽敏感度不同，仍应在相近仰角剂量处停止弯曲；加速度计提供了无需真值轨迹的重力参照。

#### 方法设计详解
输入到输出的流程为：先把轨迹划成20秒区块，将加速度计比力变换到估计的世界坐标系，并扣除估计运动加速度，以重力方向求各块倾角。再把倾角拟合为水平位置的线性场，同时吸收固定的初始倾斜和加速度计安装误差；随位置变化的梯度K就是每百米弯曲率。标准误过大的拟合不用于判定。随后给所有点的仰角加统一剂量d，保持距离与方位不变，并用原配置运行五种方法。按K(d)=γ(d−d₀)拟合每种方法的零弯曲剂量d₀，取五个剂量的中位数作为单元修正。最后在预留序列上重复原始与修正配对，检查修正是否跨序列成立。副本只改变点坐标，其他消息及方法设置不变。

#### 方法对比分析
传统雷达内参标定常需传感器、专门场景或可信轨迹，且会估计多束参数。本方法从既有记录和惯性数据估计单个单元的有效偏置，便于审查旧基准。贡献是数据诊断与校正流程，不是新的里程计算法或算法排名。若误差随距离、入射角或激光束改变，单一角度不足以修正。

#### 实验分析（精简版）
作者在十二个基准数据集及FoMo上比较五种LIO方法，为六个数据集的七个雷达单元求修正。KITTI原始数据估计为+0.202±0.014度，接近常用加载修正+0.205度。五个参考姿态水平的数据集中，118组可测结果有116组弯曲减小；119组配对中，90组位置误差下降超过3%，9组上升超过3%，总体几何平均误差比0.84，垂直误差比0.48。收益主要在竖直方向。VBR背包在留出序列上显示修正偏大；部分横向误差也会上升。FoMo参考精度未核验，配对共享序列与参考，因此汇总结果并非完全独立。

#### 实用指南
论文给出七个单元的修正值，并开放可改写ROS 1/ROS 2记录的工具：https://github.com/MOLAorg/lidar_bag_correction。复现需有同步加速度计和足够覆盖范围的轨迹，预先留出测试序列，并在原始与修正数据上固定方法设置；若不同序列空值不一致，就不应套用单一剂量。该流程无需训练或GPU，适合数据集质检，也可迁移到自动驾驶和移动机器人基准的高度漂移检查。

#### 总结
核心思想：用重力找出并抵消雷达仰角偏差

1. 用加速度计估计轨迹倾斜。
2. 拟合倾斜随位置增长的弯曲率。
3. 找出各方法的零弯曲剂量。
4. 汇总修正并用留出序列核验。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.28101v1)
- [arXiv](https://arxiv.org/abs/2612.28101v1)

---

<a id='2612.28726v1'></a>
## [RAC-Nav: Benchmarking and Improving Social Robot Navigation in Dynamic Human Environments](https://arxiv.org/abs/2612.28726v1)

**Authors:** Mengyang Li, Shengmin Song, Youquan Liu, Wenhui Wei, Alan Liang, Yu Yang, Runnan Chen, Yuexin Ma

**Published:** 2026-12-17

**Categories:** cs.RO, cs.AI, cs.CV

**Abstract:**

Navigating among people requires reaching goals, avoiding pedestrians, and obeying spatial rules, yet arrival rates capture only the first. We introduce RAC-Nav (Reach, Avoid, Comply), combining a closed-loop benchmark (RAC-NavBench) with a real-time safety harness (RAC-Harness). RAC-NavBench spans 32 indoor, outdoor, and transitional scenes (1,701,012 m$^2$), 269 routes (15.8 km), and 1,614 PointGoal and vision-and-language navigation (VLN) episodes across three nested crowd loads. Evaluating 25 specialized policies, two open-source vision-language models, four frontier large language models (LLMs), and human teleoperation yields three findings on the paired subset. (I) Crowds collapse safe arrivals despite high compliance: with a local planner, frontier LLMs average 78.1% PointGoal and 61.7% VLN arrival in moderate crowds, yet only 21.1% and 12.5% arrive without robot-initiated contact (SafeSR), trailing human VLN (28.1%). (II) Delegation cuts API costs by up to 62% compared with discrete control yet lowers PointGoal SafeSR across all four models, whereas a 10 Hz predictive guard raises SafeSR without LLM calls. (III) Under blocking execution, pooled GPT-6.2 Astra SafeSR falls from 17.2% with simulation paused during inference to 6.3% in real time. Accordingly, RAC-Harness pairs asynchronous buffering with this guard without retraining, raising pooled SafeSR $5.2\times$ to 32.8% in real time (28.1% VLN, matching observed human SafeSR), $2.7\times$ to 46.9% paused, and real-time RAC-SR@80 from 4.7% to 25.0%. On quadruped and humanoid robots, it deploys directly, avoids pedestrians, and keeps moving during cloud calls. Safe social navigation thus requires evaluating arrival, avoidance, and compliance in real time while supervising local motion between decisions.

### 论文解读

#### 摘要翻译
RAC-Nav把社交导航中的抵达、避开行人和遵守空间规则放进同一套闭环评测，并提出无需重训的运行时防护层。基准覆盖32个室内、室外及过渡场景、269条路线和1,614个PointGoal与视觉语言导航回合。实验显示，机器人即使常能抵达，也可能在途中主动碰人；高层模型思考期间，单靠等待或无监督地继续行驶都不够安全。

#### 方法动机分析
传统导航常用抵达率与路径效率衡量成功，无法区分安全通过、碰撞后抵达和抄近路穿越禁行区域。作者进一步指出，慢速语言模型负责选路、快速局部控制器负责执行时，二者之间的空档成为风险来源：停车等待会浪费实时通行机会，照旧执行旧航点又可能撞上新出现的行人。核心假设是由高频安全层检查局部轨迹，可以在不重训高层模型的前提下补上这个监督缺口。

#### 方法设计详解
RAC-NavBench先在Unreal Engine 5场景中为同一路线配对PointGoal坐标任务与自然语言路线任务，再回放静态、中等和高密度的嵌套人群。评价同时记录抵达率SR、无机器人主动接触的安全抵达率SafeSR、允许地面上的行驶比例DCR，以及要求DCR至少80%的联合分数RAC-SR@80。物理可走区域与合规区域分开标注，因此走上草坪虽能前进仍会损失合规分。

RAC-Harness由慢、快两环组成。慢环读取车载RGB-D、目标和通行规则，让语言模型给出1至3个世界坐标航点；系统根据剩余航点路程与模型延迟的滚动90分位数异步补充计划。模拟相机为640×360，模型调用中位延迟3.95秒。快环以10 Hz产生局部候选轨迹，YOLO26n结合深度和恒速Kalman跟踪预测行人位置，并检查候选路径及刹车尾迹。安全时保留原轨迹；否则换用更安全候选、DWA弧线，或停车并重规划。过期的前进命令也会被拒绝。

#### 方法对比分析
相比只测单一室内任务、静态人群或暂停仿真的基准，RAC-Nav在匹配路线中统一比较到达、接触、地面合规和实时执行。相比单纯提高语言模型的路径推理能力，RAC-Harness将控制重点放在两次高层决策之间。基准适合诊断系统失效位置，安全层则可接在冻结的局部规划器和高层策略之间。

#### 实验分析（精简版）
在32场景配对路线的中等人群、暂停推理条件下，委托FLUX执行的四个前沿模型平均PointGoal抵达率为78.1%，但无主动接触的SafeSR仅21.1%；VLN对应为61.7%和12.5%。在64个GPT-6.2 Astra配对回合的实时对照中，阻塞等待的SafeSR为6.3%，异步但无防护仅1.6%，加入防护后升至32.8%，RAC-SR@80达到25.0%。模拟人群不响应机器人，仿真使用干净深度和地面真值里程计；实体机器人试验每种条件只运行一次，仍需更广验证。

#### 实用指南
作者表示将在发布时提供任务定义、路线、评估代码和可再分发数据；论文没有证明当前已有完整复现包。复现需准备UnrealZoo场景、UE5闭环环境、匹配的人群轨迹及官方策略适配器，并严格区分暂停时钟和实时钟。部署安全层时应按目标平台重新校准深度、里程计、行人预测与制动距离；论文中的Go2和G1试验使用外接GPU并由人员监督，迁移到自动驾驶或开放人群需补充交互式行人和传感器误差测试。

#### 总结
核心思想：抵达、避碰与守规并行

1. 配对任务与路线，构造嵌套人群。
2. 同轨迹计算抵达、接触和合规指标。
3. 异步请求高层航点，由10 Hz安全层持续筛查并干预。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.28726v1)
- [arXiv](https://arxiv.org/abs/2612.28726v1)

---

<a id='2612.29337v1'></a>
## [Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics](https://arxiv.org/abs/2612.29337v1)

**Authors:** Erwin Coumans, Eric Heiden, Stan Birchfield

**Published:** 2026-12-17

**Categories:** cs.RO

**Abstract:**

Metamorphysics (MMP) is a GPU physics engine for real-to-sim modeling, policy training in simulation and sim-to-real transfer. It combines Bullet 4, the next generation of Bullet Physics, with articulated dynamics from the Tiny Differentiable Simulator and supports analytical and neural solvers. MMP runs a calibrated digital twin alongside a real robot. The twin tracks the robot and objects online, comparing observed and predicted motion to reveal gaps between simulation and reality. The robot can preview policies and select camera views to recover the pose of an occluded part. Under simulated occlusion, active viewing reduced median translation error from 21.9 to 1.08 mm. From one snapshot of an AgileX Piper cell with NIST Task Board 1, we ran 4,096 parallel rollouts of a gear-lifting policy. In a half-speed open-loop replay, the arm reproduced a regrasp predicted in an earlier preview. A prototype bridge connects the Piper simulation to RoboSimStudio. By replacing PyTorch PPO with custom CUDA PPO, we capture the CUDA physics engine, CUDA environment and PPO updates in a single CUDA graph. On one RTX 5090, training throughput increased by at least an order of magnitude on three tasks. The speedup over MuJoCo Warp + PyTorch PPO was 15.0x for Unitree Go2 locomotion. Against Isaac Lab + PyTorch PPO, speedups were 20.3x for NVIDIA Dex lifting with matched network widths and 10.2x for Wuji Hand 2 cube reorientation. In MMP, simulations can morph along a continuum of cost and fidelity during training and inference. A physics curriculum can vary the level of detail, tune solver iteration counts, switch solvers or combine analytical and neural models. In single-seed trials, our curricula cut training-loop time by 35.4% on MicroDuck and 11.1% on Wuji Hand 2 compared with using the final physics throughout. We also compare direct state prediction with iterative learned optimization using NeDO.

### 论文解读

#### 摘要翻译

Metamorphysics（MMP）是一套机器人 GPU 物理引擎与实虚迁移工作流，支持刚体、多关节动力学及解析、神经求解。校准数字孪生与实体并行，根据相机和关节观测追踪机器人与零件，预演策略、比较预测并主动选择能看清遮挡零件的视角。实验覆盖仿真操控、运动和手内操作；实体 Piper 仅重现预演中的一次重新抓取，尚未证明闭环装配率或提前预警。

#### 方法动机分析

纯视觉或学习世界模型难判断齿轮、插销是否对齐；接触、遮挡和托盘移动又会使仿真偏离现实。作者假设，保留几何与解析物理并持续跟踪现实，可为动作预演和误差诊断提供依据；对高成本精度按训练阶段或动作风险分配，状态不确定时重新观测或切回解析求解。

#### 方法设计详解

流程从实体校准开始：机械臂触碰任务板角点估计板面，再用多视角图像拟合关节零位和腕部相机位置。系统用标记、分割、6D 位姿估计和深度对齐跟踪零件；遮挡时利用稳定抓取下的夹爪相对姿态，检测滑移后搜索可见且无碰撞的腕部视角。

从静止观测形成快照后，MMP 并行运行带感知噪声的策略 rollout，估计成功率和耗时；真实动作中同步关节、电流与视觉追踪，记录预测分歧。紧配合零件用凸分解或有符号距离场表示。柔性 PGS 在多个子步内推开穿透点并消除人为速度；预判接触避免闭合间隙时穿越，DAT 几何修正处理旋转边缘。ABA 将接触响应传入关节动力学。

训练侧将固定结构动力学编译为 CUDA，并把物理、环境步进和 PPO 更新捕获进同一 CUDA graph；课程从较便宜的接触几何或求解器开始，策略稳定后再细化。执行时可用神经代理推进规则运动，遇抓取或潜在碰撞便切回解析求解，模型重新一致后再恢复代理。

#### 方法对比分析

本质区别与创新点是保留显式几何和接触查询，并把孪生用于在线跟踪、动作预演和视角选择；常见学习世界模型主要预测潜变量或图像，域随机化则多发生在训练期。GPU 加速由专门化动力学、并行环境和融合 PPO 共同实现，物理课程调节成本。适用场景偏向接触操控与并行训练，但也增加校准、建模和验证负担。

#### 实验分析（精简版）

一张 RTX 5090 上，4,096 个 Go2 环境运行 500 次 PPO 更新，MMP 烘焙动力学与 CUDA PPO 用时 5.93 秒；MuJoCo Warp 加 PyTorch PPO 用时 89 秒，报告 15.0 倍，但比较同时改变引擎和学习器。合成深度中 75% 遮挡的主动视角实验，将中位平移误差从 21.9 毫米降至 1.08 毫米，真实遮挡验证仍待完成。薄盘回放的最大穿透为 0.0204 毫米，略超 0.0200 毫米目标；物理课程每种条件只有一个训练种子。证据支持受控仿真中的吞吐和几何处理，不能证明现实闭环鲁棒性。

#### 实用指南

Go2 基准用 4,096 个环境、500 次更新、5 毫秒物理步和 20 毫秒控制周期。复现时固定初态与策略，分别计时物理、任务、推理和学习，并回到原任务检查失败率。作者计划发布引擎和实验代码，论文未证明代码已公开。迁移至机械臂或自动驾驶规划，可尝试先快速生成候选、再精查高风险动作；碰撞模型、传感器时延和分布外回退须重新验证。

#### 总结

核心思想：仿真按风险分配精度

1. 校准现实并追踪数字孪生。
2. 并行预演动作，遮挡时主动找视角。
3. 用几何接触与 GPU 求解执行并监测偏差。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29337v1)
- [arXiv](https://arxiv.org/abs/2612.29337v1)

---

<a id='2612.29375v1'></a>
## [WAMology: What Matters in World Action Modeling](https://arxiv.org/abs/2612.29375v1)

**Authors:** Elie Aljalbout, Moritz Reuss, Alperen Degirmenci, Jenai Xuning Yang, Yashraj Narang, Fabio Ramos

**Published:** 2026-12-17

**Categories:** cs.RO, cs.AI, cs.CV, cs.LG

**Abstract:**

World action models (WAMs) jointly predict future video and actions, typically building on pretrained language-conditioned video models to yield generalist robot policies. Because WAMs are expensive to train, their numerous design choices remain largely under-studied, and new models often inherit them from prior work. We perform a large-scale study of WAMs, training over 200 policies and running over 3 million closed-loop trials on four benchmarks: LIBERO-based suites, RoboDojo, RoboLab, and MolmoSpaces. We first disentangle the three components that define WAMs: video pretraining, the joint video loss, and the conditioning of actions on the predicted future. Our findings show that, first, removing the video loss barely affects LIBERO but reduces RoboLab success from 38% to 3% when training on DROID. Second, video pretraining matters most under strong visual perturbations in low-data regimes, but its importance relative to the other components diminishes as data scales. Third, conditioning on future observations matters most for generalization. We also find that the choice of architecture for coupling video and action barely affects success but affects computational cost, whereas observation history and frozen vision-language model features strongly improve success. Visual representations also matter: heavy spatial compression in the video encoder hides the benefit of larger backbones, and semantic targets yield strong WAMs even without video pretraining. Combining these findings, our 1.3B WAM trained only on DROID reaches 49.9% on RoboLab and 53.6% on MolmoSpaces, ranking first on both and outperforming larger policies that rely on robot mid-training, with 15x less training compute than the next-best model. On RoboDojo, the same recipe ranks first among policies without robot pretraining. We hope that our findings and recipe help the community build strong and efficient WAMs.

### 论文解读：WAMology研究世界动作模型的关键设计
#### 摘要翻译
世界动作模型联合预测未来画面和机器人动作，常借助预训练视频模型获得物理动态先验。但已有系统同时改变骨干、训练数据和动作耦合方式，难以判断性能提升来自何处。本文在共享训练与评估设置下训练两百余个模型，并进行三百多万次闭环试验，考察视频预训练、视频预测损失、动作对未来的依赖、视觉表征、历史信息和模型结构。作者发现，视频建模因素对困难的零样本迁移尤其关键，而具体动作耦合结构主要影响算力与延迟。
#### 方法动机分析
若每篇工作采用不同数据和测试协议，比较最终成功率就无法分辨设计本身的作用。作者因此从共同的Wan视频骨干出发，每次改变一个设计轴，在LIBERO、RoboDojo、由真实DROID数据迁移到仿真的RoboLab与MolmoSpaces上评估。研究的关键假设是：统一训练预算和数据后，单因素消融能揭示可复用的设计规律；但作者也承认，逐轴研究不能完整呈现不同设计之间的交互。
#### 方法设计详解
输入是语言指令、一个或多个摄像头画面、可选机器人状态与历史；视频VAE把观测和未来帧压缩成潜变量，视频DiT通过流匹配预测未来潜变量，动作流则与视频共同训练。动作可被铺成额外视频帧、融合进视觉token、作为独立token，或交由单独动作网络读取视频特征。其损失由视频项和动作项组成；测试时不必解码预测视频像素，只需从噪声积分生成潜变量与动作。LIBERO使用两步去噪，其他主要基准使用四步。作者在每种数据上统一优化器和训练预算，并在DROID、LIBERO使用三种子、RoboDojo使用两种子。完整配方另加入冻结VLM语义特征和稀疏观察历史。
#### 方法对比分析
最重要的差异来自是否保留视频损失、预训练和未来条件，而不是动作token如何接入骨干。五种保留未来预测的架构在多基准上接近，SimpleWAM去掉未来视频预测后表现显著下降。冻结视觉语言模型在未见物体和指令上帮助迁移；更少压缩、保留更多空间token的视觉表征也更适合杂乱桌面操作。从头训练时，DINOv2语义目标在分布偏移下优于像素重建潜变量。稀疏历史则帮助模型从失败抓取中恢复，但会增加训练和推理成本。
#### 实验分析（精简版）
去掉视频损失后，RoboLab-120成功率由完整WAM的38.4%降至2.6%，而标准LIBERO仍保留大部分表现，说明饱和基准会掩盖差异。组合后的1.3B配方在RoboLab-120为49.9%，对照Praxis-1的46.2%，论文估算机器人阶段训练算力约少15倍。真实Franka上，该方案八项任务共160次试验平均成功率80%，DreamZero为71%。实机每项任务仅20次，预测时域扫描为单种子；跨论文基线并未全部统一重跑。
#### 实用指南
复现时需锁定数据版本、相机布局、动作表示、随机种子、训练步数和评测协议。建议先验证视频损失与未来条件，再按目标场景测试历史、VLM和空间token配置；记录去噪步数、已执行动作长度、GPU显存及端到端延迟。作者提供了模型与项目页面信息，但复现仍需确认相应权重和实现的可获得状态。跨论文比较应把官方数字与统一重跑结果分开报告，并用真实机器人验证仿真迁移。
#### 总结
核心思想：先保留有效世界建模
1. 编码图像、语言和历史。
2. 联合预测未来视频与动作。
3. 按任务选择表征和耦合结构。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29375v1)
- [arXiv](https://arxiv.org/abs/2612.29375v1)

---

<a id='2612.29206v1'></a>
## [Tail2Drive: A Collaborative Benchmark for Long-Tail Driving](https://arxiv.org/abs/2612.29206v1)

**Authors:** Éloi Zablocki, Elias Ramzi, Ellington Kirby, Amaia Cardiel, Monika Wysoczanska, Alexandre Boulch, Andrei Bursuc, Matthieu Cord

**Published:** 2026-12-17

**Categories:** cs.CV, cs.RO

**Abstract:**

Driving policies now score close to a privileged expert on closed-loop benchmarks, yet these scores say little about how they handle rare situations. Such situations are countless, often safety-critical, and together form the long tail of driving, which no fixed set of scenarios built by one team can cover. We introduce Tail2Drive, a collaborative closed-loop benchmark of the long tail, designed to grow generation after generation. Its first generation spans 75 distinct rare situations in CARLA with no counterpart in Bench2Drive. Many of them need new assets and motions, such as a hot-air balloon whose basket is dragged across the road, a wheel that comes off a truck and rolls into the lane, or a crane that lifts a slab across the street. To grow Tail2Drive together, we release tools to write new scenarios with coding agents and check them automatically. Despite their high scores on existing benchmarks, six state-of-the-art policies succeed in at most 9.3% of the scenarios of Tail2Drive, far from handling rare situations safely. The code is available at https://valeoai.github.io/tail2drive

### 论文解读

#### 摘要翻译
常见闭环基准上的高分不代表策略能应对罕见且安全关键的事件。Tail2Drive 是可由社区逐代扩充的闭环基准；首代在 CARLA 收录 75 种 Bench2Drive 未覆盖的情境，提供代码代理编写场景与自动检查工具。六种策略在该基准最高成功率仅 9.3%。

#### 方法动机分析
固定基准偏向熟悉、常见的路况；单纯改变已有场景的外观或布局，也测不到行为规则被改变、物体运动异常或危险临近才出现等能力。模仿学习受演示覆盖限制，视觉语言动作模型是否把语言推理落实为制动、让行等动作也需要闭环验证。论文的核心假设是：让不同贡献者持续提出案例，并为每例写明正确行为，再用自动检查和人工审核筛选，能扩展单一团队难以预见的情境，同时保持测试可解、可重复。

#### 方法设计详解
流程从情境描述和正确驾驶行为开始，来源可为人工构思、语言模型提议、道路事件目录、交通规则或事故分类。贡献者与代码代理在 CARLA 中实现一组场景：布置演员和动作，指定特权专家的正确响应，编写判断策略行为的 oracle，并设置可由随机种子控制的地点、天气、位置和触发时机。事件按自车位置与速度触发，以减少车辆速度差异造成的时序变化；每个危险场景另配无危险的 twin route，用于检查道路本身。

验收先检查确定性和可重复性。获知正确响应的 PDM-Lite 专家需无违规完成路线、避开危险并遵守 oracle；移除提示后，PDM-Lite 必须碰撞或违背 oracle，证明场景有难度；专家还需通过 twin route。随后人工确认场景真实、新颖、动作清楚且 oracle 合理。基准复用 Bench2Drive 的传感器、路线和违规规则，但 oracle 将结果分为撞上危险、违背指令、其他碰撞、未完成或成功。成功率 SR 统计成功比例；驾驶分 DS 对路线完成度施加常规违规惩罚和情境惩罚，成功时完成项计满；论文以 SR 与 DS 的调和平均数 HM 汇总结果。社区可通过提议或提交实现参与后续版本。

#### 方法对比分析
Fail2Drive 主要改变熟悉场景的外观、布局或行为，HiDrive 覆盖多种驾驶能力但包含许多常规路况；Tail2Drive 首代的 75 条路线各代表一种新情境，并加入异常运动预测、道路表面判断、交通人员指挥和地方规则等考验。方法贡献在于可扩充的场景生产与筛选流程，以及逐场景定义的行为判据，而非新的驾驶网络。它适合检查罕见事件中的实际动作与规则遵循，须与常规基准搭配，判断长尾提升是否损害日常驾驶。

#### 实验分析（精简版）
作者让六种端到端或视觉语言动作策略保持原样，在 CARLA 1.0 的 75 个场景中各运行一次，所有策略共用种子；策略原训练于 CARLA 0.9.15。Tail2Drive 成功率为 1.3%–9.3%，最高的 MCL-VLA 通过 7/75；相同六种策略在论文引用的 Bench2Drive 结果为 67.3%–89.3%。此外，55 个场景没有任何受测策略成功，多数失败是撞向危险或违背 oracle。此结果说明测试集确实能区分常见场景成绩与长尾表现，但单次运行不提供种子方差，且 CARLA 场景与 PDM-Lite 难度筛选限制了覆盖范围。

#### 实用指南
论文报告发布场景运行时、生成器和新资产，并给出代码入口。复现应固定 CARLA 版本、传感器、路线、种子与 oracle；六种策略的训练集来自 CARLA 0.9.15，原样在 CARLA 1.0 每场景运行一次，策略共用种子，危险未触发则重跑，并报告 SR、DS、HM 和逐例结果。迁移到机器人时，可把 oracle 改写为停等、让行或安全恢复条件，再构造无危险对照路线；还应加入多种子评测、人工审查和常规任务分数，避免策略靠一律停车取得表面高分。

#### 总结
核心思想：让长尾驾驶难例持续共建并闭环测评
1. 提出稀有情境及正确驾驶行为。
2. 生成可重复场景，并验证可解、够难且可信。
3. 用 oracle 逐例评分，社区持续扩充基准。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29206v1)
- [arXiv](https://arxiv.org/abs/2612.29206v1)

---

<a id='2612.29444v1'></a>
## [Accelerating Video World Models at the Edge via Defect-Adaptive Reanchoring](https://arxiv.org/abs/2612.29444v1)

**Authors:** Umair Nawaz, Ufaq Khan, Abdelrahman M. Shaker, Muhammad Haris Khan, Salman Khan, Fahad Shahbaz Khan

**Published:** 2026-12-17

**Categories:** cs.CV, cs.AI

**Abstract:**

Video world models require many expensive neural evaluations along their sampling trajectories. Caching skips some of them, but each approximate output alters the subsequent trajectory, and its error is unobservable precisely when the evaluation is skipped. We introduce the Defect-Adaptive Reanchoring Controller (DARC), a training-free method that uses every fresh evaluation twice: as an anchor for predicting complete model outputs, and as feedback on the forecast it replaces. DARC predicts outputs from recent anchors using latent-state and timestep geometry, calibrates this predictor from pre-call forecast errors, and reanchors once accumulated exposure indicates that further prediction is unreliable. It adds no neural evaluation on skipped steps and leaves the native schedule and solver unchanged. Its routing signal tracks the reuse error more closely than those of prior caches (Spearman $ρ{=}0.95$ against each method's own error, versus at most $0.50$, and $0.61$ against a common error, versus at most $0.36$). Across four world-model families and seven benchmarks, DARC is faster and more energy-efficient than prior caches on every family, reaching 2.4-3.0$\times$ end-to-end speedup with 59-70\% lower energy on the edge-class Jetson AGX Thor and up to 3.8$\times$ across five GPU platforms, with near-reference quality. When all caches are tuned to the same speed, DARC stays closest to the unaccelerated model on all seven benchmarks.

### 论文解读

#### 摘要翻译
视频世界模型在生成过程中要反复调用昂贵的神经网络。缓存虽能跳过计算，但预测误差会改变后续轨迹，而跳过时恰恰看不到误差。作者提出训练无关的缺陷自适应重锚控制器DARC：它用近期真实输出预测完整模型输出，再用下一次真实调用检验先前预测，并据此调整预测强度和刷新时机。实验覆盖四类世界模型、七个基准及多种GPU；在保持原采样器的同时提升推理效率，并接近未加速模型的质量。

#### 方法动机分析
已有缓存常根据输出变化、预测分歧或预估风险决定跳过，但这些信号未必等于当前轨迹上真正发生的预测误差。缓存输出还会改变后续潜状态，因此后来一次精确调用不能把轨迹复原。DARC的核心假设是：相邻真实调用间的输出变化可由近期锚点和当前状态几何近似；真实调用产生的延迟误差虽不对应此刻，却足以校准下一个区间。作者明确把它作为经验控制准则，而非误差保证。

#### 方法设计详解
输入是模型当前潜状态、时间步、条件信息及两次最近的真实模型输出。首先从锚点潜状态的确定性抽样签名估计当前状态沿锚点连线的进度，并与时间步进度融合；再构造两种候选：保持最新输出H，或按两锚点差分外推的割线S。预测为H+β(S−H)，β控制外推幅度。发生真实调用后，控制器比较调用前保存的预测和同一已到达状态上的真实输出，计算相对误差，并在线拟合新的β。随后把该误差、当前状态与时间进度不一致、偏离锚点连线的程度及时间步间距累加成曝光值；超过预算ε或跨度上限m便刷新。前两次调用用于建立锚点，首个校准步和终步也固定真实计算。跳过时没有额外神经网络调用，但求解器的每个原生更新照常执行。推理配置固定签名长度p=8192和几何权重，仅按基准选择预算ε与最大跨度m。

#### 方法对比分析
EasyCache、WorldCache等方法更多依赖启发式阈值、变化量或风险预测。其创新在于，相较依赖这些间接信号的缓存，DARC直接用真实调用测得的旧预测误差校准下一段。它预测的是完整模型输出，保留原时间步和求解器更新；一些潜状态近似方法则直接替换状态转移。该设计适合采样步数足够、近期输出来得及校准且能接受小幅轨迹偏移的生成模型，极短采样链的受益空间较小。

#### 实验分析（精简版）
作者在四个模型族的七个基准上与多种缓存比较，并在H200上逐基准匹配推理速度。等速时，DARC相对每项最佳先前缓存的配对PSNR高0.7–1.4 dB；例如MiniWorld的DROID-100上同为2.26倍加速，DARC为39.99 dB，优于WorldCache的38.69 dB。Jetson AGX Thor上四类模型达到2.4–3.0倍加速、能耗降低59–70%。消融支持状态割线、在线校准和缺陷路由的作用。边界是误差预算没有形式化保证，长视频与精确轨迹仍会逐渐分离；置信区间主要只在SANA-Bench提供，其他结果多为点估计，且没有真实机器人闭环验证。

#### 实用指南
DARC无需再训练模型，接口放在模型输出和求解器之间；实现时须确认输出适配器满足论文要求的逐样本仿射关系，并在轨迹或窗口切换时清空旧锚点。先以独立校准样本选择ε和m，再按目标延迟与任务质量评估。论文首页列有项目站点和GitHub地址，但仅凭论文内容无法确认仓库当前状态或复现完整性。迁移到机器人动作条件生成是合理方向，实际控制收益仍需在目标模型、硬件和任务闭环中单独验证。

#### 总结
核心思想：误差反馈决定何时重算
1. 保存两次真实调用，结合状态和时间几何预测完整输出。
2. 每次刷新后测量旧预测误差，并在线校准外推幅度。
3. 累积误差暴露，达到预算或跨度上限就重新调用。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29444v1)
- [arXiv](https://arxiv.org/abs/2612.29444v1)

---

<a id='2612.29272v1'></a>
## [DexLoop: A Scalable, Generalizable, Asynchronous Learning System for Real-World Robot Post-Training](https://arxiv.org/abs/2612.29272v1)

**Authors:** Long Yang, Xiaohang Shi, Xianchi Deng, Chao Wang, Siyu Zhang, Biao Wang, Zhiyu Duan, Ze Yu, Botao Liu, Kangjun Guo, Jie Zhao, Kai Liu, Bin Xie, Tiancai Wang

**Published:** 2026-12-17

**Categories:** cs.RO

**Abstract:**

Obtaining high-performance, deployable robot policies from real-world interaction remains costly in time, computation, and human effort. We present DexLoop, an asynchronous edge-cloud infrastructure for efficient real-robot policy post-training. DexLoop decouples robot execution from cloud-side learning, enabling asynchronous real-world interaction and policy improvement. In single-task evaluations on Dexmal Mirror robots, policies post-trained with DexLoop achieve 95.0% average autonomous success on 10 tasks from RoboChallenge Table30 V2 and 93.1% across 16 challenging manipulation tasks spanning long-horizon, deformable-object, contact-rich, and open-set scenarios. Moreover, the online HIL workflow reduces end-to-end post-training turnaround by 3.9-8.3x and operator collection time by 2x compared with iterative offline SFT + HG-DAgger. System evaluations further demonstrate concurrent operation across 1-16 physical robots and continued cloud training during injected client failures.

### 论文解读

#### 摘要翻译
真实机器人策略训练受交互成本和收集、训练、部署间的等待限制。DexLoop将本地执行与云端学习解耦，使机器人持续收集经验、云端并行优化。Dexmal Mirror实测十项公开任务平均成功率95.0%，十六项任务93.1%；三项工作流对比周转为每项4小时，较迭代式离线SFT加HG-DAgger快3.9至8.3倍。

#### 方法动机分析
动机是把部署转成持续学习来源。传统采集、训练、部署流程让机器人和算力轮流等待，人工纠正延迟进入策略；增加机器人数量也难解决通信延迟、干预边界与多任务覆盖。DexLoop假设本地保留动作控制权和接管记录，云端异步汇总带来源的经验，就能在物理交互持续时更新策略。

#### 方法设计详解
输入是同步相机画面、关节状态、任务指令及自主执行或人工接管产生的轨迹；输出是经过本地安全检查的关节动作块，以及不断更新的策略。

1. 本地Agent Gateway先记录动作提案和控制版本。它把绝对关节位置裁剪到机械范围，再限制相对当前状态的单步变化量；人类接管会改变版本，旧的云端动作因此失效。
2. 边端RTC根据近期云端推理延迟估计可安全执行的动作前缀。新动作块返回时只在动作块边界切换；前缀先耗尽就保持在当前姿态并重新请求，减少网络抖动造成的停顿。
3. 推理请求和人工轨迹上传走独立通道。后者按顺序持久化帧与回合边界，避免图像编码较慢时完成标记越过尾部数据。
4. 云端把桥接服务、策略推理、混合回放和多卡学习拆成异步阶段。回放混合离线示范、自主片段与人工纠正，并按任务配额、数据来源和新近程度采样。
5. 收集者可给轨迹片段标注质量。训练时将质量作为文本条件并随机丢弃该条件，推理时用无分类器引导偏向高质量行为；更新后的权重只在动作块边界生效。

#### 方法对比分析
与离线SFT加反复HG-DAgger相比，DexLoop把操控采集和云端训练并行起来，并把安全控制、人工接管、数据持久化及策略更新明确分层。它的创新重点是可复用的边云系统协调方式，而非新的机器人网络结构或基础损失。适合已有预训练策略、希望在多台同类机器人上持续吸收人类纠正的团队；跨机器人形态的通用性仍是架构目标，尚非实验证明。

#### 实验分析（精简版）
在十项RoboChallenge任务上，DexLoop策略平均成功率95.0%，在十六项任务上为93.1%；每项测试包含20次自主实机回合。三项工作流对比中，DexLoop每项用时4小时，迭代SFT加HG-DAgger需15.5至33小时，且人工采集时间由8小时减为4小时；每种流程每项任务仅报告一次训练运行。四机器人训练的策略在同形态留出机器人上达80%成功率。实验支持同类双臂平台上的效率、任务表现与故障隔离；未知物体只做定性试验，跨形态与长期连续加任务仍缺证据。

#### 实用指南
论文给出的设置是14自由度双臂机器人、三路同步448×448 RGB相机、30 Hz控制和预训练DM0.5；默认AdamW学习率为1e-5，动作预测跨度为30至50步。复现需关注相机时间同步、接管边界、回放任务配额、机器人安全限位及人工操作质量。文中提供项目主页，但未明确交代代码是否公开。向移动机器人迁移可先复用本地安全闸门、版本化接管和异步回放；向自动驾驶迁移属于系统思路推断，论文未测试车辆数据或道路闭环。

#### 总结
核心思想：边端自治，云端异步共学
1. 机器人安全执行并记录带来源的经验。
2. 云端混合回放、并行更新策略。
3. 在动作边界部署新策略，持续循环改进。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29272v1)
- [arXiv](https://arxiv.org/abs/2612.29272v1)

---

