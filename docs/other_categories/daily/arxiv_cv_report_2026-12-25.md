time: 20261225

# Arxiv Computer Vision Papers - 2026-12-25

## Executive Summary

## 执行摘要

这批论文的共同焦点，是让视觉与机器学习系统从识别和预测走向持续感知、规划与行动。具身智能尤其突出：多篇工作尝试把场景记忆、地形几何、交通规则或物理模型纳入控制过程，让机器人和驾驶策略能根据新观测调整行动，并在执行前检查风险。

**值得关注的工作**包括：

- **Memor**以共享场景记忆支持三维重建、跟踪、语言定位、导航和新视角合成，展示了几何预训练向多类任务迁移的潜力。其预训练规模很大，在线与离线能力也使用同一骨干；但长期机器人闭环部署仍待验证。
- **LLaVA-OneVision-2.5**利用视频编码流中的运动和残差信息，在固定视觉 token 预算下处理高帧率视频，并让持续观察与回答生成并行。它代表了面向实时视频理解的压缩感知与流式推理路线。
- **ReCycle**从无动作视频中学习动作相关监督，减少对带标签机器人示范的依赖。模拟和少量实机结果显示提升，但效果取决于视频与目标任务的运动和接触动力学是否匹配。
- **WorldRUA**让机器人智能体先在持续更新的场景模型中排练动作；模型不确定时主动取景，再决定是否执行。这种“建模、检查、观察、更新”的循环对多步操作有启发性，实机评估规模仍有限。
- **Terrain-Aware Whole-Body MPC**把地形几何、全身动力学、摩擦约束和落脚点放入滚动优化，展示了地图与控制联合设计的价值；实机测试也指出落地和较大落差仍是薄弱环节。

其他工作从不同层面补充了这一趋势：CoCo用可检查、可迭代的代码技能表达城市导航中的安全边界；The Harness将程序调度、学习策略与快速安全检查组合成通用行动框架；AutoSandbox把驾驶日志编译为可复位的闭环强化学习任务；Litchi探索由智能体扩展并校准多尺度物理仿真；“Not Your Average Joe”则依据岗位先验分配机器人到场后的探索预算。

**新兴方向**可概括为三点：一是把世界模型或几何记忆用于行动前验证，而不只用于预测；二是用代码、技能和安全约束把高层智能体接入低延迟控制；三是从无标签视频和日志中提取动作监督或闭环训练环境。共同难题是模型与真实环境之间的差距：仿真或重建场景中的成功，并不能直接证明长期实机可靠性；地图误差、接触建模、动态交通和分布变化仍需要专门验证。

若时间有限，建议优先精读 **Memor、LLaVA-OneVision-2.5、ReCycle 和 WorldRUA**：它们分别代表共享空间表征、实时视频理解、无标签动作学习和模型辅助机器人执行。关注控制与部署的读者可再读 **Terrain-Aware Whole-Body MPC**；研究驾驶强化学习的读者可选择 **AutoSandbox**，并重点查看其日志沙箱假设及与真实部署的差异。

---

## Table of Contents

1. [Memor: Scaling Flexible Memory Decoding for Spatial Intelligence](#2612.38632v1)
2. [Terrain-Aware Whole-Body MPC for Agile Quadrupedal Locomotion](#2612.38079v1)
3. [Code of Conduct: Code-Only Policies for Embodied Urban Navigation](#2612.38342v1)
4. [Not Your Average Joe: Role-Guided Robot Acclimation at Deployment](#2612.38641v1)
5. [ReCycle: Training Visuomotor Diffusion Policies on Unlabeled Data with Cycle-Consistency](#2612.38769v1)
6. [WorldRUA: Zero-Shot Robot-Use Agents with a Built-in World Model](#2612.38306v1)
7. [The Harness: One Agent Harness for Anything that Acts](#2612.39739v1)
8. [LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence](#2612.38897v1)
9. [Litchi: A Multiscale Agentic Simulator for Physical AI](#2612.38163v1)
10. [AutoSandbox: Driving Logs as Sandboxes for Efficient Reinforcement Learning of End-to-End Driving](#2612.38555v1)

---

## Papers

<a id='2612.38632v1'></a>
## [Memor: Scaling Flexible Memory Decoding for Spatial Intelligence](https://arxiv.org/abs/2612.38632v1)

**Authors:** Nikhil Keetha, Yuchen Zhang, Johannes Schönberger, Duncan Zauss, Manuel Lopez-Antequera, Mehar Khurana, Darshil Jariwala, Minsik Jeon, Saksham Sharma, Jay Karhade, Omar Alama, Lorenzo Bertoni, Linfei Pan, Kevin Sheridan, Khiem Vuong, Jensen Zhou, Christian Richardt, Peter Hedman, Samuel Rota Bulò, Shubham Tulsiani, Sebastian Scherer, Wenshan Wang, Deva Ramanan, Peter Kontschieder

**Published:** 2026-12-23

**Categories:** cs.CV, cs.AI, cs.LG, cs.RO

**Abstract:**

Models for spatial intelligence are largely built per task, yet they share one computation: they encode images into a latent scene memory and read it out. Since many of these tasks depend on camera motion and metric 3D structure, we ask: can pose and geometry pretraining alone produce one memory that serves them all? We answer with Memor, in which any task can read the same memory with its own queries, ranging from 3D points and camera rays to language and noisy tokens for generation. The same weights build the memory offline over all views or online as views arrive. Memor keeps improving with model and data scale: at 6B parameters it is the most accurate feed-forward reconstruction model offline and online and, without bundle adjustment, matches or outperforms SfM on up to 2,048 views. We freeze the backbone and train only the task decoders, using a small fraction of the pretraining GPU-hours. They rival or outperform specialized methods in 4D tracking, 3D language grounding, robot navigation, and static plus dynamic novel view synthesis. All four tasks improve as the backbone sees more images during pretraining. We will release the model, benchmarks, and training recipe.

### 论文解读

#### 摘要翻译
空间任务常各自建模，但都要从多视图图像建立场景记忆并按需读出。Memor仅以位姿和几何预训练共享记忆，用不同查询覆盖3D点、射线、语言及生成token，并以同一权重支持离线和在线处理。作者报告，6B骨干在重建上表现领先；冻结后训练任务解码器，可迁移到4D跟踪、3D语言定位、导航和静态、动态新视角合成，且四类任务随预训练图像量增加而改善。

#### 方法动机分析
现有系统按重建、跟踪、语言定位、导航或渲染分别训练，流式与离线模式也常分离。作者认为相机运动和度量三维结构是共同基础，提出先学可扩展场景记忆，再由查询与任务解码器定义输出。核心假设是几何预训练能提供跨任务共享表示，但迁移到更多任务仍待验证。

#### 方法设计详解
输入是N张图像。编码器逐张产生图像token，memory transformer聚合成共享记忆；任务查询Q通过cross-attention读取记忆，再由任务头输出。查询可表示patch、3D点、相机射线、文字或带噪轨迹token；独立查询适合密集预测，相互交互的一组查询适合姿态和轨迹。

几何读出按结构设计：patch查询预测局部点图，网格查询成组预测各视图位姿，单个可学习查询预测场景尺度；位姿和尺度组成度量重建。每个查询预测16×16像素块，预训练只监督12.5%的图像patch，之后在冻结骨干上拟合DPT头以减轻块边界伪影。离线时所有视图双向交互；在线时按chunk到达，新chunk读取旧记忆的最终层表示并追加自己的表示。readout forcing冻结编码器和解码器、训练记忆变换器，使同一骨干适应两种模式。最终6B模型扩展到1,024视图上下文，训练涉及3.6B次图像呈现、2.4T tokens和54.5K GB300 GPU-hours；下游只训练任务解码器。

#### 方法对比分析
相较逐帧几何网络，Memor保存跨视图记忆，查询决定输出类型；相较逐层保留历史的因果模型，滚动编码只从前一chunk最终记忆续接。贡献是同一骨干兼容离线双向和在线因果输入，并支持冻结后多任务迁移。每个任务仍需设计查询与解码器，记忆也会增长。

#### 实验分析（精简版）
TDX重建评测中，Memor的ATE为0.030、pose AUC为79.7；VGGT-Ω的ATE为0.055，GLOMAP的AUC为74.9。WorldTrack动态点跟踪中，离线APD为84.3，高于OpenD4RT的77.3；在线为83.2。PointBench导航成功率为室内90.4%、室外77.3%，但RL方法ABot-N1更强。静态新视角合成中，无输入相机的PSNR/LPIPS为22.86/0.306，对照LagerNVS为20.78/0.360。结果覆盖多任务基准，内部预训练数据和基准表现仍不能证明真实机器人长期闭环部署。

#### 实用指南
复现重点是多视图采样、位姿与点图监督、patch查询、readout forcing，并分开评测离线、在线和长上下文。6B骨干预训练约54.5K GPU-hours；跟踪、定位、导航解码各少于预训练算力的5%，合成约5%。论文计划发布模型、基准和训练配方。机器人迁移还需验证尺度标定、环境变化、内存成本、延迟和安全闭环。

#### 总结
核心思想：共享几何记忆，按需读出
1. 多视图图像编码成可扩展场景记忆。
2. 用点、位姿、语言或噪声轨迹查询记忆。
3. 通过轻量任务解码器输出，并支持在线更新。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.38632v1)
- [arXiv](https://arxiv.org/abs/2612.38632v1)

---

<a id='2612.38079v1'></a>
## [Terrain-Aware Whole-Body MPC for Agile Quadrupedal Locomotion](https://arxiv.org/abs/2612.38079v1)

**Authors:** Nick Karydakis, Konstantinos Chatzilygeroudis

**Published:** 2026-12-23

**Categories:** cs.RO, eess.SY

**Abstract:**

We present a terrain-aware whole-body model predictive controller (MPC) for agile quadrupedal locomotion that jointly optimizes whole-body motion, contact forces, and continuous foothold placement under explicit physical bounds. To run full rigid-body dynamics in real time, we introduce a reduced inverse-dynamics formulation that eliminates unactuated base accelerations while preserving exact base-joint inertial coupling and imposing explicit nonlinear bounds on recovered actuator torques. From an online local elevation map, we extract soft foothold references, fitted contact planes, oriented friction cones, and edge-aware touchdown regions, coupling the optimizer to hardware via contact-aided estimation, delay prediction, measured contact feedback, and asynchronous inverse-dynamics tracking. On 448 frozen test problems under a 12 ms solve budget, our sequential quadratic programming (SQP) solver reaches deployment-grade physical tolerances on 100% of stance, trot, and takeoff problems and 81-89% of flight and landing problems, matching acados in acceptance while reaching acceptable iterates 1.4-2.2x faster and outperforming ProxDDP. In simulation, we show that our sensed-map controller matches an exact map across stairs, rough ground, and ramps where blind planning fails as difficulty increases, completing 108/120 obstacle-course runs, 30/30 in-place jumps, 27/30 flat forward jumps, and 63/90 platform jumps up to 20 cm. On a physical Unitree Go2, we achieve 100/100 successive in-place jumps across ten runs with every solve under 12 ms, and 22/30 operator-driven crossings of a 15 cm pallet on the online sensed map with fewer than 1% of solves over budget. We further verify fully onboard execution at 48 Hz in a sample trotting run and demonstrate push recovery, jumping, and uneven-terrain traversal on hardware with the same unified controller. Video: https://youtu.be/U8LSuHdxcJ8

### 论文解读

#### 摘要翻译
本文提出面向敏捷四足运动的地形感知全身模型预测控制器，在物理边界内联合优化身体运动、接触力和连续落脚点。在线高程图提供落脚参考、接触平面、摩擦方向与避边区域；降维逆动力学和结构化 SQP 支持实时求解，接触反馈、延迟补偿与异步跟踪连接规划和执行。仿真及 Go2 实机结果显示该方法可用于多类地形与跳跃，但落地和较大高度下降仍会失败。

#### 方法动机分析
崎岖地面的落脚位置会改变机身姿态、支撑力和关节负载；台阶边缘的错误接触可能让机器人失去恢复余量。学习控制难在在线规划中直接约束物理量，已有感知 MPC 又常简化全身惯性耦合、固定落脚高度，或把摩擦与力矩限制留给下游控制。本文假设把地图几何、刚体动力学和接触反馈放入同一滚动控制闭环，可使机器人逐周期调整脚点，同时兼顾可行性。

#### 方法设计详解
流程从 LiDAR 点云和 IMU、编码器、支撑脚状态开始：点云融合成 4×4 米、2 厘米分辨率的局部高程图；控制器再从候选落脚点邻域拟合接触平面，生成软目标、平面摩擦约束和随边缘收缩的触地矩形。优化以关节加速度和接触力为决策量，从基座方程解出基座加速度，保留基座—关节惯性耦合，再由关节动力学恢复并限制力矩。目标同时考虑机身、关节、速度、力和脚点参考，并显式约束关节位置/速度、摩擦、力矩及支撑脚速度。结构化 SQP 用 HPIPM 求解稀疏二次规划，以滤线搜索和移位热启动更新轨迹；接触序列由每次求解间的实测触地更新。外部控制的优化预算为 12 毫秒、最多两次 SQP 迭代；仿真示例时域为 14 步、每步 20 毫秒。

#### 方法对比分析
相较只用基座近似或预先固定脚点的方法，本文保留基座—关节惯性项，让落脚点在接触平面内连续变化；摩擦和力矩也作为预测时域内的显式约束。创新点在于把地图拟合平面、避边区域与全身动力学放入同一 OCP，并用异步跟踪补偿传感和执行时延。离散接触顺序仍在 OCP 外安排，方法没有联合发现步态与接触序列。

#### 实验分析（精简版）
448 个冻结问题中，12 毫秒内站立、慢跑、起跳的可接受率均为 100%；飞行和落地为 89% 和 81%，acados 对应 84% 和 81%。首次可接受解的中位时间快 1.4–2.2 倍。地形消融中，感知地图和精确地图各成功 261/270 次；无地图在困难台阶与粗糙地面明显退化。仿真障碍路线完成 108/120 次。实机连续原地跳跃为 100/100，15 厘米托盘路线为 22/30，整高下台阶仅 4/8；这表明落地和下降仍是瓶颈。证据覆盖单一 Go2 及给定任务设置，不能直接外推到其他平台。

#### 实用指南
复现需要四足动力学与力矩限制、LiDAR 地图、接触传感、状态估计、SQP/HPIPM，以及匹配执行周期的预测和跟踪。论文提供 SSQP 项目代码入口；外部实机测试使用 i9 电脑，Jetson Orin NX 样例以 48 Hz 运行，但计时样例不代表可靠性。迁移到其他四足机器人需重做模型、传感、时延和求解预算标定，并重点验证边缘、迟触地及大落差。把地图几何送入受约束预测优化可启发其他移动机器人；自动驾驶并未在本文测试。

#### 总结
核心思想：让地图与全身约束共同决定落脚

1. 融合地形地图、机身状态和触地反馈。
2. 联合规划身体、关节、接触力与脚点。
3. 滚动求解、异步执行并按真实触地更新阶段。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.38079v1)
- [arXiv](https://arxiv.org/abs/2612.38079v1)

---

<a id='2612.38342v1'></a>
## [Code of Conduct: Code-Only Policies for Embodied Urban Navigation](https://arxiv.org/abs/2612.38342v1)

**Authors:** Alan Liang, Mengyang Li, Shengmin Song, Youquan Liu, Minghao Wang, Yu Yang, Dongyue Lu, Wei Chow, Yue Liao, Lingdong Kong, Runnan Chen

**Published:** 2026-12-23

**Categories:** cs.RO, cs.CV

**Abstract:**

Just as in human social life, most smooth motions along an urban sidewalk are continuous and permissible, while safe conduct hinges on excluding discrete inadmissible actions. Learning those boundaries from demonstrations demands broad coverage of rare encounters, whereas online language agents handle unfamiliar scenes only by consuming inference time while traffic keeps moving. We present Code of Conduct (CoCo), a Code-Only-as-Policy framework in which an offline coding agent revises executable functions via recursive self-improvement to cover both common norms and corner cases. On the street, these discrete skills predict gap occupancy, verify ground support and constrain a continuous planner without online language calls. To test interactive conduct, we introduce CityNav, a shared-clock benchmark covering crowded sidewalks, intersections and shared streets across varied traffic and weather. On CityNav, CoCo achieves 33.60% safe success and outperforms the strongest online vision language agent by 2.10x while using only 27% of its per-step compute. Under sparse goals, CoCo outperforms FlowPilot by 3.73x, and the identical library transfers zero-shot to real reconstructions in ABotN-Bench, where it reaches 89.8% outdoor PointBench success to surpass ABot-N0 and approach ABot-N1. These results establish Code-Only-as-Policy as a more general, interpretable and safer paradigm for embodied urban navigation.

### 论文解读

#### 摘要翻译
城市道路导航中的大多数动作是连续的，安全与礼让却常由少数离散边界决定，例如何时让行、何处停车、能否踏入车道。CoCo让离线编码代理递归修订可执行技能，在线由这些技能预测通行间隙、核验脚下支撑并约束连续规划器，因此控制时不调用语言模型。作者提出共享时钟的CityNav，并报告仿真街道上的安全到达、计算效率及向三维重建场景迁移的结果。

#### 方法动机分析
学习策略往往把路线几何与交通规则揉在一起，罕见违规难以定位和修补；在线视觉语言代理则需等待模型调用，路上交通不会暂停。手写规则容易漏掉长尾例外。CoCo的核心假设是：常见通行可交给连续规划器，关键安全边界可写成可检查的函数，再由离线编码代理利用失败轨迹逐步补齐。这样既保留平滑运动，又让红灯、行人和路缘等条件在每次控制更新时生效。

#### 方法设计详解
输入包括彩色图、深度、平面测距、里程计与路线或点目标。持久状态记录局部可行空间、行人和车辆轨迹、路线进度及路口状态；目标不同，系统使用滚动距离场或融合深度的占据栅格，并加入人行道、斑马线、路缘和车道的语义代价。34个按优先级排列的技能在每个控制周期更新速度上限、侧向偏置、社交间距、走廊余量或停车标志。通行技能同步预测机器人与行人的未来位置；深度投影检查机身 footprint 下方是否有地面，满足支撑证据后才允许较宽绕行。无安全间隙时转为等待。之后局部规划器对一组圆弧按路线偏差、障碍间距、平滑度与死路代价评分，并逐步重选；独立安全盾可基于新测距紧急制动。离线阶段，系统归纳带有技能触发记录的失败轨迹，编码代理提出单技能改动，经语法检查、沙箱执行和固定种子成对回放后，只有效用改善且不超过安全成功回退预算的版本才进入库。

#### 方法对比分析
端到端导航模型在参数中同时表示去哪与怎样遵守规则，CoCo把路线运动交给弧规划器，把通行边界交给可读代码；在线视觉语言方案周期性输出意图，CoCo则每个控制周期重算技能约束。与缺少信号和历史状态的反应式局部规划相比，CoCo保存停车、让行与道路语义。其创新不只是规则库，而是把离线自改、成对回放门控和命令变化的可达范围分析连在一起。

#### 实验分析（精简版）
CityNav含2,800个任务，测试集有500条留出路线；默认控制更新为10 Hz，推理时共享仿真时钟暂停。CoCo安全成功率为33.60%，高于Qwen3.8-27B Plan的16.00%；每步平均计算69.69 ms，对方为258.83 ms。稀疏路点Track A上，CoCo为34.89%，FlowPilot为9.36%。在重建场景的Outdoor PointBench上，CoCo为89.8%，低于ABot-N1的92.9%。原生CARLA街区安全成功仅5.34%，而合成街区为43.63%；较长路线也落后于ABot-N1，表明路缘几何、停车保守和远端斑马线恢复仍是难点。结果来自交互仿真及三维重建评估，不能等同真实街道部署验证。

#### 实用指南
论文首页列出[项目页](https://sii-esilab.github.io/coco)和[GitHub仓库](https://github.com/SII-ESILab/CoCo)。复现时应对齐机器人尺寸、深度与测距标定、语义地图、路线指导级别及安全事件判定；CityNav推理与控制更新以0.10秒周期（10 Hz）运行，Go2深度分辨率为144×256，测距扫描为361条射线、覆盖240度。迁移到其他机器人时，足迹支撑检查和车道代价需要按传感器视野与机体尺寸重新校准。

#### 总结
核心思想：用可改代码守住导航边界
1. 融合传感器并保存道路与交通历史。
2. 技能筛选合法间隙，设置 planner 约束。
3. 弧规划器执行运动，离线回放筛选规则更新。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.38342v1)
- [arXiv](https://arxiv.org/abs/2612.38342v1)

---

<a id='2612.38641v1'></a>
## [Not Your Average Joe: Role-Guided Robot Acclimation at Deployment](https://arxiv.org/abs/2612.38641v1)

**Authors:** Jadelynn Dao, Milan Ganai, Yasmina Abukhadra, Mozhgan Nasr Azadani, Clark Barrett, Jiajun Wu, Marco Pavone

**Published:** 2026-12-23

**Categories:** cs.RO, cs.AI

**Abstract:**

Generalist robot policies transfer skills across environments, but effective deployment requires site-specific knowledge, such as where things are kept, that can only be acquired by physically exploring the site. Exploration before any task is given is typically task-agnostic and aims at coverage, which spends a limited budget on knowledge no future decision will use. We propose to condition this pre-task exploration, a stage we call acclimation, on coarse prior knowledge of the decisions the robot will face. Even information as generic as the robot's role suffices: a foundation model turns it into a prior over the object categories future tasks will involve, and a value-of-information objective under this prior decides which places to inspect and which experiences to retain to specialize the embodied planner, with the skill policy unchanged. Across about 440,000 simulated task evaluations and 255 real-world trials on a Franka DROID arm and a GALAXEA R1 Pro, conditioning on anticipated decisions yields its largest gains exactly when budgets are tight, nearly tripling task success over coverage-based exploration at the smallest warehouse budget and approaching exploration that knows the future tasks. Our findings suggest that coarse information about anticipated decisions is an effective and inexpensive way to specialize exploration to a deployment.

### 论文解读

#### 摘要翻译
通用机器人策略能把技能迁移到新环境，但部署仍需知道物品放在哪里，这类知识只能靠到场探索获得。任务尚未下达时，常见做法追求环境覆盖，有限预算因此可能耗在无关信息上。本文提出“适应勘察”：用机器人岗位等粗略先验预测未来任务涉及的物品类别，再按信息价值决定检查地点与保留经验，不改底层技能策略。模拟和两种实体机器人实验表明，任务导向的勘察在预算紧张时收益最大。

#### 方法动机分析
问题在于，全面检查成本高，均匀覆盖又不知道哪些位置对未来工作有用。作者假设岗位足以粗略预测将来要处理的类别；如果再结合物品通常存放位置的先验，就能把探索预算花在“既可能用得上、又值得去看”的地点。这样介于完全盲目覆盖与已知具体任务后的定向搜索之间。

#### 方法设计详解
输入是岗位描述、候选物品类别、场地位置和检查预算。模型先给每类物品一个任务相关权重，并给出其通常存放位置的通用先验。机器人维护“类别—位置”信念：检查到物品或读到标签后按贝叶斯规则更新，同时容许错放物品与错误标签。对每个候选地点，估计检查后岗位加权知识效用会增加多少；贪心选择增益最大的地点，直到预算耗尽或没有正增益。推断置信度达到0.9的地点知识被整理成动作经验，错放物品另存例外；记忆有限时优先保留岗位相关且置信度高的经验。最后把同一批经验放入上下文、检索库、结构化记忆或参数适配等规划器接口。模拟默认规划器为 Qwen3.5-9B、推理关闭；每次部署评估24个未见请求。

#### 方法对比分析
覆盖式探索不需要任务先验，但在预算紧时容易检查无关位置；已知任务的搜索更精准，却要求任务先给出。与覆盖探索和已知目标搜索相比，本文的区别是把先验从具体指令放宽为岗位分布，并让它同时影响检查顺序和记忆筛选。方法可迁移到有稳定职责线索、场地知识可通过有限交互获取的机器人；岗位猜错或储物习惯不典型时，优势可能消失。

#### 实验分析（精简版）
家庭场景中检查18个设施里的3个时，ROLE-VOI普通规划成功率为0.67，通用位置先验单独探索为0.59，sweep覆盖为0.42；预算扩大后差距缩小。两种实体机器人、六类任务的全任务完成数为41/84（岗位引导）对9/86（随机探索）。证据覆盖多种模拟场地和255次硬件试验，但大多数模拟不计真实感知与导航成本；作者也承认“可归因成功”不能证明记忆对决策的因果作用。

#### 实用指南
论文未说明代码是否开放。复现需固定类别权重、位置先验、错放与标签噪声、检查预算和记忆容量；家庭默认置信阈值为0.9。可先比较岗位先验与通用先验、错误岗位和覆盖基线，再把采集到的相同经验送入不同记忆接口。迁移到仓储或巡检时，应单独验证岗位先验准确性和移动成本；这是合理延伸，论文未直接测试这些新任务。

#### 总结
核心思想：按未来职责选择先学什么
1. 用岗位估计未来会用到的物品知识。
2. 按预期信息价值检查地点并更新信念。
3. 保留高相关经验，供规划器完成未知任务。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.38641v1)
- [arXiv](https://arxiv.org/abs/2612.38641v1)

---

<a id='2612.38769v1'></a>
## [ReCycle: Training Visuomotor Diffusion Policies on Unlabeled Data with Cycle-Consistency](https://arxiv.org/abs/2612.38769v1)

**Authors:** Aniket Roy, Yichi Zhang, Van Thanh Le, Sriram Narayanan, Rajnish Gupta, Ziyu Jiang, Yu-Kai Huang, Zaid Tasneem, Manmohan Chandraker

**Published:** 2026-12-23

**Categories:** cs.RO

**Abstract:**

Visuomotor diffusion policies are trained by imitation on action-labeled demonstrations, which are orders of magnitude scarcer than action-free video. Classical control couples forward and inverse dynamics through a shared notion of action: the action that explains a transition must also produce it. Many recent diffusion policies already represent this structure: their policy, forward-dynamics, and inverse-dynamics roles are conditionals of one learned distribution, linked by a shared latent action. Yet imitation constrains these conditionals only on the demonstrations, so the denoised trajectory space is optimized for imitation accuracy alone. We constrain it to also encode action-consistent transition structure by enforcing that latent actions inferred from a transition are sufficient for forward evolution under the same policy latent space. The resulting cycle-consistency objective turns action-free video into supervision for the policy without fabricating action labels. Enforced naively on out-of-domain video, however, it degrades performance, for two reasons: unlabeled transitions may not be realizable by the robot, and the cycle gradients conflict with the supervised signal. We address the first with slot-wise latent mixup, which brings unlabeled transitions in-domain while leaving the action variable untouched, and the second with a staged schedule and batch-relative variance reweighting. The resulting recipe, ReCycle, plugs into Cosmos Policy (CP), Unified Video Action Model (UVA), and Video Policy (VP) without changing inference. Using action-free video from physics simulation, other robots, or humans, ReCycle improves CP, UVA, and VP by up to 5.4, 8.3, and 40.0 on LIBERO-10 and RoboCasa, and improves CP's real-robot success by 18.3 on average.

### 论文解读

#### 摘要翻译

视觉运动扩散策略通常靠带动作标签的机器人示范学习，但这类数据昂贵且稀缺，无动作视频则来自仿真、其他机器人和人类活动。ReCycle 利用策略、逆动力学与正向动力学共享的动作潜变量，让从视频转移推断出的动作必须能够重建下一帧。循环损失因此能监督策略而无需伪造动作标签。为避免异域视频和训练冲突造成退化，作者结合观察潜变量混合、监督预热和批内方差重加权。方法用于三种策略骨干，并报告模拟基准和 Stretch 3 实机任务上的提升；收益取决于视频是否含有目标任务需要的动力学。

#### 方法动机分析

视觉预训练主要改善策略看到的表征，未直接教会它如何选择动作；单向未来帧预测可能忽略动作变量；先预测伪动作再训练策略，则会冻结逆动力学模型的误差。作者的核心假设是：若同一潜变量既能解释观察到的转移，又能驱动模型生成该转移，它就能为动作策略补充动力学监督。难点在于视频来自不同视角、实体和物理环境，且循环目标与早期模仿目标会争夺共享参数，所以无标签视频并非越多越好。

#### 方法设计详解

训练输入分成带动作的示范和无动作的视频帧对。示范走原有扩散策略路径，学习从当前观察生成动作；视频帧对先经逆向条件推断动作潜变量，再把当前观察与该潜变量输入正向路径，预测下一观察。循环损失比较预测与真实下一观察，并向逆向和正向两次计算反传，因此动作必须同时满足“解释转移”和“产生转移”。

为缩小视频域差异，slot-wise latent mixup 只混合无标签与有标签样本的观察潜变量，动作及本体感觉槽保持原值，循环目标同步改为混合后的未来观察。训练先以有标签策略损失预热，再启用循环项；批内方差重加权则按当前动作误差调节示范损失的样本权重。CP 用掩码切换共享去噪器的三种角色，UVA 组合已有动作逆向头和视频正向头。Video Policy 原先没有动作条件的视频预测路径，需加入动作条件 MLP；推理时用空条件维持原有采样行为。

#### 方法对比分析

本方法的创新贡献是把动作一致的循环约束嵌入共享策略潜变量。相较伪动作标签，ReCycle 不预先冻结动作预测，而让逆向与正向过程端到端共同更新；相较只预测下一帧，它要求未来重建实际依赖推断出的动作。相较独立预训练表征，循环梯度经共享骨干直接影响策略。它适合已有逆、正向路径的生成策略，尤其是示范未覆盖而无标签视频能补足的接触动力学；转移分布不匹配时可能退化。

#### 实验分析（精简版）

主基准的 RoboCasa 24 项任务上，Cosmos Policy 成功率从 73.75% 提高到 79.17%，即增加 5.42 个百分点；比较使用相同骨干和训练预算。咖啡任务中 ReCycle 为 76.7%，伪标签与正向预测均为 70.0%，带动作标签基线为 50.0%。Stretch 3 的三个桌面任务各评估 20 次，平均成功率提高约 18.3 个百分点。局限是实机任务范围较窄，且仿真中 Stove、Drawer 等任务出现负增益；结论应理解为依赖任务与视频动力学重合的改进。

#### 实用指南

CP 的模拟训练总计 45k 次，先做 40k 次有标签预热，再用 5k 次加入循环项；默认取 2k 条 PhyCo 视频、mixup α=0.2，推理仍走原策略路径。复现前要核对方差权重：主文写 0.5，附录配置表写 0.05。论文提供项目页，但未说明代码或权重的开放方式。迁移到其他机器人需先确认动作条件的正向模型与逆向路径可用，再检查视频是否覆盖目标接触和运动模式。

#### 总结

核心思想：让潜在动作解释并重现转移。

1. 用带标签示范建立策略动作空间。
2. 从无动作帧对推断潜在动作并重建未来。
3. 通过混合、预热和重加权稳定训练。
4. 按视频与目标任务的动力学重合度验证收益。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.38769v1)
- [arXiv](https://arxiv.org/abs/2612.38769v1)

---

<a id='2612.38306v1'></a>
## [WorldRUA: Zero-Shot Robot-Use Agents with a Built-in World Model](https://arxiv.org/abs/2612.38306v1)

**Authors:** Guangyang Wu, Zhibin Qin, Wenting Luan, Xiufeng Song, Wenzhen Li, Xinchao Wang, Yongbin Zheng, Xiaohong Liu

**Published:** 2026-12-23

**Categories:** cs.RO, cs.AI

**Abstract:**

Robot-use agents let an off-the-shelf language-model agent operate a robot through software, with no robot data and no training. A coding agent, however, owes much of its competence to its environment: a repository keeps what it has learned, and tests check a change before it ships. A robot's world offers neither and has no undo, so robot-use agents learn by trial and error on the robot and largely relearn in every task. We argue that the agent should grow its own world model while it acts, and present WorldRUA, which rehearses every program in this model and runs on the robot only the steps that the rehearsal certifies as safe. Growing the model raises three questions. How much to model: only enough to decide the next step, a criterion we call plan sufficiency, which yields a foveated model, coarse everywhere and precise where the next contact depends on it. When to look: only when a step cannot be certified; the model then names what is in doubt, and the agent actively moves a camera to find out. What to keep: the model itself, which is persistent and stays with the scene, so later tasks start from what is already known. On RoboTwin 2.0, WorldRUA succeeds in 90.6% of episodes, against 85.0% for the strongest robot-use agent with the same agent model, and takes 37% less time per episode. The gain holds with a weaker open-weights agent model, with which WorldRUA takes 58% fewer environment steps than the same baseline on LIBERO-PRO. Relative to the stronger model, the weaker one doubles the model calls but adds only a tenth more environment steps: its extra trial and error stays in the world model, off the robot. On a real dual-arm robot, the same system completes 8 of 12 trials across three multi-stage tasks without human intervention, against 5 for the best prior robot-use agent, and scene memory makes later tasks in a familiar scene 1.7x faster.

### 论文解读
#### 摘要翻译
WorldRUA让通用语言模型智能体通过软件操控机器人，并在执行中为当前场景建立可持续更新的世界模型。它先在模型中排练程序，只把通过间隙检查的动作交给真实机器人；模型粗略覆盖远处区域，在下一次接触相关的位置精细建模。遇到无法判断的动作时，系统指出需要确认的对象，智能体主动移动相机观察。对象和机器人状态会随接触、观察更新，场景记忆还能供后续任务复用。论文在仿真和双臂实体机器人上报告了成功率、耗时与动作步数改善。

#### 方法动机分析
机器人没有数字环境那样的撤销功能，试错会造成碰撞、掉落或抓取失败；普通机器人使用智能体又会在新任务中重复认识同一场景。预先重建全场景很费力，且执行中的接触结果不一定回流模型。论文的核心假设是：模型不必处处精确，只需精确到足以判断当前动作是否安全；模型不确定时再取针对性观察，并将累积知识留在场景中。

#### 方法设计详解
输入是任务指令、RGB-D相机帧、机器人状态和接口说明。智能体通过Python接口查询抓取与放置位姿、选择相机观察并编写动作程序。W由深度点云建立对象身份、几何和位置误差；远离路径的对象保持粗略，接近下一次接触的对象再细化。排练逐步计算机械臂及手持物到非目标实体的最小间隙h，并与误差余量ρ比较：ρ由对象、机械臂和手持物误差相加后乘置信系数k构成，实验取k=2。间隙超过余量才执行；负间隙判为不可行；信息不足则暂停并报告需观察的实体及其所需精度。智能体可转动腕部相机补看，更新模型后重新检查后续动作。接触会扩大对象误差，重看则重新配准并收紧误差。任务结束后，机器人真实关节范围、工作区模型和操作笔记持续保留。

#### 方法对比分析
端到端视觉语言动作策略主要从机器人数据中学习控制；无模型的机器人智能体则在实体上行动后再纠错。数字孪生流程通常先扫描再规划，之后开环执行。WorldRUA强调让通用智能体边做任务边建立局部模型，并逐步排练、根据新观察复查每一步，还把已学场景带到后续任务。贡献是将计划充分性、主动取景和场景记忆整合成一个循环，重点适合多步桌面操作与重复使用的工作区。

#### 实验分析（精简版）
在RoboTwin 2.0的500回合中，使用同一Opus 5.5智能体模型时，WorldRUA平均成功率为90.6%，ORA为85.0%；平均耗时8.0分钟，对照为12.7分钟。LIBERO-PRO上成功率分别为82.0%和80.6%；使用DeepSeek时WorldRUA每回合1061个环境步，对照ORA为2533个，减少58%。真实双臂机器人三个多阶段任务各测4次，完整任务分别成功3/4、2/4和3/4次，合计8/12。实体测试规模有限；误差界、接触模型和静态场景假设也限制安全结论的外推。

#### 实用指南
推理时系统读取RGB-D帧和任务指令，不需要针对机器人示范训练。复现要校准相机深度误差、维护物体身份和点云、测量抓放造成的不确定度，并实现间隙检查、暂停取景、更新后复查。论文给出双臂平台相机配置、误差参数和评估协议，但正文未明确说明代码是否开放。迁移到移动操作可尝试相同的局部建模与验证循环；迁移到道路场景还需表达动态目标和时序风险，本文没有验证这一点。

#### 总结
核心思想：先在更新模型中排练
1. 从指令和RGB-D建立场景状态。
2. 为下一动作按需细化几何并排练间隙。
3. 不确定时主动观察，更新后再检查。
4. 只执行已通过检查的动作，并保存场景经验。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.38306v1)
- [arXiv](https://arxiv.org/abs/2612.38306v1)

---

<a id='2612.39739v1'></a>
## [The Harness: One Agent Harness for Anything that Acts](https://arxiv.org/abs/2612.39739v1)

**Authors:** Sihan Xu, Zilin Wang, Hui Shen, Zhengjie Xu, Weiyang Jin, Yuwei Niu, Ye Li, Jiechen Zhang, Yinpei Dai, Yunhao Luo, Wenhao Chai, Xuweiyi Chen, Ziwei Liu, Stella X. Yu

**Published:** 2026-12-23

**Categories:** cs.AI, cs.CV

**Abstract:**

Agents that act from pixels, whether they move a robot arm or operate desktop applications, are usually built around one model in one role: a trained action model maps observations to actions, or a foundation model is asked for every action. Trained models are skilled and fast but narrow; foundation models are general but slow, costly, and unsafe when every action waits on them. We present The Harness, an open platform in which one harness turns a foundation model into a policy for any embodiment. Every decision is ordered code, then learned policy, then language model: the model writes programs that perceive, act, and check their own results; programs call learned action models as bounded skills; agent-written guards react at every step without querying the model; and a fixed shield checks every command. Models, skills, tools, embodiments, and benchmarks enter through configuration. In its Max setting, The Harness reaches 72.12 Score (64.58% SR) across all 34 non-Open RoboDojo tasks in four dimensions using compiled skill programs with SAM 3 perception and joint control, and achieves 59.4% success on OSWorld (+13.0 pp over 46.4% for the GUI policy alone). In Minecraft, starting from an empty inventory on an unseen seed with zero game commands, The Harness defeats the Ender Dragon in a single run in 46 min 02 s with zero deaths, with its reflex tree responding in 0.001 s median against 2.25 s for a median model reply.

### 论文解读

#### 摘要翻译
机器人抓取、桌面操作和游戏代理都要从像素采取行动。训练动作模型速度快、技能专一；每一步都询问基础模型则通用但慢、昂贵且可能不安全。The Harness 提出可配置的通用控制框架：模型编写程序，程序组合解析技能和学习策略，反应守卫在每步工作，固定安全层检查命令。Fast 在 RoboDojo 得分 39.59，超过所用策略的 33.95；OSWorld 成功率 59.4%，超过 GUI 策略的 46.4%。单次 Minecraft 测试中，代理在 46 分 02 秒击败末影龙且零死亡；这些结果来自不同条件，不能直接横比。

#### 方法动机分析
作者认为问题来自决策层、技能层和反馈控制层被混成一层。让大模型选每个动作，纠错都要等推理；让训练策略包办全部工作，超出数据覆盖的任务就难处理；传统分层控制虽然反应快，却需要工程师逐任务手写。核心假设是：编码代理足以在高层写出可执行程序，把适合的动作交给已有技能，并生成简单的快速守卫；这样模型负责难以预先编程的分解，局部响应则不必等待模型。

#### 方法设计详解
系统策略由固定权重模型 M 和调度层 H 组成。输入是任务指令、近期图像、结构化状态和执行记录；模型只在任务开始、程序结束或异常事件未解决时生成 Python 程序，不逐步输出控制命令。程序把每项技能封装成有界执行：指定技能、参数、最长时间、可影响范围和停止条件，结束后记录事件与轨迹。解析技能包括目标定位、分割、抓取/运动规划及桌面 shell、文件和应用接口；学习技能可调用 VLA、世界动作模型或 GUI 策略；模型也可写小型辅助函数。策略按能力描述选择技能，再由程序检查结果。每个控制周期，反应层评估守卫或运行反馈控制器；所有命令还要经过不可由模型修改的固定 shield。事件优先由代码处理，再由学习策略或模型接手。开发阶段产生的笔记、技能和守卫须经其他布局验证，并在正式评测前冻结。

#### 方法对比分析
与每步调用大模型相比，该框架把高延迟调用移到较少发生的规划节点；与固定技能列表相比，程序能组合解析工具和学习策略、基于事件重试并检查结果；与纯解析程序相比，学习策略覆盖难以手写的运动技能。新意集中在编排与安全边界的统一接口，而不是训练出新的基础动作模型。它适用于既有可调用技能、又需按任务组合的机器人与桌面工作流；性能仍受模型判断、策略能力和 embodiment 安全规则限制。

#### 实验分析（精简版）
主要实测配置 Fast 使用 DeepSeek V4.1 Flash（medium reasoning）与 Simate-beta，每回合最多 30 次模型调用。RoboDojo 42 项仿真双臂任务上，Fast 得分 39.59，对照 Simate-beta 的 33.95；OSWorld 的 361 项桌面任务上，成功率为 59.4%，对照 GUI-Owl-1.5-32B 的 46.4%。另一个 Max 配置在 seed 3 的 34 项非 Open RoboDojo 任务、四个维度上得到 72.12 Score / 64.58% SR，但它是编译技能上限展示，不是 Fast 消融；Open 任务和多 seed 结果尚缺。成长反应树的受控危险试验存活 39/50，手写树 23/50、空树 0/50；Minecraft 通关则只有一次 unseen seed 运行，不能代表跨种子可靠性。

#### 实用指南
论文列出 GitHub 项目 EvolvingLMMs-Lab/the-harness。复现实测要固定配置、提示、策略说明、布局和预算；Fast 推理每回合最多 30 次调用，RoboDojo 用 RGB、机器人状态与 14 维关节控制。新增模型或策略可通过模型文件、服务清单接入，新机器人需定义 embodiment profile 和 worker；桌面则须明确目录、域名及不可逆操作的拒绝边界。迁移到其他机器人或自动驾驶时，可复用分层调度思路，但需重做传感器、控制周期、作用域与安全约束验证。论文证据主要来自仿真操作、虚拟桌面和单次游戏运行，尚不足以证明真实环境部署可靠性。

#### 总结
核心思想：让代码调度分层行动
1. 读取指令与观测，决定任务分解。
2. 编写程序，组合解析技能和学习策略。
3. 由快速守卫反应，所有命令经过安全检查。
4. 记录结果与事件，未解决的问题再交给模型。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.39739v1)
- [arXiv](https://arxiv.org/abs/2612.39739v1)

---

<a id='2612.38897v1'></a>
## [LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence](https://arxiv.org/abs/2612.38897v1)

**Authors:** Yin Xie, Yunyao Yan, Weisong Liu, Feilong Tang, Zijun Li, Kaicheng Yang, Yize Liu, Weiyang Jin, Xinjie Zhang, Xiaoyi Zhang, Xiangru Chen, Yifei Shen, Han Wang, Senqiao Yang, Ming Hu, Xiang An, Manyuan Zhang, Liangchen Liu, Ruqi Huang, Zheyu Yang, Zhangquan Chen, Yuwei Niu, Bin Qin, Zimin Ran, Sihan Xu, Zerui Chen, Xiuwei Zhao, Changrui Chen, Dehua Song, Keming Wu, De Song, Mengdi Xu, Zongyuan Ge, Ziwei Liu, Ziyong Feng, Jiankang Deng

**Published:** 2026-12-23

**Categories:** cs.CV, cs.AI

**Abstract:**

High-frame-rate visual perception is important for computer-use agents and embodied AI. For example, GPT-6.3 Astra can perceive motion directly from video and revisit key moments at a higher frame rate. This requires efficient encoding of dense visual inputs and continuous perception during response generation. To this end, we present LLaVA-OneVision-2.5 (OV2.5), a family of 4B and 9B multimodal models that unify offline and streaming video understanding with shared weights and support full-frame-rate streaming at up to 30 fps through codec-based tokenization. Specifically, Adaptive Peak-Canvas (APC) uses coding costs from the video bitstream to select the most active block at each spatial location across frames, ensuring full spatial coverage within a fixed visual token budget. During streaming inference, fork-and-commit duplex inference architecture allows the parent stream to continuously process incoming frames while a forked decoder generates a response, which is then committed to the parent stream's memory. With codec-based tokenization, OV2.5-9B outperforms Qwen3.5-9B with uniform frame sampling on 22 of 23 offline video benchmarks. On 10 benchmarks, it matches or exceeds Qwen3.5-9B's best score with a 2.3--24.1$\times$ reduction in visual token count. For streaming video understanding, OV2.5-9B achieves an overall score of 72.0 on OVO-Bench, outperforming MOSS-VL-11B (70.2). On RefSpatial-Bench, a spatial referring benchmark for robotics, OV2.5-9B surpasses Qwen3.5-9B by 21.4 points (61.4 vs. 40.0). At an input rate of 1 fps, fork-and-commit reduces peak frame delay during 2,048-token responses from 25.2s to 187ms. We release our code, data, and model weights to facilitate future research.

### 论文解读

#### 摘要翻译
LLaVA-OneVision-2.5（OV2.5）是一组4B与9B视觉语言模型，目标是在同一套权重下兼顾离线长视频理解和实时视频流。它用压缩码流中的运动与残差成本挑选视觉块，在固定 token 预算内覆盖整幅画面；生成回答时，持续观察视频的主流与并行回答的分支协作。论文报告，9B版在23项离线视频基准中的22项超过同规模Qwen3.5，并在多项流式、空间理解测试上取得较好结果。

#### 方法动机分析
均匀抽帧让 token 数随帧率线性增加，预算有限时只能在时序细节和视频长度间取舍；低频采样则容易漏掉快速动作和短暂事件。既有 codec 选块可能把预算重复花在高运动区域，留下空间盲区；不少流式模型在回答时暂停视觉输入。论文假设码流编码成本能低开销提示局部变化，并且按空间位置保留峰值观察，能比全局挑选热点更充分地留下证据。

#### 方法设计详解
输入视频先解析编码器的运动向量和残差 bit cost，将每帧划为16×16像素 patch，再组成3×3 patch块；成本经对数压缩、逐帧百分位归一化后成为块分数。离线阶段均匀保留 I-anchor，再按各段活动强度把固定数量的 P-window 分给不同时间段。每个窗口对每个空间位置挑出分数最高的一帧，将选中 RGB 块按原始时空坐标打包成定长 P-canvas。ViT 与语言模型的位置编码保留来源坐标，让拼接后的块仍带有时间和位置关系。在线阶段每秒读取到达帧，生成一个 I-anchor 和一个 P-canvas，未来帧不参与当前选择，视觉 token 数不随输入帧率增长。

流式推理中，parent 持续处理新画布并预测静默或回答触发；触发后冻结其 KV 缓存，child 从该快照生成完整答复，parent 同时继续看视频，答复完成后再写回上下文作为记忆。离线问答和流式问答使用统一自回归序列训练；SBFL在当前监督区段平衡“继续等待”和“开始回答”两类控制 token，答案仍用交叉熵。最终联合训练阶段采用128K上下文，流式样本占训练混合的19%。

#### 方法对比分析
相比OV2.0的Readiness策略，APC把可变长度阈值缓冲改为严格画布预算，并将全局Top-K改成每个空间位置独立取峰值；相比回答期间暂停感知的串行架构，fork-and-commit让观察和生成并行。创新重点是把 codec 输入压缩、因果全帧率处理和统一训练格式连成一套方案。它适合视频长、动作快且希望控制视觉 token 预算的理解任务；若任务依赖小字识别或回答期间的新事件插入，则需额外验证。

#### 实验分析（精简版）
9B版在23项离线视频基准中的22项超过Qwen3.5；十项 token 效率测试中，用少2.3–24.1倍的视觉 token 达到或超过对方峰值。OVO-Bench总分为72.0，高于MOSS-VL-11B的70.2。1 fps输入、2048-token回答时，9B峰值帧延迟由串行的25.2秒降至187毫秒；128-token回答在15 fps以内未出现迟到帧。基准分数为单次贪心解码，延迟测试为单张A800的三次运行中位数；20 fps时9B仍有17帧迟到，不能把30 fps输入能力等同于所有负载下都无延迟。

#### 实用指南
论文说明将发布代码、数据和模型权重。复现重点是保持解码器 bit cost 与预处理 patch 网格对齐、准确保存帧时间戳，并实现 parent/child 的 KV 快照与完成后记忆写回；最终训练使用Muon，峰值学习率2×10⁻⁵并余弦衰减至10⁻⁶。迁移到机器人或自动驾驶时，可尝试用于动作与事件感知，但需重新评估传感器同步、视频编码差异和闭环安全；本文没有实体机器人或道路部署结果。

#### 总结
核心思想：编码线索支持持续省算感知

1. 从码流成本估计每块的局部活动。
2. 按固定预算挑选全空间峰值块并保留坐标。
3. parent持续看视频，child并行作答，再把答案写回记忆。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.38897v1)
- [arXiv](https://arxiv.org/abs/2612.38897v1)

---

<a id='2612.38163v1'></a>
## [Litchi: A Multiscale Agentic Simulator for Physical AI](https://arxiv.org/abs/2612.38163v1)

**Authors:** Wanqi Zhong, Tianyu Xin, Jiankun Zhong, Haoran Liao, Heyang Yu, Haomin Li, Mingkang Zhang, Xiaobiao Du, Jie Tan, Yiming Wang, Haotian Shen, Bo Peng, Zizhuo Wang, Weitao Xiong, Kexu Li, Zhenyi Yang, Zhenyu Yang, Jiakang Jin, Chi Wan, Liyi Luo, Yongliang Shi, Haoxi Ran, Xiaoyu Tian, Haozhe Lou, Yiming Li

**Published:** 2026-12-23

**Categories:** cs.RO

**Abstract:**

Simulation is to physical AI what a coding environment is to software agents: the place where ideas are run, checked, and improved. Simulators for embodied AI have gone through three generations (hand-crafted physics engines, GPU-parallel and photorealistic platforms, and data-grounded or generative simulation), and we argue a fourth has begun. In an agentic simulator, coding agents build the world, add physics, calibrate it against measurements, and develop policies, with every step recorded so it can be checked by people and on hardware. The physics a task needs is set by the scale at which the robot interacts and the frequency at which it must decide: crossing a city spans kilometers at a few decisions per second, while peeling a fruit involves sub-millimeter contact and millisecond reactions. Litchi is built along these two axes. Litchi-Pangea provides open indoor-outdoor worlds for long-horizon spatial reasoning, navigation, and memory; Litchi-Agora provides interactive environments for mobile manipulation in places such as shopping malls; Litchi-Forge provides workcells for tool use and complex materials and shapes. They loosely mirror the System 2/1/0 hierarchy and run on LitchiCore, a task-oriented engine and harness built with Warp, in which human experts supply the physical sensing that agents lack and coding agents turn it into reusable solver components. Every component passes human verification at the decision level; real-world tests, the stricter control-level standard, so far cover a first set of tasks. Over 75 tasks, the share requiring a new solver fell from 68% to 24%, and sim-trained policies succeeded in 30/30, 19/20, and 8/10 held-out real-world trials. Agentic simulators will grow with every human interaction, mastering richer materials and tasks and closing the Real2Sim2Real loop at a fraction of today's real-world cost.

### 论文解读

#### 摘要翻译
作者将仿真比作具身智能的可执行开发环境：智能体在其中搭建世界、补充物理、依据测量校准并训练策略，人类判断与实机试验负责把关。Litchi 沿交互空间尺度和决策频率组织 Pangea、Agora、Forge，共用任务导向的 LitchiCore，目标是让物理知识随任务积累并支持从城市到指尖的机器人活动。

#### 方法动机分析
现有仿真平台常能扩场景或并行训练，却难同时覆盖大范围空间与细致接触；编程智能体还不能仅从代码、图像推断材料撕裂、局部打滑等缺失物理。论文的驱动力是让机器人在越来越多任务中复用可验证的物理组件。核心假设是专家能指出“哪里不真实”，真实传感器能告诉系统偏差有多大；两者结合可将一次观察转成后续任务可复用的求解器。

#### 方法设计详解
流程从真实任务出发：先固定仿真与硬件共享的任务契约，包括初始条件、传感通道、命令、奖励和终止规则；再识别参与作用的物理场与物质，选择或补写相应机制。求解器重放实测命令，拟合预测读数与真实读数的加权误差；数据约束不到的参数保留先验。人类以标准、文字批评或操作演示指出模型族缺了什么，智能体据此修改并比较 rollout。求解器通过人工验证后进入共享库，版本化 harness 记录场景、校准、训练和评估。

LitchiSim 提供机制库，LitchiMimic 提供匹配机器人观测与命令接口的向量化环境，LitchiHarness 保存构建和实验过程。策略可用 model-free 或 model-based 强化学习训练。Pangea 以较轻物理支持城市尺度导航与记忆，Agora 对远景、可达物和接触物体分级建模，Forge 聚焦指尖接触、材料断裂与流体。三者将算力分别放到空间范围、移动操作和高频接触所需之处；层间技能可作为更高层行为的组成。

#### 方法对比分析
手工引擎主要服务控制，GPU 并行和逼真平台主要提供训练场，数据驱动仿真扩展重建和生成内容，但作者认为这些路线通常难以验证物理或跨尺度覆盖。Litchi 的关键贡献是让智能体能够扩展物理求解器，并把人的感知、测量校准、固定评估器和实机测试纳入同一迭代过程。它更适合需要复用物理机制、连接多种任务或机器人形态的研究；其“城市到指尖”是平台设计范围，不能直接视为所有组合都已验证。

#### 实验分析（精简版）
在 75 项任务中，44 项完全使用已有求解器；每连续 25 项任务中需要新增求解器的比例由 68% 降到 32%、再降至 24%。7 项相关任务有库可用时比无库快 5.2%，作者称增益仍有限。仿真训练策略在未参与校准和策略筛选的实机测试中，柠檬旋转成功 30/30、黄瓜去皮 19/20、药盒条码扫描 8/10。结果支持初步复用和迁移可能，但任务数有限，缺少充分的独立复现、完整训练配置和跨任务对照。

#### 实用指南
论文称将按 Core、Forge、Agora、Pangea 的顺序开放，当前各组件的实际发布状态未在文中确认。实现基于 Warp 并兼容 Newton；复现需准备任务演示、相应物理传感、专家验证标准、冻结的测量和独立实机试验。训练使用机器人匹配的向量化接口，可采用 model-free 或 model-based 强化学习，但未给出优化器、批量大小等细节。分层仿真和共享契约可借鉴到多机器人及移动操作系统，性能迁移仍需实机校准。

#### 总结
核心思想：让智能体在实测约束下共建多尺度仿真
1. 从真实任务识别场、物质和交互需求。
2. 由智能体扩展求解器，经测量校准与专家验证。
3. 在分层环境训练策略，并以独立实机试验检验。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.38163v1)
- [arXiv](https://arxiv.org/abs/2612.38163v1)

---

<a id='2612.38555v1'></a>
## [AutoSandbox: Driving Logs as Sandboxes for Efficient Reinforcement Learning of End-to-End Driving](https://arxiv.org/abs/2612.38555v1)

**Authors:** Zhidong Wang, Qihang Huang, Yangang Ren, Zirui Li, Zhan Chen, Han Yu, Chen Lv

**Published:** 2026-12-23

**Categories:** cs.RO, cs.LG

**Abstract:**

End-to-end autonomous driving is dominated by imitation of expert logs, a paradigm that suffers from distribution shift, causal confusion, and imperfect demonstrations. Reinforcement learning (RL) promises closed-loop robustness without inheriting expert biases, but remains constrained by the cost of closed-loop interaction at scale. We instead close the loop on the logs themselves: AutoSandbox compiles annotated driving logs into validated tasks with reactive traffic, verifiable rewards, and resettable states, rendering observations in the feature space to make large-scale closed-loop RL affordable. DMR-PPO (Decisive-Moment Restart PPO) keeps the privileged annotations inside the learner: it restarts training before decisive moments in the logs and channels annotations to the critic, with a formal bound on the bias the restarts introduce. Evaluated on Bench2Drive with logs from two experts of different driving styles and two perception pre-training paradigms, RL from scratch on a pretrained perception-only backbone yields the first end-to-end policy trained without imitation to approach state-of-the-art performance (75.9% success rate and 90.4 driving score within 24 GPU-hours), while RL post-training of TransFuser++ raises its driving score from 84.2 to 89.8. Case studies further show that the RL policies can avoid failures the experts incur in certain scenarios.

### 论文解读

#### 摘要翻译
端到端自动驾驶通常通过模仿专家日志训练，容易受分布偏移、伪相关和不完美示范影响。强化学习能让策略根据自身动作后果优化驾驶，但真实闭环交互成本高。AutoSandbox把带标注的驾驶日志编译成可复位、可验证奖励、含反应式交通的任务，并在感知特征空间训练，避免每一步渲染传感器。DMR-PPO在日志中的关键时刻前重启，并让critic读取标注，以有限偏差指导探索和信用分配。

#### 方法动机分析
普通离线优化只看专家走过的状态，难以练习策略偏离后如何恢复；模拟器闭环又需为大量反事实状态生成传感器观察。核心假设是：日志中的路线、交通和场景触发器足以构造局部有效的闭环任务，规则可核验奖励，而部署感知网络的特征可由状态模型近似。这样策略能对自己的动作后果学习，同时不被专家动作牵引。近似环境的有效范围和观测误差仍决定结论边界。

#### 方法设计详解
先把每段日志转成地图、路线、交通轨迹、触发条件和有效起点；自车用动力学模型推进，背景车在自车离开日志轨迹后按跟车、让行等规则反应。奖励由路线进度、车道与方向合规、限速和碰撞等规则构成，离开日志附近的有效区域则截断。冻结感知骨干提供部署接口，模型将沙箱状态映射为规划特征，并叠加从真实日志残差采样的噪声。策略只看到这些特征、自车运动和导航，输出路径选项及目标速度，由固定控制器执行。

训练时，DMR-PPO混合普通日志起点、策略失败前的缓冲状态，以及决定性冲突前2、4或6秒的重启状态；重启采样偏向尚未稳定成功的任务。critic读取当前完整标注状态，帮助估值，但不读取未来，也不向策略提供隐藏交通信息。策略通过PPO更新。其关键是让日志负责提供任务、起点和价值信息，而不是示范动作。作者给出的偏差界依赖转移、观测误差等条件；这些误差没有被全局测量，且日志起点与部署分布只近似匹配。

#### 方法对比分析
与逐步渲染的模拟器、重建场景或生成式世界模型相比，AutoSandbox在日志编译的状态空间中展开，省去昂贵的图像生成；与开放环路日志训练相比，它让交通对策略动作作出反应；与专家接管或蒸馏相比，它不以专家动作作为策略目标。主要新意是将可重放日志任务与决定时刻重启、非对称critic结合。它适合有结构化日志、可执行场景规则和预训练感知接口的任务，效果依赖局部交通模型和观测特征是否可信。

#### 实验分析（精简版）
在Bench2Drive官方220条路线评测中，从头训练的AutoSandbox-S取得90.41驾驶分和75.91%成功率，高于同一对比组SparseDriveV2的89.15分和70.00%；TransFuser++感知后训练的AutoSandbox-T为89.76分、76.82%，高于TF++的84.21分、67.27%。两者强化学习阶段分别约22和24 GPU小时。移除真实特征残差后，驾驶分分别下降16.65和10.71，显示训练观察与真实感知对齐很关键。结果来自CARLA模拟评测；作者没有提供道路安全证据，选定案例也不代表总体优于专家。

#### 实用指南
复现需准备日志中的地图、交通状态和同步感知特征，搭建可复位的反应式交通与规则奖励，并校准沙箱特征噪声。论文使用两张RTX 3090、4,000次迭代和每轮60个环境步；训练决策间隔为0.5秒，部署为0.2秒，需注意该差异未纳入理论界。代码是否公开，文中未明确说明。迁移到机器人时，可复用“日志转任务、关键状态重启、特权critic”的思路，但应重新验证局部动力学、奖励判定、感知接口和未见场景泛化。

#### 总结
核心思想：把日志编译成闭环任务
1. 从日志提取路线、交通和有效起点，建立可复位沙箱。
2. 用感知特征训练策略，以关键时刻重启和标注critic改善探索。
3. 在闭环基准验证策略，并检查沙箱误差与部署差异。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.38555v1)
- [arXiv](https://arxiv.org/abs/2612.38555v1)

---

