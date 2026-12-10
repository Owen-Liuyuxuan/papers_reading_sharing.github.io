time: 20261210

# Arxiv Computer Vision Papers - 2026-12-10

## Executive Summary

## 执行摘要

本期 10 篇论文共同呈现出一个清晰方向：视觉与生成模型正从离线感知或视频合成，转向服务于机器人和自动驾驶的闭环决策、可控仿真与可靠性保障。研究重点不仅是提高单项基准分数，也包括如何把状态表征、道路或路线结构、传感器时序、校准误差和不确定性纳入可追溯的系统设计。

### 主要进展

- **世界模型与视觉表征更紧密地连接行动。** DriveMoT 通过训练期视觉专家约束规划所用的未来表征，并在推理时移除专家；VR4WAM 的受控比较则显示，预训练表征潜变量在视觉分布偏移下比重建潜变量更稳健。Atlas 将视角生成、场景重建与视角补全统一到自回归框架，为稀疏观测下构建场景先验提供了新思路。三者分别从表征监督、潜变量选择和多视角生成切入，但真实闭环收益仍需验证。
- **可控生成开始显式利用任务结构。** RAPID 将未来轨迹表示为相对参考路线的 Frenét 坐标，以路线条件控制多车运动生成；Kinex 则把机器人能力封装为类型化设备，并将试错经验蒸馏成可复用程序或技能。两项工作都把生成或学习结果转化为更可执行、可组合的接口，同时仍受路线图质量或有限实机任务覆盖的约束。
- **可靠性从单个目标扩展到场景与完整身份生命周期。** BEV conformal 方法针对完整驾驶场景给出匹配目标框的覆盖保证，并量化覆盖与框面积之间的代价；异步雷达跟踪方法在真实采集时刻统一处理轨迹假设、弱回波点身份与轨迹发布，改善了重复轨迹和初现目标的点级标注。两者分别针对检测不确定性和跟踪连续性，但保证与指标均有明确边界：前者不覆盖漏检或分布变化，后者仍需改进行人召回与协方差校准。
- **仿真迁移和评测基础设施得到更多关注。** RoboRAS 将静态标定、动态控制辨识与后验驱动域随机化结合，在三类机器人留出测试及 Piper 抓放任务中报告了较强结果；WorldAA 则拆分世界模型任务和能力，并保留基准原生协议以提高评测可追溯性。两者强调从可解释的误差建模和评测流程入手，但目前证据仍受单一真实策略任务、模型覆盖和配置差异等因素限制。
- **通用生成模型仍在探索参数与结构效率。** WaDi 利用权重方向的低秩结构做少步生成蒸馏，在图像与视频实验中取得有竞争力的结果。其主要贡献面向生成模型效率；笔记中没有直接的机器人感知或策略收益证据。

### 值得优先关注的论文

1. **RoboRAS**：若关注仿真到实机迁移、标定偏差或域随机化，值得优先细读。它把观测误差与可补偿硬件参数联系起来，并提供了留出覆盖和真实抓放结果；实机验证目前集中于 Piper 的单一任务。
2. **Scene-Level Conformal Guarantees for BEV Object Detection**：适合关注自动驾驶感知可靠性与规划风险的读者。场景级覆盖目标更贴近系统需求，也显式呈现安全覆盖与保守性的代价；保证依赖场景可交换性，且只覆盖匹配真阳性。
3. **Unified Hypothesis-Driven Multi-Object Tracking and Point Cloud Segmentation for Asynchronous Automotive Radars**：适合雷达感知研究者。共享轨迹假设把异步融合、初现点身份和轨迹生命周期纳入同一设计，报告了重复轨迹减少及早期身份识别提升；开发过程中使用过 RadarScenes 测试集，跨平台验证也不是盲测。
4. **DriveMoT 与 VR4WAM**：适合研究视觉世界模型如何服务规划或机器人动作的读者。前者展示训练期专家监督的接口，后者提供表征选择的受控比较；两者的实机域外或闭环证据仍有限。
5. **Kinex 与 RAPID**：若关心可复用机器人技能或道路结构条件下的生成仿真，可进一步阅读。Kinex 的自改进与 ROS 2 编排设计具有系统参考价值，但少量实机任务不足以证明广泛泛化；RAPID 的路线控制表现突出，同时依赖准确地图和历史选路，尚无实车验证。

Atlas 和 WorldAA 适合作为多视角世界生成与评测体系的补充阅读；WaDi 则更适合关注扩散模型蒸馏和参数高效生成的读者。整体而言，本期最值得跟进的交叉方向是：以任务结构约束生成，以域外闭环表现选择视觉表征，并将覆盖保证、校准与可追溯评测纳入面向部署的世界模型研发。

---

## Table of Contents

1. [Kinex: One Self-Improving Agent for Every Robot](#2612.12448v1)
2. [WorldAA: A Unified Framework for World Model Evaluation and Capability Analysis](#2612.13258v1)
3. [Unified Hypothesis-Driven Multi-Object Tracking and Point Cloud Segmentation for Asynchronous Automotive Radars](#2612.12224v1)
4. [RAPID: Route-Conditioned Diffusion for Controllable Motion Generation](#2612.12293v1)
5. [Scene-Level Conformal Guarantees for Bird's-Eye-View Object Detection with Per-Axis Uncertainty Scales](#2612.12332v1)
6. [Exploring Visual Representations for World-Action Models](#2612.12528v1)
7. [Atlas: Autoregressive View Synthesis from Reconstruction to Generation](#2612.12474v1)
8. [WaDi: Weight Direction-aware Distillation for Few-step Visual Generation](#2612.12549v1)
9. [DriveMoT: A Mixture of Transformers with Plug-in Visual Experts for Driving World Action Modeling](#2612.12541v1)
10. [RoboRAS: A Unified Calibration and Domain Randomization System for Zero-Shot Sim-to-Real](#2612.12589v1)

---

## Papers

<a id='2612.12448v1'></a>
## [Kinex: One Self-Improving Agent for Every Robot](https://arxiv.org/abs/2612.12448v1)

**Authors:** Chenxiao Gao, Rushi Qiang, Haitong Ma, Yizhou Zhao, Huijie Tang, Yuyang Zhang, Lening Li, Na Li, Bo Dai

**Published:** 2026-12-08

**Categories:** cs.RO, cs.AI, cs.LG

**Abstract:**

Coding agents now excel at software engineering, yet controlling physical robots remains difficult without a general embodied harness. Existing harnesses rely on rigid task-specific wrappers, suffer from timing mismatches between simulation and hardware, and expose static tools that cannot accumulate experience. We present the Kinex agent, which equips any foundation model with a general and self-improving robotics harness, allowing it to operate across diverse robot morphologies in both simulation and the real world. Kinex structures robot control into three layers, comprising a Device layer of modular ROS 2 interfaces, an Execution layer orchestrating them via Python asyncio over a persistent runtime with a unified world clock for sim-to-real alignment, and a Skill layer of progressively disclosed procedural guidance. Beyond interactive control, Kinex supports two self-improving deployment modes: Code-as-Policy distills a standalone task program that runs with zero LLM calls, while Code-as-Skill distills a reusable, task-agnostic library of tools and skills that an LLM agent invokes at runtime, transferring across unseen tasks and models. Empirically, on RoboDojo at the highest reasoning effort, Kinex with only raw primitives operates purely zero-shot without prior task knowledge and reaches 77.4% success at up to 4.8x lower API cost than baseline harnesses, while self-improvement via Code-as-Skill raises this to 79.8%. On RoboCasa, Code-as-Skill doubles zero-shot success from 41% to 82% and transfers directly across unseen models. In real-world trials on a physical bimanual robot, Kinex simplifies hardware onboarding and achieves zero-shot control with 32% lower wall time and 49% lower API cost on average than baseline harnesses, while simulation-distilled Code-as-Policy programs transfer zero-shot to cut execution time by over 3x with zero LLM calls at runtime.

### 论文解读

#### 摘要翻译
编码智能体已能完成许多软件工程任务，但要控制实体机器人，仍缺少通用的具身运行框架。现有方案常绑定特定任务，仿真与硬件的时间机制不一致，静态工具也难以积累经验。KINEX 为基础模型提供由 Device、Execution、Skill 组成的机器人框架：ROS 2 设备提供模块化能力，Python asyncio 在持久运行时中编排操作，共享世界时钟帮助仿真与实机对齐，技能文档按需提供操作指导。它还将经验蒸馏为固定任务程序或可复用工具库。在多个模拟基准与双臂实机上，作者报告了操作成功率、成本和运行时间改善。

#### 方法动机分析
许多具身方案要么把观察直接映射为动作，遇到新任务组合时需要额外数据；要么让语言模型编程，但依赖预先设计的高层 API。作者认为连接模型与机器人的 harness 受专用接口、固定动作时长、仿真/实机时钟差异及经验难沉淀所限。核心假设是先暴露机器人栈中可组合的基础操作，并统一设备、执行与时空语义，模型就能自行构造控制流程，练习所得的规律还能进入可验证的程序或技能库。

#### 方法设计详解
输入是自然语言任务、ROS 2 设备数据和技能文档；输出可以是当前任务的机器人动作，也可以是经实践更新的代码或技能库。流程分三层：
1. **Device：**以配置文件描述相机、机械臂、底盘、夹爪和模型等类型化设备；一次请求用 service，连续观测用 topic，持续目标及反馈用 action。MoveIt 2、Nav2 等软件也能封装为设备。
2. **Execution：**模型通过 Python exec 调用 rclpy-backed asyncio 接口，在常驻运行时中并行组合传感器与动作。tf2 将变换和关节状态关联到图像采集时刻；模型决定执行长度与观察时机。
3. **对齐时间：**world device 提供 world.now()、world.wait(dt)、world.rate(hz)。等待和数据时间戳基于世界时钟，而非直接依赖主机墙钟，以兼容实机连续运行、仿真实时运行及暂停步进模式。
4. **Skill：**Markdown 操作知识按需加载，Python 工具封装可复用控制逻辑，减少每轮都重新生成基础运动代码。
5. **经验沉淀：**Code-as-Policy 在同一任务的多个随机场景练习，按执行轨迹和独立评分修订程序，最终无 LLM 调用地运行；Code-as-Skill 则跨多个任务收集经验，蒸馏通用工具和操作指南，再回测已解决任务。

#### 方法对比分析
KINEX 与端到端动作策略互补：它保留显式程序组合和可读技能，不依赖每种新任务都重新训练策略。相较于固定高层运动工具，它把关节、观测与时间操作解耦，由模型选择执行窗口和检查点；相较于裸 ROS 命令行，它增加了持久执行、统一时钟、类型化设备、技能发现与自改进工作流。Code-as-Policy 适合目标固定、对速度和在线费用敏感的部署；Code-as-Skill 适合任务不断变化、希望在运行时组合既有经验的场景。

#### 实验分析（精简版）
RoboDojo 在 42 个双臂任务、两种布局上共测 84 回合。GPT-6.2 Astra 的 xhigh 推理下，KINEX Code-as-Skill 成功率为 79.76%，高于 uni-robot-agent 的 73.81%；每回合 API 成本为 1.55 美元，低于其 5.31 美元。RoboCasa 的 50 项目标任务、100 个未见种子回合上，技能库演化把成功率由 41% 提高到 82%。实机 I2RT YAM 只测堆碗与立瓶，各三种布局；两项任务均为 3/3 成功，仿真蒸馏程序在实机上无需运行时 LLM。模拟器覆盖较广，但实机任务有限，尚不足以证明普遍的跨形态转移；作者也未实现形式化安全验证。

#### 实用指南
KINEX-SIM 包装八个基准、14 种形态和 892 个基础任务，覆盖 MuJoCo、SAPIEN 与 Isaac 系引擎；RoboDojo 使用 GPT-6.2 Astra medium/xhigh 推理及步进执行。复现需记录传感器、模型档位、种子和评分协议。落地先封装 ROS 2 驱动，完成相机/手眼标定并核对 world time。工具和技能库迁移到其他机器人仍需适配驱动、坐标系、控制频率和安全约束。

#### 总结
核心思想：用统一运行时积累机器人经验

1. 将传感器、执行器和软件服务映射为 ROS 2 设备。
2. 用 asyncio 编排设备，并以共享世界时钟对齐仿真和实机。
3. 从多场景试错中蒸馏固定任务程序，或跨任务技能库。
4. 通过独立评分与回测检查改动，再部署到目标环境。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.12448v1)
- [arXiv](https://arxiv.org/abs/2612.12448v1)

---

<a id='2612.13258v1'></a>
## [WorldAA: A Unified Framework for World Model Evaluation and Capability Analysis](https://arxiv.org/abs/2612.13258v1)

**Authors:** Junshu Pan, Zhixiang Zhou, Xingyu Hu, Wenhan Wang, Kejia Bian, Xiaoyang Yuan, Ji Zhao, Yuanshi Wang, Zongkai Liu, Ningxin Hu, Tiancheng Yu, Tiancheng Han, Jiayin Chen, Kaipeng Zhang, Bin Fu, Tianxing Chen, Yu Qiao, Qiaosheng Zhang, Wenqi Shao

**Published:** 2026-12-08

**Categories:** cs.CV, cs.AI, cs.RO

**Abstract:**

World modeling is increasingly pursued across diverse model paradigms, including general world models, world action models, vision-language-action policies, video generation models, and foundation models. However, heterogeneity in evaluation protocols, model interfaces, and execution environments hinders systematic comparison across these paradigms. To address this challenge, we introduce World Artificial Analysis (WorldAA), a unified evaluation framework that characterizes world modeling capabilities across four task categories and eight capability dimensions. WorldAA is implemented through WorldAAKit, a modular and extensible toolkit that automates model-benchmark matching while preserving native evaluation protocols and result traceability. We evaluate 20 models across 24 benchmarks and propose the WorldAA Index to disentangle performance on supported tasks from coverage-aware overall performance. Our results reveal growing overlap in task capabilities across model paradigms, yet their relative strengths remain task-dependent. Foundation models rival specialized policies on selected manipulation tasks, while strong world understanding and planning do not necessarily translate into reliable physical execution. Similarly, high visual generation quality and strong single-task performance do not imply accurate physical dynamics or robust long-horizon execution. These findings highlight the importance of evaluating both world modeling capabilities and their utility for interaction and downstream task execution.

### 论文解读

#### 摘要翻译
世界建模已扩展到通用世界模型、世界动作模型、视觉语言动作策略、视频生成模型和基础模型等不同范式，但各自接口、评测协议与运行环境不同，难以系统比较。论文提出 WorldAA，以四类任务、八个能力维度组织评测，并用 WorldAAKit 匹配模型与基准，保留原生测法及结果追溯。作者评测20个模型、24个基准，并用 WorldAA Index 区分任务专长和覆盖广度。结果显示范式间任务重叠增加，但优势仍依赖任务：基础模型在部分操作任务上接近专用策略，理解与规划能力却未必转化为可靠执行；视频质量和单任务高分也不代表物理动力学准确或长时程可靠。

#### 方法动机分析
过去常按模型类型分别评测，无法判断某范式的优势是否能迁移到另一类任务。作者的核心假设是，异构系统可以通过明确的输入、输出和语义协议接入共同框架，同时让基准保留自己的模拟器、裁判和评分。任务类别描述“做什么”，能力维度描述“体现何种能力”，避免混淆生成、理解与执行。

#### 方法设计详解
四类任务构成能力链：T1理解观测并输出答案/状态；T2由条件生成未来图像、视频、3D或状态；T3根据状态和动作预测环境变化；T4依据目标输出动作、轨迹或执行结果。C1–C8跟踪视觉、控制、状态表征、时序、物理、因果、一致性和下游效用。

WorldAAKit解耦模型和基准插件。双方声明协议，规划器检查完整协议与能力标志是否兼容；不兼容则标记“不适用”，不把缺席记作零分。普通评测按 cases→predict→evaluate 执行，交互任务用 rollout 替代 predict，由基准驱动模拟器并逐步查询模型。模型端处理权重、预处理、推理和格式转换；基准端管理样例、私有标签、模拟器与裁判。阶段哈希支持缓存和续跑；输出通过协议检查后计分，并记录配置、日志、预测及覆盖率。

WorldAA Index 提供三种读法：Specialization 汇总模型已覆盖基准上的加权成绩；Versatility 按24个基准的全局权重衡量覆盖广度；Balanced 平均两者。每个任务类别占总权重25%，类别内权重参考基准引用数与发布时间。这样可以区分“少数任务很强”和“广泛覆盖”，但总分依赖所选权重。

#### 方法对比分析
WorldAA 不把所有模型改造成同一种接口，也不重写每个基准的原生流程；它以协议匹配和插件隔离来比较 VLM、视频生成、GWM、WAM、VLA。相较于仅汇报单一排行榜，任务/能力双轴和覆盖率让“没测”“不适用”与“测得零分”含义不同。主要贡献是可复用的评测组织方式和可追溯执行管线，而非新的预测或控制算法。

#### 实验分析（精简版）
20个模型覆盖24个基准。Claude-fable-5.2 在 RoboTwin 2.0 成功率为73.80%，高于对照中最佳专用策略 InternW0-Δ 的69.24%；但在 LIBERO 上基础模型为0.20%–64.20%，专用策略为93.15%–99.40%。长程执行差距更明显：CALVIN 五任务成功率中 InternW0-Δ 为76.4%，VPP2 为4.6%。视频模型 MUSE-Video 的 VBench-2.0 T2V 分数为72.25，但 Physics-IQ Verified 为28.21，低于 Cosmos 3 Super 64B 的44.63。结果支持“外观与理解不等于物理和控制可靠性”。但只有 Cosmos 3 覆盖全部24项；部分结果来自子集、单次生成或外部评测，机器人分数未核实排行榜一致性，多数比较无重复试验方差。

#### 实用指南
WorldAAKit 代码公开于 GitHub，排行榜和代码链接见论文摘要页。复现时先声明协议并检查兼容性，保留基准数据、模拟器和裁判；记录版本、提示、环境、有效样例和排除原因。无通用训练配方：T4专用策略按基准数据SFT，基础模型零样本测试。迁移到机器人或自动驾驶，可分测预测与闭环效用，固定策略、动作接口和环境作对照，并明确坐标系、单位和控制频率。

#### 总结
核心思想：理解、预测、执行分开评测

1. 按任务类型和能力维度组织基准。
2. 用明确协议匹配模型与原生评测工具。
3. 执行、校验并保存可追溯的结果证据。
4. 同时比较任务专长、覆盖广度和真实下游效用。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.13258v1)
- [arXiv](https://arxiv.org/abs/2612.13258v1)

---

<a id='2612.12224v1'></a>
## [Unified Hypothesis-Driven Multi-Object Tracking and Point Cloud Segmentation for Asynchronous Automotive Radars](https://arxiv.org/abs/2612.12224v1)

**Authors:** Honglin He, Minti Liu

**Published:** 2026-12-08

**Categories:** cs.CV, eess.SP

**Abstract:**

Sparse radar returns, irregular scan times, and intermittent visibility make it difficult to track road users and consistently identify their individual returns. We propose a unified hypothesis-driven framework that fuses detections at their acquisition times using position, line-of-sight Doppler, and field-of-view-dependent existence evidence. Updating a shared set of hypotheses lets each radar contribute to a persistent identity as the object moves across views. Heading-aligned extent gates and Doppler preference use these hypotheses to label weak returns and returns from unassociated detections. Tentative and temporarily withheld tracks can supply labels before or between reports. Fragment reconciliation and separate survival and reporting scores preserve identities through observation gaps while screening unreliable tracks from the object list. On RadarScenes, the framework yields higher tracking accuracy, fewer duplicate tracks, and stronger early instance association than conventional approaches. An evaluation on TruckScenes assesses cross-platform transfer without retraining. {Automotive radar, asynchronous sensor fusion, multi-object tracking, point cloud segmentation, track~identity~preservation.

### 论文解读
#### 摘要翻译
本文联合解决异步汽车雷达目标跟踪与回波点身份标注。共享轨迹假设在各雷达真实采集时刻融合位置、多普勒和视场存在证据，并给弱回波及未关联检测分配身份。轨迹可在停止报告时继续存活、供点标注使用；片段修复与分离的生存/报告分帮助身份跨越观测空档。

#### 方法动机分析
雷达回波稀疏、扫描不同步且视场有限，独立跟踪再融合容易错配或重复建轨。仅给报告轨迹标点会漏掉暂定目标和弱点。作者主张以共享假设维护身份，并将内部存活与对外报告分开；漏检惩罚还应取决于目标是否处于雷达可检测范围。

#### 方法设计详解
点网络预测运动概率及质心偏移，回波在投票空间聚成检测，并保留位置协方差、视线方向和径向速度统计。三模式IMM按扫描时间差预测轨迹，再以位置和视线速度联合更新；马氏距离、空间门控与最大基数匈牙利匹配共同关联检测。轨迹按航向和尺寸构造范围门，为弱回波、未关联检测选身份；多候选时优先采用多普勒一致者，暂定轨迹也能提供标签。窗口关闭时按回波时刻回看轨迹，恢复附近且速度相符的标签。生存分按雷达检测概率处理漏检，报告分仅在可见且检测概率足够时下降；系统再合并持续相近的轨迹碎片，并筛除假轨迹。RadarScenes设置为四雷达，平均扫描间隔74 ms、融合流18.5 ms，每200 ms输出一窗。

#### 方法对比分析
相较先独立跟踪再做track-to-track融合，本文直接用共同假设关联各雷达测量；相较仅给报告对象标点，所有活跃假设都参与身份赋值。其贡献在于统一跨雷达身份、早期点标注和选择性报告；代价是依赖准确的时空标定、视场与检测概率模型。

#### 实验分析（精简版）
RadarScenes 22段测试集上，解耦生存版本LSTQ为0.724，匹配的track-to-track基线为0.678；完整系统MOTA/IDF1为0.698/0.764，基线为0.615/0.723，重复轨迹由每百目标窗9.4降至1.5。首次出现后0.6秒的正确点身份率由29.1%升至69.6%。TruckScenes 75个验证场景适配雷达覆盖后MOTA为0.248，较基线高0.155。限制是RadarScenes测试集曾参与开发评估；作者还报告行人召回偏低及NIS偏小，跨平台盲测仍待验证。

#### 实用指南
作者报告GTX 1060上的Python推理中位数16–21 ms。复现需先核对采集时间、雷达外参与自车运动补偿，再校准每雷达可见性及多普勒噪声，最后调节关联和生命周期门限。论文未说明代码仓库。迁移到Autoware可先在融合节点验证时间戳、轨迹生存/报告状态及点身份接口，参数需重标定。

#### 总结
核心思想：共享假设延续轨迹和点身份

1. 按采集时刻融合雷达检测。
2. 以活跃假设关联、标注回波并修复碎片。
3. 分开维护轨迹生存与目标报告。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.12224v1)
- [arXiv](https://arxiv.org/abs/2612.12224v1)

---

<a id='2612.12293v1'></a>
## [RAPID: Route-Conditioned Diffusion for Controllable Motion Generation](https://arxiv.org/abs/2612.12293v1)

**Authors:** Wenxing Lan, Qingquan Zhang, Jialin Liu, Bo Yuan, Huanhuan Chen, Xin Yao

**Published:** 2026-12-08

**Categories:** cs.RO

**Abstract:**

Simulation-based testing of autonomous driving systems requires realistic, topology-aware, and controllable multi-vehicle motion generation. However, existing diffusion-based generators typically operate in Cartesian or control spaces, leaving road topology implicit and often producing map-infeasible trajectories. Furthermore, existing control mechanisms either require costly inference-time optimization and carefully designed guidance objectives or are restricted to semantic behaviors predefined during training. We propose RAPID, a route-conditioned diffusion framework for topology-consistent multi-vehicle motion generation with flexible route-level control. RAPID aligns the diffusion space with road topology through a compact incremental Fren{é}t representation. A complementary route-informed Gaussian prior derived from lightweight motion prototypes initializes finite-step sampling in route- and motion-consistent regions. RAPID then jointly denoises the future motions of all vehicles while conditioning on scene context, motion histories, and vehicle-specific reference routes, enabling scene-adaptive lane-sequence control without inference-time optimization or restriction to predefined semantic modes. On Argoverse~2 and WOMD, RAPID achieves the best kinematic realism and topology compliance, reducing off-road rates by 88\% and 94\%, respectively, relative to the strongest baselines, with over 99\% road compliance. It also achieves competitive interaction realism and top-two performance in both displacement metrics. It attains a 0.998 control success rate at 1.4~s generation latency. Furthermore, its applications to closed-loop simulation and predictor-targeted hard-case generation highlight its potential for autonomous driving system testing.

### 论文解读
#### 摘要翻译
自动驾驶仿真需要能生成真实、符合道路拓扑且可控的多车运动。现有扩散方法多在笛卡尔坐标或控制空间生成，容易忽略车道连接并产生驶出道路的轨迹；推理时梯度引导开销较高，预设语义模式又难表达具体车道序列。RAPID以路线条件扩散生成未来运动：使用紧凑的增量Frenét表示、路线原型构成的高斯先验，以及融合场景、历史和车辆路线的联合去噪器。在Argoverse 2与WOMD上，它提升运动学和道路拓扑指标，支持路线控制、闭环仿真和预测器定向难例生成。

#### 方法动机分析
作者把地图约束视为运动生成空间的结构，而非采样后的检查项。相似驾驶行为在不同道路位置和曲率下的笛卡尔表示并不相似；而“左转”这样的离散模式又不够精细。核心假设是：已知可行参考路线后，车辆未来可用相对路线的前进量和横向偏移描述，路线既规范几何，也提供连续、场景自适应控制。

#### 方法设计详解
流程从地图、车辆历史和参考路线开始。路线提取器根据车道图与历史位置、朝向筛选可行路线；用户也可在推理时指定路线。随后将轨迹投影到路线Frenét坐标(s,d)，用纵向增量Δs和横向偏移d替代绝对位置，并通过线性编码器压缩到10维潜变量。编码映射以重构误差、几何尺度保持和潜变量方差正则共同训练。

为了从有限扩散步数开始采样，模型沿路线构造不同纵向速度轮廓，并与横向偏移轮廓组合成运动原型。原型潜变量的均值和逐维标准差构成路线条件高斯先验。场景编码器提取历史车辆与地图关系，路线编码器以卷积和双向LSTM提取路线形状；注意力融合后，联合去噪器同时处理多车未来，借此建模车辆间依赖。扩散训练采用噪声预测目标；推理使用确定性DDIM，100步训练噪声过程以stride 10采样，每次为每车生成6条轨迹。

#### 方法对比分析
相比直接在笛卡尔空间扩散，Frenét增量表示将道路方向和横向偏离显式纳入生成变量。相比推理时梯度引导，路线直接作为条件，无需反复优化手工代价；相比预设转弯等语义模式，路线可表达具体车道序列。路线先验提供轻量初始化，联合去噪再校正原型，使可控性与分布真实性不只依赖规则轨迹。

#### 实验分析（精简版）
在Argoverse 2验证集上，RAPID的运动学分数为0.507，较最强基线高14.7%；驶出道路率ORR为0.169%，较最强基线相对降低88.2%，道路合规率RCR为99.775%。但minADE/minFDE为2.492/6.452，位移误差仍逊于OptTrajDiff。跨数据集直接测试WOMD时，ORR为0.815%、RCR为99.144%。路线控制成功率为0.998，生成延迟1.407秒。消融与三随机种子实验支持拓扑优势；实验仍基于数据集和仿真，未验证真实道路部署，且尚未施加硬动力学约束。

#### 实用指南
论文给出代码仓库 RAPID-Codebase。复现要点包括路线提取与投影、10维潜变量映射、路线原型先验、DDIM十步推理以及多车联合注意力去噪。作者报告训练64轮、batch size 32、AdamW优化器，使用单张A800进行每次训练或评估。迁移到新数据时应先检查车道图连接、参考路线平滑性和投影有效率；对规划器评测，还应补充动力学、碰撞与规则约束。路线不确定会导致位移误差，因此多候选路线建模是重要扩展方向。

#### 总结
核心思想：沿路扩散生成可控车流
1. 从地图和历史提取车辆参考路线。
2. 用路线相对增量轨迹压缩为潜变量。
3. 根据路线运动原型初始化扩散先验。
4. 联合去噪生成多车未来，并按需闭环重规划。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.12293v1)
- [arXiv](https://arxiv.org/abs/2612.12293v1)

---

<a id='2612.12332v1'></a>
## [Scene-Level Conformal Guarantees for Bird's-Eye-View Object Detection with Per-Axis Uncertainty Scales](https://arxiv.org/abs/2612.12332v1)

**Authors:** Mehak Saleem, Eunjeong Hyeon

**Published:** 2026-12-08

**Categories:** cs.CV

**Abstract:**

Autonomous vehicles plan their motion around the bounding boxes predicted for surrounding objects' locations, and underestimated prediction can cause an unsafe maneuver. Thus, quantifying prediction uncertainty and providing statistical bounds on the errors are crucial. Conformal prediction (CP) provides such bounds by enlarging predicted boxes to contain the true boxes with a guaranteed probability. Under object-level calibration, however, this guarantee holds only on average over objects, not within each driving scene. Detections in a scene share weather, traffic, and sensor conditions, so coverage failures concentrate in difficult scenes. This paper shifts the guarantee from the object to the scene: The proposed post-hoc method guarantees that a prescribed fraction of the objects detected in a new scene lie entirely within their expanded bird's-eye-view boxes. To limit excessive conservativeness in conformal prediction region, the per-axis adaptive uncertainty scaling method is proposed, which adapts each object's expansion margins along the longitudinal and lateral directions. The proposed method is validated by applying four different detectors on nuScenes and Waymo datasets and compared to baseline methods including the object-level CP and hierarchical CP. The results show that our method increases percentage of scenes satisfying the required within-scene coverage by 15.6-34.8 percentage points compared to the baselines. Additionally, the per-axis adaptive uncertainty scaling lowers the median area ratio of the expanded boxes by 18.8-44% relative to unscaled calibration.

### 论文解读
#### 摘要翻译
自动驾驶规划依赖周围目标的边界框，定位偏差被低估可能造成不安全动作。传统对象级 conformal prediction（CP）只在所有检测对象上平均保证覆盖，无法保证每个驾驶场景内部的覆盖比例。本文提出场景级校准：以至少 1−α 的概率，保证新场景中至少 1−β 的匹配目标，其完整 BEV 真值框落在扩张后的预测框内；同时用纵、横向自适应尺度降低区域过度保守的问题。

#### 方法动机分析
同一场景中的检测会共享天气、交通、遮挡和传感器状态，误差可能相关。容易场景中的高覆盖会掩盖困难场景的低覆盖，因而总体覆盖不能直接回答“这一场景里有多少目标被可靠包住”。作者的关键假设是校准场景与未来场景可交换，场景内检测则允许相关。目标是让统计保证与规划面对的一组障碍物相对应。

#### 方法设计详解
输入为冻结 3D 检测器输出及对应真值；先投影为有向 BEV 框。对每个框，将真值四角投影到预测框的纵向、横向轴，计算超出预测半长、半宽的最大距离。两个方向的越界量分别除以分轴不确定性尺度，再与零取最大值形成联合分数；按阈值乘尺度扩张两个方向的半尺寸，就得到完整框包含区域。

尺度由两个梯度提升分位数回归器预测，在 development 场景上用 τ=0.90 的 pinball loss 拟合。推理特征包括检测置信度、速度、对数传感器距离、最近邻距离及相对朝向的正余弦，共六个数值。训练、特征与尺度下界在 conformal 校准之前固定。随后先在每个 calibration scene 内取能覆盖至少 1−β 检测的分数分位点，再对这些场景分数作 split-conformal 排序，得到统一阈值。推理时不需要真值，只需用冻结检测器、回归尺度与校准阈值扩张框。

#### 方法对比分析
对象级 CP 校准所有检测对象，提供的是对象平均覆盖；层级 CP 对场景等权，控制新场景内覆盖率的期望。本文直接校准场景分数，保证随机未来场景达到指定组内覆盖比例的概率。分轴尺度根据对象与方向改变边距，联合最大分数则确保两个方向同时满足完整框包含要求。其适用前提是场景交换性，且覆盖目标只针对匹配检测。

#### 实验分析（精简版）
作者在 nuScenes 与 Waymo 验证集上使用四种冻结检测器，按场景切分 development/calibration/test，取 α=β=0.10。固定划分中，场景级方法在 nuScenes 达到 91.1–95.6% 场景成功率，在 Waymo 达到 92.8–94.2%；对象级基线分别为 62.2–75.6% 和 58.0–66.7%。分轴自适应缩放相较不缩放使面积比降低 18.8–44%。20 次划分中，Waymo 有三个检测器的平均场景成功率为 88.7–89.6%，说明有限测试场景的经验值会围绕概率保证波动。实验只统计 2 米匹配的真阳性，不覆盖漏检；跨域与非交换场景仍需验证。

#### 实用指南
文章给出了算法、超参数和数据切分细节：nuScenes 使用 60/45/45 个场景，Waymo 使用 62/70/70 个场景；回归器采用 80 次 boosting、学习率 0.15、最多 15 个叶节点、每叶至少 200 个样本，尺度下限为 0.075 m。模型无需重训检测器或增加检测器前向计算。复现需固定场景划分和 Waymo 输入适配，并单独检查未来路线、天气或传感器状态是否仍满足场景交换性；论文未明确提供公开代码链接。

#### 总结
**核心思想：让检测覆盖按场景给出概率保证**
1. 冻结检测器产生 BEV 预测，并从开发集学习纵横向误差尺度。
2. 用真值框相对预测框的四角越界量形成联合分数。
3. 先汇总每个校准场景的分数，再跨场景确定 conformal 阈值。
4. 推理时自适应扩张检测框，以概率保证场景内指定比例的匹配目标被覆盖。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.12332v1)
- [arXiv](https://arxiv.org/abs/2612.12332v1)

---

<a id='2612.12528v1'></a>
## [Exploring Visual Representations for World-Action Models](https://arxiv.org/abs/2612.12528v1)

**Authors:** Jiacheng Dong, Lin-Zhuo Chen, Fangyi Xu, Jiayi Zhang, Kecheng Zheng, Yinghao Xu

**Published:** 2026-12-08

**Categories:** cs.RO, cs.CV

**Abstract:**

In this paper, we study which visual representation a world-action model should use as its state, the space in which it predicts how a scene evolves and which actions to take. Specifically, we conduct a controlled study (VR4WAM) that varies only this space and trains more than 100 world-action models of the same architecture from scratch. We first compare single spaces, two reconstruction latents from video and image generators and four representation latents from pretrained encoders, and evaluate each in and out of domain: representation latents provide a better state, predominantly out of domain. We then study how to couple a representation latent with a second space, through aligning or input couplings: the second space helps when it serves as a training target rather than as an input, and as a target it lets the model attain the strengths of both spaces. These findings yield a simple yet effective recipe, a representation latent aligned to a second space by Feature Forcing. Pretrained on about 24,000 hours of robot data, the recipe outperforms models pretrained on either space alone and achieves state-of-the-art results on RoboTwin, RoboCasa, and, among memory-free policies, RoboDojo.

### 论文解读

#### 摘要翻译
本文研究世界—动作模型（WAM）应在哪种视觉空间中预测场景演化和动作。作者对同一架构从头训练百余个模型，比较两种重建潜变量与四种预训练表征潜变量。表征空间在分布偏移下更稳健；把第二空间作为训练目标比作为输入更有效。约 24,000 小时机器人数据预训练后，Feature Forcing 在多个模拟基准领先。

#### 方法动机分析
WAM 常沿用视频生成器的 VAE 状态，以复原像素并利用生成模型权重；但背景、光照等细节未必有助动作，环境外观变化反而会改变状态。语义、视频或几何编码器可能保留更有用的信息，但各表征优劣不能从预训练目标直接推断。作者的假设是：动作模型应使用任务相关状态，必要时把互补视觉空间作为辅助监督。

#### 方法设计详解
每个样本取 33 帧窗口，每四帧采样，编码当前状态及两个未来状态，并预测 32 步动作。冻结视觉编码器提供待比较的状态，表征特征经训练集 PCA 压到 32 通道。约 5B 参数的 World DiT 用 flow matching 去噪未来状态；约 1B 的 Action Expert 逐层读取世界特征并去噪动作。两者以指令和本体状态为条件。训练时一次前向预测未来，另一次把未来设为纯噪声并训练动作分支；推理运行一次 World DiT，再用十步去噪输出动作，不解码图像。

双空间方法分两类。REPA 将隐藏特征对齐到辅助空间的未来表示。Feature Forcing 还预测辅助未来特征，并把停止梯度的预测加到主空间 token；推理不运行辅助编码器。Fusion、Joint Attention、Multi-expert 将第二空间作为输入，因此推理也需运行第二编码器。所有配对复用在 Wan VAE+DINOv3 上调出的参数。

#### 方法对比分析
重建潜变量保留像素细节，表征潜变量来自图像、视频、语言或几何预训练。本研究的创新贡献是系统比较训练目标式与推理输入式耦合。相比 REPA，Feature Forcing 多用自身预测的辅助未来作为输入；它避免辅助空间的推理错误直接进入策略。REPA 计算开销低，Feature Forcing 泛化较强但多一次 World DiT 前向，适用场景取决于推理预算。

#### 实验分析（精简版）
六种单空间在 RoboTwin 随机化场景中，重建潜变量均为 1.0%，表征潜变量为 6.1%–22.2%；LIBERO-Plus 上最弱的表征空间也高至少 7 个百分点。留出动作损失与分布内 RoboTwin 成功率相关为 −0.80，与随机场景及 LIBERO-Plus 仅为 −0.53、−0.52，不能代替域外测试。预训练后，V-JEPA 2.1+Wan VAE 的 Feature Forcing 在 LIBERO-Plus 达到 87.1%，高于 V-JEPA 2.1 的 78.8% 和 Wan VAE 的 77.5%；新位置实机插管为 9/20 次，V-JEPA 2.1 为 6/20。实机域外证据范围有限。

#### 实用指南
作者提供 VR4WAM GitHub 仓库和项目主页。复现需固定相机、时间窗口、动作定义与预算，PCA 仅用训练集拟合。LIBERO/RoboTwin 批量为 128，分别训练 43,400/30,000 步；规模预训练 500,000 步，批量由 512 增至 1,024。模型约 6B 参数，策略调用需数百毫秒。自动驾驶可借鉴辅助训练目标和域外闭环评估，但须重新验证传感器时序和实时性。

#### 总结
核心思想：让表征成为状态，让辅助空间成为训练目标。

1. 将当前和未来观测编码成视觉状态。
2. 世界模型预测未来，动作专家据此生成动作。
3. 以表征为主状态，用辅助空间监督训练。
4. 在视觉扰动下测闭环效果并权衡推理成本。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.12528v1)
- [arXiv](https://arxiv.org/abs/2612.12528v1)

---

<a id='2612.12474v1'></a>
## [Atlas: Autoregressive View Synthesis from Reconstruction to Generation](https://arxiv.org/abs/2612.12474v1)

**Authors:**  Atlas Team, Keunhong Park, Justin Johnson, Ben Mildenhall, Panini Bhamidipati, Jason Bunk, Minhao Chen, Zeyi Chen, Jen-Hao Cheng, Karan Desai, Mohamed El Banani, Raghav Garg, Nikunj Gupta, Winnie Lin, Baqiao Liu, Bailey Miller, Eryn Qian, Katja Schwarz, Gowthami Somepalli, Chris Wendler, Chao-Yuan Wu, Chongjie Ye, Hao Zhang, Bingbing Zhuang, Daniel Chao, Mukesh Hira, Yi Hua, Eunjae Kim, Neilson Koerner-Safrata, Oscar Lorentzon, Anushka Sagar, Joned Sarwar, Madhumitha Sivaraj, Vibhaa Sivaraman, Andreas Sundquist, Zach Teed, David Tian, Jos van der Westhuizen, Yunhua Zhang, Yufeng Zhou, Martin Casado, Bardienus Duisterhof, Sheldon Lewis, Alexander Mcneilly, David Pantera, Li Fei-Fei

**Published:** 2026-12-08

**Categories:** cs.CV, cs.AI

**Abstract:**

Reconstructing and generating 3D worlds are critical problems in computer vision and AI that share the requirement of producing consistent views of a world. Yet the community has studied reconstruction and generation as separate tasks. We argue that they lie at opposite ends of a single spectrum with inputs that constrain it to varying degrees. We present Atlas, a framewise autoregressive model, which spans this spectrum and unifies the two tasks. Atlas is a diffusion model that operates on text, images, depth maps, and timestamps, producing one frame at a time conditioned on all prior frames, whether observed or generated. We introduce a novel camera encoding scheme and represent worlds as posed spacetime images. This design allows Atlas to train on large-scale image and video data. On novel view synthesis benchmarks, Atlas beats previous methods in nearly every setting, from dense to sparse inputs. When post-trained on depth data, Atlas outperforms specialist models designed for 3D reconstruction.

### 论文解读

#### 摘要翻译
Atlas把三维重建与三维生成看作同一连续谱：观测图像越多，输出越受约束；仅给文本时，可能世界更多。它以逐帧自回归扩散模型处理文本、图像、深度、相机位姿和时间戳，生成与已观测或已生成视图一致的新视图。作者提出RICE相机编码，并以带位姿的时空图像作为世界表示，因此可直接利用大规模图像和视频训练。模型在稀疏至稠密新视角合成、显式3D和动态4D任务上取得有竞争力的结果。

#### 方法动机分析
传统重建常需逐场景优化或专用几何表示，稀疏观测下容易失败；生成模型虽然能补出合理细节，却可能不服从输入，多视图间也会漂移。作者的核心假设是：世界可由不同空间与时间位置的视图表达，图像/视频先验足以学到隐式三维结构，再按需导出深度或高斯。统一任务的关键是让“输入前缀”和“待生成后缀”共享同一种序列接口。

#### 方法设计详解
每个块是一段文本、RGB或深度，可带相机与时间。输入块保持干净，模型对下一目标块从噪声出发执行rectified-flow去噪，并以块因果注意力只访问此前视图。训练时采用双序列teacher forcing：目标的带噪副本读取其干净副本上下文，减少训练与推理不一致；完成的块进入KV缓存。RICE把每个图像patch映射到沿其射线的局部坐标系，以相对变换计算注意力，使结果对全局刚体坐标变换不敏感，并兼容畸变/鱼眼射线。时间戳和patch位置另用RoPE编码。单视图无法确定尺度时，scale anchors给选定像素附加深度。长轨迹不只顺序滚动：先生成关键帧，再在各段内补帧，缓解有限上下文遗忘。Atlas-3D在RGB视图序列上增加深度回归头和逐像素高斯参数分支；额外生成视图可用于高斯稠密化。

#### 方法对比分析
逐场景NeRF/高斯优化在密集观测下精确，但稀疏视图缺少先验；前馈重建快，却常把未观测区域模糊化；联合生成较锐利，却可能违背输入。Atlas用一个因果生成模型跨越上述设置，输入视图数量自然决定任务约束。与显式重建器不同，它首先保证目标视角图像生成，深度/高斯是后训练能力；优势是利用2D/视频规模数据和灵活的输入组合，代价是位姿须外部提供，生成几何不等同于可验证测量。

#### 实验分析（精简版）
静态NVS从2到128输入视图评测；作者报告Atlas随视图增加持续改善。Orbia上总体分85.8，表中次高为WorldCrafter-Fast的80.9；相机控制93.3，对比最佳文本条件系统43.2。深度评测涵盖DTU、ETH3D、KITTI、NRGBD、7-Scenes、Tanks and Temples、ScanNet；给定真值位姿时平均AbsRel为25.5×10⁻³。生成采用14B模型蒸馏8步；Orbia包含357/961帧、1280×720、16 FPS轨迹。局限包括长时自回归漂移尚未消除、高帧率闪烁，以及内部训练数据难以独立复现；模型不预测相机位姿。基准结果证明图像一致性与相对深度表现，不证明机器人闭环安全。

#### 实用指南
论文未在正文给出可直接复现的公开训练语料；训练系统采用BF16注意力、MXFP8矩阵乘、HSDP/Ulysses和自定义稀疏注意力内核。复现时应先统一相机坐标、内参/畸变和时间戳，再比较顺序与层级rollout，并分别评估图像质量、几何误差和长时漂移。迁移到机器人可将多相机/深度帧和动作规划的目标相机序列作为条件，生成稀疏观测下的候选视图；这属于研究推断，需真实传感器、动态遮挡及闭环任务验证。

#### 总结
核心思想：用带位姿视图统一世界重建与生成。
1. 把文本、RGB、深度、相机和时间组织为条件序列。
2. 逐块去噪生成与输入相容的新视图。
3. 通过RICE表达相对相机几何，以层级rollout延长生成。
4. 后训练深度/高斯头，把视图先验迁移到显式3D。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.12474v1)
- [arXiv](https://arxiv.org/abs/2612.12474v1)

---

<a id='2612.12549v1'></a>
## [WaDi: Weight Direction-aware Distillation for Few-step Visual Generation](https://arxiv.org/abs/2612.12549v1)

**Authors:** Lei Wang, Dong Xiang, Senmao Li, Yunlong Xi, Yudong Zhu, Ming-Ming Cheng, Yaxing Wang, Jian Yang

**Published:** 2026-12-08

**Categories:** cs.CV

**Abstract:**

Despite the impressive performance of diffusion models in image and video generation, their slow inference limits practical deployment. Recent works accelerate inference by distilling multi-step diffusion into one- or few-step generators. To better understand the distillation mechanism, we analyze U-Net/DiT weight changes between one-step image generators and their multi-step teacher counterparts. Our analysis reveals that changes in weight direction far exceed those in weight norm and exhibit a low-rank structure, suggesting that direction is a key factor in distillation. We further observe similar direction-dominated weight changes in few-step video distillation. Motivated by this insight, we propose the Low-rank Rotation of weight Direction (LoRaD), a parameter-efficient adapter tailored to diffusion distillation. LoRaD models these structured directional changes with learnable rotations whose angle matrix is factorized into two low-rank matrices. We further integrate LoRaD into Variational Score Distillation (VSD), resulting in Weight Direction-aware Distillation (WaDi), a parameter-efficient diffusion distillation framework. For one-step image generation, WaDi achieves state-of-the-art (SOTA) FID scores on COCO 2014 and COCO 2017 while training only about 10% of the U-Net/DiT parameters. Furthermore, the distilled model also plugs into downstream pipelines such as ControlNet. For four-step video generation, WaDi achieves SOTA VBench Total Scores in both bidirectional and causal settings on Wan2.1 while training only about 20% of the DiT parameters. WaDi further scales to the 33B MiniMax-H3 audio-video model, achieving the highest Total Score on VideoGen-Eval. Code is available at https://github.com/gudaochangsheng/WaDi.

### 论文解读
#### 摘要翻译
扩散模型生成质量出色，但多步采样限制了实用性。作者分析一步学生与多步教师的权重差异，发现变化主要体现在方向而非范数，并呈低秩结构；视频蒸馏也观察到类似现象。基于此提出低秩权重方向旋转 LoRaD，并将其融入变分分数蒸馏，形成 WaDi。图像任务在 COCO 上取得有竞争力的单步 FID，Wan2.1 四步视频在双向与因果设置下取得高 VBench 总分，且仅训练部分参数；方法还扩展至 MiniMax-H3 音视频生成。
#### 方法动机分析
全量微调和 LoRA 将权重范数、方向耦合更新，可能为蒸馏引入不必要的自由度。作者测得方向变化远大于范数变化，DMD2 方向残差的前30%奇异值保留93%能量；替换学生方向会造成明显质量下降。因此核心假设是：蒸馏主要需要重构低秩方向变化，范数可保持不动。
#### 方法设计详解
对线性层权重 W 按奇偶行拆成 W_odd、W_even，将每对行视为二维向量并旋转。角度矩阵 Θ∈R^(d/2×k) 分解为 AB，低秩因子 A、B 控制参数量。旋转只用逐元素乘法与 sin/cos 实现，正交性使权重范数保持。WaDi 的 input-to-output 流程是：提示词和噪声输入学生生成器，生成样本加噪后进入教师/假模型模块。它以预训练扩散模型作固定真实教师，初始化学生生成器 G 与假分数网络；学生用较大秩 LoRaD，假模型用较小秩 LoRaD。学生生成样本后加噪，教师和假模型的噪声预测差构成 VSD 更新信号；另以噪声预测均方误差训练假模型追踪学生分布，交替更新。视频因果版按块生成，使用先前块的 KV cache。训练时 A 零初始化，使初始旋转为零并保留教师行为。
#### 方法对比分析
与 LoRA 的本质区别是：LoRA 通过低秩加性增量更新权重，范数和方向都会改变；LoRaD 则直接对方向作低秩旋转并保持范数。创新点在于用蒸馏权重变化的低秩结构设计适配器。相较全量微调，它只训练适配器参数；相较 LoRA，其结构先验更贴近作者观察到的蒸馏变化。代价是前向需重建旋转权重，显存开销高于 LoRA。
#### 实验分析（精简版）
图像在 COCO 2014 随机30k样本评测：SD1.5 单步 WaDi 的 FID 为10.79，DMD2复现结果为12.96；训练83.8M/860M参数。Wan2.1 双向四步 VBench Total 为84.62，略高于 AnyFlow 的84.46；33B MiniMax-H3 四步 VideoGen-Eval Total 为83.25。训练采用1.4M图像提示词、batch 128、2 epochs；视频使用32K VidProM提示词。主要局限是 LoRaD 显存2021MB，高于 LoRA 的1259MB；视频总分领先不代表各分项领先，跨论文对比也受训练数据与复现协议影响。
#### 实用指南
代码已公开于作者的 WaDi GitHub 项目。复现应从论文对应的预训练教师与 VSD 实现开始，优先覆盖线性层，并按骨干使用学生秩256或128、较小假模型秩；保留 A=0 初始化。报告时同时给出质量、训练数据与算力、峰值显存及端到端延迟。论文展示了与 ControlNet 等图像管线结合的可能；方向受限更新也可作为其他模型适配的研究假设，但机器人任务收益尚待实测。
#### 总结
核心思想：低秩旋转权重方向
1. 比较教师与少步学生权重，识别方向主导变化。
2. 将权重奇偶行配对，以低秩角度矩阵学习旋转。
3. 把 LoRaD 接入 VSD，交替优化生成器和假分数模型。
4. 在图像、视频及音视频基准评测质量与效率。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.12549v1)
- [arXiv](https://arxiv.org/abs/2612.12549v1)

---

<a id='2612.12541v1'></a>
## [DriveMoT: A Mixture of Transformers with Plug-in Visual Experts for Driving World Action Modeling](https://arxiv.org/abs/2612.12541v1)

**Authors:** Jiaming Liu, Xin Ye, Philip Jacobson, Sungheon Park, Liam Merino, Zhen Li, Yimeng Zhang, Burhan Yaman

**Published:** 2026-12-08

**Categories:** cs.CV

**Abstract:**

Despite the promising results of world action models (WAMs) for planning in autonomous driving, their training objectives mainly target the generated video and trajectories. The semantic and geometric content of their intermediate features, which is crucial for planning, typically receives no direct supervision. We introduce DriveMoT, a unified framework that efficiently incorporates additional visual supervision into planning-oriented WAMs. Its mixture-of-transformers (MoT) backbone jointly denoises future video latents and ego trajectories. A plug-in visual expert explicitly supervises the future representations used for planning with the outputs of a frozen teacher, either DINOv3 features or metric depth. Because the backbone never reads the visual expert, such an expert is needed only during training. It can be omitted at inference without introducing any planning latency. Under matched NAVSIM-only training conditions, both instantiations improve planning on NAVSIM and NAVSIM-v2. On navhard, DriveMoT-DINO reaches 41.0 EPDMS, 7.6% above the strongest compared driving WAM. Scaling to 1,000 additional hours of driving videos without human annotations or trajectory supervision further raises this score by 7.1% to 43.9. Further evaluations demonstrate zero-shot planning on nuScenes and in closed-loop HUGSIM driving, as well as robust planning under visual corruptions.

### 论文解读

#### 摘要翻译
驾驶世界动作模型能联合预测未来画面和自车轨迹，但训练损失多作用于最终视频与少量轨迹点，未直接约束规划所依赖的中间未来表征。DriveMoT在视频—动作模型外加入训练期视觉专家，用冻结DINOv3特征或度量深度监督这些表征。专家在推理时可移除。作者在NAVSIM、NAVSIM-v2、nuScenes和HUGSIM上报告提升，并发现额外无轨迹目标的驾驶视频也能改善规划。

#### 方法动机分析
视频像素预测要求生成外观逼真，却不一定保留道路结构和周围交通参与者的语义/几何；轨迹监督则只覆盖稀疏自车未来点。作者的假设是直接训练未来状态可读出稠密教师信号，能让它更适合规划，同时不改变在线决策通路。冻结教师输出由视频帧产生，不需要人工场景标签。

#### 方法设计详解
输入为最多5张、间隔0.5秒的前视历史帧、自车状态和导航指令。Wan2.2-TI2V-5B初始化的视频Transformer与较窄的动作Transformer组成异构Mixture-of-Transformers，通过联合注意力同步去噪未来视频潜变量和8个自车位姿点，覆盖未来4秒。模型以条件流匹配训练；历史token只看历史，因此其键值可在去噪步间复用。

视觉专家用未来索引寄存器作为查询，读取主干若干层的视频未来状态与动作状态。DINO分支预测每帧15×26网格的patch特征，深度分支通过DPT头预测288×512度量深度。教师权重冻结，损失梯度回传至主干状态；主干不读取寄存器或预测结果，所以部署时可省掉专家。

训练分两阶段：先用视频流匹配和视觉损失训练80k步，再加入动作专家联合训练50k步；全局batch为512，学习率预热后固定。第一阶段可使用额外驾驶视频而不以未来轨迹作目标，第二阶段用NAVSIM轨迹学习规划。

#### 方法对比分析
传统WAM主要监督生成视频与轨迹输出，场景语义只由输出损失间接塑造；联合生成深度/几何的方法则监督预测结果，仍未必约束动作头实际使用的中间未来状态。DriveMoT的创新点是让视觉专家以寄存器查询直接读出该状态，并以冻结教师目标把稠密监督回传到视频和动作主干；骨干不读专家结果，因此训练后可完整删去旁路。相比把感知token作为策略输入，这种结构无需新增在线输入依赖。它适合在可取得连续驾驶视频、但缺少稠密人工标签的场景中训练规划表征；DINO偏空间语义，度量深度偏几何，两者接口相同，但实验显示简单叠加并无明显收益。

#### 实验分析（精简版）
在匹配NAVSIM训练条件下，NAVSIM-v2 navhard的DriveMoT-DINO得41.0 EPDMS，高于Base的39.9和对照PhysWAM的38.1；额外1000小时PAI视频后升至43.9。NAVSIM训练模型在HUGSIM无微调闭环模拟中的平均HD-Score从48.3升至50.2。结果覆盖开环、零样本迁移、模拟闭环和图像破坏测试。限制是只用前视相机、规划仍依赖日志轨迹，且没有真实车辆闭环验证。

#### 实用指南
作者报告的主干初始化为Wan2.2-TI2V-5B，视觉适配80k步、动作训练50k步，batch 512，推理用3步Euler采样。复现时要固定NAVSIM数据与两阶段预算，并分别比较Base、DINO、深度分支；PAI扩展需明确区分轨迹是否作为目标。将方法迁移到多相机或Autoware规划器时，应先对齐时间戳、相机标定与自车坐标系，并重新验证闭环表现。文中未说明代码开放状态。

#### 总结
核心思想：直接监督规划所用的未来状态

1. 从前视历史、车况和指令编码条件。
2. 视频与动作Transformer联合生成未来画面和轨迹。
3. 训练期寄存器专家读取未来状态，预测冻结教师的语义或深度。
4. 辅助梯度塑造主干，部署时移除视觉专家。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.12541v1)
- [arXiv](https://arxiv.org/abs/2612.12541v1)

---

<a id='2612.12589v1'></a>
## [RoboRAS: A Unified Calibration and Domain Randomization System for Zero-Shot Sim-to-Real](https://arxiv.org/abs/2612.12589v1)

**Authors:** Zengxiang Huang, Zhexiong Wang, Zhengyi Fang, Yuchen Bian, Hanbing Zhang, Qimai Yan, Guangxin Yang, Shengze Xu, Jianjie Chen, Haoyang Luo, Mingzhe Liu, Haifeng Zhang, Qiaozhi Wang

**Published:** 2026-12-08

**Categories:** cs.RO

**Abstract:**

Collecting real-world interaction data is expensive, limiting the scalability of robotic manipulation policies; synthesizing data at scale in simulation for zero-shot real-world transfer is a key path to overcoming this bottleneck. However, real robots and simulators suffer from simultaneous kinematic, sensing, and control mismatches, and existing work lacks an end-to-end Real-to-Sim-to-Real (R2S2R) pipeline connecting calibration with domain randomization (DR). To address this gap, we present RoboRAS (Robot Reality-Alignment System), a unified cross-embodiment R2S2R calibration and posterior-driven DR system requiring no external metrology -- relying solely on onboard sensors and low-cost calibration boards. In calibration, RoboRAS performs robust MAP estimation on a product manifold with second-moment covariance calibration to eliminate posterior collapse. In transfer, we introduce Sim-Admissible Equivalent Projection (SAEP) to optimally map the high-dimensional calibrated posterior onto simulator-tunable parameters, yielding a tuning-free joint DR distribution and theoretical bounds linking calibration error to real-world transfer success. Across dual-arm, wheeled-arm, and humanoid platforms, RoboRAS cuts reprojection error by up to 84% over open-source tools, reduces closed-loop 3D tracking error by nearly an order of magnitude, and restores 90% confidence coverage from <2% to 93.3% overall. The resulting DR achieves 88% zero-shot manipulation success, outperforming hand-tuned DR and other baselines.

### 论文解读

#### 摘要翻译
RoboRAS用机载传感器和低成本标定板联合处理机器人几何、相机与控制失配。它区分独立测量噪声和姿态级共享偏差，再把校准后验投影到仿真可调参数，形成域随机化分布。作者在三类机器人上验证标定，并在真实抓放任务取得88%零样本成功率。

#### 方法动机分析
传统标定常给点估计，域随机化依赖人工试调。若把共享姿态误差的大量角点当独立观测，后验会虚假收缩。作者假设自采视觉与运动数据足以估计主要可校准误差，且需单独建模姿态级、轨迹级相关误差。

#### 方法设计详解
输入是多姿态标定板图像、关节命令及激励轨迹。静态子图在流形上拟合运动链与相机；动态子图估计命令预滤波延迟和伺服动力学。鲁棒MAP给出点估计，单应残差估计像素噪声，跨姿态二阶矩估计共享偏差，再以留出姿态校准尺度；动态协方差按轨迹段jackknife。之后将参数分成仿真可调θ与硬件固定ψ。SAEP对双向工作空间样本做加权最小二乘，把ψ中可由θ补偿的部分折入θ后验并保留交叉协方差；相机不可映射残差成为相机扰动。最后按联合后验采样训练，每个episode固定一组参数，并用仿真成功率构造迁移下界。训练策略使用ACT；域随机化尺度取γ=1，每个episode固定联合参数样本。论文未报告策略推理延迟或硬件部署计算预算。

#### 方法对比分析
相较手眼或分阶段标定，RoboRAS把相机、全链几何与控制放进同一接口，并区分独立噪声和姿态共享误差。其创新贡献是把可校准协方差作为DR来源；相较独立噪声后验及直接截断，Godambe协方差避免置信度塌缩，SAEP补偿仿真不可调的硬件差异。适合能采集标定板和激励数据、已有仿真模型的机器人团队。

#### 实验分析（精简版）
实验覆盖Piper、Luna、RP1三类平台。四组留出校准中，普通独立噪声后验的90%置信覆盖率仅0–1.7%，RoboRAS达到87.5–98.3%，合并为93.3%。真实Piper抓放每种设置100次，RoboRAS成功率88%，高于无DR的74%、手调DR的59%及16维直接截断的76%。限制是实机迁移仅在Piper的单一抓放任务验证；作者将真实尺度扫描、姿态数量收敛和更充分的覆盖率测试列为未来工作。

#### 实用指南
论文提供 Roboparty/RoboRAS 代码。复现需准备多姿态图像、关节激励数据和可标记可调参数的仿真模型，并检查部署与标定工作空间是否相近。可借鉴于车辆偏差建模，但论文没有自动驾驶验证。

#### 总结
用可信校准后验定义仿真随机化

1. 采图像和轨迹，联合辨识几何、相机与控制。
2. 分开独立噪声和共享偏差，校准后验。
3. 用SAEP投影到仿真参数，采样训练并实机验证。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.12589v1)
- [arXiv](https://arxiv.org/abs/2612.12589v1)

---

