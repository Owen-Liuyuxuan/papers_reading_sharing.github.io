time: 20261229

# Arxiv Computer Vision Papers - 2026-12-29

## Executive Summary

## 执行摘要：2026年12月29日计算机视觉论文

这批论文呈现出三条交汇趋势：视觉模型正从单帧识别走向带记忆的时序理解；机器人研究把几何、触觉和动作反馈纳入闭环；基础模型则通过更明确的空间表示或计算路由，提升精度与效率。多篇工作报告了基准提升，但多数仍以仿真或离线评测为主，真机泛化和跨数据集验证仍是关键问题。

**值得关注的工作**包括 PointmapVLA、E5prit 和 REGAIN。PointmapVLA把机器人中心点图与三维空间问答加入 VLA 预训练，在多个模拟基准和小规模真机任务上取得较强结果，展示了显式度量几何如何服务操作。E5prit用统一的4D状态和物理合同，在动作前预测筛查、动作后检查，并将失败经验写回技能库，兼顾机器人执行与经验积累。REGAIN则补上可靠性评测中的重要缺口：它同时衡量失败检测、局部修复和最终任务完成，并指出修复成功不代表任务恢复，干预也可能伤害原本可成功的运行。

**新兴方向与技术**主要有：

- **空间与时间记忆**：Scene-SSM将 LiDAR 证据写入世界坐标网格；3DPoV用视频点轨迹和 patch 排序提升跨视角特征一致性。
- **接触感知操作**：DexTacMimic把触觉从即时动作修正扩展到阶段估计和子目标预测，面向遮挡与滑移下的长时程操作。
- **可检验的机器人闭环**：E5prit与REGAIN都强调预测、监测和执行结果之间的对应关系，为分析失败来源提供更清晰的框架。
- **几何与算力协同**：Auto-6DPose并行保留精细匹配和弱几何线索；PrefillViT先做全局语义判断，再选择性细化高分辨率区域。
- **方向鲁棒的点云表征**：GOLD尝试在不依赖重力方向的条件下完成 LiDAR 地点识别，适用于姿态不确定的扫描场景。

**建议优先阅读全文**：

1. **E5prit**：适合关注机器人世界模型、程序化控制和持续改进的研究者；其合同机制与消融结果值得细读。
2. **REGAIN**：适合研究机器人可靠性、故障恢复和评测基准的读者；配对设计能区分检测、修复与交接续行的影响。
3. **PointmapVLA**：适合关注 VLA 扩展、三维输入和机器人预训练的读者；需重点查看标定依赖及真机测试规模。
4. **Scene-SSM**：适合从事流式感知或 LiDAR 分割的读者；远距离指标提升明显，但目前仅验证单一数据集和骨干。
5. **DexTacMimic**：适合研究灵巧操作与触觉反馈的读者；其层级触觉记忆有启发性，实体机器人验证仍待补充。

---

## Table of Contents

1. [Giving LLM Agents a Body: Zero-Shot Whole-Body Operation of Humanoid Robots](#2612.43096v1)
2. [E5prit: Explore, Envision, Execute, Evaluate, and Evolve in 4D for Robot-Use Agents](#2612.43366v1)
3. [PointmapVLA: Scaling Robot Learning with Robot-Centric Pointmaps](#2612.43639v1)
4. [DexTacMimic: Toward Long-Horizon Dexterous Manipulation via Touch World Modeling](#2612.43260v1)
5. [REGAIN: Understanding Failure Handling in Robot Foundation Models](#2612.43849v1)
6. [Scene-SSM: A World-Anchored State Space Memory for Streaming LiDAR Semantic Segmentation](#2612.43317v1)
7. [Auto-6DPose: Zero-Shot Object Pose Estimation across Views and Modalities](#2612.43193v1)
8. [PrefillViT: Understand Globally, Refine Selectively](#2612.43642v1)
9. [GOLD: Gravity-Free, Orientation-Invariant LiDAR Place Recognition with Utonia-Distilled Features](#2612.43654v1)
10. [3DPoV: Improving 3D understanding via Patch Ordering on Videos](#2612.43730v1)

---

## Papers

<a id='2612.43096v1'></a>
## [Giving LLM Agents a Body: Zero-Shot Whole-Body Operation of Humanoid Robots](https://arxiv.org/abs/2612.43096v1)

**Authors:** Yan Gong, Zheng Chu, Hari Mohan Pandey, Jingrui Hou

**Published:** 2026-12-27

**Categories:** cs.RO

**Abstract:**

LLM agents such as Codex and OpenCode live in the world of software. We extend them into the physical world by giving them a body. An off-the-shelf command-line (CLI) agent can then operate a full humanoid robot: it walks, squats, and uses both hands to finish household tasks, with no robot training and no task-specific code. What makes this possible is Agent2Body, an operating platform between the agent and a whole-body controller. It offers short commands that move the whole body, images and distances on demand, and a receipt after every motion that says how far the robot moved, what is still missing, and what the fingers feel. On all 234 tasks of the LocoManiLab benchmark, GPT-6.3 Astra, running in the Codex CLI agent, solves 163 tasks, against 129 for XR-1, the best vision-language-action (VLA) model. When the tasks change from seen to unseen, the success rate of XR-1 falls from 86.0% to 33.3%, while the agent stays level, at 70.0% and 68.3%. The agent also solves 49 of the 76 unseen tasks that none of the four VLAs can do, and 113 of its 163 successes include at least one correction that it made by itself. Agent2Body works with three language models and two agent programs, including an open-weight model that runs entirely on local hardware. Agents made for software can thus work in the physical world, and the robot improves as they do.

### 论文解读

#### 摘要翻译
作者提出 Agent2Body，让现成命令行语言模型 agent 操作人形机器人。agent 可控制双手、手指、行走和姿态，按需查看相机图像与三维距离，并在每次动作后读取位移、剩余误差、关节限制和手指阻力。它无需机器人训练或任务专用程序。在 LocoManiLab 的 234 项仿真任务中，Astra 完成 163 项，超过最佳对比 VLA 的 129 项；面对同房间新任务时，Astra 的成功率基本持平，而 VLA 明显下降。

#### 方法动机分析
演示训练的 VLA 往往擅长训练过的动作，但遇到新组合就需要额外数据；通用语言 agent 已能理解长指令、分解步骤并根据命令输出纠错，却缺少稳定控制机器人身体的入口。论文的核心假设是：把控制能力、视觉与距离、动作结果做成语言 agent 易用的闭环接口，就能将其已有的常识和规划能力转成零样本操作。任务决策留给 agent，平台不内置抓取策略或任务流程。

#### 方法设计详解
输入是一句任务指令、统一的操作指南和当前回合历史。冻结的语言模型逐步发出短命令，Agent2Body 执行后返回图像与回执，再进入下一轮。第一，Act 支持手指或手部三维目标、开合抓取、双手协同、行走、转身、侧移、下蹲和弯身；目标误差驱动受限的逐步移动。第二，SONIC 以 50 Hz 接收控制信号，负责平衡、迈步和关节跟踪，让 agent 按意图发命令而不直接控制每个关节。第三，See 在动作前中后提供头部相机图像，也能查看历史帧；RGB-D 时把像素与深度变为以脚间中点为基准的三维点，纯 RGB 时 agent 通过指尖位置、分步试探和视差估距。第四，Feel 报告实际移动量、目标剩余差、停止原因和关节限位；手指相对空手闭合角的偏差充当粗略接触信号。第五，agent 比较新旧观测，自行确认成功、换姿态、移动躯干或腿部、继续操作和纠错。动作结束并不代表任务完成，任务是否完成由 agent 根据证据判断。

#### 方法对比分析
本质区别是操作权的位置不同：常见 VLA 将图像和指令映射到训练过的动作；部分语言机器人系统从固定技能中选择、生成控制程序或调用运动规划器。Agent2Body 将语言 agent 放到更直接的操作层，让它决定手指落点、身体移动和每一步是否重试。平台不含任务知识，因此更换任务或底座模型不需改任务代码；代价是更依赖模型的空间判断、操作指南质量和回执设计。该思路适合步骤可由视觉和本体反馈检查的多阶段操作，不等同于有安全保证的自主控制器。

#### 实验分析（精简版）
实验在 MuJoCo 中的 Unitree G1 基准上进行，含 100 个已见任务、123 个同场景未见任务和 11 个新场景任务。每种方法从相同初始状态出发，每任务一次尝试，控制步数最多为默认值的 12 倍，且须在 30 分钟内完成。Astra 总体成功率为 69.7%（163/234），XR-1 为 55.1%（129/234）；未见任务上分别为 68.3%（84/123）和 33.3%（41/123）。组合任务优势更明显。局限是所有结果均来自仿真，未展示实体机器人验证；单一基准也不能证明复杂现实环境中的安全性或泛化。

#### 实用指南
论文报告代码位于 [Agent2Body GitHub 仓库](https://github.com/yangong23/Agent2Body)，但没有说明许可证。复现时需对齐基准初始状态、VLA checkpoint、统一操作指南、每任务独立会话、尝试次数和超时规则；agent 型方法使用最多推理强度，DeepSeek 实验在本地四张 H200 上运行。移植到真实机器人还需校验坐标标定和接触信号，并增加独立于语言模型的速度、力、碰撞边界与急停。论文没有报告真实硬件结果。

#### 总结
核心思想：给语言agent可反馈的全身接口
1. 读懂指令，确定当前目标。
2. 通过短命令让底层控制器运动。
3. 查看图像与回执，判断进展和接触。
4. 继续、纠错或确认完成。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.43096v1)
- [arXiv](https://arxiv.org/abs/2612.43096v1)

---

<a id='2612.43366v1'></a>
## [E5prit: Explore, Envision, Execute, Evaluate, and Evolve in 4D for Robot-Use Agents](https://arxiv.org/abs/2612.43366v1)

**Authors:** Lingwei Dang, Yang Liu, Hanzhang Tu, Tianshun Han, Zhenhao Zhang, Zhanfeng Liao, Rong Zhang, Hongwen Zhang, Yuxiang Zhang, Wenbin Ning, Kaida Shi, Pang Xiao, Yibin Zhou, Wei Min, Yebin Liu, Qingyao Wu

**Published:** 2026-12-27

**Categories:** cs.RO

**Abstract:**

Robot-use agents (RUAs) express task knowledge as editable programs, but they lack a reliable way to anticipate and verify the physical consequences of their actions. As a result, they either keep a large language model (LLM) in the loop throughout execution, which is costly, or deploy frozen programs that can recover only from failures foreseen in advance. We argue that an agent should think only when its program can no longer proceed reliably, which requires evaluating each action both before and after execution. The key challenge is to establish a unified 4D physical representation in which the predicted and the actual outcomes can be evaluated under the same physical criteria. We present E5prit, a 4D-aware RUA framework that addresses this challenge with a 4D world action model (WAM). The 4D WAM jointly generates an action and predicts the resulting 4D state of the scene, in the same metric space as the actual state reached after execution. On this shared representation, we define the 4D contract, a set of physical criteria that each step of the program must satisfy. A Critic checks the contract on the predicted outcome before execution and on the actual outcome afterward, which allows the agent to reject actions likely to fail and to identify both execution failures and prediction errors. The LLM is thus invoked only when the program cannot resolve a violation on its own. These violations further drive recursive self-improvement (RSI), through which E5prit turns the experience gained from task execution into reusable skills and knowledge across episodes and tasks. Both with and without RSI, E5prit achieves state-of-the-art performance on RoboDojo. Project page: https://e5prit.github.io.

### 论文解读

#### 摘要翻译
机器人使用代理把任务写成可编辑程序，却难以提前判断动作的物理后果。每步让大语言模型参与成本高，冻结代码又只能恢复预想故障。E5prit用统一的度量4D状态表示预测与实测：世界动作模型同时生成动作和场景未来，Critic用同一物理合同在动作前筛查、动作后验收；程序无法恢复时才调用大模型，递归改进再把经验固化成技能。作者在RoboDojo报告有练习、无练习的领先结果。

#### 方法动机分析
目标是让机器人只在程序无法可靠前进时才“思考”。动作后才发现滑落或倾倒，干预已经太迟；几何预检只看可达和碰撞，不能说明释放后物体是否稳定；像素预测也不便直接表达米制距离和支撑关系。作者假设，把预测与测量映射到同一度量4D场景状态，就能用相同条件判断动作前景和执行结果，并从两者分歧定位问题。

#### 方法设计详解
输入为多视角RGB、指令和本体状态。冻结的π4骨干提供图像特征，4D几何自编码器将图像块编码成三维位置、内容与运动潜变量，可解码外观、局部几何和位移。轻量4D世界动作模型聚合夹爪附近的场景token作为上下文；动作Transformer结合冻结视觉语言模型和机器人状态，通过rectified flow生成动作段。点响应头再结合夹爪正向运动学预测场景点的未来三维位移，形成可检查的状态序列。

程序按“探索、预测、执行、复核、演化”工作。合同由有容差和持续时间的度量关系组成，并跨步骤保留。Critic先检查预测：违约就改用几何运动原语；通过时仍比较WAM与原语的历史可靠度。执行后再用同一合同检查实况。程序恢复先处理故障，只有恢复用尽仍违约才调用LLM。RSI把状态、动作和前后判定差异写入轨迹，诊断模型错误、技能/程序不足或合同缺项；候选程序经练习和独立验证后进入五层经验库。

#### 方法对比分析
相较端到端策略，E5prit保留可编辑的任务代码；相较每步调用LLM，它由合同处理常规判断；相较事后监控，它能在执行前筛动作；相较只预测未来的WAM，它把预测转成执行判据。创新贡献在于共享度量4D状态，让单回合控制和跨回合学习使用同一组物理关系。RSI更适合重复任务，新任务和意外变化仍可受益于在线编程。

#### 实验分析（精简版）
RoboDojo官方模拟评测覆盖34项任务、46种条件，按四个维度宏平均。标准agent track中，E5prit-RUA score为95.68，高于HERON-WorldRUA的85.87；练习后的非标准规则组中，RSI为94.78，高于HexaShell的89.80，两组条件不同。测试布局每回合平均时间由800秒降至120秒，LLM调用episode占比由100%降至1.8%。消融显示经验库、规则状态和WAM逐步提升六项接触丰富任务表现。限制是未做实体机器人验证，多物体同时运动仍难。

#### 实用指南
4D GAE和WAM用RoboTwin 2.0、VLABench、LIBERO-Plus及RoboDojo公开演示训练，评测时冻结；机器人状态与动作按平台适配。复现时要校准多视角几何和对象身份，实现合同的持续违约规则，并记录预测/实测轨迹。附录给出RUA代码节选和项目主页，但PDF未列明确代码仓库；训练轮数、batch size及硬件配置也未报告。可迁移的是合同驱动闭环与失败诊断结构，具体模型和安全容差需重新验证。

#### 总结
核心思想：用4D合同检验动作
1. 观测编码为度量4D状态，并为步骤定义合同。
2. 预测动作后果，筛选后执行并复查真实状态。
3. 归因失败、验证修订，把有效程序写回经验库。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.43366v1)
- [arXiv](https://arxiv.org/abs/2612.43366v1)

---

<a id='2612.43639v1'></a>
## [PointmapVLA: Scaling Robot Learning with Robot-Centric Pointmaps](https://arxiv.org/abs/2612.43639v1)

**Authors:** Dongyoon Hwang, Dongjin Kim, Byungkun Lee, Kyungmin Lee, Dohyun Lee, Hojoon Lee, Minho Park, Jaegul Choo

**Published:** 2026-12-27

**Categories:** cs.RO, cs.CV, cs.LG

**Abstract:**

Vision-language-action models (VLAs) often struggle with precise manipulation because image observations do not directly provide the metric 3D geometry of the physical environment. We introduce PointmapVLA, the first VLA pretrained at scale with robot-centric pointmaps for joint 3D spatial understanding and robot control. Because pretrained VLM backbones lack a prior for interpreting pointmaps, we jointly pretrain on pointmap-augmented robot demonstrations and 3D spatial VQA, supervising 3D grounding, metric localization, and spatial relation reasoning alongside action prediction. To support this pretraining, we construct a pointmap-paired corpus of 210.3K robot demonstrations and 10.7M 3D spatial VQA examples. PointmapVLA achieves 99.0% on LIBERO, 92.4% on LIBERO-Plus, and 78.2% on RoboCasa, outperforming recent state-of-the-art VLAs and WAMs on LIBERO-Plus and RoboCasa. In real-world manipulation, it outperforms all compared baselines on every task, including under unseen target heights, lighting, and camera viewpoints. Project page: https://godnpeter.github.io/PointmapVLA-projectpage/

### 论文解读
#### 摘要翻译
视觉语言动作模型常依赖RGB图像，难以直接获得物理环境的米制三维结构，精细操作因此容易受视角和物体变化影响。PointmapVLA把机器人中心点图加入大规模VLA预训练，并结合机器人示范与三维空间问答，让模型同时学习空间理解和动作控制。训练数据含21.03万段机器人示范和1067万组三维问答。模型在LIBERO、LIBERO-Plus、RoboCasa达到99.0%、92.4%、78.2%，真实机械臂测试也优于所比较基线。

#### 方法动机分析
RGB中的深度和尺度需要模型自行推断；即使输入点图，原本只熟悉RGB的视觉语言骨干也未必知道如何解释坐标。作者的核心假设是：空间问答可直接教模型定位、估距和理解空间关系，机器人示范则把这些几何知识接到操作动作上。二者需要在训练中共同出现，才能让点图不只是额外输入，而成为可供控制使用的度量空间。

#### 方法设计详解
每个相机视图由RGB和像素对齐的XYZ点图组成。模型先用相机内参和深度反投影像素，再用外参变换到机器人基座坐标系，让多视角几何落在动作所用的统一参考系。RGB编码器与点图编码器分别提取特征，点图编码器由预训练RGB编码器初始化；对应图块特征相加后，与语言输入一起进入视觉语言骨干。第一阶段以共享的下一个词预测目标联合学习三维问答和FAST离散动作。第二阶段加入扩散Transformer动作专家，从噪声生成连续动作块，同时保留空间问答及离散动作监督。预训练共100K次更新，两阶段各50K，global batch size为368；真实推理用4步流积分生成动作块。

#### 方法对比分析
相较只在微调阶段加入几何的策略，PointmapVLA把点图作为预训练核心模态，并用显式空间问答弥补单靠动作标签监督几何理解的不足。它也将不同相机的点图变换到机器人基座坐标，而非让各视图保留各自坐标。消融结果中，未预训练时机器人坐标点图在RoboCasa为73.6%，高于相机坐标点图的71.2%和RGB的67.9%。适用重点是需要多视角对齐、尺度和位置精度的操作任务。

#### 实验分析（精简版）
LIBERO-Plus零样本成功率为92.4%，高于最强列出VLA基线的91.4%；RoboCasa为78.2%，高于SA-WAM的76.6%。真实机械臂在三类桌面任务的已见/未见条件平均成功率为77%/48%，Pose-VLA为52%/27%，每个任务条件各测试20次。移除点图后平均成功率降至22%/12%，说明模型确实利用几何输入。局限是实体测试规模较小，且依赖深度估计和相机标定；大幅标定误差会明显伤害表现。

#### 实用指南
论文称微调与评估代码、模型权重以及部分基准演示和深度/相机参数可用；预训练数据来自多个上游数据集，部分许可限制商业使用或再分发。复现需要生成米制点图、准确标定多相机到机器人基座，并保持RGB与点图像素对应。模拟使用真实深度和外参，真实实验用立体深度估计。迁移到移动操作可能受益于统一机体坐标；迁移到自动驾驶还需重新验证车体坐标、深度和动作目标，论文没有相关实验。

#### 总结
核心思想：让机器人在度量三维空间中学习
1. 多视角RGB与深度生成基座坐标点图。
2. 空间问答教模型理解位置关系，示范教模型动作。
3. 连续动作专家把几何理解转成操作控制。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.43639v1)
- [arXiv](https://arxiv.org/abs/2612.43639v1)

---

<a id='2612.43260v1'></a>
## [DexTacMimic: Toward Long-Horizon Dexterous Manipulation via Touch World Modeling](https://arxiv.org/abs/2612.43260v1)

**Authors:** Yibiao Hu, Haoyu Zhao, Xudong Wang, Weiguang Zhao, Xun Xu, Ziyi Ye, Hong Han, Zuxuan Wu, Shuicheng Yan

**Published:** 2026-12-27

**Categories:** cs.RO, cs.AI

**Abstract:**

Visuomotor imitation policies learn complex manipulation skills from demonstrations, yet they must infer grasp stability from images and proprioception. When the fingers obscure the object, a policy may miss the onset of slip and continue to the next stage after losing its grasp. Changes in fingertip forces can reveal slip before the object visibly moves, giving the hand time to respond. We present DexTacMimic, a visuotactile framework for long-horizon bimanual dexterous manipulation that uses touch to correct grasps and track task progress. The Visuotactile Action Policy adjusts wrist and finger commands at every control step using normal and shear forces at the palms and fingertips. To carry contact information across stages, a Hierarchical Touch World Model learns how actions change tactile readings, proprioception, and visual features. Its upper levels estimate grasp stability and task progress from contact history and predict the next subgoal. On LiftTray under reduced friction, DexTacMimic raises task success by 16 percentage points over its vision-only counterpart. Across six DexMimicGen tasks under nominal conditions, reduced friction, and visual occlusion, DexTacMimic outperforms recurrent behavioral cloning on average (55.0% versus 51.9%). With synthetic occlusions added during training, overall success rises to 64.7% versus 59.7% for the augmented baseline. Project page: https://hybdxxw.github.io/DexTacMimic/

### 论文解读
#### 摘要翻译
视觉运动模仿能学复杂操作，但手指挡住物体或摩擦变化时，图像往往要等物体滑动后才暴露失稳。DexTacMimic把掌面和指尖触觉纳入双手长时程操作：策略逐步用法向、切向和剪切信息修正腕部与手指动作，分层触觉世界模型则追踪抓持、任务阶段并预测下个子目标。在六项 DexMimicGen 任务上，标准训练平均成功率为55.0%，高于视觉版和BC-RNN。

#### 方法动机分析
现有视觉模仿策略从可见后果推测接触，遇到遮挡时容易错过早期滑移；一次抓取失稳还会让后续数百步沿错误阶段继续。单纯快速触觉反馈只能纠正当前动作，难以维持跨阶段状态。作者的核心假设是：分布在掌面与指尖的接触力和剪切变化能更早提示物体是否仍被抓住，并能被压缩为较慢的阶段记忆，支撑遮挡下的状态估计与子目标预测。

#### 方法设计详解
输入是三路同步RGB、双臂本体感觉、12个触觉区和动作。每区记录接触、归一化法向力、切向力与受限剪切/法向比，最近三帧组成触觉历史。触觉先通过按分支独立的上下文门控；门初始接近关闭，使自由空间阶段维持干净的视觉运动行为，接触出现后再放大相关信号。

第一条分支是三级触觉世界模型：L1按动作预测下一步本体感觉、视觉特征和触觉，学习接触与滑移转移；L2汇总近期历史，估计视觉belief、任务阶段、抓持保持和滑移；L3预测跨阶段的末端姿态及视觉latent子目标。逐层变慢的GRU记忆连接瞬时接触与长时任务进度。第二条分支执行动作：相机可见时采用实时视觉特征，遮挡时切换到L2重建belief，再融合本体感觉与门控触觉，送入两层LSTM。层级上下文经分离梯度后以零初始化残差FiLM调制动作状态，线性头输出双手腕部和手指命令。联合目标包含下一步传感预测、阶段/遮挡belief/子目标监督和动作模仿；stop-gradient隔开世界模型与策略梯度，降低辅助预测损伤视觉控制的风险。

#### 方法对比分析
与BC-RNN相比，方法在动作闭环中直接读取触觉，而非等待视觉后果；与只用快速触觉修正局部动作块的方法相比，它还把接触信息送入慢速阶段估计和跨阶段规划。论文指出TacMimic虽用触觉训练世界模型和评价器，但部署策略不以实时触觉反应。这里的贡献是传感器空间的分层接触建模和梯度隔离策略，适合接触丰富且存在遮挡、滑移的多阶段双手任务。

#### 实验分析（精简版）
六个DexMimicGen任务每项评估50个留出episode，报告固定训练seed；扰动包括摩擦降至0.55倍和三段50步相机遮挡。标准设置平均成功率为55.0%，BC-RNN为51.9%，视觉版为53.7%；LiftTray摩擦变化时分别为90%、52%和74%。遮挡增强训练后总体成功率为64.7%，BC-RNN为59.7%，遮挡条件均值为51.0%。负控显示归零或打乱指垫触觉会降低多种设置表现。证据来自DexMimicGen模拟评测和成对轨迹；论文未报告实体机器人验证，也只给出固定训练seed。

#### 实用指南
复现可从作者报告的配置起步：AdamW训练30万步，batch size 16、序列长度10，学习率由1e-4余弦衰减至1e-5；每区力值上限50 N，触觉dropout为0.10。论文列有项目页，但未明确代码是否公开。迁移到不同手型需重做触觉分区与力标定，并验证低力接触、遮挡分布和阶段标签；进入真机前还需补充多seed和模拟到现实对照。其层级belief思路可启发其他部分可观测任务，但自动驾驶没有对应的触觉操控信号，直接迁移有限。

#### 总结
核心思想：触觉贯通接触与任务阶段
1. 编码多视角图像、本体感觉与多区触觉。
2. 从瞬时滑移逐层估计阶段belief和下个子目标。
3. 以门控触觉和层级上下文闭环输出双手动作。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.43260v1)
- [arXiv](https://arxiv.org/abs/2612.43260v1)

---

<a id='2612.43849v1'></a>
## [REGAIN: Understanding Failure Handling in Robot Foundation Models](https://arxiv.org/abs/2612.43849v1)

**Authors:** Jiajun Liu, Yifan Chen, Mingkang Zhang, Yangming Xiong, Heyang Li, Chenyu Zhang, Haozhe Lou, Weili Fu, Chuxi Xu, Liu Cao, Ruoqu Chen, Sicheng He, Jinyi Bai, Caiyun Liu, Yiming Li, Mengdi Xu

**Published:** 2026-12-27

**Categories:** cs.RO

**Abstract:**

Failure detection and correction are essential for reliable robot foundation models, yet how these capabilities jointly affect task completion remains insufficiently understood. Existing benchmarks evaluate recovery in isolation, rarely assess detection during execution, and often rely on injected rather than policy-induced failures. We introduce REGAIN, a unified framework built on 12,368 Y-shaped failure-recovery records from nine source policies across 38 manipulation tasks in four simulators. Each record pairs a failed continuation with a corrective trajectory from the same state. The annotations span 11 failure types and seven recovery capabilities. REGAIN evaluates the full failure-handling loop through streaming failure detection, state-conditioned stage recovery, and online task rescue. High episode-level accuracy does not ensure timely alarms, and recovery degrades under real-time constraints. GPT-6 Astra, the strongest recovery agent, repairs only 33.1% of 750 failures. After handoff, the source policy completes only 37.8% of the 193 tasks that still require action. In paired online trials, switching to a dedicated recovery policy can reduce overall task success by disrupting otherwise successful runs. Experiments on single- and dual-arm Franka robots show close agreement with simulation in monitor rankings and Astra's recovery capability profile, supporting replayable simulation as a sound proxy for studying failure handling. Project page: https://regain-robotics.github.io/

### 论文解读
#### 摘要翻译
机器人基础模型必须发现执行偏差、及时介入并恢复任务，但以往评测多把恢复孤立出来，未考察在线发现，也常依赖人为注入故障。REGAIN 汇集四个仿真平台、38 项操作任务和九种源策略产生的 12,368 条失败—纠正记录，统一考察报警、定点修复与在线任务救援。结果显示，局部修好了也不保证任务完成，干预甚至会破坏原本能成功的执行。

#### 方法动机分析
机器人动作会改变环境：抓取滑脱、碰撞或物体掉落后，后续状态已不同于策略预期。只测恢复器在已知失败状态能否修复，回答不了监测器能否及时报警；只统计修复，也回答不了源策略能否接手并完成任务。作者的核心假设是，可靠性应沿完整闭环衡量，并在同一失败状态上配对比较不同纠正行为。真实机器人难以重复自然发生的策略失败，因此可重放仿真适合控制状态变量，再用硬件检查关键排序和能力轮廓。

#### 方法设计详解
REGAIN 的输入是任务指令、源策略执行轨迹和多视角状态，输出是可重放的配对失败记录及三项评测结果。处理流程将一条记录组织成 Y 形：指令和失败前历史共享，源策略失败续行与验证过的纠正轨迹从同一状态分开。人工标出最早可见错误、错误类别、受影响阶段及恢复所需能力；记录再扩展背景和 embodiment 变化，并按源轨迹家族划分数据，避免同一失败的变体跨训练与测试。

评估分三步。第一，流式检测器仅看到当前及之前的观测，记录首次报警时间和查询延迟。时间加权准确率 TWA 同时考虑漏报、误报和报警偏离错误起点的距离，默认时间尺度 15 秒、误报权重 0.25。第二，七种恢复方案在相同重放状态和控制预算下尝试满足案例特定的阶段目标；目标需连续保持 0.2 秒才算修复，并另记交还源策略后的任务结果。第三，在线救援在同初态、同策略种子下配对比较无干预与可干预运行，区分“救援”（原本失败、干预后成功）和“伤害”（原本成功、干预后失败），统计净完成率变化。

#### 方法对比分析
与从人工注入故障开始的恢复基准相比，REGAIN 关注源策略自然产生的错误；与只看固定状态局部修复的基准相比，它增加了流式报警和完整任务成败。相同状态的 Y 形配对让恢复方法更可比，三轨道又能区分错误来自检测时机、修复能力还是交接续行。代价是基准依赖人工标注和可验证纠正轨迹，覆盖不到无成功修复路径的不可逆故障。

#### 实验分析（精简版）
检测实验比较 1,000 条干净轨迹及 500 条背景随机重放。Qwen3.5-0.8B 经 FailSafe 微调后 TWA 为 69.99%，基线 45.98%，平均查询延迟约 114 ms；随机背景下得分仍低于干净背景。Astra 在 750 个固定状态案例中修复 248 个（33.1%）。修复后仍需执行的 193 个任务里，源策略只完成 73 个（37.8%）。Franka 上监测器排序与仿真相关 ρ=0.755，能力轮廓相关 ρ=0.775。硬件实验验证的是监测排序和阶段恢复轮廓，在线干预增益跨机器人迁移仍未证实。

#### 实用指南
论文提供项目主页，但正文没有明确说明完整代码与权重的开放范围。复现时需保留每个失败的共享前缀、标注 onset、失败状态、局部目标和源策略续行，并让纠正参考同时通过局部与原任务目标验证。关键协议包括家族级数据划分、15 秒 TWA 时间尺度、阶段目标持续 0.2 秒，以及配对 OFF/ON 试验。推理预算不可忽略：文中 Qwen3.5-0.8B FailSafe 平均约 114 ms，而部分 API 监测查询需数秒；Franka 源策略按单臂 15 Hz、双臂 10 Hz 运行。迁移到自动驾驶可借鉴报警时机和干预伤害统计，但必须重订安全目标与可恢复状态定义。

#### 总结
核心思想：评估完整失败处理闭环

1. 记录自然失败并锚定共享状态。
2. 分别测及时报警与定点修复。
3. 配对统计干预后救援、伤害和最终完成。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.43849v1)
- [arXiv](https://arxiv.org/abs/2612.43849v1)

---

<a id='2612.43317v1'></a>
## [Scene-SSM: A World-Anchored State Space Memory for Streaming LiDAR Semantic Segmentation](https://arxiv.org/abs/2612.43317v1)

**Authors:** Sheng-Wei Chan, Hsin-Jui Pan, Chun-Po Shen, Chia-Min Lin, Yung-Che Wang, Jen-Shiun Chiang

**Published:** 2026-12-27

**Categories:** cs.CV

**Abstract:**

LiDAR semantic segmentation networks usually label each scan independently, even though a vehicle observes the same scene many times as it drives. This independence is most harmful in distant and occluded regions, where a single scan contains only a few points. We present Scene-SSM, a lightweight memory that turns a frozen single-scan segmentation network into a streaming one. Scene-SSM maintains a sparse grid of state tokens anchored in world coordinates at five resolutions. For each incoming scan, every point first retrieves information from the stored cells around it through local attention, and the retrieved feature is added to the backbone feature through a zero-initialized residual. Only then is the scan written into the memory, where each cell updates its state with a gated linear recurrence. Because reading precedes writing and the residual starts at zero, the network with an empty memory is exactly the original backbone, so every improvement can be attributed to the memory. With only 0.21 M trainable parameters and 6.9 ms of additional latency per frame, Scene-SSM improves a frozen PTv3 from 67.35 to 70.83 mIoU on SemanticKITTI validation under a strict streaming protocol, and by 12.47 mIoU beyond 40 m. A controlled study of 14 design variants further shows that the gain comes mainly from accumulating evidence at the same locations over time, and that an update gate aware of the stored state is the key ingredient.

### 论文解读

#### 摘要翻译
Scene-SSM 为单帧 LiDAR 分割增加轻量时序记忆，让车辆反复看到的同一位置能够共享证据。它将状态存入世界坐标稀疏网格，当前帧先读取历史、融合特征并预测，再把本帧写回；空记忆时仍等同于原分割网络。在 SemanticKITTI 验证中，方法提升整体与远距离分割精度，同时只增加少量参数和逐帧耗时。

#### 方法动机分析
车载 LiDAR 连续扫描大量重叠，但常见单帧模型彼此独立，远处和被遮挡区域因点少而容易出错。固定窗口多帧融合会随窗口增长计算量，也限制可用历史；已有循环记忆常与分割网络一起改动，难以判断收益是否来自记忆。作者假设把状态固定在世界位置，就能在多帧间积累同一地点的稀疏证据，并通过插件式残差保留原模型能力。

#### 方法设计详解
输入当前点云和传感器位姿，冻结的 PTv3 提取逐点特征。位姿把点映射到统一世界坐标；五层稀疏网格分别以 0.25、0.5、1、2、4 米单元存储状态。每个点在各层查询所在单元周围 3×3×3 邻域，用局部注意力读取相关状态，并结合位置、证据量和陈旧程度打分；随后按由细到粗的 stick-breaking 权重融合多尺度结果。检索特征经零初始化投影作为残差加回原特征，送入冻结分类器。预测完成后，系统按单元聚合当前点特征，再用选择性状态空间递推更新记忆；门控同时看新观测、旧状态及二者差异。读在写之前发生，避免当前帧标签依赖自己的写入；没有历史时残差为零，恢复原模型输出。记忆裁掉距车 80 米以外的单元。

#### 方法对比分析
相较固定窗口聚合，Scene-SSM 保持递归状态，逐帧开销不随历史长度增长；相较需改解码器或骨干的记忆方案，它冻结 backbone 和分类器，更容易归因插件带来的变化。核心有效因素是同一世界位置的证据累积，以及能比较新旧状态的更新门。消融没有支持“必须按证据选择分辨率”或“尺度越粗遗忘越慢”等直觉；单层方案总体接近多层，但远场效果较弱。适用重点是连续序列中的 LiDAR 单帧标签任务。

#### 实验分析（精简版）
实验用 SemanticKITTI 序列 00–07、09–10 训练，序列 08 的 4,071 帧验证；每帧单次前向、不做测试时增强，每种配置训练一个 seed。冻结 PTv3 的 mIoU 从 67.35 提到 70.83，提升 3.48；40 米外从 38.51 提到 50.99，提升 12.47。14 个单 seed 设计变体中，状态感知门在对应基线上带来 0.58 mIoU。局限是只测一个数据集和骨干，且没有位姿噪声测试；标签也可能从小目标扩散到周边区域。

#### 实用指南
论文没有说明 Scene-SSM 项目代码的发布状态。复现设定包括 12 个训练 epoch、每段先用 6 帧预热记忆再监督 4 帧、学习率 2×10⁻⁴、batch size 1 并累积 2 步；训练约需单张 RTX 4090 运行 17 小时。实现依赖逐帧位姿，推理额外增加 6.9 ms/帧。迁移到机器人或自动驾驶 LiDAR 感知时，应先评估定位漂移、动态物体和记忆边界的影响；论文尚未证明跨数据集或实机效果。

#### 总结
核心思想：固定坐标汇聚时序证据
1. 冻结单帧网络，按位姿把扫描映射到世界网格。
2. 预测前读取邻域记忆，融合后输出当前标签。
3. 预测后更新单元状态，让后续帧复用历史观测。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.43317v1)
- [arXiv](https://arxiv.org/abs/2612.43317v1)

---

<a id='2612.43193v1'></a>
## [Auto-6DPose: Zero-Shot Object Pose Estimation across Views and Modalities](https://arxiv.org/abs/2612.43193v1)

**Authors:** Shouzhi Zhao, Cong Wang, Haoqiang Fan

**Published:** 2026-12-27

**Categories:** cs.CV

**Abstract:**

Zero-shot 6D object pose estimation is commonly split across separate systems tailored to RGB or RGB-D sensing, fixed camera setups, and low-resolution crops. Beyond this fragmentation lies a core correspondence trade-off: focusing search on top local peaks enables subpixel localization, yet discards weaker matches that are the only ones globally consistent in 3D under clutter or occlusion. We present Auto-6DPose, a single 853M-parameter estimator that handles RGB, grayscale, and RGB-D inputs, operates from one view to eight calibrated views or unregistered static scenes, and natively supports crop sizes from 256$\times$256 to 1024$\times$1024 without object-specific training. Over the same bidirectional 2D-3D correspondences, a dual-branch 128-slot search pairs 64 learned peak queries with 64 geometric groups sampled from the unpruned coarse distributions, followed by render-and-refine verification and gated alignment. Trained on over one million procedural CAD models and real scenes, Auto-6DPose sets a new state of the art on all four BOP-Classic-Core leaderboards, reaching 92.2% AP and 89.4% AR on RGB-D and 80.1% AP and 78.1% AR on RGB. It likewise ranks first under default detections and transfers zero-shot to BOP-Industrial RGB-D at 81.4% AP. Our implementation is available at https://github.com/ShouzhiZhao/Auto-6DPose.

### 论文解读

#### 摘要翻译
Auto-6DPose 面向 CAD 已知、测试物体未见过的 6D 位姿估计。一个 853M 参数模型可处理 RGB、灰度和 RGB-D，支持单视角至八个标定视角、静态未注册场景，以及 256 至 1024 像素裁剪。它把局部精细峰值和未剪枝的几何匹配结合起来，在 BOP 基准与工业数据上报告了有竞争力的零样本结果。

#### 方法动机分析
现实工作站可能只有单目 RGB，也可能有灰度工业相机、深度或多相机；遮挡和近似对称又让对应关系含糊。只沿最高分局部峰搜索，便于亚像素定位，却可能删掉唯一能在三维上解释全局形状的弱匹配；保留全部粗分布则不够精确。论文的核心假设是两种搜索互补，几何一致性可在后续阶段淘汰歧义。

#### 方法设计详解
输入是 CAD 网格、物体可见掩码、相机内参和图像/深度。系统按掩码裁剪并同步更新内参；共享 DINOv3 编码图像，卷积传感器金字塔补细节，CAD 表面则汇集局部形状与多个渲染视角的外观。四轮双向注意力把 512 个表面锚点与图像区域匹配，保留未匹配概率，并以由粗到细的局部搜索求亚像素峰和协方差。多视角时，用射线三角化、深度重投影及遮挡感知代价检查跨视角一致性。随后 128 个提案槽各分一半：学习查询从细化峰提出位姿，几何分组从完整粗分布采样，并按 CAD 与观测距离关系聚合匹配。两支共同进入三轮渲染与细化、对称感知验证和神经排序；最多四个候选再进行六步带门控的 Gauss–Newton 对齐。训练共 70,200 次 AdamW 更新，batch size 先为 64、后为 72；推理裁剪大小可选 256、384、512、768 或 1024。

#### 方法对比分析
相比只依赖模板/高分对应或只做几何分组的路线，本文的创新贡献是把两种候选生成机制放在同一匹配空间并共享验证器，以兼顾细定位和被遮挡时的弱线索。标定多视角信息进入对应验证阶段，既可联合已有掩码，也可恢复漏检视角的目标。该设计适合有 CAD 且传感配置多样的工业位姿任务，代价是大模型与较重的验证流程。

#### 实验分析（精简版）
BOP-Classic-Core 多检测器设置下，RGB-D 多视角检测 AP 为 92.2%，较 PoseLoop-Zero-MV 的 91.0% 高 1.2 个百分点；RGB-D 定位 AR 为 89.4%。固定 SPOT 检测器时，IC-BIN RGB 的 AP 从单视角 49.61% 升至多视角 72.18%，表明多视角融合本身有贡献。局限是 IC-BIN RGB 中 68.7% 已被提案覆盖的目标仍未选为正确 top-1；作者也指出细化在拥挤场景可能漂移。高分辨率收益是在合成场景上测得，尚不等于实体机器人效果。

#### 实用指南
论文称代码见 https://github.com/ShouzhiZhao/Auto-6DPose。复现或迁移需要 CAD、可见实例掩码和相机几何；灰度、RGB-D 缺失深度和多视角虽由同一模型覆盖，输入标定、尺度和遮挡仍需匹配任务。384 像素是低分辨率输入的稳妥起点；当原始图像真有细节时再尝试 512–1024。Fast 模式在部分设置更快，但拥挤场景准确率损失更大。机器人抓取、分拣可借用其多视角恢复思路，实际时延与成功率需在目标硬件和真实场景核验。

#### 总结
核心思想：保留弱匹配并联合几何验证

1. 编码图像与 CAD，建立双向对应。
2. 学习查询和几何分组并行提出位姿。
3. 多视角检查、渲染细化并门控选出结果。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.43193v1)
- [arXiv](https://arxiv.org/abs/2612.43193v1)

---

<a id='2612.43642v1'></a>
## [PrefillViT: Understand Globally, Refine Selectively](https://arxiv.org/abs/2612.43642v1)

**Authors:** Gaoxiang He, Bin Zhu, Bo Xie, Yi Chen, Xuanling Feng

**Published:** 2026-12-27

**Categories:** cs.CV

**Abstract:**

Deciding where high resolution pays off requires understanding the image, yet understanding itself consumes compute. We introduce \textbf{PrefillViT}, which decouples spatial resolution from semantic depth within one shared Vision Transformer. A full-depth coarse prefill pass uses $1/16$ of the dense attention pairs. It selects regions for refinement, caches context at every layer, and supplies final features elsewhere. A second pass refines the selected regions without recomputing unrefined tokens. Two findings emerge. First, \emph{semantic depth drives task-specific spatial allocation}. On the same COCO scenes, person and vehicle detectors have a mean refinement mask IoU of $0.231$ with full-depth routing, $0.429$ with half-depth routing, and $0.477$ when fine-tuning DVSP's CNN. In a separate token-matched comparison, PrefillViT leads DVSP with a frozen CNN by $2.18$--$2.44$ Box AP. Second, \emph{the value of reading coarse context varies across tasks, while write-back has little effect}. At fixed weights, omitting fine-to-coarse updates changes the primary metric by at most $0.5$ points across four tasks. Removing coarse context costs $7.61$ Box AP on COCO ($1.43$ after adaptation) and $0.23$ percentage points on ImageNet-1k with MAE-L. On EVA-02-B, PrefillViT at $1536^2$ gains $4.1$ $\mathrm{AP}_S$ and $1.2$ Box AP over dense $1024^2$ inference at similar detector latency. On EVA-02-L, it speeds up the detector $2.93\times$ before soft-NMS while retaining over $98\%$ of dense Box AP.

### 论文解读

#### 摘要翻译
高分辨率视觉模型需要先理解整幅图像，才能判断哪里值得增加分辨率，但全图细看本身很耗计算。PrefillViT让同一个Vision Transformer先以较粗网格完整运行，再只细化路由器选中的区域；第一遍留下的逐层上下文也供第二遍使用。作者发现，路由所用语义深度会影响模型针对人物或车辆分配细节；而在多项任务中，更新未细化区域的特征通常只带来很小变化。

#### 方法动机分析
统一缩小图像便宜，却会丢掉小目标所需的纹理；先密集运行再剪枝，又已支付了早期计算。依赖像素统计或独立CNN预选区域，决策未必掌握最终任务特征。论文的核心假设是：粗分辨率经过完整网络后已能形成足够的任务语义，判断哪里应细化；这些粗特征还能作为上下文留给细区域读取。

#### 方法设计详解
输入图像切成16像素细patch，再把相邻四块组成一个32像素父区域。第一遍由共享ViT完整处理全部父区域，并逐层缓存注意力键和值；末层父特征经轻量MLP得到路由分数。超过阈值的父区域拆成四个细patch，其余父特征直接保留。第二遍只为细patch计算新查询，让它们读取当前细特征和未拆分父区域的缓存；已细化位置不再重复使用父缓存。最后把粗、细特征放回规则网格，交给密集预测头。训练阶段用连续权重混合父子特征与缓存，并惩罚路由分数以鼓励稀疏；推理时再按阈值作离散选择。第一遍全深度计算同时服务于路由、粗位置输出和细查询上下文。

#### 方法对比分析
APT按图像局部统计选区域，DVSP依靠ViT外的CNN提前路由，CF-ViT在粗看后仍重新编码混合网格。PrefillViT把路由放到共享ViT的深层语义之后，并复用逐层缓存，重点节省未细化位置的重复计算。它适用于需要保留局部高分辨率、同时具有密集预测头的视觉任务；收益取决于粗路由质量和硬件上的稀疏执行效率。

#### 实验分析（精简版）
在COCO的EVA-02-B、1536²输入上，PrefillViT取得57.38 Box AP和40.64 AP_S，检测延迟72.0 ms；密集1024²基线为56.21 AP、36.51 AP_S和67.3 ms。也就是说，延迟略高时小目标指标增加4.13点，整体AP增加1.17点。相较密集1536²，它牺牲1.55 AP但约快一倍。固定权重消融中，移除粗上下文读取令AP下降7.61点，允许全量写回则比只读缓存低0.11点。结论受数据集、骨干、适配轮数和推理实现限制。

#### 实用指南
复现可从密集检查点微调；COCO默认1 epoch、batch 128或120、FP16，推理路由阈值为0.5。报告的延迟在TITAN RTX、batch 1、融合CuTe kernel上测得，且不含soft-NMS。论文覆盖检测、实例分割、语义分割和分类，但未说明代码是否公开。迁移到自动驾驶或机器人感知时，可优先验证远距离小目标召回、不同天气/场景下的路由稳定性，以及网格重建后的端到端延迟；这些应用尚未由本文实测。

#### 总结
核心思想：先全局理解再局部细化
1. 粗网格经过完整ViT，产生任务语义与逐层缓存。
2. 路由器挑选需要细节的父区域，只计算对应细patch。
3. 细patch读取粗上下文，粗位置复用原输出并恢复密集网格。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.43642v1)
- [arXiv](https://arxiv.org/abs/2612.43642v1)

---

<a id='2612.43654v1'></a>
## [GOLD: Gravity-Free, Orientation-Invariant LiDAR Place Recognition with Utonia-Distilled Features](https://arxiv.org/abs/2612.43654v1)

**Authors:** Simone Ferrari, Emanuele Giacomini, Luca Di Giammarino, Giorgio Grisetti

**Published:** 2026-12-27

**Categories:** cs.RO, cs.CV

**Abstract:**

LiDAR place recognition is mostly studied on road vehicles, where the sensor stays level. Handheld and aerial platforms and tilted mounts offer no such guarantee. The strongest methods, however, rely on bird's-eye views, range images, or networks trained on upright scans, and degrade already at a moderate tilt. We propose to learn the orientation invariance in the point features themselves, by distilling a 3D foundation model into a compact student whose input we rotate at random. The features of the foundation model transfer across sensors and scenes, but change with the orientation of the scan. The student learns to reproduce those of the upright scan from any orientation. The descriptors and the geometric verifier that we build on the student thus need no inertial unit and no ground plane. The verifier returns the six-degree-of-freedom relative pose. We train on a few KITTI sequences and evaluate zero-shot on single raw scans from handheld, aerial, and vehicle datasets. Within a session, our method, GOLD, is ahead of the strongest methods that assume a level sensor, on handheld and aerial platforms and on sensors with few beams. Its recall stays flat when we rotate the scans onto their side, where the released models that we tested collapse. GOLD runs online on a desktop GPU. We release code and weights.

### 论文解读
#### 摘要翻译
GOLD面向手持、无人机和倾斜安装的LiDAR地点识别。作者把3D基础模型在直立扫描上的判别特征蒸馏给小型学生，使其从任意朝向的单帧扫描恢复这些特征；再以全局检索和局部几何验证识别地点并估计六自由度位姿。系统不需要惯性单元或地面方向。

#### 方法动机分析
鸟瞰图、距离图和直立数据训练的点云网络都暗含重力方向，适合水平车载扫描，却难以应对手持摆动、无人机姿态变化和倾斜安装。用惯导校平需要额外输入，从扫描拟合地面会受墙面等伪平面影响；直接采用旋转等变结构或旋转增强，也可能损失区分能力。作者假设可以保留基础模型在直立场景中的判别力，同时训练学生从旋转与传感器采样变化后的扫描复现教师特征。

#### 方法设计详解
冻结的Utonia教师处理完整直立扫描，拼接五层编码器特征作为逐点目标。LitePT-S学生每个占用体素输出72维特征，输入为距离对数和由邻域协方差特征值导出的六类形状量，不使用法向、强度或高度。训练时随机遮束、限距、缩窄视场、丢点和遮挡方位，再旋转扫描并以5厘米体素重采样；同一点索引把学生输出与直立教师目标对齐，以五层余弦距离蒸馏。旋转采样中完整三维旋转占六成，绕竖直轴旋转和保持直立各占两成。

冻结学生后，训练两层MLP和64簇NetVLAD头，将点特征聚合为256维全局描述子。局部分支以一米网格点为关键点，在0.5米单元聚合特征，并按外半径1、2、4、8、16、32米划六个同心壳；只使用距离壳而不设角度区间，因此无需局部朝向。全局近邻和局部匹配核各给出25个候选，交错去重后验证前25个。双向近邻匹配经谱几何一致性筛选，再用加权Kabsch和三次ICP估位姿；系统按匹配一致性、点云重叠和自由空间可见性重排候选并输出置信度。学生蒸馏30轮约需单GPU 7小时，描述子头训练10轮约12小时。

#### 方法对比分析
相比要求扫描水平的鸟瞰或范围投影，GOLD在逐点特征中学习方向适应；相比只做全局检索，它用多尺度壳上下文生成局部对应并作几何验证。Newer College查询绕水平轴转90度时，GOLD的R@1为0.934；旋转增强并重排但不校平的BEVPlace++为0.343。使用真值竖直方向校平的BEVPlace++为0.922，说明GOLD接近理想校平对照而无需该输入。它适合方向不确定的原始单扫描地点识别，但不保证跨安装方向的稀疏传感器也能互认。

#### 实验分析（精简版）
测试覆盖手持、森林背包、车载、无人机和倾斜车载数据，主要按同一会话建库，另有一组HeLiPR跨会话测试。查询旋转30或90度时，GOLD各设置R@1相对原样最多变化0.031，其他测试的已发布学习模型在90度时普遍明显下降。原始扫描上，Newer College的AUC/R100为96.3/73.2%，Oxford森林为93.4/77.2%。但NTU水平数据库与垂直查询的跨传感器场景中，GOLD的AUC/R100仅20.1/0.5%；真实倾角测试也混有视角和行进方向变化。

#### 实用指南
作者称代码和权重已发布。复现需准备Utonia与LitePT-S、实现传感器掩码和随机旋转，并用KITTI序列03至10蒸馏和训练。论文在RTX 5090上报告完整KITTI库每查询中位149毫秒、HeLiPR Town03为84毫秒；需约8,576 MiB显存和每扫描1.3 MB存储，资源随数据库增长。作者未测手持或无人机嵌入式设备。迁移到机器人或自动驾驶前，应核对视场交集、点云稀疏度和地图存储预算。

#### 总结
核心思想：把旋转适应学进点特征
1. 随机变换扫描，蒸馏直立教师特征。
2. 聚合全局描述子与同心壳上下文，生成候选。
3. 几何验证和位姿细化，输出地点与位姿。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.43654v1)
- [arXiv](https://arxiv.org/abs/2612.43654v1)

---

<a id='2612.43730v1'></a>
## [3DPoV: Improving 3D understanding via Patch Ordering on Videos](https://arxiv.org/abs/2612.43730v1)

**Authors:** Ioana Simion, Mohammadreza Salehi, Shashanka Venkataramanan, Cees G. M. Snoek, Yuki M Asano

**Published:** 2026-12-27

**Categories:** cs.CV, cs.LG

**Abstract:**

Visual foundation models have achieved remarkable progress in scale and versatility, yet understanding the 3D world remains a fundamental challenge. While 2D images contain cues about 3D structure that humans readily interpret, deep models often fail to exploit them, underperforming on tasks such as multiview semantic consistency--crucial for applications including robotics and autonomous driving. We propose a self-supervised approach to enhance the 3D understanding of vision foundation models by (i) introducing a temporal nearest-neighbor consistency loss that finds corresponding points across video frames and enforces consistency between their nearest neighbors, (ii) incorporating reference-guided ordering that requires patch-level features to be not only expressive but also consistently aligned, and (iii) constructing a mixture of video datasets tailored to these objectives, thereby leveraging rich 3D information. Our method, 3DPoV, achieves state-of-the-art performance in keypoint matching under viewpoint variation, as well as in depth and surface normal estimation, and consistently improves a diverse set of backbones, including DINOv3. Code is available at https://github.com/Ioana-Simion/3DPoV.

### 论文解读

#### 摘要翻译
视觉基础模型虽然通用性不断增强，却仍难以从二维图像中稳定理解三维结构，尤其在视角变化时，多视图语义对应会明显变差。3DPoV利用视频中的点轨迹和参考 patch 排序来微调视觉特征，使同一位置在不同帧中保持相近的相对相似度结构。作者在关键点匹配、深度与表面法线任务上报告了改进，并展示了对多个 DINO 系列骨干的适配。

#### 方法动机分析
静态图像或邻近帧训练容易把颜色、纹理和语义学好，却没有保证不同视角中的同一物体部位仍能对应。TimeTuning、MoSiC侧重跨帧传播语义分组，NeCo虽使用 patch 排序，却依赖同一图像的重叠裁剪。3DPoV的假设是：视频跟踪提供同一空间点的跨视角轨迹；若模型在这些点上维持相对于公共参考 patch 的排序，就能获得更稳的空间描述，而不必硬性拉近全部特征向量。

#### 方法设计详解
输入是视频帧。首先在首帧规则网格上初始化 CoTrackerV3，得到点轨迹与可见性；学生网络编码各帧，EMA 教师编码首帧作为稳定锚点。方法沿轨迹从特征图采样对应 patch 序列，并从 batch 中其他视频及当前视频非锚帧构造参考特征。每个 query patch 与参考 patch 计算余弦距离，再由可微排序变成软排列矩阵。学生未来帧的排列分布以交叉熵对齐教师锚帧；两端均可见的点权重较高，遮挡和追踪失败区域权重较低，最后对帧和参考取平均。训练数据混合 CO3D、DL3DV 与 YouTube-VOS。主文实验微调 Transformer 的第 10、11 块，其余冻结；视频设置为 4 帧、间隔 4 帧，batch size 32，输入 224×224，作者报告约 5 小时在 4 张 A100 上完成微调。排序关注相似关系的次序，因此比直接要求特征距离相等更能表达跨视角关系。

#### 方法对比分析
相较语义传播方法，3DPoV直接训练跟踪 patch 的空间对应结构；相较静态图像排序，它在完整视频帧上使用点轨迹和固定时间锚点。与直接匹配特征相比，排序损失允许参考 patch 的相对次序改变，同时通过可见性权重减弱不可靠点。作者把它设计成骨干无关的后训练策略，但实验证据集中在 DINOv1、DINOv2-register 和 DINOv3，不能据此断言任意 dense 特征模型都同样受益。

#### 实验分析（精简版）
在 SPair-71k 的 DINOv2-register 对照中，关键点 All recall 从 53.47 提升到 55.40；小、中、大视角分组也分别提高到 60.16、52.79、54.50。Navi 深度评估的 scale-aware δ1 从 57.62 到 59.17，RMSE 从 0.0960 米降到 0.0933 米，表面法线 11.25°准确率从 37.10 到 38.29。合成遮挡测试只统计未遮住的关键点，结果同样支持提升。作者还报告三种随机种子的 SPair All 标准差为 0.10。局限是这些主要为离线基准和轻量探针；视频理解测试采用缩小的数据与输入配置，没有机器人或车辆实测。DINOv3 总分增量较小，个别视角桶未提升。

#### 实用指南
论文称代码公开于 GitHub 的 Ioana-Simion/3DPoV 项目。复现要准备三类视频、点跟踪器、ViT dense 特征和 Probe3D 评估；报告的样本规模为 CO3D 3,471、YouTube-VOS 3,471、DL3DV 2,300。训练采用四帧、步长 4、batch size 32，4 张 A100 约 5 小时。附录对微调层数有一处前后不一致，主文明确为第 10、11 块，复现前应核对代码。迁移到机器人或驾驶感知时，可先测多视角匹配、深度与法线，再验证动态物体、夜间和长遮挡；现有结果尚不能推出定位或控制收益。跟踪器把相似目标混淆时，降权只能减轻影响。

#### 总结
核心思想：用时序排序稳住跨视角特征
1. 从视频跟踪同一图像点。
2. 采样师生特征并建立参考集。
3. 对齐跨帧排序，训练空间一致表征。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.43730v1)
- [arXiv](https://arxiv.org/abs/2612.43730v1)

---

