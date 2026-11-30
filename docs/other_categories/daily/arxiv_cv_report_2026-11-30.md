time: 20261130

# Arxiv Computer Vision Papers - 2026-11-30

## Executive Summary

## 2026-11-30 ArXiv 计算机视觉论文执行摘要

本期 10 篇论文的共同主题，是让视觉模型更可靠地表征并预测物理世界：研究者正把视频生成、视觉表征和多模态理解连接到动作后果、闭环控制及可执行仿真中。方法上，关注点从“生成或识别得像不像”扩展到“状态变化是否符合动作、模型能否发现失败并恢复、评测环境是否足以支持可信比较”。证据仍以模拟器和离线评测为主；真实机器人结果虽已出现，但任务、设备和场景覆盖有限。

### 主要趋势

- **从视觉逼真度转向动作条件下的动力学可信度。** GroundedDream以轨迹级物理动力学对齐训练世界模型，在真实机器人任务中报告了相对监督微调和未对齐世界模型强化学习的成功率提升。NaviBridge则以共享扩散模型预测多种具身任务的未来图像与动作，并显示跨任务数据和偏航后的纠正数据各有作用。两者都把“预测出的未来是否有助于行动”作为核心问题，但真实环境中的泛化仍待更广泛验证。
- **把隐式状态与失败处理变成显式接口。** Predictive Code Worlds（PCW）将可观测事实、动作效果和目标进度写成可执行代码世界，再用经过故障样本校准的判定支持回滚；它在 LIBERO-Pro 上报告了相对 ASPIRE 的提升。SPELL则根据技能的语言和短视频证据生成适配器及终止头，支持长程技能序列中的动态切换。两项工作分别从可验证状态和策略权重适配入手，回应了组合式机器人行为中的状态漂移与子任务衔接问题。
- **增强评测环境与监督数据的可用性。** AETHER从驾驶日志重建相机与 LiDAR 环境，并让交通参与者对自车作出反应，旨在减少日志回放带来的伪碰撞。PseudoWorld用多视角图像生成语义占据伪标签，减少对人工 3D 标注的依赖。SciGenesis则将科学仪器及其控件、联锁和样品过程纳入可执行仿真。这些工作扩展了可训练、可评测的世界，但各自仍受标定、仿真真实性、数据生成成本或实机覆盖范围约束。
- **学习可迁移的多模态和因果表征。** World-R0以因果视觉表征连接视频动态、语义与增量缓存；JEP-AV在共享时间轴上联合建模视频与原始音频，并探索潜在动态规划。FIDO则从真实环境中的取球互动采集物体运动视频，展示参与者和环境多样性对迁移的帮助。三者体现了从被动汇集视觉数据转向强调时间、动作及物理来源的表征和数据采集。

### 值得关注的贡献

- **GroundedDream** 是本期较直接连接世界模型训练与机器人策略优化的工作。其轨迹级对齐信号针对动作后果不可靠这一问题；论文报告真实机器人四项任务的平均成功率为 51.0%，并优于所比较的 SFT 和未对齐世界模型 RL。其方法依赖真实交互参考轨迹，且策略训练时世界模型保持冻结，因此对分布外泛化的结论应谨慎看待。
- **PCW** 对机器人代码代理的设计有较强启发：它让代理先写出可执行的任务状态模型，再编写技能，并要求失败判定通过注入故障的开发试验校准后才可触发回滚。在 LIBERO-Pro 上，代码世界本身已带来明显提升；但认证覆盖取决于人工设计的故障，真实机器人与未覆盖故障仍是关键检验。
- **AETHER** 针对自动驾驶闭环评测中的交通响应问题提出一套相机与 LiDAR 一致的重建测试环境。其规划器比较显示，将交通从日志回放改为反应式后，非责任碰撞减少，而责任碰撞变化不显著。该结果凸显了交通模拟方式会影响评测解释；可信范围目前由检测输出标记，交通行为与真实驾驶的一致性尚未验证。
- **NaviBridge** 和 **FIDO** 分别从跨具身共享经验与低门槛真实数据采集切入。NaviBridge显示跨任务共享和失败后纠正可能互补；FIDO展示少量、来源更多样的真实抛球轨迹可改善跨物体动力学预测。两者都提示，数据的任务阶段、来源和纠错信息可能与数据量同样重要。

### 新兴方向

1. **以动作条件轨迹评价世界模型。** 从像素相似度转向衡量动作是否产生正确的状态变化，并把这种信号用于模型训练、策略优化和评测。
2. **具备校准机制的具身代理。** 将环境状态、子目标进度和失败判定显式化；当证据不足时允许判定保持未知，而不是强行继续执行或回滚。
3. **由多视角视频构造动态 3D 监督。** 伪标签可降低人工标注依赖，但标定精度、伪标签噪声和生成算力决定其实际可扩展性。
4. **让仿真与数据采集更贴近物理过程。** 反应式交通、仪器联锁、交互式物体动力学数据等设计，尝试缩小离线数据与闭环部署之间的差距；其有效性仍需跨场景、跨设备验证。
5. **组合能力从规划层走向表征与策略层。** 技能权重适配、因果视觉状态、多模态时间对齐和共享具身模型，提供了不同层次的组合接口，后续关键问题是接口能否在真实环境中稳定复用。

### 建议精读

- **关注世界模型与机器人策略优化：** GroundedDream。重点看轨迹级 critic、真实参考数据的作用，以及冻结世界模型带来的泛化边界。
- **关注机器人代理可靠性与自我纠错：** Predictive Code Worlds。重点看代码世界如何表达状态、故障注入如何校准回滚判定，以及判定认证的覆盖限制。
- **关注自动驾驶闭环评测：** AETHER。重点看日志重建、反应式交通和可信范围标记如何改变碰撞归因。
- **关注跨具身数据与泛化：** NaviBridge 与 FIDO。前者适合研究多任务共享和纠正数据配置，后者适合研究真实物理数据采集及跨物体迁移。
- **关注占据预测与标注效率：** PseudoWorld。其多视角伪监督路线有潜在扩展价值，但需结合约 800 GPU 小时的伪标签生成成本及标定依赖评估落地性。

总体而言，本期工作呈现出一个清晰转向：视觉模型开始被当作具身系统的动态世界接口，而不只是感知或生成模块。最值得跟进的进展，是如何把动作后果、失败恢复和评测可信度纳入统一的学习与验证闭环；当前主要限制则是模拟器结果、有限实机实验与开放环境部署之间仍存在明显距离。

---

## Table of Contents

1. [What Transfers in Navigation? Scaling Across Embodiments with Shared and Corrective Experience](#2611.37301v1)
2. [Predictive Code Worlds: Write the World First, Then Predict It, for Robot Code Agents](#2611.36808v1)
3. [GroundedDream: Aligning Physical Dynamics in World Models for Policy Optimization](#2611.36926v1)
4. [AETHER: An Autonomous-driving Evaluation Testbed with High-fidelity Environment Reconstruction](#2611.37062v1)
5. [Long-horizon Compositional Manipulation via Meta-Network Dynamic Adaptation](#2611.37211v1)
6. [FIDO the Robot Dog: Learning Dynamics Models via In-the-Wild Fetch](#2611.37297v1)
7. [World-R0: A Unified Representation for World Modeling](#2611.37003v1)
8. [Predicting Sight and Sound for Audio-Visual Perception, World Modeling and Intuitive Physics](#2611.37579v1)
9. [SciGenesis: Building Executable Scientific Worlds for Embodied Intelligence](#2611.36784v1)
10. [PseudoWorld: 3D Pseudo-Supervision for Semantic Occupancy World Models](#2611.37459v1)

---

## Papers

<a id='2611.37301v1'></a>
## [What Transfers in Navigation? Scaling Across Embodiments with Shared and Corrective Experience](https://arxiv.org/abs/2611.37301v1)

**Authors:** Jintao Kong, Yingnan Guo, Zedong Chu, Mu Xu, Weihuang Chen, Hongbin Sun

**Published:** 2026-11-27

**Categories:** cs.RO

**Abstract:**

To guide data collection across embodiments, we study which navigation behaviors transfer through shared experience and which failures require corrections at states reached after policy deviations. We propose NaviBridge, a unified world-action model that jointly predicts future observations and actions for indoor and outdoor point-goal navigation, aerial instruction following, and driving. At fixed source proportions, more data improve outdoor navigation, driving, and aerial instruction following, while indoor performance plateaus earlier. With the full corpus, NaviBridge achieves 40.74 EPDMS on NAVSIM navhard and 55.43\% success on OpenFly. Behavior analysis links shared training to safer driving, more consistent replanning, and more reliable aerial task completion after goal approach, highlighting different demands for stopping and continued road progress. Corrective training achieves 100\% indoor and 95.11\% outdoor success on ABotN-PointBench, exceeding the larger ABot-N1 trained on more data. We deploy NaviBridge on a quadruped and a UAV and make open-loop predictions on real driving recordings.

### 论文解读
#### 摘要翻译
本文研究导航经验如何在不同环境和具身平台间迁移，以及策略偏离后怎样补充恢复经验。作者提出 NaviBridge，以一个世界动作模型联合预测未来视觉观测和动作，覆盖室内外点目标导航、无人机指令跟随和驾驶。固定数据比例扩充数据时，室外导航、驾驶和航空任务持续受益，室内常规导航较早趋于饱和。四源模型在 NAVSIM navhard 得到 40.74 EPDMS，在 OpenFly 得到 55.43% 成功率；DAgger 纠错训练则在 ABotN-PointBench 达到室内 100%、室外 95.11% 成功率。四足与无人机闭环演示及道路录制开环预测提供初步实机证据。

#### 方法动机分析
传统导航示范集中于专家顺利走过的状态，既难说明不同任务究竟共享了什么，也少覆盖策略犯错后真正到达的位置。作者提出两类互补经验：跨任务共享路径跟随、避障和接近目标的数据；以及从策略 rollout 的偏离状态出发、由专家示范如何恢复的数据。核心假设是迁移取决于目标任务所需的行为阶段：靠近目标后停下有益于无人机任务，但驾驶更需要持续道路进度。

#### 方法设计详解
统一模型基于 Cosmos-Predict2-2B 视频扩散骨干。输入为四帧历史加当前图像，以及点目标、自然语言指令或驾驶命令；输出联合包含未来五步动作增量和未来图像潜变量。动作在各数据源中按不同运动尺度归一化，再映射到共享动作空间；执行时反向缩放并累计为航点。联合预测使动作与预期视觉变化相互约束，按数据来源的采样比例加权扩散损失，视觉和文本编码器冻结。

数据包含约 599k 室内、6.09M 室外、1.86M OpenFly 和 53.1k NAVSIM 窗口。四源训练配比为 0.35/0.40/0.20/0.05（室内/室外/航空/驾驶）。作者分别比较固定配比下 25–100% 嵌套数据子集和不同来源组合。纠错阶段从室内外联合策略出发，收集策略偏离轨迹，对策略访问状态用 A* 路径产生专家恢复标签，再与基础导航数据混合训练。

#### 方法对比分析
单任务模型对自身领域有效，却难以跨室内外迁移；室内外联合模型建立较强地面导航基线。加入航空和驾驶后，地面指标略降，但同一模型获得更强的驾驶与无人机结果。与仅延长训练相比，偏离状态纠错带来明显提升，说明关键是补充训练分布缺失的状态及动作，而非单纯增加优化步数。共享训练改善常规跨域能力，DAgger 针对闭环恢复，两者解决的问题不同。

#### 实验分析（精简版）
25% 到 100% 数据时，NAVSIM EPDMS 从 32.42 升至 40.74；单任务训练为 35.19。纠错模型室内/室外成功率达到 100%/95.11%，高于联合地面基线的 96.67%/93.78%。安全行为分析显示 NAVSIM 第二阶段四项安全与道路合规同时满足率从 58.35% 升至 62.05%，但进度下降 3.04 分。结论来自仿真基准和配对轨迹；OpenFly 评价使用参考航高，实车驾驶只验证开环预测，不能据此推断真实闭环安全。

#### 实用指南
论文报告 Cosmos-Predict2-2B、AdamW、峰值学习率 1e-4、标准训练每设备 batch size 36；四足实机部署在 Jetson Orin 上约 0.8 秒一次推理，无真实环境微调。无人机使用四条完整示范联合微调，约 1 秒推理。复现需对齐各来源动作尺度、任务条件、采样比例和 OpenFly 的航高评价规则。对机器人或自动驾驶迁移，可先分析目标行为与数据分布，再针对闭环失败状态采集纠正轨迹；驾驶端需另行权衡安全、合规和进度。

#### 总结
核心思想：共享常规经验，补齐偏航恢复

1. 汇集室内外、无人机和驾驶轨迹，统一观测与动作表示。
2. 联合预测未来图像与五步动作，比较数据规模和来源配比。
3. 找出常规示范稀少的策略偏离状态，以专家恢复动作纠错。
4. 按任务阶段评估迁移收益与代价，谨慎扩展到真实闭环。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.37301v1)
- [arXiv](https://arxiv.org/abs/2611.37301v1)

---

<a id='2611.36808v1'></a>
## [Predictive Code Worlds: Write the World First, Then Predict It, for Robot Code Agents](https://arxiv.org/abs/2611.36808v1)

**Authors:** Ge Wang, Zhixin Mai, Zheng Sun, Mingkai Jia, Ziyue Zhu, Zhen Li

**Published:** 2026-11-27

**Categories:** cs.RO

**Abstract:**

Code-as-policy agents write robot programs on top of perception and motion APIs, and how well they do depends heavily on the language model behind them. Masks, depth and bounding boxes are not a model of the task's world, so the model has to work that world out by itself. We present Predictive Code World (PCW), in which the agent writes the world down before the policy and then makes that world predictive. The agent first writes a code world, an executable model of its task that keeps measured facts, predicts what each action should change and judges progress toward the goal, and writes its skill on it. Once the skill works, the code world also predicts the observable outcome of each subgoal. These world predictions come from the same agent as the skill they check and are not trusted by default: faults injected during development label their verdicts, and only predictions certified on these labels may roll the program back. With a small open-weight model, Qwen3.8-Flash, and self-improvement, PCW reaches 89.4% success on 80 LIBERO-Pro tasks, surpassing ASPIRE with the same model, a larger open-weight model, and even the closed-source Claude Opus 4.6; its gains carry over to Robosuite and BEHAVIOR-1K. Under disturbances, world predictions catch failures that would otherwise go unnoticed and recover from them.

### 论文解读

#### 摘要翻译

代码策略需要模型从掩码、深度和边界框自行推断任务状态。预测代码世界（PCW）让代理先把场景写成可执行模型，再在其上编写技能。模型记录带单位和证据的事实，预测动作变化和目标进度；技能稳定后，为子目标编写成功与典型失败的观测预测。检查器经开发期故障注入标注，达到标准后才可在运行时触发回滚。Qwen3.8-Flash配合自改进在80项LIBERO-Pro任务上达到89.4%，并在Robosuite、BEHAVIOR-1K和扰动实验中验证。

#### 方法动机分析

Code-as-policy便于组合工具和修复程序，但直接对着感知输出写策略，会把“物体是否被抓住”“抽屉开了多远”等任务状态散落在程序中。动作调用成功也不表示子目标之后仍然成立：抽屉可能在搬运物体时被推回。PCW的假设是，将任务相关状态和预期效果先显式编码，可降低模型重复推断负担；而让检查器直接获得控制权有风险，因此必须用可观察结果而非生成者自信度验证它。

#### 方法设计详解

PCW先构造代码世界W=(σ,f,g)。σ将感知API结果整理为事实，注明数值、单位、坐标系与证据；f预测一次运动调用后事实应如何变化；g判断目标是否完成并给出进度。策略读取这些结构化事实，候选程序可先在f、g上离线排练，失败记录也能指出偏离的事实。此代码世界来自原有观测，不读取模拟器内部状态，也不学习通用动力学。

技能成功后，代理为每个子目标定义世界预测c=(gc,mc,Sc,Fc)：预测包含子目标、测量函数、成功时的范围Sc、典型失败时的范围Fc。新观测落在成功或失败范围时分别返回pass或fail，证据不足则unknown。成功和失败两种判断分别使用开发样本认证，均要求至少5个有标签样本；通过率阈值分别为0.9和0.8。开发时注入物体掉落、位移或部件回退，提供稀少的失败标签。运行时未认证判断沿用原程序路径；认证pass推进，认证fail则重查已完成子目标并回滚到最早失效步骤。默认每个子目标最多尝试三次、每轮最多回滚两次，执行时不调用语言模型。

#### 方法对比分析

与直接代码策略相比，PCW先构造共享的任务状态接口；与学习式世界模型相比，它针对单一任务编写可执行事实和效应，而非预测像素或潜变量。生成的检测器须先经故障样本校验，才能改变控制流。方法适合状态可量化、任务可分解的操控；若测量受遮挡或接触误差影响，代码仍可能基于错误事实。

#### 实验分析（精简版）

在80项LIBERO-Pro任务、每项50个保留测试种子上，Qwen3.8-Flash+PCW成功率为89.4%（带自改进），对比ASPIRE同模型的63.8%；不带自改进时分别为83.4%和49.4%。消融显示代码世界将成功率从49.4%提高至78.2%，加入世界预测后为83.4%。在六项任务的扰动测试中，确认后子目标被撤销时成功率从11%提高至29%。Robosuite七项任务与BEHAVIOR-1K两项任务上，带自改进结果分别为95.1%和96.0%。这些证据来自模拟器；ASPIRE的Claude Opus 5和5.5在LIBERO-Pro分别达到94.5%和98.8%，所以PCW结果说明小模型方案有竞争力，并非优于所有大模型。故障注入只覆盖设定的扰动类型，尚无实机证据。

#### 实用指南

实现依赖已有感知与运动API：实验使用SAM 3分割、深度、点云和定向框，Qwen3.8-Flash负责开发，运行程序仅调用API。迁移时可将代码世界封装为任务状态模块，为事实保留单位、坐标系和观测证据；用掉落、抓取失败、部件回退等扰动验证监控器，并隔离开发与测试场景。实机还需评估感知延迟、TF/标定误差和误报回滚代价。论文基于ASPIRE代码，但正文未给出完整复现材料。

#### 总结

核心思想：**先写任务世界，再认证预测**

1. 将观测整理为有单位、有证据的事实。
2. 基于效应模型写策略并排练。
3. 为子目标写成功与失败预测。
4. 注入故障，为判断积累标签并认证。
5. 运行时只用认证结果推进或回滚。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.36808v1)
- [arXiv](https://arxiv.org/abs/2611.36808v1)

---

<a id='2611.36926v1'></a>
## [GroundedDream: Aligning Physical Dynamics in World Models for Policy Optimization](https://arxiv.org/abs/2611.36926v1)

**Authors:** Hui Liu, Fangqi Zhu, Junhao Li, Xiaoyi Pang, Huang Jiarui, Zhuo Han, Yue Lin, Ying Chen, Hongrui Yin, Xuanzhi Feng, Jie Zhang, Song Guo

**Published:** 2026-11-27

**Categories:** cs.RO

**Abstract:**

Generative world models hold great promise for scalable robot policy evaluation and optimization in imagined environments. However, their pixel-level training objectives emphasize appearance, so rollouts often look realistic but mispredict the outcomes of actions, especially when errors unfold across multiple video chunks. We introduce GroundedDream, a post-training framework for video world models based on Physical Dynamics Alignment (PDA). Instead of comparing rollouts in pixel space, PDA learns a conditional critic in a predictive latent space that distinguishes the model's own multi-chunk rollouts from reference rollouts. Because the critic is differentiable, the world model can directly minimize the Wasserstein distance estimated by the critic, aligning all chunks of a rollout jointly while flow matching preserves visual fidelity. The aligned model then serves as an imagined environment for policy evaluation and model-based reinforcement learning (RL) of vision-language-action models (VLAs) and world action models (WAMs). Experiments in simulation and on four real-robot tasks show that GroundedDream (1) improves both the physical correctness and the visual quality of long-horizon predictions, (2) evaluates policies more accurately, and (3) yields better policies from model-based RL than other world models, improving real-robot success by 20.0 percentage points over the initial supervised fine-tuned (SFT) policy.

### 论文解读

#### 摘要翻译
视频世界模型有望在想象环境中低成本评估和优化机器人策略，但像素训练目标偏重外观，长视频尤其跨多个生成片段后，画面逼真仍可能误判动作结果。GroundedDream提出物理动力学对齐（PDA）：在预测潜空间训练条件critic，区分模型多片段自回归预测与真实参考轨迹，并用可微Wasserstein信号联合校正全轨迹，同时保留flow matching维持视觉质量。校正后的模型用于VLA和WAM的策略评估及模型强化学习。模拟和四项实机任务显示，预测、评估和优化均有改善，实机平均成功率比初始SFT高20个百分点。

#### 方法动机分析
抓取成败由接触附近的小区域决定，像素平均误差容易忽略它；部分物理事件要观察后续搬运才能确认，因此逐帧或逐片段目标也看不到完整事件顺序。作者假设：若在相同初始观测、指令和动作条件下比较真实执行与生成结果，预测表征能突出场景变化；让critic联合查看多个chunk，就能为动作后果提供比外观损失更直接的训练信号。

#### 方法设计详解
输入是多视角观测、任务及动作chunk。模型从Cosmos 3 Edge初始化，按自身上一chunk末帧连续生成未来；每chunk用VAE潜变量上的flow matching拟合参考画面。参考和生成的整段轨迹分别经冻结V-JEPA 2编码，保留时空特征并按参考数据标准化。条件critic同时读取初始观测、任务ID、有序动作及轨迹特征，学习区分真实与生成分布；生成模型则提高生成轨迹的critic分数以缩小条件Wasserstein距离。由此形成“跨chunk动力学对齐 + chunk内视觉监督”的联合目标。模型随后冻结为想象环境，策略根据生成观测闭环动作；冻结奖励模型对整段视频评分，采样组内终端奖励转成GRPO优势，更新VLA/WAM动作策略，WAM还可更新视觉组件。仿真默认每chunk 16步、20Hz，四chunk训练窗为3.2秒；用8张H100、全局batch 8和四步Euler采样，训练约1至2天。

#### 方法对比分析
Self Forcing匹配教师视频分布，目标仍主要是外观；逐片段奖励难以判断跨chunk动作后果。相比Self Forcing的教师视频分布匹配和逐片段奖励，PDA的创新贡献是以同动作真实交互作条件参考，在预测表征中由整段critic联合评分，直接检验动作导致的状态变化。它保留视频接口，可向视觉策略提供生成观测，适用场景是需要长时闭环评估的操作任务；代价是依赖成对交互轨迹和额外预测编码器/critic训练。

#### 实验分析（精简版）
LIBERO-Spatial中四chunk PDA将目标中心误差从未对齐模型的9.02降为5.47像素（39.4%），成功/失败动作排序AUROC由0.712升至0.849；逐chunk对齐、无动作条件和替换预测特征的消融均变差。LIBERO-Long 25.6秒预测也有优势。奖励模型测试准确率93.6%，但想象成功率仍偏高3.2个百分点。真实机器人瓶子扶正、笔抓取、叠杯、试管插入各50次，平均成功率51%，对比SFT 31%和未对齐模型RL 39%。

#### 实用指南
论文给出较完整训练参数和评测协议，但未在本文明确提供代码开放状态。复现需准备覆盖成功与失败状态的策略交互数据，统一多相机与动作时间轴，并校准冻结奖励模型阈值。部署前应以真实执行验证想象环境对策略排序及动作回放的预测能力。迁移到自动驾驶可探索匹配控制序列的日志回放和长时预测表征对齐，但交通参与者交互、稀有危险事件及传感器时序需另行验证，本文尚无驾驶实验。

#### 总结
**用真实动作后果校准想象世界**

1. 收集示范及策略成功/失败交互。
2. 按记录动作自回归生成多段视频并保持视觉监督。
3. 用预测表征critic联合对齐真实与生成轨迹。
4. 冻结世界模型，在想象环境闭环评估并优化策略。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.36926v1)
- [arXiv](https://arxiv.org/abs/2611.36926v1)

---

<a id='2611.37062v1'></a>
## [AETHER: An Autonomous-driving Evaluation Testbed with High-fidelity Environment Reconstruction](https://arxiv.org/abs/2611.37062v1)

**Authors:** Siying Li, Yujia Zhao, Yuanbiao Cao, An Xie, Yuhang Chen, Jie Sun, Jian Sun, Ying Ni, Haotian Shi

**Published:** 2026-11-27

**Categories:** cs.CV

**Abstract:**

Closed-loop evaluation of end-to-end driving requires sensor observations that remain faithful once the policy departs from the recorded trajectory, and road users that respond to the ego rather than replay the log. We present AETHER, a testbed that turns real driving logs into interactive Gaussian environments for camera-LiDAR closed-loop evaluation of off-the-shelf end-to-end planners. AETHER renders both sensors from shared Gaussian geometry, restores novel views with a learned restorer, and flags each step by whether perception fidelity is preserved at the current deviation from the log. Vehicles move on a route-anchored ground with consistent attitude, while pedestrians and riders are driven by an online model that couples crossing intent, root motion, full-body pose, and ground contact. Across nuScenes and PandaSet with four representative planners, AETHER sustains high-fidelity camera and LiDAR observations under policy-induced viewpoint shifts, outperforming existing view restoration and matching dedicated LiDAR reconstruction at a fraction of its training cost, while its pedestrians and riders are behaviorally realistic and physically consistent. Our closed-loop study further reveals that replaying logged traffic inflates collision rates while under-counting collisions caused by the ego itself. Code is available at https://github.com/siyingli99/Aether.

### 论文解读
#### 摘要翻译
闭环驾驶评测要求偏离日志后传感器仍可信，周围道路使用者也能响应自车。AETHER将真实驾驶日志转换成交互式高斯场景，以共享几何渲染相机和LiDAR，用学习式恢复器修复新视角，并根据偏离量标记当前感知是否仍可信。车辆在路线锚定地面上保持合理姿态；行人和骑行者由在线模型联合决定过街意图、根部运动、全身姿态与接地。作者在nuScenes、PandaSet和四种规划器上展示了较高传感器保真度，并发现日志回放会夸大碰撞总数、低估自车造成的碰撞。
#### 方法动机分析
开放环只比较预测轨迹与记录轨迹，无法观察误差累积及交互后果；而重建式模拟器一旦自车偏离，图像会逐渐失真，固定回放车辆还可能撞向已改变路线的自车。单独修复图像又可能破坏与LiDAR的对应关系。AETHER的核心假设是：日志应作为真实场景的锚点，离线部分可被模型补足，但必须量化补足后还能否支撑规划器评估。
#### 方法设计详解
流程从真实日志重建组合高斯场开始，将静态背景、刚体车辆和可动人体放入共享几何。相机直接渲染；LiDAR射线利用高斯局部平面法向求深度交点，并由学习头预测强度和丢点，使两种传感器共享几何且受联合监督。对离线图像，单步扩散式NVR只修复外观，不改几何。作者按自车横向偏移分组，计算规划器检测AP相对日志视角的保留率，达到阈值前的最大偏移形成可信半径，另限制航向误差不超过10°。
车辆地面由渲染深度和日志轮迹接触高度校正，车身姿态以临界阻尼跟随坡度。日志车辆沿原路和速度前进，受自车或其它车阻挡时由IDM减速，交通稀疏时补入车辆。行人行为层根据车辆到达时间、等待、斑马线等估计进入道路的风险；根部运动层以有界速度和朝向响应生成路径；全身层从动捕库匹配动作，并锁定支撑脚、用逆运动学调整腿部。骑行者使用单车模型，约束人体与车把、坐垫、踏板接触，并依据速度和弯道曲率倾斜。规划器输出路线后，仿真更新所有参与者，构成下一步传感器观测。
#### 方法对比分析
区别于游戏引擎的合成资产和生成式视频模拟，AETHER以真实日志与共享高斯几何维持多传感器一致；相比单独图像修复，它保留LiDAR几何并标记感知可信范围。相较日志回放，交通参与者能响应自车。创新在于把重建、交互交通和可信标记纳入同一闭环协议。
#### 实验分析（精简版）
17个HUGSIM场景的相机对比中，横向偏移3米时AETHER的FID为25.5，优于所有基线；UniAD检测AP在各偏移区间至少保持日志视角的94%。PandaSet留出扫描上的LiDAR深度RMSE为2.85米，低于SplatAD的3.75米，但强度和丢点指标稍差。55个留出场景中，日志回放改为反应式交通后非责任碰撞差值为-0.28（95%区间-0.38至-0.20），责任碰撞差值+0.04（区间-0.02至0.10），表明回放会制造大量追尾假象。局限是反应式交通与真实驾驶的匹配尚未验证，可信标记只测检测输出，可信范围仅数米。
#### 实用指南
代码已公开，复现涉及高斯场训练、NVR微调、LiDAR特征和规划器适配器。NVR用20个nuScenes训练场景、5个模型选择场景，800×450图像训练200步，批量大小1、学习率2×10⁻⁶；这些场景不进入评测。仿真步长0.25秒，规划器4Hz调用，行人和骑行者以30Hz积分。论文报告RTX 5090上含恢复器和规划器的单步平均耗时约1.97秒。迁移时需重新校准可信半径，并验证地图、预测、信号灯、标定和交通反应。
#### 总结
核心思想：让日志锚定可交互闭环
1. 从真实日志重建共享相机-LiDAR高斯环境。
2. 修复离线图像，并按感知保留率标记可信范围。
3. 让车辆、行人和骑行者根据自车动作响应。
4. 在闭环中区分规划器错误与回放交通造成的伪碰撞。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.37062v1)
- [arXiv](https://arxiv.org/abs/2611.37062v1)

---

<a id='2611.37211v1'></a>
## [Long-horizon Compositional Manipulation via Meta-Network Dynamic Adaptation](https://arxiv.org/abs/2611.37211v1)

**Authors:** Christian Bianchi, Mehdi Amlal, Alessio Palma, Matteo Gioia, Edoardo Ensoli, Alessio Sampieri, Andrea Roberti, Fabio Galasso, Luca Franco

**Published:** 2026-11-27

**Categories:** cs.RO, cs.CV, cs.LG

**Abstract:**

Vision-language-action (VLA) policies have greatly expanded the range of robotic manipulation behaviors learned from large-scale imitation data. However, adapting them to new long-horizon tasks remains challenging, as a single policy must identify, sequence, and execute multiple skills within a novel task composition. We introduce SPELL, a Skill-level Parameter Encoding framework for Long-horizon Learning that addresses this problem by composing task-specific adaptations directly in weight space. SPELL starts from LoRA experts trained on individual skills and learns a meta-network that, given a language instruction and visual demonstration, generates the adapters required for the skills composing a new task. During execution, SPELL dynamically activates the appropriate skill adapter as the task progresses, enabling adaptation to unseen compositions without target-task action labels or test-time gradient updates. We evaluate SPELL on held-out task compositions in CALVIN and LIBERO-10, on state-dependent compositions in Isaac Sim, and on a real-world Franka Emika Panda setup. Across these settings, SPELL improves long-horizon execution over monolithic policies and non-compositional adapter generation, showing that skill-level weight-space composition provides an effective mechanism for reusing learned expertise in novel task sequences.

### 论文解读

#### 摘要翻译
VLA 策略借助大规模模仿数据学会了多种操作，但面对新的长程任务组合仍难以判断需要哪些技能、按什么顺序执行，以及何时完成切换。SPELL 从单技能 LoRA 专家出发，训练元网络根据语言指令和短视频示例为任务中的每个技能生成专属 adapter。执行过程中，系统根据完成度动态切换 adapter，因此可以处理训练中未见的技能组合，无须目标任务动作标签或测试时梯度更新。作者在 CALVIN、LIBERO-10、Isaac Sim 和真实 Franka 机械臂上验证了该方法。

#### 方法动机分析
长程控制的难点会随阶段数累积：一个技能的小误差可能改变下一技能所处的场景状态。单体 VLA 必须依靠同一组参数隐式辨认并执行全部技能；一次性为整段任务生成 adapter，也难以充分利用已经学会的局部专长。SPELL 的核心假设是，若任务由已知基础技能构成，就应分别生成这些技能的参数，再按任务进度调用，而不是把整段任务压成一个策略更新。

#### 方法设计详解
输入是一组有序的子任务，每项包含语言指令和一段短视频。冻结的多模态编码器把两种证据编码为任务向量；元网络随后为该子任务预测 LoRA 权重更新、层级尺度统计和终止头参数。LoRA 更新注入冻结的 VLA 主干，形成当前技能策略；尺度归一化帮助稳定不同模块上的权重生成。运行时只保留主干和当前 adapter，按需生成下一项技能的 adapter。

每个技能还有一个轻量终止头，读取视觉观测、本体状态和任务嵌入，输出完成度。源终止头用轨迹归一化时间进度作稠密监督；元网络学习从任务证据同时重建终止头。完成分数超过阈值 δ=0.9 时，控制器切换至下一项，另设保守超时回退。整个流程把任务的“分解”作为输入，把技能参数生成与阶段切换作为要解决的问题。训练专家使用 rank-16 LoRA；元网络为 5 层 3D CNN，训练 5000 步，推理阶段不使用目标任务动作标签或梯度更新。

#### 方法对比分析
单体策略让同一参数集隐式承担多个技能；SPELL 将专长拆分成技能级 adapter，并逐段激活。与 WIZARD 等为完整组合生成一个 adapter 的方法相比，SPELL 的组合单位是各子任务权重序列。它也不同于程序或语言规划：规划器确定任务步骤，SPELL 专注于如何将给定步骤转化为具体策略参数，两者可互补。该设计尤其适合任务顺序已知、基础技能已有专家的长程操作。

#### 实验分析（精简版）
在 CALVIN ABC→D 五阶段测试中，SPELL平均完成长度达到4.58，高于FLOWER的4.53、π0.5的4.42和WIZARD的4.11；第五阶段成功率达到0.86，对照FLOWER的0.78。LIBERO-10全套平均成功率达到0.50，InSpire为0.25。Isaac Sim三种四阶段状态依赖任务的平均成功率达到0.41，适配π0.5为0.29。真实Franka上共做30次试验，SPELL三阶段成功率达到0.27，对照为0.10。受控实验显示视频条件优于单帧或纯语言，学习切换也优于固定时长切换。边界是机器人实测只覆盖一台Franka，且方法假设子任务顺序已提供；来源专家不足或阶段间状态漂移仍会影响效果。

#### 实用指南
论文报告了训练规模和关键设定，但未在正文给出可直接获取的开源仓库链接。复现时需准备覆盖各基础技能的单任务专家、成对的语言与视频证据，并训练元网络联合预测 adapter 和终止头；保持评估组合与元训练组合隔离。LIBERO 使用桥接复位将机械臂回到中性位并保留场景状态，CALVIN 则保持阶段连续，比较时应注意这一协议差异。迁移到移动机器人或自动驾驶，可探索将已知高层技能映射为可切换的参数适配器，但需要额外检验连续状态变化、切换延迟和安全约束。

#### 总结
核心思想：**逐技能生成参数，按完成度切换**

1. 将长任务表示为已排序的技能序列。
2. 用每项技能的指令和短视频生成任务嵌入。
3. 元网络为该技能生成 LoRA adapter 与终止头。
4. 执行当前技能，完成度过阈值后切到下一项。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.37211v1)
- [arXiv](https://arxiv.org/abs/2611.37211v1)

---

<a id='2611.37297v1'></a>
## [FIDO the Robot Dog: Learning Dynamics Models via In-the-Wild Fetch](https://arxiv.org/abs/2611.37297v1)

**Authors:** Michelle Pan, Maximilian Du, Sriram Yenamandra, Ajay Sridhar, Mark Zolotas, Dorsa Sadigh, Jennifer Grannen

**Published:** 2026-11-27

**Categories:** cs.RO, cs.AI

**Abstract:**

Learning generalizable dynamics models requires diverse, grounded training data. Existing approaches trained on internet-sourced data are constrained by the availability of high-quality samples, while the diversity of real-world data collection efforts is limited by infrastructure and operator demands. In our work, we propose collecting dynamics data through natural, embodied robot interactions. We present Fetch Interaction for Dynamics Observation (FIDO), a robot quadruped that collects in-the-wild dynamics data by playing fetch. FIDO first observes a ball trajectory thrown by a user. Then, it retrieves the ball and returns it, creating a naturally engaging and repeatable interaction that yields grounded observations of object dynamics, including the arc of throws, the effect of gravity, and the variability of real-world conditions. We collect FIDO data across N=18 users in three in-the-wild environments. A projectile dynamics model trained on this data exhibits strong transfer to unseen domain-adjacent tasks. FIDO outperforms a pretrained VLM baseline by 29.1% on shuttlecock trajectory prediction in badminton and by 26.8% on ball trajectory prediction in baseball, with both results improving monotonically with the diversity of collected fetch data. Our learned dynamics model is also directly useful for robot planning: a robot plans through these learned dynamics to catch a balloon before it hits the ground, where the addition of FIDO data improves catching performance by 20.0%. These results suggest that in-the-wild interaction diversity is a key driver of learning generalizable physical dynamics. Additional visuals can be found at our website https://fido-robot.github.io/site

### 论文解读

#### 摘要翻译

通用动力学模型需要多样且来自真实世界的数据。网络视频中相关物理事件往往偶然出现，实验室采集则受设备和人员限制。作者提出FIDO（Fetch Interaction for Dynamics Observation）：四足机器人与人玩接球，观察抛球、取回并交还，以自然互动采集球体运动。研究在18名参与者、3种环境中收集数据，微调视觉语言模型，并测试其在羽毛球、棒球轨迹预测及机器人接气球任务中的迁移。

#### 方法动机分析

现有数据的痛点是：互联网视频里目标事件偶然出现，难以保证轨迹质量；实验室采集条件可控，却常缺少参与者和环境变化。作者受此驱动，提出核心假设：只要互动简单、重复且有趣，非专家也能自然地产生对准目标物理现象的观测，而不必完成专业示范。抛球游戏直接展示飞行轨迹、重力和落地，同时保留不同人的投掷方式及真实环境差异。

#### 方法设计详解

FIDO使用Unitree Go2和头部RealSense D435i相机。包毡磁铁末端与磁性泡沫球构成被动取球机构。参与者将球抛入相机视野，机器人检测并接近球，拾取后返回交还。75段单次投掷视频来自18人、3个户外环境，互动共59分钟；每段只保留球出现至机器人开始追球的部分，平均约1.64秒。

检测与跟踪算法提取球心像素坐标。预测器输入起始图像 I、最近5个球心位置 H 和未来时间偏移查询 Δ，输出未来位置 Ŷ=fθ(I,H,Δ)，可按任务请求不同预测时域。作者在Qwen3-VL-2B-Instruct上用LoRA微调：rank=8、α=16、dropout=0.05，AdamW学习率10⁻⁵，cosine decay、有效batch size 8、训练1000步。对照包括预训练VLM、经典轨迹预测器、仅输入坐标的模型，以及用同等数量互联网视频轨迹微调的VLM；另比较不同人员与环境多样性。

#### 方法对比分析

主要贡献是数据采集方式，而非新网络结构：主动用简单机器人互动诱发目标物理事件，补足实验室数据的单一和网络素材的偶然性。FIDO数据负责适配，预训练VLM提供视觉先验。当前方法面向可重复、可跟踪的球体抛掷，尚不能证明适用于接触丰富或多物体动力学。

#### 实验分析（精简版）

羽毛球测试100条TrackNetV2轨迹，棒球测试77条MLB轨迹，均不使用目标域训练数据。最高多样性FIDO模型的羽毛球归一化RMSE为0.39±0.05，较预训练VLM的0.55±0.08降低29.1%；棒球RMSE为0.30±0.03，较0.41±0.06降低26.8%。两域结果随数据多样性提升，但棒球低多样性微调反而不如预训练模型。实机接气球每种配置50次；FIDO加5条气球轨迹后成功入篮17次、完全漏接1次，预训练模型分别为12次和11次。单独FIDO增益有限，说明气球的阻力和漂移仍需目标域适配。证据限于两类球体预测和受控捕捉任务。

#### 实用指南

论文给出主要硬件与LoRA训练设定，但正文未说明权重或完整代码是否公开。复现需关注轨迹筛选、未来时刻采样和归一化误差，并保持多样性对照组规模一致。自动驾驶可借鉴主动设计低门槛场景来积累特定运动观测；道路上的遮挡、多目标和交互使迁移仍需单独验证。

#### 总结

核心思想：**让机器人游戏采集真实动力学**

1. 人向机器人视野抛球。
2. 机器人取回并交还，互动产生轨迹。
3. 跟踪球心并以视频与历史位置微调VLM。
4. 用新球类预测和接气球任务验证迁移。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.37297v1)
- [arXiv](https://arxiv.org/abs/2611.37297v1)

---

<a id='2611.37003v1'></a>
## [World-R0: A Unified Representation for World Modeling](https://arxiv.org/abs/2611.37003v1)

**Authors:** Yifeng Shi, Mingwei Xing, Xinliang Wang, Jinrang Jia, Zhenjia Li

**Published:** 2026-11-27

**Categories:** cs.CV

**Abstract:**

World models support video generation, action generation, and 3D scene generation, but these tasks often rely on different visual representations. Existing methods adapt foundation representations separately for each task, hindering a unified, reusable interface and potentially discarding information. We propose World-R0, a general-purpose world representation that supports causal updates and serves as a unified interface across world-modeling tasks. We compare representation adaptation strategies and develop a simple yet effective post-training approach based on asymmetric distillation. A causal encoder is supervised by a bidirectional video teacher with full spatiotemporal context and an image teacher that processes frames independently. It captures temporal dynamics and fine-grained semantics while accessing only current and past frames. Across five frozen-encoder probing tasks, World-R0 achieves performance broadly comparable to bidirectional V-JEPA2.1-L, while supporting causal updates and temporal compression. We also find that generation quality depends on the alignment between the noise schedule and the representation's energy distribution. Based on feature covariance spectra and feature recoverability after noise addition, we propose feature-energy-aware shift modulation to adapt the noise schedule to each representation. Finally, we evaluate World-R0 on three types of world-modeling tasks. For video generation, it obtains gFVD scores of 114.96, 66.07, and 51.51 on UCF101, Diving48, and K600, outperforming V-RAE under matched DiT settings on all three datasets. For action generation, it achieves a 97.75% average success rate on LIBERO. For 3D Gaussian scene generation, it achieves a gFVD of 93.21 on RE10K without explicit camera-pose inputs. These results show that World-R0 supports video, action, and 3D scene generation while retaining its understanding capabilities.

### 论文解读

#### 摘要翻译
World-R0提出一种支持因果更新的通用世界表征，尝试以统一视觉接口服务视频生成、机器人动作生成和三维场景生成。它用双向视频教师提供时空动态，用逐帧图像教师补足细节，蒸馏训练只能读取当前及历史帧的因果编码器；同时依据特征能量谱调整生成噪声日程。作者报告其在五项冻结编码器探测中接近双向V-JEPA2.1-L，并在视频、动作、3D生成任务上验证下游用途。

#### 方法动机分析
世界模型任务各自适配视觉编码器，接口难复用，压缩和因果改造也可能损害原有语义、几何或外观。作者的关键假设是：完整上下文教师可以把动态知识传给因果学生，逐帧教师补充局部语义；而生成模型面对不同特征谱时，应采用与信号能量相配的噪声强度。

#### 方法设计详解
训练阶段先对视频切成时空token并做tube mask。因果ViT-L学生只能用当前和历史token，通过共享预测器及视频头、图像头，分别匹配冻结的双向V-JEPA2.1-g和逐帧DINOv3-H教师；遮挡位置接受预测监督，可见位置也受一致性约束。部署时只保留学生编码器。因果注意力保证新增帧不改变旧位置表示，因而可缓存历史KV；默认时间压缩为2倍。生成阶段先统计特征通道协方差特征值，用有效方向比例ρ和对数谱宽σ调节shift：s_mod=s_0σ√ρ，再以该shift改变流匹配中的噪声日程。动作任务由未来潜变量预测器和动作DiT组成，直接从预测潜变量生成动作；3D任务由单图提取首个条件潜变量、DiT生成完整潜变量序列，再由Gaussian解码器输出场景。

#### 方法对比分析
时间特征自编码器偏向重建帧特征，跨帧建模较弱；特征预测适配器学习时空关系，但受冻结图像特征空间限制。非对称蒸馏能整体训练因果视频骨干，联合吸收视频动态与图像细节。相比双向编码，它牺牲部分依赖未来上下文的密集预测能力，换来在线增量更新；谱感知shift则是生成侧的经验校准，不改变DiT主体。

#### 实验分析（精简版）
冻结探测中，World-R0在K400达到70.03% Top-1，略高于双向V-JEPA2.1-L的69.96%；但YouTube-VOS J&F为0.5791，低于基线0.6111。视频生成gFVD在UCF101/Diving48/K600为114.96/66.07/51.51，均优于同配置V-RAE的117.86/87.96/52.26。LIBERO模拟闭环平均成功率为97.75%，比同规模从头训练V-JEPA-Policy高0.90个百分点。动作证据限于模拟环境；生成结果同时受表征、解码器和噪声shift影响。

#### 实用指南
论文给出了较完整训练细节：最终表征训练用约240万样本、256×256输入、16帧；生成用DiTDH XL/1，UCF101全局batch size 96、1700 epochs、峰值学习率2×10⁻⁴。作者称项目页已提供材料，但复现仍需相应大规模视频数据、预训练教师和GPU资源。迁移到在线机器人可优先评估因果缓存及潜变量动作条件；需另行检验实机延迟、观测分布变化与长时域稳定性。

#### 总结
核心思想：用因果表征统一世界模型
1. 双教师蒸馏因果视频编码器。
2. 缓存历史特征并压缩时间表示。
3. 按特征能量调整生成噪声。
4. 将潜变量用于视频、动作和3D生成。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.37003v1)
- [arXiv](https://arxiv.org/abs/2611.37003v1)

---

<a id='2611.37579v1'></a>
## [Predicting Sight and Sound for Audio-Visual Perception, World Modeling and Intuitive Physics](https://arxiv.org/abs/2611.37579v1)

**Authors:** Angel Villar-Corrales, Phillip Rust, Or Tal, Revant Teotia, Dongyan Lin, Jiaang Li, Mahi Luthra, Yosuke Higuchi, Jiayi Shen, Tom Fizycki, Charles-Éric Saint-James, Surya Parimi, Balázs Kégl, Emmanuel Dupoux, Juan Pino

**Published:** 2026-11-27

**Categories:** cs.CV, cs.RO, cs.SD

**Abstract:**

Sight and sound provide complementary supervision on a shared time axis. Yet, audio-visual (AV) self-supervised methods commonly encode the two streams separately and align them only per clip, and few benchmarks require integrating them; we address both gaps. We introduce JEP-AV, a joint-embedding predictive architecture whose single transformer encodes video, audio, or both over a shared time axis. It predicts a teacher's assignments to learned prototypes (ProtoLoss) within and across modalities, using token-level and 500 ms chunk-level targets. Building on JEP-AV, we explore world modeling over its representation space: AVJ-WM, an autoregressive world model with modules designed for its features, predicts future AV states and plans through lightweight action adapters, and we compare it with diffusion world models (CDiT) trained on the same features. To evaluate cross-modal integration, we introduce two benchmarks: IntPhys-X, whose intuitive physics tasks can only be solved by combining sight and sound, from matching the two streams to reasoning over sound-action associations in context, and AVNav-Bench, in which the world model itself plans toward image or sound goals. JEP-AV sets the state of the art among frozen self-supervised encoders on audio and AV classification and on sound-prompted segmentation. On AVNav-Bench, AVJ-WM reaches the highest success on distant and sound goals, scoring 39.6% and 19.1% vs. at most 26.9% and 5.1% for diffusion world models. On IntPhys-X, JEP-AV averages 65.5% on the no-context scenarios, ahead of all representation models and on par with Gemini-4 Argon (65.3%). Humans reach 84-99%, whereas the best model in each scenario trails them by over 20 points on average. Cross-modal physical understanding remains an open challenge.

### 论文解读
#### 摘要翻译
本文提出 JEP-AV，用同一个 Transformer 在共享时间轴上编码视频和原始音频，并通过同模态掩码 token 与跨模态 500 ms 时间块的 prototype 预测学习表征。基于该表征，AVJ-WM 自回归预测未来视听状态，并以轻量动作适配器进行规划。作者还提出 IntPhys-X 跨模态直觉物理基准，以及 AVNav-Bench 图像或声音目标导航基准。冻结 JEP-AV 在音频、视听分类和声音提示分割上表现领先；AVJ-WM 在远距离图像目标和声音目标导航上胜过所比较的扩散世界模型。但跨模态物理理解仍明显落后人类。
#### 方法动机分析
视听信息天然同步，独立编码再做整段对比容易丢失事件发生的时间对应；而视觉直觉物理和视听问答基准也没有充分检验两种感觉是否真正互补。论文假设，共享编码器上的局部预测能迫使模型学到可迁移的事件对应，冻结后的视听潜状态也能成为预测未来与规划的状态空间。
#### 方法设计详解
输入是 4 秒视频与原始波形。视频分为每 500 ms 一组 tubelet，音频卷积前端每 20 ms 输出 token；多模态旋转位置编码把它们映射到共同时间轴。学生网络接收独立掩码的可见 token，EMA 教师处理完整片段。同模态预测每个掩码 token，跨模态先在同步的 500 ms 窗口内池化，再预测另一模态的 prototype 软分布。损失以 KL 匹配学生和教师分配，并用熵正则防止塌缩。世界模型阶段把每个半秒的视听特征压到 64 个状态 token，由因果 Transformer 预测下一时刻两种模态的特征；随后加入残差动作适配器，以记录轨迹微调。规划器采样动作序列、展开潜状态并按终态与图像或声音目标的匹配代价排序，再闭环重规划。音频使用双耳输入以保留声源方向。
#### 方法对比分析
与 M-JEPA 对比，JEP-AV 不依赖频谱图和整段级跨模态目标，而使用原始波形、共同时间轴和局部时间块预测。相较扩散世界模型，它在抽象特征上直接回归未来，每步只需一次前向预测，适合大量候选轨迹搜索；代价是规划质量仍受潜状态预测和目标代价误差影响。IntPhys-X 将视听最小对构造为必须结合两种模态的二选一任务，AVNav-Bench 则直接测世界模型是否能规划到声音目标。
#### 实验分析（精简版）
ViT-B 消融中，完整 JEP-AV 在 AudioSet-20K 联合输入为 42.6 mAP，高于 M-JEPA 的 41.1。IntPhys-X 无上下文平均准确率为 65.5%，与 Gemini-4 Argon 的 65.3%接近，但人类达到 84–99%。在模拟导航中，AVJ-WM 对 9 秒外图像目标成功率为 39.6%，对声音目标为 19.1%；扩散基线最高分别为 26.9%和 5.0%。物性判断、上下文声—动作推理及跨房间导航仍有明显困难，且导航实验是仿真环境。
#### 实用指南
作者公开代码：github.com/facebookresearch/jep-av。复现时需保留音视频时间戳、采样同步和双耳通道；预训练采用 4 秒片段、16 帧 4 fps 视频和 16 kHz 单声道音频，默认 AudioSet 配方训练 270k 步、每步 batch 448、16 张 GPU。迁移到机器人或自动驾驶时，可先冻结编码器验证跨模态表征，再训练小型动作适配器；须另行评估真实声学、时间同步、闭环误差与安全代价。
#### 总结
核心思想：让视听在时间中互相预测
1. 视频与波形切分成同轴 token。
2. 以 token 和同步时间块做原型预测。
3. 将冻结特征压缩为潜在世界状态。
4. 用动作适配器预测未来并比较目标代价。
5. 在物理与导航基准上检查跨模态能力。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.37579v1)
- [arXiv](https://arxiv.org/abs/2611.37579v1)

---

<a id='2611.36784v1'></a>
## [SciGenesis: Building Executable Scientific Worlds for Embodied Intelligence](https://arxiv.org/abs/2611.36784v1)

**Authors:** Rui Li, Zixuan Hu, Fucheng Cai, Chenxi Li, Zhangrui Zhao, Minting Pan, Lei Bai, Weinan Zhang, Lingyu Duan, Wangmeng Zuo, Dongzhan Zhou

**Published:** 2026-11-27

**Categories:** cs.RO, cs.AI

**Abstract:**

AI scientists can already search the literature, propose hypotheses and design experiments, yet wet-lab execution still largely depends on human researchers. Embodied agents could take over these complex, repetitive operations, but training them directly on real instruments is risky, making simulation a practical alternative. Existing simulation assets, however, primarily target household settings and lack realistic instrument behavior. To address this critical gap, we present SciGenesis, a library of 500 high-quality scientific instrument assets across five disciplines: general laboratory work, chemistry, biology, medical laboratory science and physics. Each instrument is modeled part by part with live state-driven displays, and its physical and electronic mechanisms are composed following its manual. A shared scientific environment models processes, samples and containers, linking instrument operation to experimental outcomes. Based on these executable assets, we further introduce SciGenesis-Bench to evaluate multimodal LLMs, vision-language-action (VLA) and world-action models (WAM) across visual question answering, closed-loop operation and robot manipulation, in both simulation and real instruments. We find that while leading LLMs read displays and identify next steps well, they often fail to ground controls or blocking evidence and struggle to complete closed-loop procedures safely, whereas manipulation policies trained in SciGenesis transfer reliably to real benches. Code, assets and demos are available at https://rui-li023.github.io/scigenesis-site.

### 论文解读

#### 摘要翻译

科学仪器模拟资产往往只有外形和关节，不能真实呈现按钮逻辑、实时读数和样品变化。SciGenesis提供500种覆盖五个领域的仪器资产，并把手册中的操作机制、共享实验环境和状态驱动屏幕连接起来；SciGenesis-Bench评估多模态模型的仪器理解、闭环流程操作，以及VLA/WAM机器人策略。实验显示，模型读屏和判断下一步较强，但控件定位、安全闭环仍弱；在一个热板任务中，仿真训练策略可迁移到真实台面。

#### 方法动机分析

实验室操作需要把细小控件、操作规程、样品状态和安全条件一起考虑。家居仿真常能开关门，却不模拟离心不平衡、读数校准或样品沉淀；真实仪器采集又昂贵且有风险。作者的假设是，若模拟器能表现仪器运行机制和实验结果，便能在低风险环境测试智能体并积累操作数据。

#### 方法设计详解

SciGenesis按手册和照片将500种设备逐部件建模，覆盖通用实验、化学、生物、医学实验和物理。每个资产清单连接控件、关节、样品槽、屏幕和安全状态，并导出至Isaac Sim。常见行为被归纳为12类模块：六类物理机制处理联动、旋钮定位、弹性复位、装载、软管和机械锁；六类电子机制处理控件输入、屏幕触摸、状态指示、执行器、程序计时和电子联锁。触碰实体控件与调用程序工具最终进入同一控制器。

实验环境持续跟踪样品成分、质量、体积、温度、相态和细胞状态，也记录容器容量、压力限制和残留污染。加热、溶解、蒸发、离心等过程改变样品，再把液位、颜色、浑浊和沉淀呈现给智能体。仪器读数还依赖校准、冲洗和等待：例如电极未冲洗会带入上个样品的影响，过早读数会因尚未稳定而偏移。

基准包含823项图像问答与控件定位、35项单仪器至完整实验的闭环任务，以及五项接触操作任务。闭环智能体每步只看当前图像和执行反馈，最终按目标、有效读数/产物及整段操作无安全违规计分。

#### 方法对比分析

相比仅有几何和关节的资产库，SciGenesis还表达仪器内部控制、动态屏幕、样品过程和测量历史；相比只测实验室视觉问答，它还测试长流程和机械臂接触。它提供的是可操作、可评分的任务环境，仪器重建和过程参数仍需逐项校验，简化过程模型不应视为完整实验物理。

#### 实验分析（精简版）

15个通用多模态模型的读数理解平均64.5%，高于部件定位63.0%和动作定位61.0%；动作类型识别为93.4%，但控件位置定位仅62.9%。12个多任务模型的闭环成功率由单设备L1的60.4%降至多设备L2的30.8%，只有GPT-6.1 Sol完成一个端到端L3任务。五项模拟操控任务平均成功率为27%。在热板烧瓶任务、各50次试验中，π0.5仿真/实机成功率为62%/52%，OpenWAM为76%/70%。这支持该任务上的迁移可行性，尚不能说明多种仪器或完整实验流程可稳定部署。资产真实性问卷均分3.56/5，高于比较库的2.63–3.13。

#### 实用指南

资产、代码与演示通过论文项目站点提供。机器人策略使用每项任务100条专家示范，训练20,000步、batch size 64、两块GPU；实机动作以30 Hz运行。复现时应核对对应仪器手册、联锁、安全阈值、样品参数和测量误差模型。其统一状态控制器、历史相关读数和轨迹安全评分适合借鉴到机器人实验自动化；迁移至自动驾驶只能借用仿真任务建模思路，不能直接外推仪器资产或实验结果。

#### 总结

核心思想：**让仪器与实验流程在仿真中运行**

1. 按手册建立仪器部件和控制接口。
2. 用共享模块驱动屏幕、联锁及设备状态。
3. 让样品和读数随实验过程与历史变化。
4. 评测看图、闭环操作与机器人接触策略。
5. 在一个热板任务上检查实机迁移。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.36784v1)
- [arXiv](https://arxiv.org/abs/2611.36784v1)

---

<a id='2611.37459v1'></a>
## [PseudoWorld: 3D Pseudo-Supervision for Semantic Occupancy World Models](https://arxiv.org/abs/2611.37459v1)

**Authors:** Nicolas Schischka, Rohit Mohan, Abhinav Valada

**Published:** 2026-11-27

**Categories:** cs.CV, cs.RO

**Abstract:**

3D semantic occupancy world models provide rich semantic and spatial scene understanding of the environment evolution. However, their training typically requires expensive human-labeled 3D semantic annotations derived from LiDAR data. Existing approaches that avoid manual 3D annotations rely on 2D supervision, which provides only indirect constraints on 3D geometry and therefore underperforms. We propose PseudoWorld, a novel framework that leverages foundation models to generate 3D semantic pseudo-labels from posed multi-view images, enabling semantic occupancy world model training without human annotations or LiDAR data. Our pseudo-labeling approach identifies moving objects through long-term motion segmentation and completes their 3D shapes. We employ hybrid-resolution supervision that captures fine object details and harness the per-voxel motion annotations to introduce motion-guided losses, which steer the training of a sparse occupancy world model. PseudoWorld achieves state-of-the-art performance for weakly-supervised occupancy prediction on the established Occ3D-nuScenes benchmark and outperforms prior 3D label-free methods for 4D semantic occupancy forecasting on both Occ3D-nuScenes and Occ3D-Waymo, without using LiDAR depth or 2D semantic labels. Project page: https://pseudoworld.cs.uni-freiburg.de.

### 论文解读

#### 摘要翻译
语义占据世界模型能在三维空间表达道路场景的几何、类别和动态，但训练常依赖昂贵的 LiDAR 派生人工 3D 标注。PseudoWorld 使用已知相机位姿的多视角图像和视觉基础模型生成 3D 语义伪标签，再训练稀疏占据世界模型。它通过长时序运动分割区分静止与运动物体，补全移动车辆形状，并以双分辨率标签和运动引导损失加强细节及动态学习。作者在 Occ3D-nuScenes 上取得无 3D 标签占据预测领先结果，在 nuScenes 与 Waymo 上改善无标签 4D 占据预测。

#### 方法动机分析
以语义类别代替运动状态会把停车车辆也当作动态体，既丢失可积累的静态几何，又无法解释车辆暂时离开视野后在标签中消失、重现。仅从 2D 渲染监督虽可绕开 3D 标注，却间接约束几何并可能产生深度渗漏。作者的关键假设是：多帧实例轨迹能可靠地区分实际运动与“可能运动”的类别；静态点可跨时间融合，运动物体则需单帧形状补全，组合成比 2D 投影更直接的 3D 监督。

#### 方法设计详解
流程分两阶段。首先输入多相机图像、标定内外参和整段时间序列。MapAnything 或 Pi3X 输出深度与置信度，像素被反投影到全局坐标；SAM3 分割静态语义，SAM3.1 对车辆、行人等实例分割并关联 ID。算法计算实例的 BEV 质心，用双向 Kalman 平滑后，以距离加权的逐帧平均位移 AD 与首末位移 FD 对比时间相关速度阈值；短于三次观测的实例保守标为动态。这样，静态场景和停靠车辆能够跨帧累积，不会混入行驶目标的拖影。对 car、bus、trailer、truck，SAM 3D Objects 根据图像、掩码和稀疏点云预测完整占据形状，再通过重投影校准尺度。最终得到 Occ3D 粗网格、分辨率加倍的细网格及逐体素动态掩码。

第二阶段将标签用于 SparseWorld 或 SparseWorld-TC。大面积 stuff 类取粗网格体素中心，小目标类取细网格，以较小开销保留物体表面；预测器依据历史多相机特征和未来自车轨迹，输出未来多时刻的稀疏语义占据。损失由动态加权的几何 Chamfer 距离、动态加权语义 focal loss，以及约束静态伪标签在未来坐标变换后仍保持一致的静态损失构成。权重 γ 提升动态体素影响，η 控制静态一致性。

#### 方法对比分析
ShelfOcc、FreeOcc 以类别作为动态代理，常把所有潜在动态类排除出时序累积；TT-Occ-Camera 依赖相邻帧光流。PseudoWorld 用长程实例轨迹判断运动，再对动态大车补形，并把运动属性传入训练损失。其新意在监督构造的协同设计，不是单独提出新的占据网络。它适合有准确标定的多视角车载视频、需要摄像头数据预训练且可离线生成标签的场景。

#### 实验分析（精简版）
在 Occ3D-nuScenes 的相机可见区域协议中，SparseWorld-TC-Small* 变体平均 1–3 秒 mIoU 达到 15.10、IoU 达到 43.71；同协议无 3D 标签 PreWorld 为 3.78、9.19，全监督模型为 27.71、51.05。Occ3D-Waymo 上平均 mIoU 为 8.12，高于无标签 PreWorld 的 6.77。STCOcc 伪标签评估得到 24.86 mIoU，优于论文所比的 LetOccVote-L（23.11）。消融中全组件 mIoU 14.04，高于基线 11.61；加入动态损失后运动目标 mIoU 从 1.98 提至 4.00。结果覆盖两个数据集与多种设置，但小型类别和行人仍弱；全监督差距明显，且无实车验证。

#### 实用指南
论文报告 nuScenes 的 SparseWorld-TC 使用 256×704 图像、七帧历史，训练 70 个 epoch；Waymo 使用 640×960 图像，训练锚点取 2 Hz。伪标签生成依赖 SAM3/3.1、SAM 3D Objects 和 Pi3X 等预训练模型。150 个验证场景约耗 171 GPU 小时，外推 700 个训练场景约 800 GPU 小时。作者称将在接收后公开代码、伪标签和模型。迁移时需优先检查相机标定、深度尺度、长轨迹跟踪质量与生成成本，并对小目标及低速车辆做专门验证。

#### 总结
核心思想：轨迹区分动静，分辨率分工监督。
1. 多视角视频估深、分割并关联实例。
2. 长时轨迹识别运动，补全大型移动车辆。
3. 生成粗细占据网格和动态掩码。
4. 以混合分辨率及运动、静态损失训练未来占据。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.37459v1)
- [arXiv](https://arxiv.org/abs/2611.37459v1)

---

