time: 20261209

# Arxiv Computer Vision Papers - 2026-12-09

## Executive Summary

## 2026-12-09 ArXiv 论文执行摘要

本期收录 10 篇论文，主题集中在具身机器人与高效视觉推理，同时覆盖道路场景重建、多模态表示和陌生模态适配。一个共同趋势是把结构先验和反馈纳入模型流程：研究者不仅提升单次预测质量，也在处理数据如何生成、策略如何练习、推理如何分配计算，以及模型如何接入新传感器。

### 主要进展

- **机器人策略开始形成可迭代的学习与执行闭环。** Humanoid World 提供大规模仿真场景、交互资产和任务，并用物理验证筛选示范；其 G1 基础任务仿真与真机成功率相关系数为 0.910，但真机平均成功率低 23.1 个百分点。NeuRobot 将任务提议、轨迹验证和策略更新纳入自主练习循环，Piper 机械臂八项任务平均成功率由 55.32% 提高至 74.42%。CARIO 则让编码代理依据几何查询、可达性和实际执行反馈推进长时程移动操作，在 50 个 BEHAVIOR 实例上的平均任务进度高于同模型 RoboHarness。
- **推理效率与动作执行质量被联合优化。** FIT 针对异步动作块交接时的新旧动作偏移进行校正，并依同步成功曲线选择执行长度；六种策略的延迟相关成功差斜率幅度下降 85%。CleanGuide 将扩散策略的部署代价对齐到最终可执行动作块，在 Panda 六个新障碍下取得 79.4% 成功率，且每轮耗时较 DOIT 低 31%。C2S 依据频谱和后验不确定性联合调度分辨率与注意力窗口，在高分辨率图像、视频去噪中报告最高 12.8 倍加速；机器人结果目前来自单模型仿真评测。
- **视觉表示与重建更强调时空结构和计算预算。** RoadSplat 以相机轨迹引导的 BEV 网格组织道路高斯表示，在有限输入频率下改善渲染质量，但尚未直接评估几何误差与轨迹噪声鲁棒性。CausalViT 用固定大小递归状态保存远程视频上下文，并显式处理近期局部帧；匹配的冻结编码器迁移评测平均分为 43.50，高于逐帧版本的 42.37。OmniDeBERTa 探索用单一编码器处理文本、图像和英语语音，展示了表示共享与推理提速的潜力。
- **陌生传感器适配仍是开放问题。** GUAVA 比较提示示例、参数高效微调和代理构造任务专用工具等路线；整体上，训练或构造工具的方法优于纯上下文示例和零样本，但任务离线且形式各异，不能据此推断真实机器人在线适配效果。

### 值得优先阅读全文

- **NeuRobot、CARIO、Humanoid World**：适合关注机器人学习和具身代理的读者。三者分别展示自主练习闭环、通用代理与低层技能协作，以及仿真数据和迁移评测基准；阅读全文时应重点核对真机任务覆盖、评测规模和失败恢复能力。
- **FIT、CleanGuide、C2S**：适合关注异步推理、扩散规划和计算受限部署的读者。它们分别处理动作块交接、部署时引导目标和生成过程的计算分配，体现了将推理机制与执行目标对齐的不同路径。迁移至实机仍需针对控制坐标、闭环行为和安全性验证。
- **CausalViT、RoadSplat、GUAVA**：适合关注长视频、自动驾驶场景表示和新型传感器接入的读者。它们提供了可复用的结构设计思路，但证据仍受限于特定数据、仿真或离线任务。

总体来看，本期最值得跟进的方向是让具身系统依据真实状态持续练习与恢复，以及在明确任务目标下分配推理计算。论文已展示多项仿真和有限真机进展；跨场景泛化、端到端部署成本和更广泛的实机验证仍是判断方法可用性的关键。

---

## Table of Contents

1. [Humanoid World: A Comprehensive Benchmark for Humanoid Loco-Manipulation from Simulation to the Real World](#2612.11498v1)
2. [NeuRobot: Self-Discovery-Driven Policy Evolution for Robot Manipulation with a Fully Autonomous Practice Loop](#2612.10197v1)
3. [Fitting Execution Length to Inference Time for Asynchronous Visuomotor Policies](#2612.10255v1)
4. [CARIO: Coding Agents for Long-Horizon Mobile Manipulation](#2612.10357v1)
5. [RoadSplat: Feed-forward Road Surface Reconstruction with Meshgrid Gaussian](#2612.10383v1)
6. [CleanGuide: Clean-Action-Aligned Guidance for Deployment-Time Adaptation of Diffusion Policies](#2612.10453v1)
7. [Coarse-to-Sparse Diffusion for Efficient Image and Video Generation](#2612.10446v1)
8. [GUAVA: GUiding Adaptation to Virtually Any Modality](#2612.10961v1)
9. [OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech](#2612.11176v1)
10. [CausalViT: A Native Causal Vision Encoder at Million-Token Scale](#2612.11463v1)

---

## Papers

<a id='2612.11498v1'></a>
## [Humanoid World: A Comprehensive Benchmark for Humanoid Loco-Manipulation from Simulation to the Real World](https://arxiv.org/abs/2612.11498v1)

**Authors:** Kuangji Zuo, Jiaqi Bai, Zhuoyuan Yu, Wenqi Liang, Chuhao Zhou, Bofan Lyu, Hengyu Dai, Junpeng Zhang, Tong Li, Yiyan He, Zhiqin Zhang, Fengrui Huang, Wenrui Hu, Daoyuan Zhu, Yuhang Zhang, Yuman Gao, Jindou Jia, Jiahua Dong, Jianfei Yang

**Published:** 2026-12-07

**Categories:** cs.RO

**Abstract:**

Humanoid robots need to coordinate locomotion, posture, and dexterous hand actions in human environments, yet collecting demonstrations by teleoperation is costly and hard to scale across embodiments. Simulation is a scalable alternative, but existing humanoid benchmarks assemble scenes from modeled assets rather than real deployment spaces, lack visual and geometric fidelity, focus on rigid and articulated objects, and rarely support cross-embodiment or cross-scene evaluation. To address these challenges, we propose Humanoid World, a comprehensive sim-to-real benchmark for whole-body loco-manipulation and dexterous manipulation. Specifically, we reconstruct 50 scenes from real-world homes, hotels, restaurants, and offices with LiDAR and 3D Gaussian Splatting, and a coding agent builds 1K physically validated assets spanning rigid, articulated, deformable, granular, and liquid interactions. A coding agent also generates demonstrations in these scenes, physically verifying each stage and reusing validated skills across tasks and embodiments. The benchmark provides 100 tasks for multiple humanoids, including 40 foundational interaction, 20 dexterous manipulation, and 40 long-horizon compositional tasks, and supports within-scene, cross-scene, and sim-to-real evaluation. On Humanoid World, representative imitation-learning policies, vision-language-action models, and world action models struggle with long-horizon execution and dexterous manipulation and achieve limited success in unseen scenes. On the real Unitree G1, policies trained in simulation transfer zero-shot to foundational interaction tasks, whereas long-horizon compositional tasks require few-shot fine-tuning on real demonstrations for deployment.

### 论文解读

#### 摘要翻译
人形机器人要在真实人类环境中协调行走、姿态调整和灵巧手操作，遥操作演示昂贵且难扩展到不同机器人。Humanoid World：从真实家庭、酒店、餐厅和办公室重建50个场景，以LiDAR获取几何、3D Gaussian Splatting重现外观，并构建约1K种可交互资产。基准含100项任务、G1与H2两种人形机器人，覆盖基础交互、灵巧操作和长时组合任务。实验显示当前模仿学习、视觉语言动作模型和世界动作模型在长时、灵巧及未见场景任务上仍困难；仿真训练策略可零样本迁移到部分G1基础任务，而长时组合任务需要少量真机示范微调。

#### 方法动机分析
逐任务遥操作不易扩展，传统模拟场景又常由模型资产拼出，造成视觉、尺寸和接触动力学与部署环境不一致。作者的核心假设是，以真实空间重建场景、校准交互物体并验证生成演示，可同时改善数据规模和迁移评测。基准进一步把同场景变化、跨场景测试与真机部署纳入统一框架。

#### 方法设计详解
流程由场景、资产、演示和评测组成。首先用同步LiDAR/RGB扫描室内空间，LiDAR建立公制静态几何，3DGS重建相机视角下的外观。然后为刚体、关节物体、衣物、颗粒和液体建立约1K个交互模型：对齐实物尺寸和关节范围，按测得质量校准摩擦、阻尼等动力学参数，再在任务中检查模型响应。

任务集含40项基础交互、40项长时组合和20项灵巧操作，支持G1-Inspire与H2-Sharpa。每项任务定义语言目标、初始状态分布、阶段顺序与状态谓词。评估覆盖同场景变化、未见场景和仿真到真机。成功率衡量最终完成；任务进度统计首个失败前按序完成的阶段。

Humanoid Composer将任务拆成由目标物体、肢体动作和空间关系组成的阶段。编码代理检索或编写技能程序，可把人类第一视角/第三视角视频作为动作先验；通过运动学、可达性和碰撞约束后，在仿真状态中检查每阶段完成与交接条件。失败则修复并随机化复测，验证通过的技能进入共享库。程序并行生成示范，经物理状态、动作质量和人工抽查筛选，约10% rollout保留。以30 Hz记录；策略输入头部/胸部图像与本体状态，输出各机器人原生动作。

#### 方法对比分析
与以建模资产场景为主、偏刚体或单本体的基准相比，Humanoid World把真实空间重建、非刚性/流体交互、双本体、跨场景和真机测试结合起来。创新重点是评测与数据生成基础设施，以及“技能组合—物理验证—筛选”的演示生产流程；它本身并未提出新的通用策略架构。适合研究人形机器人全身操作、模拟器评测和迁移诊断。

#### 实验分析（精简版）
六种策略在10项任务上各测50次；H2双手开瓶中ACT成功率78%，GR00T N1.7为10%、Ψ0为42%、Fast-WAM为16%。篮子搬运跨到未见场景时没有策略成功。G1三项基础任务的9个策略-任务组合中，仿真与真机成功率相关系数为0.910，但真机平均低23.1个百分点。脚踏垃圾桶任务经仿真训练后用10条真机示范微调，GR00T N1.7达到40%、Ψ0达到20%；仅用这10条数据训练均为0%。这支持仿真训练及少样本适配，也显示跨场景和长时任务仍脆弱。真机证据限于G1的少数任务，H2结果为仿真评估。

#### 实用指南
论文称场景、资产、任务、示范和评测代码将公开，以项目页实际发布内容为准。训练集每任务100条示范，记录频率30 Hz；标准仿真测50次，泛化每组合300次。G1动作以SONIC控制接口输出，H2使用关节目标，动作空间随本体而异。迁移时可复用阶段谓词和留出场景设计，但需重建几何、动力学与控制接口，并单独验证真机表现。

#### 总结
**核心思想：让真实空间成为人形机器人的可测模拟世界。**

1. 扫描室内空间，重建视觉与公制几何。
2. 校准多材料对象并生成物理验证的阶段技能演示。
3. 在两种本体、未见场景和真机上比较成功率与阶段进度。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.11498v1)
- [arXiv](https://arxiv.org/abs/2612.11498v1)

---

<a id='2612.10197v1'></a>
## [NeuRobot: Self-Discovery-Driven Policy Evolution for Robot Manipulation with a Fully Autonomous Practice Loop](https://arxiv.org/abs/2612.10197v1)

**Authors:** Huaiyuan Xu, Junliang Chen, Yixiong Jing, Hao Lu, Sixu Lin, Xuebin Sun, Yi Wang, Brian Sheil, Guangming Wang, Lap-Pui Chau

**Published:** 2026-12-07

**Categories:** cs.RO

**Abstract:**

Self-evolution for robot manipulation policies requires a robot to determine both what to practice and how to evaluate its attempts. Existing policy self-evolution methods typically learn from interactions constrained by predefined tasks and scene-dependent supervision, limiting their applicability to unfamiliar environments. In this paper, we present NeuRobot, a general paradigm that couples task self-discovery, execution, self-verification, and policy optimization in a propose-act-verify-improve cognitive loop. A shared vision-language model serves two complementary roles: a task proposer and an execution verifier. The proposer produces executable tasks from scene observations and a vague goal, while the verifier assesses task completion from visual manipulation trajectories. These verified trajectories provide learning signals to drive policy updates, allowing the robot to internalize its interaction experience and automate self-improvement without human assistance. NeuRobot accommodates diverse environments and policy architectures. Experiments on ManiSkill and RoboTwin simulations with OpenVLA, OpenVLA-OFT, and $π_0$ policies show average success-rate gains of 7.90-12.35% and 5.76-13.70% under standard and open-ended instructions, respectively. On a real robot, NeuRobot achieves a 34.5% relative improvement in $π_{0.5}$'s average success rate across eight tasks, with gains extending to out-of-distribution scenes.

### 论文解读
#### 摘要翻译
机器人操作策略要靠交互继续进步，但既有自进化方法通常依赖预先定义的任务和场景专用监督。NeuRobot 提出自主练习闭环：视觉语言模型从场景中提出任务，机器人执行后再由模型检查完整轨迹，验证通过的经验用于更新操作策略。ManiSkill 与 RoboTwin 仿真中，多种策略的成功率均有提升；实体机器人八项任务的平均成功率相对提高 34.5%，并在部分未见场景条件下保持收益。

#### 方法动机分析
过去的策略自改进通常已知要练哪些任务，或依赖人为设计的成功条件。到了陌生场景，机器人既缺任务清单，也缺可直接使用的奖励。NeuRobot 的核心假设是：一个冻结的视觉语言模型可以同时承担任务提议和视觉轨迹验证；只要把不确定判断排除，模型就能为策略更新提供足够有用的监督。

#### 方法设计详解
其 input-to-output pipeline 由提议、执行、验证和更新四个模块构成：输入是初始场景图像与宽泛目标，提议模块用同一个冻结 VLM 的专用提示生成具体指令；当前策略执行并保存轨迹；验证模块查看指令以及初始、中间、最终图像，判断任务是否完整完成；更新模块把可信标签转为策略学习信号。它对同一证据独立询问两次，两次都判断成功或失败才接受该标签，不一致或无法确定的样本标为 uncertain。

仿真阶段每个任务从同一初始状态收集八条 rollout，以成功为 1、失败为 0 做组内归一化，用掩码 GRPO 更新策略。不确定样本不进入统计且优势设为零；没有有效判定或没有奖励差异的组不产生更新信号。实体机器人交互代价较高，因此筛选验证成功轨迹，按策略原生监督目标微调；π0.5 使用 flow-matching SFT。提议器和验证器在整个策略演化期间保持冻结。

#### 方法对比分析
与从固定任务库练习的方法相比，NeuRobot 增加了根据当前场景提出任务的能力；与由模拟器规则或人工示范提供标签的方法相比，它从完整视觉轨迹生成成功反馈。相比只优化运行时分解或技能调用的 harness evolution，它会把经验写入策略参数。其代价是质量依赖 VLM 的提议和判定，且双查询不能消除相关误判。该机制适合任务视觉结果清楚、可重复练习、成功轨迹能安全收集的操作环境。

#### 实验分析（精简版）
在 ManiSkill，OpenVLA 标准指令的跨场景平均成功率由 41.75% 升至 50.32%，π0 由 29.59% 升至 41.94%；在 RoboTwin，OpenVLA-OFT 六个任务与指令条件的平均值由 51.01% 升至 63.93%。实体 Piper 机械臂八项任务平均成功率从 55.32% 升至 74.42%，相对提升 34.5%。实验还显示双次验证将成功预测 PPV 从 78.40% 提升到 83.23%。实体测试规模为每个策略 134 次，OOD 四种条件每种 15 次；其覆盖和规模尚不足以证明广泛部署可靠性。

#### 实用指南
论文没有在本文中给出公开代码仓库链接。复现实验需分别实现结构化任务提议、轨迹图像采样、双查询共识、uncertain 掩码及仿真 GRPO/实体 SFT 两条更新路径。关键配置包括冻结 Qwen3.5-4B 负责两种 VLM 角色，仿真每组八条 rollout；真实策略使用原生 flow-matching SFT。迁移到新机器人时，需先验证任务是否可执行、视觉证据是否足以判断完成，以及筛选后的成功轨迹是否覆盖不同物体与场景。

#### 总结
核心思想：让机器人自己找任务并验证进步

1. 观察场景，由 VLM 提出可执行练习任务。
2. 策略完成操作，VLM 根据全过程图像双次核验。
3. 仿真用可信标签做 GRPO，实体机器人用成功轨迹做 SFT。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.10197v1)
- [arXiv](https://arxiv.org/abs/2612.10197v1)

---

<a id='2612.10255v1'></a>
## [Fitting Execution Length to Inference Time for Asynchronous Visuomotor Policies](https://arxiv.org/abs/2612.10255v1)

**Authors:** Han Liu, Zesen Zhao, Boyuan Zheng, Hui Shen, Joyce Chai, Z. Morley Mao

**Published:** 2026-12-07

**Categories:** cs.RO, cs.PF

**Abstract:**

Large pretrained visuomotor policies are advancing rapidly, but inference latency limits their deployment in the real world. Asynchronous inference overlaps policy computation with robot execution, yet it can underperform synchronous execution, and faster inference can lower success further. We trace this gap to a start-point mismatch: the arriving chunk assumes its skipped prefix was executed, while the robot followed the previous chunk. Our prefix correction adjusts the first executed increment using the displacement difference between that prefix and the commands issued during inference. After correction, asynchronous success follows the synchronous success curve at d+E, where d is inference delay and E is execution length, both in control steps. FIT applies this correction without retraining and selects the longest execution length with near-optimal success predicted by this curve. Because shorter delays permit longer execution at the same predicted success, the curve and measured latency also determine how many robots can share a GPU. Across six policies on LIBERO-10 and RoboCasa, FIT reduces the per-delay-step slope of the success gap to the synchronous curve by 85%. On RoboCasa, FIT raises a world action model's success by 6.3 percentage points over the official default with 21% fewer inference calls. On a shared GPU, FIT serves twice as many robots as the official default.

### 论文解读
#### 摘要翻译
大型预训练视觉运动策略能力提升很快，但推理时延限制了真实部署。异步推理让机器人执行动作时并行计算下一段动作，却可能比同步执行更差，推理加速也可能降低成功率。作者发现原因是动作块起点不匹配：新块假定被跳过的前缀已执行，机器人实际执行的却是旧块。前缀校正依据两者位移差调整首个执行增量。校正后，异步成功率近似等于同步成功曲线在d+E处的值，d为推理延迟、E为执行长度。FIT无需重训，选择预测成功率接近最优的最长执行长度。六种策略上的成功差斜率幅度下降85%；RoboCasa中X-WAM比官方默认成功率高6.3个百分点、推理调用少21%；共享GPU可服务两倍机器人。

#### 方法动机分析
异步运行消除了等待，却让新动作块从错误的实际位姿开始。作者的核心假设是：在增量位姿控制下，这个交接偏移可从“新块跳过前缀”与“等待期间实际命令”的位移差估计。另一关键观察是固定E时，更短推理延迟会改变窗口末端d+E；如果同步成功曲线非单调，加速可能让任务更难。

#### 方法设计详解
输入为同步成功率曲线S(n)、延迟d、候选块长及策略输出动作。离线阶段在满足d≤E≤H−d的候选中，选出同步成功率处于最佳值一个标准误范围内的最长E；它尽量减少调用又控制预测成功损失。在线阶段累计前缀位移差D=Σ(新块前缀−实际发出命令)，只将首个执行增量改为â_d+0.5D。理想加性运动下剩余偏移为0.5D；半增益也可抑制E=d时修正进入下一请求所产生的交替反馈。夹爪命令不改、不增加推理调用。若n端点跨多个延迟均可达，E随d减小而增加，使执行覆盖窗口近似不变。共享GPU上，无排队条件为机器人数量R乘请求延迟d不超过E。论文测试的仿真控制频率为20 Hz。

#### 方法对比分析
与RTC的生成时前缀约束、时间融合方法的多块动作平均相比，FIT的核心创新与区别是在生成后根据真实发出命令修正交接，不改变策略输入或采样。它利用同步曲线预测不同延迟下的成功率，不必逐个异步配置重新拟合。因而可复用于单次前向ACT，也可组合已有执行方法；前提是动作坐标可累加并能测量真实命令。绝对目标控制可在坐标与跟踪条件满足时自然消除偏移，力控则需另行设计校正。

#### 实验分析（精简版）
六策略覆盖LIBERO-10、RoboCasa及动态物体等环境。校正使成功差斜率从−1.76降至−0.27个百分点/延迟步，幅度下降85%；RoboCasa的X-WAM较官方默认增加6.3个百分点，调用数减少21%。UR7e实机上ACT三项任务各30次，总成功率62.2%，官方默认54.4%。动态目标速度达到5 cm/s时校正收益仅3个百分点；实机只测ACT，GPU多机器人容量主要由仿真评估。

#### 实用指南
作者提供参考实现链接：https://github.com/Detachm/fit-async。复现需测每个策略/任务的同步成功曲线及请求时延，核对延迟、块长约束，并记录实际下发命令（含裁剪和已有修正）。ACT的LIBERO-10设置为500条示范、batch 64、学习率1e−5、12,500步；策略控制频率20 Hz。迁移时应先确认动作空间的坐标一致性，再用消融验证前缀校正对接触、动态目标和裁剪是否稳健。

#### 总结
**校正动作块交接偏移**
1. 测量同步成功率随窗口长度变化。
2. 按推理延迟选择接近最优的最长执行块。
3. 用前缀位移差修正新块首个动作。
4. 用请求时延与执行长度估计GPU服务容量。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.10255v1)
- [arXiv](https://arxiv.org/abs/2612.10255v1)

---

<a id='2612.10357v1'></a>
## [CARIO: Coding Agents for Long-Horizon Mobile Manipulation](https://arxiv.org/abs/2612.10357v1)

**Authors:** Honglei Jin, Haoyang Yu, Wenshuo Chen, Haozhe Jia, Cheng Liu, Changyuan Wang, Zhuyu Qian, Yuan Zhang, Fei Xu, Debang Zhang, Pinhan Fu, Yutao Yue, Xianda Guo

**Published:** 2026-12-07

**Categories:** cs.RO

**Abstract:**

Coding agents built on multimodal large models pursue a goal over many turns by inspecting state, calling tools, and writing programs. Robot systems that use such agents usually add extra structure around them, such as staged workflows, skill libraries, or separate agents that build tools, and it remains unclear how far a general coding agent can go on its own. We study a design we call simple agent, strong tools and present CARIO (Coding Agents with Robotic Interfaces for Operations), in which a general-purpose coding agent serves as the high-level closed-loop policy for long-horizon mobile manipulation. Support for the robot is placed in the tools, which provide visual observation, queries of scene geometry and robot posture, motion control, and execution feedback. In a persistent session, the agent chooses its next observation, action, or Python program based on execution results. Without demonstrations or robot-specific model training, CARIO reaches mean task progress of 0.681 on 50 BEHAVIOR episodes, compared with 0.520 for a baseline coding agent that uses the same model and hand-written task procedures. With identical tools, it also outperforms a fixed write-execute-debug workflow. On a real wheeled dual-arm robot, the same agent completes a multi-stage collection-and-delivery task in each of three runs, and it also handles a simulated restaurant. These results suggest that, with suitable robot tools, a general coding agent can carry out long-horizon mobile manipulation. Project page: https://www.dstarai.com/cario/

### 论文解读
#### 摘要翻译
CARIO让通用编码代理作为移动操作的高层闭环策略，在持续会话中观测状态、调用工具或写Python，并依据结果决定下一步。工具提供视觉、几何与身体查询、运动控制及执行反馈。无需示范或任务专属训练，50个BEHAVIOR实例平均进度为0.681，高于同模型基线0.520；真实双臂机器人三次完成采果送篮。

#### 方法动机分析
长时程操作中，底盘一移动，旧目标坐标可能失效；机械臂可能无法到达候选点；控制器称动作完成，也可能只是手到位而物体仍在地面。若程序按固定顺序执行，这些偏差会累积到后续搬运和放置。作者的核心假设是：通用编码代理本身能承担观察、选择和恢复，前提是机器人工具能准确提供当前几何、身体状态、动作可行性和真实执行结果，因此不必在代理侧叠加机器人专属规划器、固定阶段流程或技能库。

#### 方法设计详解
系统由编码代理、工具运行时和低层控制器组成。代理读取目标、工具文档、会话与观测，运行时推理设置为高，输出工具请求或Python程序；运行时校验并执行，控制器跟踪运动。程序运行期间场景继续变化；失败动作不自动重放。

工具提供三类能力：①场景定位：从相机图像选取像素，查询当前底盘坐标系下的三维表面点；移动后重新扫描，避免沿用过期坐标。②身体状态与可行性：读取实测关节姿态，并预览候选姿态和手臂接近路径，提前识别不可达动作。③执行反馈：底盘、末端、夹爪和关节动作返回控制器报告、实际终点和动作后的新图像。报告只表示运动是否执行，代理仍须通过图像确认物体是否抓到、是否放稳。工具可由代理直接调用，也可在Python中组合分支和循环；代理自行选择观测、动作、程序及完成时机。迁移至真实机器人时，替换平台工具实现，保持代理会话和接口契约。

#### 方法对比分析
许多机器人语言模型依靠预训练技能、运动规划器或固定工作流。CARIO将专用支持集中于工具接口，代理自主决定任务推进、查询和恢复；相比固定程序调试流程，它能观测后再改程序或直接行动。适用于环境变化、需多次核验的长任务，但反馈检查增加调用并减慢执行。

#### 实验分析（精简版）
BEHAVIOR实验在10项任务、每项5个实例上评估。CARIO平均任务进度Q为0.681，同模型RoboHarness为0.520；完成实例数分别为25/50和20/50。十个共享实例的消融中，CARIO的Q为0.878，去掉动作后图像降至0.644，固定写入—执行—调试流程为0.702，表明图像反馈与自主交互组织都有贡献。真实机器人三次约一小时的采果送篮均完成。消融仅五项任务各两例，实机仅三次同类任务；抓取重试仅63%恢复成功，铰接小部件和长距离导航仍困难。

#### 实用指南
论文使用GPT-6-Astra、RGB-D与腕部相机、持续Python会话及受限动作接口，但未提供完整复现细节。复现需将查询绑定最新观测/坐标系，回传实际终点和动作后图像，并禁止失败命令自动重放。项目页为dstarai.com/cario，正文未说明代码许可。迁移至ROS2/Autoware，可将带时间戳、坐标系和拒绝原因的查询/动作封装为工具；这是工程推断，论文未测试。

#### 总结
核心思想：以可靠工具赋能通用代理
1. 接收任务目标，读取当前图像和机器人状态。
2. 查询三维位置与可达性，选择合适动作或生成程序。
3. 执行动作，获取报告、实际终点和新图像。
4. 核验物理效果，调整或重试，直到目标满足。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.10357v1)
- [arXiv](https://arxiv.org/abs/2612.10357v1)

---

<a id='2612.10383v1'></a>
## [RoadSplat: Feed-forward Road Surface Reconstruction with Meshgrid Gaussian](https://arxiv.org/abs/2612.10383v1)

**Authors:** Dahang Huang, Kangwei Liu, Bo Zheng, Jianbin Chen, Shaohua Qian, Wang Chengliang, Fan Ren, Yifeng Pan, Ji Tao

**Published:** 2026-12-07

**Categories:** cs.CV

**Abstract:**

Accurate 3D road reconstruction is crucial for autonomous driving. Recent 3D Gaussian Splatting (3DGS) methods achieve high-fidelity rendering but rely on time-consuming per-scene optimization. Feed-forward architectures bypass this bottleneck but predict unconstrained primitives, causing severe geometric fragmentation on texture-less asphalt. To resolve this, we propose RoadSplat, an optimization-free, feed-forward 3DGS framework. RoadSplat introduces a strong geometric prior by anchoring Gaussian primitives to a trajectory-guided reference meshgrid. Furthermore, a height-adaptive pillar sampling mechanism lifts multi-view features into a structured Bird's-Eye-View (BEV) representation. This design robustly recovers the true 3D topology and decodes physical attributes in a single forward pass. Extensive experiments on large-scale datasets demonstrate that RoadSplat achieves state-of-the-art rendering fidelity and geometric consistency. By eliminating per-scene optimization, our method delivers a superior accuracy-efficiency trade-off while simultaneously outputting accurate 2D semantic maps. Our project page is at https://zackh2002.github.io/RoadSplat_HomePage/

### 论文解读
#### 摘要翻译
RoadSplat提出一种无需逐场景优化的前馈3D高斯道路重建方法。它将高斯锚定在由车辆轨迹引导的网格上，通过高度自适应柱采样把多视角特征提升到BEV，再一次前向预测道路几何、外观和语义。作者报告其在nuScenes上兼顾重建质量、语义一致性与速度。
#### 方法动机分析
逐场景拟合高斯虽能得到细致图像，却要为每段道路反复优化；一般前馈重建省时，却容易在纹理单一的沥青上把高斯放散，出现断裂、孔洞和漂浮点。RoadSplat的核心假设是道路相对车辆轨迹具有可用的连续拓扑先验：先约束基元位于规则网格附近，再学习高度和表面属性，可以减少稀疏视角下的位置歧义。
#### 方法设计详解
输入为带相机位姿的连续图像。VGGT骨干和DPT头提取透视特征与深度；轨迹在地面平面上生成0.05米间隔的网格锚点。每个锚点沿高度方向在±0.4米范围放置11个采样点，注意力根据多视角投影特征选择合适高度，随后将修正坐标重新投影、双线性采样并融合视角。门控时序融合在当前观测与历史BEV特征间自适应取舍，以应对车辆、遮挡和极端视角。高斯头输出颜色、不透明度、水平尺度和偏航角；垂直尺度固定为0.01，使基元呈薄片状。语义头则为相同基元预测类别。光栅化后获得RGB、深度和语义图，并用道路区域内的重建、深度与语义损失联合训练。训练使用nuScenes，700场景训练、150场景验证；30,000次迭代、batch size 16，在16张PPU-ZW810E GPU上约需40小时。
#### 方法对比分析
与RoGS等逐场景优化方法相比，RoadSplat以固定网格和属性预测替代反复拟合，重点是处理整段连续道路而非单帧自由场景；与平面BEV提升相比，柱采样保留局部起伏与路缘高度变化。共享高斯同时承载几何和语义，也使渲染边界与表面位置一致。它适用于有连续位姿和相机图像、关注道路表面地图与新视角渲染的场景。
#### 实验分析（精简版）
论文在10个nuScenes验证场景上比较。相同2 Hz输入下，RoadSplat处理20秒序列耗时9.36秒，达到22.25 dB PSNR和0.56 mIoU；RoGS两轮优化耗时8.61秒，PSNR为17.61 dB、mIoU同为0.56。RoGS改用12 Hz输入后PSNR为21.78 dB，但耗时增至22.61秒。时序融合消融影响最大，去掉后PSNR/mIoU由22.25/0.56降到19.19/0.51。局限是量化数据来自少量场景，语义监督为Mask2Former伪标签，且未给出直接几何误差；AnySplat仅作定性比较。
#### 实用指南
复现时需准备nuScenes多帧图像、相机标定与轨迹，构建高密度BEV锚点并确保高度先验与坐标系一致。作者训练约40小时且用了16张PPU-ZW810E GPU，硬件门槛较高。实际迁移可先检查轨迹漂移、动态遮挡和伪标签质量，再评估坡道/路缘几何；作者也提出后续加入环视相机、Radar或稀疏LiDAR，并处理噪声里程计。项目页提供于论文摘要链接。
#### 总结
核心思想：轨迹网格约束道路高斯
1. 多帧图像提取透视特征与深度。
2. 轨迹生成网格，在高度柱中采样并融合时序BEV。
3. 预测共享的几何和语义高斯，渲染道路结果。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.10383v1)
- [arXiv](https://arxiv.org/abs/2612.10383v1)

---

<a id='2612.10453v1'></a>
## [CleanGuide: Clean-Action-Aligned Guidance for Deployment-Time Adaptation of Diffusion Policies](https://arxiv.org/abs/2612.10453v1)

**Authors:** Seunghun Oh, Chong Han, Chen Tang

**Published:** 2026-12-07

**Categories:** cs.RO

**Abstract:**

Diffusion policies provide expressive priors over multimodal action chunks, but may be misaligned with deployment-time objectives unseen during training. Gradient-free guidance can adapt a frozen policy to these objectives using only forward cost evaluations. However, guidance operates at intermediate denoising steps, whereas the deployment cost is naturally defined on the rollout induced by an executable clean action chunk. Existing methods bridge this gap with reverse-space guidance proxies that may not faithfully reflect the final clean-action cost. We introduce CleanGuide, a training-free deployment-time adaptation method that resolves this mismatch by deriving its denoising target directly in executable clean-action space, where deployment costs are evaluated. We further introduce a schedule-aware local Gaussian proposal to efficiently generate clean-action candidates online. This clean-action formulation and efficient approximation allow CleanGuide to achieve the strongest overall task performance while enhancing trajectory efficiency and maintaining low inference latency. Across Simple2D, NarrowPassage, and U-trap with unseen obstacles, CleanGuide achieves the highest or tied-highest success rates of 99%, 89%, and 100%, respectively. In 7-DoF Panda motion planning, it achieves 79.4% success, with 31% lower per-cycle replanning time and a 20% lower detour ratio than the strongest baseline. On four MuJoCo residual-reward tasks, CleanGuide achieves the best total return among gradient-free baselines.

### 论文解读

#### 摘要翻译

扩散策略能表达多模态动作块，但预训练目标可能与部署时新出现的障碍或奖励不一致。CleanGuide 将引导目标定义在实际执行的干净动作块空间，并用随噪声日程变化的局部高斯分布生成候选。论文在二维避障、7自由度 Panda 规划和四项 MuJoCo 任务上报告了竞争力。

#### 方法动机分析

微调需要额外数据和模型更新；梯度引导需要对动力学与代价求导，无法直接处理不可微目标。梯度自由方法虽然只需前向 rollout 代价，却往往在仍含噪的反向状态上评价候选，或者依赖清洁动作代理。代理代价与最终可执行动作的真实代价可能错位。CleanGuide 的核心假设是：先验策略应继续提供行为分布，而新目标只通过可计算的前向代价改变采样；因此引导应在真正执行的清洁动作空间中形成。

#### 方法设计详解

给定观测和冻结扩散策略，策略生成长度为 H 的动作块。对每个噪声层，作者从 KL 正则化目标推导出适配分布：先验动作块按 `exp(-J/λ)` 加权。进一步利用扩散前向核和 Tweedie 恒等式，得到该噪声层应使用的清洁预测，它是“与当前噪声状态相容”的清洁动作条件分布的代价加权均值。

精确条件分布难以采样，于是算法在冻结去噪器输出附近构造高斯候选：均值是当前清洁预测，协方差为 `γ²(1-ᾱ_k)I`。噪声较大时候选更分散，接近去噪终点时逐步收窄。每个候选动作块由前向模型 rollout，以新部署代价评分；指数权重形成清洁动作均值，再代入 DDPM 或 DDIM 的反向更新。整个过程不需要代价梯度，也不为每个候选额外调用去噪器。主运动规划设置为动作块 H=16、每轮执行 Hexec=8、15步 DDIM、随机性 η=0.5，每个引导步评估 N=64 个代价；MuJoCo 采用 K=10、每轮执行一个动作。

#### 方法对比分析

GG-DP 用代价梯度引导，依赖可微目标。GRACE 对反向状态候选直接评分，DOIT 把反向状态候选转换为清洁动作代理后评分。CleanGuide 直接对可执行清洁动作块评分，并在同一空间计算加权目标，因此避免代理误差把引导带向高代价的最终动作。它与 MPPI 一样采用代价加权均值，但将此操作嵌入扩散去噪；其局部高斯尺度还随噪声层调整。适用于有前向模型、代价可评估但不可微且在线计算预算有限的策略适配任务。

#### 实验分析（精简版）

实验以相同冻结策略、采样器和测试实例比较方法，并在独立验证集选择各方法超参。二维未见障碍场景的成功率为 Simple2D 99%、NarrowPassage 89%、U-trap 100%。Panda-Spheres3D 六个未见障碍、500个测试试验中，CleanGuide 成功率 79.4%，略高于 DOIT 的 78.0%；每轮耗时 273.6 ms，低于 DOIT 的 393.8 ms，绕行比也由 2.10 降至 1.68。四项 MuJoCo 任务中，它在梯度自由方法里取得最高总回报，平均每集 2.28 秒，略快于 GRACE 的 2.39 秒。消融支持噪声感知候选：NarrowPassage/Panda 成功率为 89%/79.4%，反向状态代理为 43%/51.2%。局限是 rollout 代价仅覆盖当前动作块预测时域，局部高斯可能漏掉远处或多模态的优质动作；Panda 证据来自模型化评估，论文未报告真实机器人部署。

#### 实用指南

实现需有冻结策略、前向 rollout 模型和部署代价函数。`γ` 与温度 `λ` 在验证集选择；运动规划搜索网格分别为 `{0.5,0.75,1,2}` 与 `{0.03,0.1,0.3}`。代价可批并行；预算紧张时仅在最后 L 个去噪步骤引导。正文未给代码仓库链接，复现需自行实现模型接口与代价。迁移到自动驾驶可把碰撞、道路边界或舒适性编码为代价，并进行闭环验证。

#### 总结

核心思想：在可执行动作空间中引导。

1. 冻结预训练扩散策略，依据当前观测生成含噪动作块。
2. 在去噪预测附近按噪声尺度抽取干净候选，并对 rollout 代价评分。
3. 用代价权重求清洁动作均值，更新反向扩散并执行动作块前缀。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.10453v1)
- [arXiv](https://arxiv.org/abs/2612.10453v1)

---

<a id='2612.10446v1'></a>
## [Coarse-to-Sparse Diffusion for Efficient Image and Video Generation](https://arxiv.org/abs/2612.10446v1)

**Authors:** Howard Xiao, Weiwei Wu, Gordon Wetzstein

**Published:** 2026-12-07

**Categories:** cs.CV

**Abstract:**

Diffusion models have been widely used for visual content generation, but self-attention in diffusion transformers scales quadratically with the number of generated tokens, making it substantially more costly to scale to higher resolutions and longer videos. The power-law spectra of images and videos suggest that diffusion models resolve coarse low-frequency structure early in denoising, with attention increasingly localized as high-frequency details emerge. We propose Coarse-to-Sparse (C2S) Diffusion, a principled framework that accelerates diffusion models by progressively increasing resolution and localizing attention during denoising. To this end, we use the model's power spectrum to determine spatiotemporal coarse and sparse schedules with only two hyperparameters. C2S accelerates pre-trained diffusion models training-free by up to 12.8x on images, 7.6x on videos, and 86.6x with few-step distillation, generating faster than one base-model denoising step while maintaining high generation quality. It also accelerates world-action models while maintaining success rate, improves quality and efficiency with post-training, and supports pre-training with an order of magnitude less compute.

### 论文解读
#### 摘要翻译
扩散 Transformer 的自注意力随生成 token 数平方增长，高分辨率图像和长视频成本很高。作者观察到去噪先确定低频整体结构、再生成高频细节，注意力也会逐步局部化。据此提出粗到稀疏（C2S）扩散：逐步提高分辨率并收窄注意力窗，由数据功率谱计算时空调度，仅需两个阈值。方法无需改动预训练网络，并可扩展到训练与机器人 world-action 模型。
#### 方法动机分析
单独渐进升分辨率，最终仍恢复全计算；只稀疏注意力则留下投影和 MLP 成本。C2S 假设低频比高频更早可靠、已确定内容只需局部上下文细化，因而把早期计算用于低分辨率全局构形，后期再集中到局部细节。
#### 方法设计详解
先拟合 latent 幂律频谱 `Pω=A|ω|^-β`。粗调度以 δ 判断频率何时足够由数据主导，选择 Nyquist 截止能覆盖该频率的最低支持分辨率；视频分别拟合空间和时间谱。稀疏调度用 Wiener 后验不确定性 `Uω=σ²/(Pω+σ²)`，把 `Uω≤η` 的最高频率视为已解析，再按 `a(t)=G(t)/ωη(t)` 设窗口宽度，`G(t)` 为当前 token 网格尺度。噪声下降时，窗口随分辨率升高而局部化。图像用交替行/列优先展平的 FlashAttention 滑窗，视频和 world-action 用 NATTEN 三维邻域核，条件 token 保留完整交互，损失仍为速度预测平方误差。训练时按频率定义噪声路径，使频率从首次进入粗网格 Nyquist 范围时开始学习。预训练谱由训练 latent 估计；推理复用底模频谱。两项阈值在独立于评测的少量提示上选取，训练免改方案则直接将既有去噪器接入调度。
#### 方法对比分析
SPEED 等方法只减少早期 token，注意力压缩只降低二次项；C2S 联合处理两者，窗口还会随频谱动态变化。相比之下，C2S 的创新贡献是联合调度 token 数与注意力交互范围，并让窗口随谱动态变化；它无需学习路由器，可与采样步数削减、蒸馏和特征缓存叠加。
#### 实验分析（精简版）
500 条 4096² 图像提示、单张 B200 上，C2S 对 Ideogram 4/FLUX 3 分别加速 12.8×/8.2×，质量指标接近 Full-Dense。WAN 2.2 在 200 个 5 秒、16 FPS 视频提示上，720p/960p 加速 3.9×/7.6×，VBench 分为 0.8285/0.8288，基线为 0.8269/0.8237。LingBot-VA 在 RoboMME 仿真成功率为 31.4% 对 30.5%，速度约快 2.5×。限制是机器人证据仅单模型仿真；调度共享平均谱；预训练只验证 0.3M–57M 参数图像 DiT 和 1 万张图像。
#### 实用指南
作者按目标 latent 预先拟合频谱，并在独立小提示集上选 δ、η。图像默认 48/50 步，WAN 2.2 为 40 步；去噪计时用单张 B200、batch=1，不含文本编码和 VAE 解码。复现应针对目标 VAE 与分辨率重测频谱，并比较端到端时延和质量。作者图像实验用 500 个提示、WAN 视频用 200 个提示，并将基线步数调到不低于 C2S 的运行时间。迁移机器人前还需检验闭环成功、安全约束及延迟尾部。
#### 总结
核心思想：按频谱动态分配去噪算力。
1. 测量 latent 空间与时间频谱。
2. 用 δ 决定每步分辨率。
3. 用 η 估计频带不确定性并设定局部窗口。
4. 联合调度完成生成或训练。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.10446v1)
- [arXiv](https://arxiv.org/abs/2612.10446v1)

---

<a id='2612.10961v1'></a>
## [GUAVA: GUiding Adaptation to Virtually Any Modality](https://arxiv.org/abs/2612.10961v1)

**Authors:** Michelle Li, Milan Ganai, Marco Pavone

**Published:** 2026-12-07

**Categories:** cs.LG, cs.AI, cs.CV, cs.RO

**Abstract:**

The physical world contains a wide range of modalities that are largely absent from foundation model pre-training, many of which may never be represented in internet-scale datasets. While modern foundation models have demonstrated increasing effectiveness in limited-data settings, it remains unclear whether these capabilities extend beyond text and images. To this end, we investigate modality onboarding, the adaptation of pre-trained models to novel input and output spaces. We specifically study how to best use the weights of a large pre-trained model to improve performance on low-data prediction challenges. Our study focuses on five such modalities: force, embodied navigation, EMG to pose, olfaction, and molecular toxicity. We systematically compare in-context, parametric, and agentic harness methods alongside specialist baselines across data budgets ranging from as few as 16 examples to full datasets. We find that leveraging the general knowledge of foundation models is not straightforward when inputs are unfamiliar. Across modalities, in-context methods alone provide limited benefits, while parametric methods and agentic harnesses enable substantially stronger adaptation. We also study scaling curves to quantify how difficult it is to learn each modality and how data-efficiently each method learns, and then identify specific design choices that facilitate onboarding new modalities. Together, these findings provide practical guidance for GUiding Adaptation to Virtually Any (GUAVA) new modality. More broadly, we view modality onboarding as a promising path toward foundation models that keep learning after training. As LLMs increasingly become the common interface to new sensors and data sources, the ability to adapt in a data-efficient manner to previously unseen modalities could be central to building general-purpose intelligent systems.

### 论文解读

#### 摘要翻译
GUAVA研究如何把预训练模型接入训练中罕见的新模态。作者在力觉、具身导航、肌电到手姿、电子鼻嗅觉和分子毒性五类任务上，比较上下文学习、参数训练、代理工具链及领域专家模型，并考察从16个样本到完整训练集的效果。提示中加入例子通常帮助有限；微调和代理方案更能学会解释陌生信号。不同模态的数据效率差异明显，适配策略也应随样本预算变化。

#### 方法动机分析
以往少样本学习常假设模型已经理解输入，只需从例子获得任务知识。新传感器打破了这一假设：模型可能连信号与目标之间的表示关系都不熟悉。作者因此提出模态接入问题，检验“先学会读信号”是否比单纯提供更多上下文更关键，并把机器人力觉、导航等与生物信号和分子数据放在统一对照框架中。

#### 方法设计详解
研究把每项任务统一成任务说明、输入输出对、训练预算、验证集和对应指标。主干采用Qwen3.6-35B-A3B，比较零样本、ICL、RAG、可学习检索、LoRA、KV-prefix、检索加微调以及代理harness。LoRA冻结主模型，仅学习低秩参数更新；KV-prefix学习一段连续前缀状态。二者通过训练把陌生信号映射到目标格式。ICL把训练例直接放进提示，RAG只检索最相似的5例。代理路线由教师模型检查训练数据、试验特征和算法，生成代码与说明包；测试时，冻结学生使用该包调用专门训练的经典模型，必要时再结合视觉判断。

训练样本按16例起步、约四倍递增至全量。主模型思考关闭、贪心解码，上下文为262,144 tokens；LoRA使用rank 32、学习率2×10⁻⁴、batch 8，KV-prefix长度256、学习率2×10⁻³。代理教师最多迭代8轮，以验证表现选择工具包。任务覆盖分类、候选匹配和连续结构化预测：例如力觉输入为拔出前后11秒的三轴力，输出成功概率；导航输出16个路径点；肌电输出10时刻、每时刻20个手指关节角。

#### 方法对比分析
核心差别在于适配知识放在哪里：ICL/RAG把样例放在上下文中，LoRA和KV-prefix改变可学习参数，代理则让教师把数据分析转成任务专用算法。后两类路线能直接塑造对新信号的处理过程，因而更适合模型原本缺少该模态经验的场景。方法并非全局排序：极少样本时，示例提示仍可作为起点；数据增多后，LoRA、KV-prefix和RAG-FT通常增长更快。代理方法的价值在于利用模型编程和工具能力，而不是保证某种固定模型结构更优。

#### 实验分析（精简版）
五类任务的训练集规模为516至103,866例，每个方法设置运行3个随机种子。跨21个任务预算设置，LoRA、KV-prefix、RAG-FT和代理harness整体优于纯ICL、RAG及零样本，四种领先方法彼此差异不显著。力觉任务在516例完整训练预算时，微调路线AUROC约0.90，相比0.50随机参考线有明显提升。EMG全量训练时，代理方案相关性约0.20，显著高于多数接近零的LLM路线；但专家检查点约0.26且训练数据更多。总体数据缩放拟合R²为0.81。结果来自离线数据集；导航使用基准验证集并将路径重采样到16点，故与原榜单不可直接比较。

#### 实用指南
论文给出了模型、主要超参数、数据协议和代理提示，足以复现对比框架；但不能由文中确认完整代码或模型权重已公开。迁移到机器人传感器时，可先比较ICL与LoRA，再用代理自动试验统计特征和经典模型；保持传感器/场景留出，并单独检查标定漂移、闭环可靠性和延迟。论文的力觉实验只研究单一装配板拔出成败，不是控制策略或实机泛化证明。LLM训练每次使用两张GPU，代理迭代成本和推理耗时未统一报告。

#### 总结
核心思想：让模型先学会读懂新信号

1. 定义陌生模态的输入、输出与评测任务。
2. 按数据预算对比提示、检索、参数训练和代理工具链。
3. 用留出集和专家基线判断各路线何时有效。
4. 根据模态结构与数据量选择适配方法，并验证迁移边界。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.10961v1)
- [arXiv](https://arxiv.org/abs/2612.10961v1)

---

<a id='2612.11176v1'></a>
## [OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech](https://arxiv.org/abs/2612.11176v1)

**Authors:** Mykhailo Shtopko, Ihor Stepanov, Dmytro Vodianytskyi, Oleksandr Lukashov

**Published:** 2026-12-07

**Categories:** cs.CL, cs.CV, cs.IR, cs.LG, cs.SD

**Abstract:**

Multimodal embedding models are usually built from separate towers, with a language model, a vision encoder and an audio encoder that together run hundreds of millions of parameters per input. We present OmniDeBERTa, a family of compact encoders in which text, images and speech pass through one DeBERTa trunk with a feed-forward expert per modality. The encoder is trained from scratch, and the only pre-trained network used in training is a multi-tower teacher, EmbeddingGemma-2, which supervises two depths of the student. A middle layer predicts discrete codes of the teacher's patch and frame features, and the top layer matches the teacher's embeddings and their neighbourhoods. Masked language modelling and cross-modal reconstruction in the same trunk let the encoder also make token-level decisions and write captions and transcripts without a decoder. With 115M active parameters, OmniDeBERTa-300M-A115M-Embedder scores 66.3 on MTEB(eng, v2), 1.2 points below the teacher's public results, reaches 91.5% of the teacher on the English non-OCR tasks of MIEB with 2.7x fewer active parameters per image, and comes within 1.2 points of it on the English speech tasks of MAEB. The 4-layer OmniDeBERTa-100M-A30M-Embedder, with 30M active parameters, keeps 96.7% of the teacher's MTEB score. OmniDeBERTa-300M-A115M-Base transcribes LibriSpeech with 3.6% and 7.3% WER on test-clean and test-other, close to Whisper small.en, and reaches 79.0 CIDEr zero-shot on NoCaps with selection among six candidates. All Embedders share the teacher's vector space and, on GPU with our fused kernels, encode images and speech 4-18x faster than the teacher.

### 论文解读

#### 摘要翻译

OmniDeBERTa提出一组紧凑多模态编码器，让文本、图像和语音共用DeBERTa主干，并以按模态分流的前馈专家保留专门处理能力。学生从头训练，以EmbeddingGemma-2监督中间层预测patch/帧离散码、顶层对齐嵌入邻域；掩码重建还支持词元判断、字幕和转录。115M活跃参数版本在MTEB英语v2得66.3；图像和英语语音质量接近教师，GPU编码速度报告为教师的4–18倍。基础版还可不借助解码器转录语音和描述图像。

#### 方法动机分析

独立模态塔质量强，却让每种输入都执行较大模型，并需要分别压缩、部署和维护。作者假设教师的全局嵌入与局部patch/帧目标足以迁入共享编码器，固定模态专家以较低单次计算保留容量；不同粒度的监督分置不同深度。

#### 方法设计详解

图像先缩放到256×256并切为256个16×16 patch；语音转成16kHz、128-bin log-mel，经两层步幅卷积形成每40ms一个的词元；文本用分解词嵌入。三路输入以任务标记组装成同一序列，进入16层、768维DeBERTa主干。注意力共享，FFN按模态固定路由，图像行列坐标编码进相对位置；每词元激活约115M参数，媒体stem合计1.4M。

训练分两阶段：先从头训练稠密模型，再把FFN复制为三个模态专家继续训练。唯一的预训练教师EmbeddingGemma-2离线产生目标，不向学生提供权重。第12层预测教师视觉patch和音频帧的k-means码；顶层池化向量用余弦损失对齐教师，并匹配batch内样本相似度及近邻bank上的教师相似度分布。关系损失用于避免逐向量对齐压缩样本间距离。学生还执行掩码语言建模、图文/语音文本互相重建和短语分割。生成时追加掩码槽，按置信度逐轮填词，并限制同轮竞争的左侧窗口，从而用编码器本身转录或写短描述。训练使用8张RTX PRO 6000 GPU；主模型稠密阶段100k步、专家阶段250k步。

#### 方法对比分析

与CLIP、SigLIP等分别编码文本和图像的双塔相比，OmniDeBERTa把文本、图像和语音放入共同主干，并利用固定路由使单模态输入不运行其他模态的FFN。与多模态语言模型转成的嵌入器相比，它不需大型生成式语言模型处理媒体。掩码词元、分割和迭代填空让其也能执行判别与生成；贡献在于分层蒸馏、模态专家和多目标训练的组合。

#### 实验分析（精简版）

在MTEB英语v2的41项任务上，300M版本得66.3，教师得67.53；仅30M活跃参数的100M版本仍得65.27。MIEB英语非OCR子集上，115M活跃参数版本得52.6，是教师57.5的91.5%；MAEB英语语音子集各尺寸得51.0–51.7，教师为52.9。Base在LibriSpeech test-clean/other的WER分别为3.59%/7.29%，NoCaps六候选选择的CIDEr为79.0。单张RTX PRO 6000上，300M版本图像、30秒语音编码均为6.1ms，教师分别为21.0ms和26.9ms。主要优势是参数复用、共享向量空间和多任务能力；局限是英语范围、图像不支持读字、没有正式分割基准，且速度依赖定制融合核。作者未训练等预算塔式基线，且只有单条训练轨迹，结构贡献仍需严格对照。

#### 实用指南

作者在Hugging Face发布Base、三个Embedder和Discriminator，可通过Transformers或Sentence Transformers加载，并需启用`trust_remote_code=True`；嵌入维度为768并做L2归一化。文本最长8192词元，图像统一变形缩放到256×256，音频为16kHz单声道且建议切分到60秒以内。部署可按模态只加载对应路径，也提供ONNX的fp32、fp16和int8图；100M版本的int8文本图约75MB。复现需关注教师提示模板、图像分辨率、耦合掩码比例、关系蒸馏bank和块式解码设置。迁移到机器人传感器时，可借鉴局部特征加共享空间的分层蒸馏，但点云、深度、时序及传感器标定都需新增数据与验证。

#### 总结

核心思想：分层蒸馏压缩多模态塔

1. 将文本、图像patch、语音帧映射为统一词元序列。
2. 共享注意力并按模态选择轻量FFN专家。
3. 中层学习教师局部离散码，顶层学习教师嵌入及邻域关系。
4. 用掩码重建和分割训练决策与生成能力。
5. 按任务加载同一编码器及所需模态路径。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.11176v1)
- [arXiv](https://arxiv.org/abs/2612.11176v1)

---

<a id='2612.11463v1'></a>
## [CausalViT: A Native Causal Vision Encoder at Million-Token Scale](https://arxiv.org/abs/2612.11463v1)

**Authors:** Muxi Diao, Lele Yang, Jiankang Chen, Bin Wen, Jiapeng Chen, Yulong Chen, Haonan Fan, Kaiyu Jiang, Yingxin Li, Changyi Liu, Xinwei Long, Na Nie, Yijie Nie, Jianxiong Wang, Qingliu Wu, Yu Xia, Qi Zhang, Tianke Zhang, Xuanyu Zheng, Lingzhi Zhou, Tingting Gao, Chengru Song

**Published:** 2026-12-07

**Categories:** cs.CV

**Abstract:**

We introduce CausalViT, a native causal vision encoder that scales to millions of visual tokens under constant history memory while preserving fine-grained spatial semantics. At its core lies a 3:1 hybrid spatiotemporal backbone pairing intra-frame bidirectional interaction with strict cross-frame causality: Kimi Delta Attention (KDA) propagates long-range temporal context through a fixed-size recurrent state, while Mixture-of-Time Attention (MoTA) provides direct access to bounded recent neighborhoods, backed by continuous-time encoding and bespoke hardware-efficient kernels. Pretrained in two stages---first on 20B image-text pairs, then on 5B image-text and 1M-hour video-text data (captions and QA)---CausalViT serves as a standalone, transferable visual backbone. To further cut downstream LLM prefill cost, we pair it with PatchSelector, a query-independent sparse token selector over CausalViT's contextualized features, and dense-to-sparse on-policy distillation (D2S-OPD). Under fair comparisons, CausalViT surpasses mainstream vision encoders across image retrieval, image understanding (+3.40 average), and frozen-encoder long-video benchmarks, while PatchSelector removes 60%-75% of visual tokens with near-lossless accuracy and delivers a 2.23x LLM prefill speedup at 256K context. These results establish CausalViT as a scalable, drop-in causal vision backbone for image understanding, hour-long video reasoning, live video streams, and multi-turn multimodal agents.

### 论文解读

#### 摘要翻译

CausalViT是一种因果视觉编码器，目标是在历史记忆量不随视频变长的条件下处理数百万视觉token，并保留细粒度空间语义。它采用混合时空骨干：帧内双向交互，帧间严格因果；Kimi Delta Attention（KDA）用固定大小递归状态传播远程信息，Mixture-of-Time Attention（MoTA）直接读取有限的近期邻域。模型先在200亿图文对上学习图像语义，再用50亿图像和100万小时视频的描述及问答数据学习时序。为降低语言模型预填充开销，作者还提出查询无关的PatchSelector与稠密到稀疏在线蒸馏。报告称在图像检索、图像理解和长视频任务上优于对照；选择器可移除60%—75%视觉token，在256K上下文实现2.23倍预填充加速。

#### 方法动机分析

逐帧视觉编码缺少跨帧状态，迫使语言模型从长序列中重建运动与事件；全局时空注意力又使计算、缓存随视频长度快速增长。CausalViT的假设是远程上下文可压缩进递归状态，近期视觉细节仍需显式访问，同时帧内语义应保留全局交互。由此将时序建模放入视觉编码器。

#### 方法设计详解

图像与视频切成14×14 patch，保留宽高比并编码帧序号、经过时间和采样间隔。24层主干按六组堆叠，每组为三层KDA、一层MoTA。KDA从GDN转换而来，以固定大小状态递归传递远程信息；通道级衰减让不同特征保留不同时间尺度，零初始化残差保证刚转换时与原GDN等价。MoTA让当前帧patch全局互看，同时只为每个位置读取过去最多8帧中3×3空间邻域，并用联合softmax融合当前与历史候选。这样帧数增加时历史缓存保持有界，固定分辨率下计算随帧数线性增加。

输出特征送入PatchSelector后再投影给语言模型。选择器融合每个token本身、与前帧之差、与空间邻居的对比及边界标记，分时间块按预算做Top-K；它不看问题，因此同一视频的筛选结果可以缓存复用。冻结语言模型的描述似然与预算约束构成选择奖励。D2S-OPD再让稀疏输入学生模型匹配完整视觉输入教师模型在学生自身生成前缀上的词分布，只更新语言模型。训练规模方面，图像阶段全局batch为32K，最高学习率5×10⁻⁴；视频阶段在图像语义基础上加入5B图像与1M小时视频数据。

#### 方法对比分析

逐帧ViT把时序推理留给语言模型；全局时空注意力则直接连接整段视频，代价随长度增加。CausalViT将职责拆给两种互补机制：KDA压缩远程历史，MoTA保留近期空间细节。PatchSelector则压缩已经带有上下文的视觉特征，区别于依赖问题或语言模型注意力的裁剪方式；代价是查询无关选择必须为未知问题保留通用信息。

#### 实验分析（精简版）

在冻结编码器、相同下游适配设置下，Stage 2 CausalViT在Video-MME、MMVU和LVBench平均43.50分，逐帧Stage 1版本为42.37分。Qwen3.5-4B经D2S-OPD后保留40%视觉token，平均57.63分，距同一模型全量输入57.85分差0.22；大模型在256K上下文的语言模型预填充提速2.23倍。视频平均增益并非每项任务一致：因果编码消融中Video-MME略降。速度数据针对LLM预填充或单层算子，不是端到端实时视频延迟；训练语料规模巨大，独立复现和真实流式性能尚待验证。

#### 实用指南

迁移时应分别评估编码器吞吐、历史缓存和LLM预填充，不能只看token压缩率。复现需要处理动态分辨率、可变帧间隔、因果缓存及并行分片边界；实现用FlashAttention、TileLang和序列并行KDA，未给完整配置。对机器人视频，可将递归全局状态与近期局部证据结合，并按时间块分配视觉预算；是否适用于闭环控制还需测相机时间戳抖动、快速运动和决策延迟。文中提供项目主页，但报告未明确可获取的代码与权重清单。

#### 总结

核心思想：压缩远史，保留近景。

1. 图像与视频帧切块，并编码真实时间信息。
2. KDA递归记住远程上下文，MoTA读取近期局部细节。
3. PatchSelector按预算筛选上下文特征，D2S-OPD适配语言模型。
4. 在长视频任务验证精度与预填充收益，并继续检查端到端流式性能。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.11463v1)
- [arXiv](https://arxiv.org/abs/2612.11463v1)

---

