time: 20261222

# Arxiv Computer Vision Papers - 2026-12-22

## Executive Summary

## 近期 Arxiv 计算机视觉论文执行摘要（2026-12-22）

这批论文的共同关注点，是让视觉模型更好地表示和评估**动作带来的变化**。在机器人与世界模型研究中，CLEAR 将场景结果和动作轨迹分开建模；ChangeJEPA 直接预测与规划相关的几何变化；LeWM 案例研究则揭示，模型预测的终点未必能正确排序实际动作。另一条相关方向是检查生成视频是否呈现了动作应有的空间后果：MTS-Bench 为此提供了逐案评测框架。

机器人研究也在向更实用的控制流程推进。意图感知修正只在策略动作偏离目标时介入；WBC-Agent 将技能编写、仿真验证与感知落地串成持续改进流程；连续体机器人观测器则尝试统一不同位置和类型的稀疏传感信息。生成模型方面，TangentQuant 将帧间变化纳入低比特量化目标，PRICE 按误差传播风险和计算预算安排扩散缓存。ALWM 则探索让紧凑视觉潜变量承载可供语言推理使用的未来事件信息。

**较值得关注的论文**各有侧重：

- **CLEAR**：把“场景变成什么样”和“机器人如何完成动作”分别表示，在 LIBERO、RoboTwin 和有限真机任务上取得较高成功率。其路线多样性与真机结果值得细读，同时需留意真机任务范围较窄。
- **ChangeJEPA**：把预测目标缩小到规划所需的几何变化，展示了减少无关状态预测的一种清晰思路。平均成功率为 90.61%，但任务几何代理、跨研究基线设置和缺少真机验证限制了结论范围。
- **Mind the Space**：提供评价视频空间状态演化的基准，能区分“动作看起来做了”和“空间后果正确”这两类能力，对视频世界模型评测尤其有用。
- **WBC-Agent**：展示代理生成和修复人形全身技能的系统流程，并包含 Unitree G1 演示；适合关注长时序控制和仿真到实机研究的读者。
- **TangentQuant** 与 **PRICE**：分别针对视频扩散的时间一致性和扩散推理的预算内缓存，给出了兼顾生成质量与计算效率的具体方法。

值得进一步关注的研究方向包括：用任务相关变化而非完整画面作为世界模型目标；把动作意图、执行轨迹和真实闭环效果纳入统一评估；通过选择性干预保留策略原有技能；以及将时序稳定性和误差传播纳入模型压缩与推理优化。当前证据仍以仿真和有限基准为主，迁移到真实机器人及更广泛模型架构的效果有待验证。

若时间有限，建议优先通读 **CLEAR、ChangeJEPA 和 Mind the Space**，分别了解动作与场景变化建模、面向规划的预测目标，以及空间后果评测。研究人形机器人控制可加读 **WBC-Agent**；研究生成模型效率可选读 **TangentQuant** 或 **PRICE**；研究预测模型可靠性则可读 **How World Models Misjudge Actions**，其分析提醒读者把预测评分与实际闭环选择分开检查。

---

## Table of Contents

1. [CLEAR: Combining Scene Changes and Action Trajectories for Robot Control](#2612.33052v1)
2. [How World Models Misjudge Actions: A Case Study of LeWM](#2612.32755v1)
3. [A Unified Dissipative Observer Framework for Dynamic State Estimation of Soft Continuum Robots](#2612.32856v1)
4. [Intent-Aware Selective Correction for Frozen Vision-Language-Action Policies](#2612.32977v1)
5. [ChangeJEPA: Learning and Planning in the Space of Changes](#2612.32781v1)
6. [Mind the Space: Benchmarking Spatial State Evolution in Video World Models](#2612.32905v1)
7. [WBC-Agent: Scaling Self-Improving Agents for Humanoid Whole-Body Control](#2612.32725v1)
8. [Quantize Dynamics, Not States: Tangent-Preserving Quantization for Video Diffusion Transformers](#2612.32942v1)
9. [ALWM: Accessible Latent World Modeling for Video Event Prediction](#2612.32982v1)
10. [PRICE: Propagation-Risk-Informed Dynamic Diffusion Caching under Exact Compute Budgets](#2612.33015v1)

---

## Papers

<a id='2612.33052v1'></a>
## [CLEAR: Combining Scene Changes and Action Trajectories for Robot Control](https://arxiv.org/abs/2612.33052v1)

**Authors:** Jingxin Wang, Mingya Liu, Zhihao Xie, Junchao Huang, Feifan Huang, Shucheng Tu, Yan Xia, Li Jiang, Xinting Hu

**Published:** 2026-12-20

**Categories:** cs.RO, cs.AI

**Abstract:**

World-action models guide robot control by anticipating how a scene will change. However, similar visual transitions can arise from trajectories with different motion paths, orientation changes, and gripper timing. Learning to reconstruct future observations therefore does not ensure that the resulting representation captures how the change is carried out. We introduce CLEAR, which combines representations of scene changes and action trajectories. Its geometry-regularized effect space encourages transitions with similar scene changes to have nearby effect representations. Differences between frozen current and future visual features define the similarity reference, adding relational supervision beyond reconstruction. An effect-conditioned ActionVAE learns action-trajectory representations from demonstrations. Through effect-guided policy learning, the policy predicts an effect, decodes it into future visual features, and uses dense transition features to predict an action latent that conditions a flow-matching expert. CLEAR achieves average success rates of 99.1% across the four LIBERO task suites and 93.86% / 90.92% under RoboTwin clean / randomized evaluation, respectively. On three real-world tasks with deliberately diverse demonstration trajectories, CLEAR achieves 68.9% average success and reduces mean successful execution time by 43.6--45.5% relative to $π_{0.5}$.

### 论文解读

#### 摘要翻译
CLEAR 面向机器人世界动作模型：相似的起点和终点可能由不同路径、朝向变化与夹爪时序实现，因此只重建未来画面还不够。方法把视觉场景变化与示范动作轨迹分开表示，再让两种信息共同指导动作生成。在 LIBERO 四套任务中平均成功率为 99.1%；RoboTwin 的干净与随机化评估为 93.86% 和 90.92%。三项真实机械臂任务平均成功率为 68.9%，成功执行时间也明显缩短。

#### 方法动机分析
视觉变化描述了操作造成的结果，却可能把不同的执行过程压成同一转移。比如物体最终都被放入篮中，机械臂仍可能绕行、从不同方向接近，或在不同时间开合夹爪。若只训练未来特征重建，模型没有明确理由保存这些路线差异，策略就可能犹豫或反复修正。CLEAR 的核心假设是让 effect latent 表示“场景变了什么”，让 action latent 表示“在这个效果和当前状态下怎样完成动作”；前者组织视觉变化，后者保留轨迹信息。

#### 方法设计详解
训练分两阶段。第一阶段用冻结视觉编码器提取当前与未来图像特征，effect encoder 压缩两者的转移，LaWM 根据当前特征和 effect 重建未来特征。训练还比较视觉转移和 effect 空间的局部近邻分布，使相似变化更可能拥有相近 effect code。随后固定 effect encoder，以机器人状态和 effect 为条件，让 ActionVAE 把完整示范动作块编码成 action latent，再解码回位置、旋转和夹爪轨迹。

第二阶段只用当前图像、指令和机器人状态推理。视觉语言模型提供任务语境，策略先预测 effect，再解码成未来 patch 特征。稠密转移模块逐 patch 融合当前特征、预计未来特征及差值；动作查询关注这些转移 token，并预测 action latent 分布。其均值经残差适配器注入带噪动作 token，条件 flow-matching expert 逐步生成动作块。损失共同蒸馏两种 teacher、监督未来特征并拟合动作生成。模型使用 32 维 effect 与 action latent；LIBERO 输出 20 Hz 下 8 步、0.4 秒动作块，推理时 flow 积分 10 步。

#### 方法对比分析
相较于只用视觉转移的 feature-space WAM，CLEAR 给“结果”和“执行”各自明确的表示及训练目标；动作编码器受 effect 条件约束，学的是给定场景变化下的轨迹，而不是再复制一遍视觉变化。它仍沿用未来特征预测和动作专家的框架，主要新增邻域几何约束与 effect-conditioned 轨迹蒸馏。消融显示，去掉 action latent、邻域损失或未来预测分支都会降低 LIBERO 成功率，说明收益来自组合设计，且依赖有效的 teacher 与条件信息。

#### 实验分析（精简版）
LIBERO 四套件平均成功率 99.1%，高于 LaWAM 的 98.6%；RoboTwin 50 项任务的干净与随机化结果分别为 93.86% 和 90.92%，比 LaWAM 高 1.22 和 1.12 个百分点。真机实验每任务收集 30 条路线多样的成功示范，并各评测 30 次；CLEAR 成功率 68.9%，对比 π0.5 的 54.4%，成功 episode 平均耗时 91.7 秒，对比 165.0 秒。真机只覆盖单台 Franka 的三种放置任务；抽屉任务仍仅 14/30 成功，接触可能推合抽屉。

#### 实用指南
论文首页列有 GitHub 与 Hugging Face 入口，具体仓库内容和许可仍需核对。复现需准备冻结 DINOv3 特征、示范轨迹与分阶段训练；LIBERO policy finetuning 为 25k 更新、全局 batch 256，RoboTwin 为 50k 更新、batch 1,024。迁移时需适配机器人状态、动作维度、控制频率和时序窗口；RoboTwin 的冻结 ActionVAE 在 LIBERO 上仍配合下游策略训练，结果不能视作零样本部署。真机跨平台迁移尚未验证。

#### 总结
核心思想：把场景结果与执行路线分开学习
1. 从当前与未来视觉特征学习 effect，并保持相似转移的邻域关系。
2. 在 effect 和机器人状态条件下，把示范动作压缩成轨迹 latent。
3. 部署时预测 effect 与 action latent，再由 flow expert 生成动作块。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.33052v1)
- [arXiv](https://arxiv.org/abs/2612.33052v1)

---

<a id='2612.32755v1'></a>
## [How World Models Misjudge Actions: A Case Study of LeWM](https://arxiv.org/abs/2612.32755v1)

**Authors:** Yingjie Lei

**Published:** 2026-12-20

**Categories:** cs.LG, cs.AI, cs.RO

**Abstract:**

World models guide planning by comparing predicted action consequences, yet the distinctions they make need not match those that matter for execution. We study this mismatch in LeWorldModel (LeWM) across Reacher, TwoRoom, Cube, and PushT through matched candidate executions and controlled interventions on physical states, commands, scoring, and output formation. Across all four tasks, realized-endpoint scoring ranks candidates better than predicted-endpoint scoring, and interventions reveal mismatches in both directions. Cube's action encoder nearly ignores differences that move the object, whereas TwoRoom predictions respond to command differences discarded by execution clipping. Reacher's single-frame input conceals velocities that alter future motion, and PushT scoring cross terms involving orientation edits and prediction error can reinforce or offset physical misrankings. Elite averaging can pass ignored action differences into execution or break equivalence between interchangeable commands, altering success without changing selected members. Guided by these diagnoses, three training-free planner changes improve 50-step success in Cube, Reacher, and PushT, whereas tested architectural and training changes yield no reliable gain over their controls. Beyond LeWM, realized-endpoint scoring also improves ranking over predicted endpoints for both DINO-WM and JEPA-WM on Wall and for JEPA-WM on PushT.

### 论文解读

#### 摘要翻译
世界模型通过预测动作后果帮助规划，但模型认为重要的动作差别，未必对应真实执行中的关键差别。本文以 LeWorldModel（LeWM）研究这种错位：在 Reacher、TwoRoom、Cube 和 PushT 中，让同一批候选动作分别接受模型预测和环境实际执行，再检查两者如何影响排序、精英动作平均与成功。作者发现，真实终点评分在四项任务上都比预测终点评分更会把成功动作排在前面；训练免改动规划器的三种调整提高了 Cube、Reacher 和 PushT 的五十步成功率。

#### 方法动机分析
只看预测误差或潜变量距离，可能看不出规划器最终会选错动作。动作变化可能被编码器压掉，却改变物体运动；反过来，模型可能区分执行器裁剪后完全相同的命令。单张图像还可能遗漏速度等隐状态。作者的核心假设是：要理解规划成败，必须追踪物理差别从输入、动作编码和目标评分，直到精英集合的输出平均与实际执行，而不能把预测准确度等同于决策质量。

#### 方法设计详解
每个查询从一张归一化并缩放到 224×224 的图像开始，推理时，CEM 产生候选动作序列，世界模型预测二十五步后的潜表示，并按其到目标表示的平方欧氏距离评分。LeWM 每轮采样 300 条序列，共运行 30 轮，每轮保留 30 条精英；一条序列含 25 个环境动作，按五个动作分块。作者对同一起点执行固定候选，编码第 25 步真实图像，比较“预测终点距离”和“执行终点距离”对成功/失败候选的排序一致性。随后分别干预评分后重选、固定精英成员而替换其命令、固定输出而改变初始状态。Cube 检查 25 维动作块经秩为 10 的首层后留下的 15 维零空间；TwoRoom 对比裁剪前后命令；Reacher 改变观察中不可见的速度；PushT 通过静态方向编辑拆解目标距离中的方向交叉项。

#### 方法对比分析
本文的贡献是诊断接口链条怎样造成偏好错位，并把候选排序与最终执行拆开检验。它不同于只比较预测质量的评估：预测误差方向也会改变目标距离排序，精英均值还可能把单条命令的等价性打破。Cube、TwoRoom、Reacher 和 PushT 的具体机制依赖 LeWM；DINO-WM 与 JEPA-WM 的实验只支持“预测端点评分可能误排候选”这一更宽结论，不证明相同内部机制。方法适合检查图像式模型规划、动作预处理和执行接口是否一致。

#### 实验分析（精简版）
在 Cube、Reacher、PushT 各 150 个测试查询、五个规划随机种子下，三种免训练改动使五十步成功率分别变化：Cube 50.67%→56.80%（+6.13 个百分点），Reacher 82.40%→94.27%（+11.87 点），PushT 84.27%→86.80%（+2.53 点），均值相对原生规划器，且各随机种子方向一致。TwoRoom 的投影 CEM 反而下降 12.50 点。改进排序不保证闭环收益；换更宽动作编码器或针对机制微调也未可靠胜过对照。结果限于论文测试的基准环境和 CEM 规划。

#### 实用指南
论文列出公开 LeWM 模型和源数据集页面，并细述图像预处理、动作缩放、成功判据、状态恢复及 CEM 参数，可作为复现实验的起点；论文未注明本研究分析代码仓库。迁移时先对齐模型输入命令与执行命令，再用配对执行测量候选排序、均值动作和闭环结果。历史观测或在线残差校正须确认传感器时间同步和执行延迟；仿真中的增益不能直接视为真实机器人或自动驾驶部署效果。

#### 总结
核心思想：沿执行链审计动作判断
1. 生成候选并预测终点。
2. 对照实际执行，找出丢失、虚增或隐藏的状态差别。
3. 分开检查评分、精英平均和闭环成功。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.32755v1)
- [arXiv](https://arxiv.org/abs/2612.32755v1)

---

<a id='2612.32856v1'></a>
## [A Unified Dissipative Observer Framework for Dynamic State Estimation of Soft Continuum Robots](https://arxiv.org/abs/2612.32856v1)

**Authors:** Tongjia Zheng, Jessica Burgner-Kahrs

**Published:** 2026-12-20

**Categories:** cs.RO

**Abstract:**

Soft continuum robots have infinite-dimensional states, but sensing is discrete, heterogeneous, and spatially sparse. Existing dynamic estimators often restrict measurement types and locations. We present a dissipative observer framework derived directly from full Cosserat rod dynamics. A common energy-dissipation construction accepts any available combination of pose, linear and angular velocity, strain, strain rate, force, and moment measurements at boundaries, interior points, or over distributed intervals without observer redesign. This flexibility enables systematic gain-tuning and measurement-placement studies. Wrench corrections support derivative (D) and proportional--derivative (PD) modes. We simplify PD tuning through gain scaling based on a spring--mass analogy. Numerical sweeps show that convergence time first decreases then increases with D gain across all tested correction families and locations, yielding well-defined optima. This convexity also holds for PD modes at fixed P gain. Optimal scaled D gain varies approximately linearly with P gain. Fitting this empirical relation reduces two-dimensional PD tuning to P-gain selection. Spatial sweeps of D modes show that velocity measurements favor the tip, while wrench and strain rate measurements favor the base. Toward opposite ends, external corrections require rapidly increasing gains to maintain convergence speed, risking numerical instability. Internal corrections lose convergence speed with little benefit from gain adjustment. Experiments evaluate 29 correction combinations on a tendon-driven robot under approximate calibration. Proportional correction improves accuracy under model uncertainty. Well-placed pose measurements provide the main accuracy benefit, complemented by strain sensing. All 29 combinations run 2.56--4.53 times faster than real time on average.

### 论文解读

#### 摘要翻译
软连续体机器人的形变沿全身连续分布，有限传感器只能稀疏地测到不同物理量。作者从完整 Cosserat 杆动力学出发，提出耗散观测器，可组合位姿、速度、应变、应变率和力/力矩测量，并允许测点位于边界、内部或一段空间区间。仿真用于分析增益与测量位置，腱驱实机实验检验多种传感组合的估计精度和运行速度。

#### 方法动机分析
开放环模型会因参数、输入或初始状态误差而逐渐偏离真实运动；单次形状拟合又难描述动态惯性。现有动态估计器往往绑定特定测量量和传感位置，换一类传感器就需要改造算法。论文的核心假设是：若把测量残差按动力学中的功率共轭关系注入，便可用同一能量耗散构造拼接多种稀疏观测，同时保留分布式机械状态。

#### 方法设计详解
输入是已知的基座运动、腱张力等驱动，以及可用的位姿/速度、内力矩或应变信息；输出是随时间变化的整根杆的位姿、速度、应变和内力矩。首先用 Cosserat PDE 推进杆体状态，再按测量形式形成残差：位姿用群对数表达，速度与应变率提供 D 修正，位姿与应变比例项可组成 PD 修正。边界、内部点与连续区间分别对应边界功率、点跳变功率和分布功率；力矩与速度、内力矩与应变率成对。各修正的耗散贡献相加，因此可以按设备传感条件组合，不需重新设计整体观测器。增益以惯量和刚度矩阵归一化；弹簧—质量类比给出 D 增益搜索方向，仿真再拟合各模式下最优 D 与 P 增益的近线性经验关系。实现上，每个时间步从基座向尖端积分，内层反复调整基座力矩直到尖端边界残差收敛，外层更新隐式积分历史。

#### 方法对比分析
核心创新在于相较固定边界测量的动态观测器或降阶模型，该方法保留完整 Cosserat 杆 PDE，并把修正扩展到内部点和分布测量，适合传感器类型、位置因机器人而异的连续体平台。相较滑动窗贝叶斯估计，它采用确定性在线观测构造，未估计状态协方差或外力不确定性；参数和外力仍需作为固定已知量处理。内部点和分布修正的收敛证明尚未建立，当前优势主要来自统一设计和系统性配置比较。

#### 实验分析（精简版）
仿真杆用 33 个空间节点和 1/30 秒步长，观察自由振荡误差随增益变化；各测试 D 模式均呈先快后慢的趋势，测量位置也改变最佳增益。实机验证在一台腱驱 NiTi 连续体机器人上进行，评估 29 种修正组合。快速运动组（尖端平均速度 0.395 m/s、三条轨迹均值）中，单个 PD 位姿测点从杆长四分之一处移至尖端，保留截面位置误差由 2.92% 降到 1.75%；中点和尖端共三处位姿测量为 1.19%。各配置组均平均快于实时，实时因子为 2.56–4.53。结果支持尖端位姿提供主要精度收益，应变测量可补充改善；但实验只覆盖一台近似校准的机器人，不能证明跨平台效果。

#### 实用指南
文中未提供代码仓库链接。复现需实现 Cosserat 杆模型、传感器映射、腱路由与摩擦、shooting 边值求解及增益搜索。作者采用 BDF-α 时间积分、一阶指数映射空间积分，硬件实验与仿真均用 33 节点和 1/30 秒步长。迁移到其他柔性连续体机器人时，应重新校准本体参数和测量位置，并重新扫增益；论文未证明通用参数可直接复用。

#### 总结
核心思想：以耗散残差统一稀疏观测
1. 用完整 Cosserat 杆模型预测连续状态。
2. 按传感量和位置把残差转为功率共轭修正。
3. 联合调节测点与增益，以实机数据核验精度和速度。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.32856v1)
- [arXiv](https://arxiv.org/abs/2612.32856v1)

---

<a id='2612.32977v1'></a>
## [Intent-Aware Selective Correction for Frozen Vision-Language-Action Policies](https://arxiv.org/abs/2612.32977v1)

**Authors:** Long Ai, Huo Cao, Zhiyuan Qi

**Published:** 2026-12-20

**Categories:** cs.RO

**Abstract:**

Vision-language-action (VLA) policies fine-tuned to near-perfect success on LIBERO fail when the target object is moved or the instruction names a different object. In MolmoAct2, counterfactual patching recovers a median of 93% of the scene-induced endpoint change through a narrow text-token channel, yet at the place stage the action-chunk endpoint follows a median 7.5% of the target displacement: the target information reaches the action expert but has weak control over the generated action. Correcting every action toward the target, however, disrupts skills that were working. We propose intent-aware selective correction. A teacher specifies an ordered plan of interaction points, and at each chunk we modify the frozen policy's action only when the interaction point it is heading for differs from the planned one. Intent is estimated from two complementary signals--a linear probe on the action expert, which reveals motion toward a memorized location, and the chunk heading, which reveals motion toward the wrong object--fused by a fixed rule. Our main validation is single pick-and-place on two VLAs. On LIBERO-PRO (three seeds, 200 episodes per condition per seed), fusion raises MolmoAct2 from 22.2% to 51.0% under position and from 47.2% to 69.8% under task perturbation, at a cost of 1.2 percentage points on unperturbed scenes, and raises $π_{0.5}$ from 48.7% to 67.7% and from 12.8% to 49.8% at a cost of 3.4 points. Beyond pick-and-place, oracle-supervised correction improves position-perturbed success at the suite level on libero_goal and libero_10, while the learned long-horizon system remains limited by progress estimation and spatial interaction representations.

### 论文解读

#### 摘要翻译
视觉语言动作策略在熟悉场景中成功率很高，但目标位置改变或指令改换对象时，仍可能沿着训练时记住的动作走。场景变化虽可进入动作专家，却未必改变最终动作。若每个动作都强行朝目标修正，又会破坏原本正确的技能。为此，论文提出意图感知的选择性修正：只有当策略将要交互的位置与任务计划不一致时才调整动作，并在两种 VLA 策略和多种目标扰动中评估。

#### 方法动机分析
问题不只是模型有没有看见新目标，而是目标信息能否支配动作生成。MolmoAct2 反事实分析显示，放置阶段终点跟随比例中位数仅 7.5%，放大相关文本通道也很快饱和。另一方面，无条件引导会把原本有效的技能推离策略熟悉的动作分布。核心假设是：通过估计策略下一步要操作的交互点，并只在该点与计划目标错位时纠正，可以兼顾扰动鲁棒性和未扰动表现。

#### 方法设计详解
输入是图像、本体状态、语言指令和冻结 VLA 生成的动作块；输出是原动作块或桌面平面内修正后的动作。任务先写成有序交互点计划及当前阶段。抓取—放置例子含抓取物体与放置位置两点，教师每回合给出计划。

意图估计融合两条线索：线性探针读取动作专家激活，回归策略自身下一步会去的位置；动作块航向则沿桌面平面投射射线，若附近只有一个候选物体，就把它判为几何意图。射线上没有唯一物体时采用探针的阶段运行均值。两者分别识别朝记忆空位置、或朝错误物体运动。

修正器比较估计意图和当前计划目标。若指向同一对象或已落入目标范围，就原样保留动作；否则按动作块朝意图前进的比例，将预测终点移向计划目标，再在流生成过程中调整速度。实现只修正两个桌面平面平移维度，不改高度、旋转和夹爪命令。实验基础策略保持冻结；教师 LoRA 和策略专用探针由训练套件随机布局离线拟合。MolmoAct2 基础模型使用 LIBERO 微调 40k 步，单个执行动作块包含 10 步。

#### 方法对比分析
与始终朝目标引导的做法相比，本文先估计“策略正在做什么”，再决定要不要改；与只看内部特征或只看动作几何相比，固定融合规则利用两者互补之处。教师仍负责提供期望交互点，但修正触发信号来自策略自身意图，且无需重新训练基础 VLA。方法适合目标位置或对象身份变化、而原策略仍保有可用操作技能的情况；它依赖可定位的对象候选和可靠的任务阶段。

#### 实验分析（精简版）
LIBERO-PRO 每个条件含 10 项任务、每项 20 回合，主要结果按三个随机种子统计。MolmoAct2 的位置扰动成功率从 22.2±1.3% 提升到 51.0±1.5%，指令对象扰动从 47.2±1.2% 升至 69.8±1.0%；未扰动空间和对象成功率分别为 95.7% 与 97.0%，较基线平均下降约 1.2 个百分点。π0.5 的两类扰动也提升。限制是全部实验在仿真中进行；长时程任务仍受阶段估计和交互点表示制约，修正也不覆盖竖直下降误差。

#### 实用指南
论文未明确说明新方法代码的发布情况。复现需训练指点教师、阶段头和策略专用线性探针，建立对象候选与深度位置，并按交互点一致性触发修正。作者报告每个动作块约耗时 0.69–0.70 秒，回合初始化因教师查询和分割从 3.1 秒增至 6.3 秒。迁移到不同机械臂可借鉴选择性门控思路，但需重标定动作到末端位移映射；自动驾驶迁移只是推测，论文没有相关实验。

#### 总结
核心思想：只在交互目标错位时修正
1. 教师给出有序交互点与当前任务阶段。
2. 探针和动作航向共同估计策略意图。
3. 意图偏离计划时，只修正动作块的桌面平面终点。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.32977v1)
- [arXiv](https://arxiv.org/abs/2612.32977v1)

---

<a id='2612.32781v1'></a>
## [ChangeJEPA: Learning and Planning in the Space of Changes](https://arxiv.org/abs/2612.32781v1)

**Authors:** Liang Yao, Fan Liu, Hongbo Lu, Xiang Gu, Yijun Shen, Chuanyi Zhang, Pai Peng

**Published:** 2026-12-20

**Categories:** cs.RO, cs.CV

**Abstract:**

A world model for planning should focus its predictive capacity on the changes that determine whether an agent reaches its goal. Joint-embedding predictive architectures (JEPAs) abstract away pixel-level detail, yet predicting future embeddings can still reward a model for reproducing static scene features that do little to distinguish the outcomes of different actions. We theoretically show that, for a class of geometric planning tasks, predicting task-relevant changes alone is sufficient to recover the same plan rankings and optimal decisions as predicting full future states. Building on this result, we introduce ChangeJEPA, a world model that learns and plans in the same space of geometric changes. During training, ChangeJEPA uses visual observations and action sequences to predict only cumulative changes in position, angle, and apparent scale measured directly from RGB trajectories. At planning time, ChangeJEPA measures the desired change between the current and goal images and ranks candidate action sequences by how closely their predicted effects match that change. With just two to six predicted scalars per horizon, ChangeJEPA achieves 90.61\% mean success across TwoRoom, PushT, Reacher, and Cube. Code will be publicly available at https://github.com/1e12Leon/ChangeJEPA

### 论文解读

#### 摘要翻译
用于规划的世界模型应把预测能力放在决定能否到达目标的变化上。像素预测需要重建与动作结果无关的细节，JEPA 的未来特征也可能保留候选未来共同拥有的静态信息。作者证明，在一类几何规划任务中，只预测任务相关变化也能保留完整状态预测的计划排序和最优决策，并提出 ChangeJEPA：训练时从 RGB 轨迹测量位置、角度和表观尺度的累计变化，规划时比较候选动作的预测效果与当前到目标的所需变化。四项视觉控制任务的平均成功率为 90.61%。

#### 方法动机分析
墙体等静态结构对预测运动有用，却不随候选动作改变；若模型因预测损失而优先拟合共同静态特征，表示再抽象也未必更懂动作差异。核心假设是规划代价能由选定的几何量表达，且当前与目标在一致坐标下可测。满足这些条件时，比较相对起点的变化就能还原任务评分；障碍等背景仍作为预测上下文输入。

#### 方法设计详解
输入为当前图像、分块动作序列及可见几何量。固定视觉测量器从 RGB 提取坐标、角度、尺度和可见性掩码；视觉编码器提供场景上下文，递归预测器结合上下文与动作，逐块预测增量并累计成未来变化。训练在 5、10、15、20、25 步五个时域监督累计变化，使用 smooth L1 损失，不预测未来嵌入。规划器从训练轨迹检索相似起点和变化以初始化交叉熵方法（CEM），每轮采样 300 个候选并保留 30 个；未达目标时重规划，并用连续 3 步保持接近目标的窗口细化执行序列。每任务训练 40 个 epoch，AdamW、batch size 512，学习率由 2×10⁻³ 衰减到 6×10⁻⁵；预测模型约 9.2万至10.1万参数。

#### 方法对比分析
像素世界模型预测未来图像，常需处理大量细节；JEPA 预测未来特征，仍可能为跨动作共有内容付出容量。ChangeJEPA 的本质区别与创新贡献在于：训练目标由固定测量器定义为少量任务几何变化，预测维度每时域仅二至六个标量，而完整图像仍可用于理解运动上下文。相比重建完整状态，这种取舍适用于任务代价可由选定几何量表达的场景。其理论结果针对代价仅依赖所选几何量等条件；PushT 的位姿评分对形状重叠只是代理，Cube 的二维投影对三维目标也有遮挡和深度歧义，不能视作普遍精确替代。

#### 实验分析（精简版）
在 TwoRoom、PushT、Reacher、Cube 上，ChangeJEPA 的等权平均成功率为 90.61±0.84%，Fast-LeWM 已发表结果为 90.50%，LeWM 为 85.75%。本方法每任务每种子评估 150 个留出起终点，共三个随机种子，单回合限 50 步；作者指出各基线研究的测试规模和种子数不同，因此接近的均值是参考而非严格同协议胜出。消融从基础配置的 81.83% 提升到完整配置的 90.61%。论文称当前结果为初步，未报告实体机器人验证。

#### 实用指南
论文称代码将在后续版本公开，当前版本未确认已发布。复现需沿用各任务的 RGB 测量规则和离线轨迹，冻结 LeWM 图像、动作编码器，再训练变化预测头；规划预算是每轮 300 个候选、精英 30 个，PushT 迭代 30 轮、其他任务 10 轮。迁移到机器人时，应先校准坐标和角度、验证遮挡下目标量可测，并检查代理代价与真实任务成功标准是否一致。

#### 总结
核心思想：只预测规划相关变化

1. 从图像提取当前几何和场景上下文。
2. 按动作块预测并累计几何变化。
3. 用 CEM 搜索匹配目标变化的动作并重规划。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.32781v1)
- [arXiv](https://arxiv.org/abs/2612.32781v1)

---

<a id='2612.32905v1'></a>
## [Mind the Space: Benchmarking Spatial State Evolution in Video World Models](https://arxiv.org/abs/2612.32905v1)

**Authors:** Xinyun Liu, Mingyang Wu, Yi Nian, Siyuan Yang, Fangzhou Lin, Zhengzhong Tu

**Published:** 2026-12-20

**Categories:** cs.CV, cs.AI

**Abstract:**

A generated video can depict the requested action while failing to realize its spatial consequences. We introduce MTS-Bench (Mind the Space Benchmark), which evaluates this distinction through interventions whose task-supported spatial consequences are not fully narrated in the prompt. Its 337 curated cases pair image-to-video (I2V) and text-to-video (T2V) formulations across scene, view, and coupled motion. Case-specific rubrics assess initial-state fidelity, instruction execution, consequence prediction, temporal consistency, and endpoint completion. We evaluate nine I2V and eight T2V generators on a fixed 150-case subset, using a VLM scorer audited against blinded human ratings and selectively calibrated by dimension. The highest-scoring generator obtains 80.2 on instruction following and 56.2 on consequence prediction in I2V; the corresponding T2V scores are 77.2 and 62.4 (out of 100). Matched qualitative examples expose action without the required spatial change, while dimension profiles distinguish generators with similar aggregate scores. Evaluator analysis further shows that strong agreement with aggregate rankings can coexist with weak discrimination between videos. MTS-Bench makes intervention-induced spatial evolution an explicit, diagnosable evaluation target for video world models. We release all the code and results at https://mts-bench.github.io/.

### 论文解读
#### 摘要翻译
视频能画出提示要求的动作，却未必生成动作在空间中的后果。MTS-Bench整理337组图像转视频与文本转视频任务，围绕场景运动、视角运动及二者耦合建立逐案量规，分别检查初态、动作、后果、时序一致性和终态。作者在固定150例上比较多种生成器，并用人类评分审查视觉语言模型裁判。

#### 方法动机分析
画面逼真或动作看似正确，不能说明空间关系随干预正确改变。例如自车加速后，车距应依相对速度缩短；只看车辆向前运动无法确认结果。常见评价偏重画质、提示遵循或已明说的空间关系，单一参考视频也会把多种合理轨迹压成一种。论文的核心假设是：由初始场景与动作支持的空间后果，即使未在提示中完整叙述，也能由逐案可观察标准独立检查。

#### 方法设计详解
任务输入由初始状态、视角约束和干预构成。图像转视频提供初始图像，文本转视频以文字描述实体、关系、拓扑和运动状态；生成模型不接收后果量规，评估器才读取该量规。案例分为场景运动、视角运动、耦合运动三轨，并可标注视点几何、相对关系、轨迹、遮挡、耦合运动、拓扑六类能力。评分拆成五维：I2V检查初态保留，T2V检查初态实现；两者共同检查指令执行、隐含后果、动态一致和终态完成。评估器对匿名视频逐维输出0–3等级和等级内分值，再给出可观察依据。人类评分被用于逐模态、逐维候选单调校准；只有审计显示收益的维度启用映射。最后先在各维共同有效案例上求均值，再对五维等权汇总。这个流程把“做动作”和“结果对不对”分开，也允许不同的有效运动轨迹。

#### 方法对比分析
与画质、运动平滑或提示词匹配评价相比，MTS-Bench聚焦干预后空间状态是否按上下文变化；与要求复现参考续帧的方法相比，它评分的是关系和终态，不要求像素级复制。新意在评价目标和诊断量规，而非生成器结构。适用于研究视频世界模型是否能保持对象、视角和相对关系，尤其适合分辨总体分数相近但失败环节不同的模型。

#### 实验分析（精简版）
固定150例上比较九种I2V与八种T2V生成器。Gemini Omni Flash 的I2V指令分80.19、空间后果分56.23；T2V对应77.23和62.44（均为0–100维度分）。这支持动作执行与空间结果存在落差，但两项是跨案例聚合分数，不能解读为逐视频失败率。一个示例中，VBench运动平滑度达0.9929，而MTS-Bench的IF/SCP为33.3/45.7。裁判与人类评分仍有误差，精选案例也不能代表错误频率。

#### 实用指南
作者称代码和结果随项目资料发布，并记录数据筛选、评估量规、校准与模型配置。复现时需固定案例和共同评分支持；裁判默认观察完整视频中24个时间采样帧，帧尺寸224像素。生成模型采用各自最接近五秒目标的原生输出，未重定时。迁移到自动驾驶可检查相对距离、遮挡和视角变化；机器人可检查抓放后关系和终态，但这些迁移尚无实体部署验证。

#### 总结
核心思想：动作正确不等于空间结果正确
1. 给定初态、视角和干预。
2. 按逐案量规分别核对动作与空间演化。
3. 用人类审校的维度分数定位生成器和裁判的短板。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.32905v1)
- [arXiv](https://arxiv.org/abs/2612.32905v1)

---

<a id='2612.32725v1'></a>
## [WBC-Agent: Scaling Self-Improving Agents for Humanoid Whole-Body Control](https://arxiv.org/abs/2612.32725v1)

**Authors:** Siheng Zhao, Toan Nguyen, Ting-Hsuan Chen, Louison Lu, Daniel Seita, Yue Wang

**Published:** 2026-12-20

**Categories:** cs.RO, cs.AI, cs.CV, cs.LG

**Abstract:**

Scaling autonomous self-improvement offers a path toward general-purpose humanoids whose capabilities continually expand through experience. Existing agentic frameworks developed primarily for robotic manipulation struggle to bridge the gap between agent reasoning and the real-time, high-dimensional demands of whole-body control. We introduce WBC-Agent, a framework for scaling humanoid self-improvement through open-ended exploration. A Skill Development Agent uses simulation feedback to develop and refine skill programs that selectively specify body-part goals, while a promptable whole-body foundation policy provides real-time coordination. The evolving skill library guides an Exploration Agent to generate new learning challenges, simulation environments, and success criteria for the Skill Development Agent. To deploy these skills in the real world, we propose Agentic Grounding, in which a Grounding Agent iteratively adapts privileged-state skill programs to perception-based execution using simulation feedback. We also explore Program-to-Policy Distillation, using skill programs to generate data for training deployable policies. To evaluate the agents' evolving capabilities, we build WBC-Bench, a comprehensive benchmark spanning whole-body locomotion and manipulation, including tasks that require long-horizon reasoning. Over 1,300 agent-hours of self-improvement, WBC-Agent acquires around 200 individual and long-horizon skills. Real-world demonstrations on a Unitree G1 illustrate perception-based execution of whole-body skills and long-horizon tasks.

### 论文解读

#### 摘要翻译
WBC-Agent提出一套人形机器人自我改进框架：技能开发代理利用仿真反馈编写和修复技能程序，预训练全身策略负责实时协调；技能库再引导探索代理提出新任务。为将仿真中的特权状态技能用于真实机器人，作者提出感知落地，并尝试用程序生成示范来蒸馏可部署策略。团队构建覆盖运动、操作和长时序组合的WBC-Bench，在超过1300代理小时的探索中积累168项单技能与20项长时序组合，并展示Unitree G1上的感知执行。

#### 方法动机分析
人形机器人要在持续运动、变换支撑和接触物体时保持平衡，控制维度高且时效要求严格。以机械臂为主的编程代理难直接承担这种闭环控制；让语言模型逐步生成完整人体运动参考，也会把协调负担推给程序。作者假设，代理只需选择任务相关身体部位并设定目标姿态，固定的全身策略即可补足整体协调；技能库则能把已有经验转成更难的新挑战。

#### 方法设计详解
系统包含探索、技能开发、落地和执行代理。探索代理依据技能库设定目标、仿真环境和成功判据；技能开发代理调用旧技能，在仿真中生成或修订程序。程序根据观测历史和任务目标选择身体部位，输出其相对机器人根部的笛卡尔姿态目标；冻结的ScaleBFM结合目标、机器人反馈与动作历史，快速给出全身关节目标。反馈日志和关键帧用于定位失败，候选程序还要独立验证；依赖分析找出受影响的回归测试，测试不退化才接受更新。扰动测试记录局限并供后续修复使用。

落地代理逐步把仿真特权状态替换成共享感知接口，使用立体深度、开放词汇检测、可提示分割、本体感知与正向运动学等信息，在仿真中反复修订技能。执行代理接收自然语言目标，编排落地程序，也能调用VLA或WAM策略。另一条路线用特权状态程序产生示范，训练每技能一个ACT学生：每项技能1000条示范，采用ImageNet预训练ResNet-18图像编码器；推理时输出一秒动作块并使用时间集成，学生仅从RGB与本体感知预测关节动作。

#### 方法对比分析
相较于稠密运动跟踪接口，ScaleBFM的掩码式身体目标减少了代理手工编排全身动作的工作；相较于让LLM直接控制，程序库可跨任务复用并逐步组合。它的主要贡献是把技能增长、挑战生成、回归保护和感知落地放入同一循环，并用WBC-Bench覆盖五类全身任务。适合研究人形机器人技能生成、长时序控制和仿真到实机迁移；结果尚不能证明其优于其他完整的人形自进化系统。

#### 实验分析（精简版）
WBC-Bench有100项任务，其中36项为长时序任务；主要仿真评估选60项、每项4个种子。240次运行中WBC-Agent成功率为67%（161/240），对比直接控制的Opus 5.5 max且暂停仿真的8.8%（21/240）；平均LLM时间分别为13秒和1200秒。四项技能的落地程序平均成功率87.5%，高于蒸馏策略的77.3%，但低于特权程序的99.6%。实体G1展示了四项单技能和两项长任务。证据边界是评估仅覆盖基准子集、实机演示数量有限，且较大物体、接触交互与外观变化仍会导致失败。

#### 实用指南
复现依赖固定的ScaleBFM、MuJoCo物理仿真和Isaac Sim渲染，并需对齐两套仿真的场景描述；平均每项任务约五种场景变体。蒸馏设置包括每技能1000条程序示范、ResNet-18和一秒动作块。论文列出项目网站wbc-agent.github.io，但没有明确说明代码或权重是否开放。迁移到其他机器人时，应先重做身体目标接口、动力学与接触判据，再验证共享感知接口和回归测试；作者尚未展示跨机器人迁移。

#### 总结
核心思想：程序驱动的人形全身技能自进化
1. 探索代理从技能库提出新任务与判据。
2. 技能代理在仿真中编写、修复并验证程序。
3. 落地代理适配感知，执行或蒸馏后部署。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.32725v1)
- [arXiv](https://arxiv.org/abs/2612.32725v1)

---

<a id='2612.32942v1'></a>
## [Quantize Dynamics, Not States: Tangent-Preserving Quantization for Video Diffusion Transformers](https://arxiv.org/abs/2612.32942v1)

**Authors:** Bo-Wen Zhang, Yifan Cui, Xiaobin Zhu, Shuo Huang, Jihong Zhang, Xu-Cheng Yin

**Published:** 2026-12-20

**Categories:** cs.CV, cs.AI

**Abstract:**

Post-training quantization for video diffusion Transformers remains largely state-centric, calibrating low-bit models to match full-precision weights, activations, or denoising outputs at sampled states. Yet state fidelity does not guarantee dynamic fidelity: small pointwise errors may fluctuate across frames, corrupting denoising-response evolution and causing flicker, motion drift, and scene inconsistency. This mismatch is structural, because sampling updates propagate frame-wise response differences into subsequent latent dynamics. We propose TangentQuant, a two-stage framework built on a simple principle: quantize dynamics, not states alone. It preserves discrete temporal tangents, defined as adjacent-frame differences in full-model denoising responses. Tangent Lattice Construction calibrates scales with a joint state-and-tangent objective, making motion-sensitive variations representable before rounding. Denoising-Guided Projection then fixes the grid and applies AdaRound-style weight rounding with full-DiT output reconstruction. Across Open-Sora 1.0 and 2.0, TangentQuant consistently improves generation quality, temporal consistency, and FP16 fidelity. Under W4A4 on Open-Sora 1.0, it lowers FVD-to-FP16 by 6.6% and raises VBench Overall Consistency by 15.5% over the strongest baseline, while retaining FP16-like motion and low-bit efficiency. These results establish temporal response preservation as a key objective beyond isolated-state reconstruction.

### 论文解读

#### 摘要翻译
视频扩散 Transformer 的低比特量化通常校准单个权重、激活或去噪输出，但单帧数值接近完整精度，不代表视频演化也准确。帧间响应误差会影响后续采样潜变量，造成闪烁、运动漂移和场景不连贯。TangentQuant 因此把相邻帧去噪响应差也纳入量化目标：先构造保留时间变化的量化格，再在固定格点上优化权重舍入。作者在 Open-Sora 1.0 与 2.0 上报告了画质、时间一致性和完整精度保真度的提升。

#### 方法动机分析
现有 PTQ 多在抽样状态上压低点误差，难以区分每帧相似的共同偏差与逐帧改变方向的误差。后者会扰乱物体边缘、纹理和运动连续性，并通过扩散采样传到后续步骤。论文的核心假设是：如果校准时直接保护教师模型的相邻帧响应差，就能让低比特模型保留有意义的运动变化，而非只匹配孤立响应。

#### 方法设计详解
校准输入包含噪声视频潜变量、去噪步和文本条件；完整精度 DiT 产生教师响应，量化 DiT 产生对应输出。沿帧轴作差得到时间切线，并把状态误差与“量化切线相对教师切线的误差”组成联合目标：L = L_state + λ_motion L_tan。它惩罚量化误差随帧改变，不惩罚真实运动本身。第一阶段 TLC 固定最近舍入，调整权重量化尺度，使格点的范围与分辨率适合同时表达响应状态和帧间变化。第二阶段 DGP 固定尺度，以 AdaRound 式可学习舍入变量优化完整 DiT 输出相对教师输出的重建误差，再硬化舍入结果。两阶段分别决定低比特格能表达哪些变化、以及权重如何投影到格点；方法不改网络结构，也不需完整模型微调。教师响应可缓存，减少重复前向计算。

#### 方法对比分析
SmoothQuant、QuaRot、ViDiT-Q 和 Q-VDiT 等基线从激活平滑、旋转、敏感度或时间信息等角度改进低比特推理，但本文把相邻帧响应差本身作为校准目标，让动态要求参与量化格构造。TLC 处理表示能力，DGP 在固定格上恢复去噪保真度，二者互补。此思路适用于低比特误差会改变连续时间输出演化的生成模型；迁移到其他时序模型仍需验证。

#### 实验分析（精简版）
作者在 Open-Sora 1.0 和 2.0、W4A4/W4A6 等设置下，对比四种 PTQ 基线，并报告 VBench、FVD-FP16、语义与运动指标及模块消融。Open-Sora 1.0 的 W4A4 下，FVD-FP16 为 2.6954，低于 Q-VDiT 的 2.8860；VBench Overall Consistency 为 22.76，高于 Q-VDiT 的 19.71。运动平滑度也接近 FP16，切线误差对照支持收益来自保留动态。单张 H800 上报告内存缩减 3.68×、端到端速度提升 1.83×。证据覆盖两个同系列模型与一张加速卡，尚不能代表其他架构和硬件。

#### 实用指南
论文列出代码仓库：[TangentQuant](https://github.com/prir-data4ai/TangentQuant)。复现时需准备教师响应和与各基线一致的激活量化管线，先校准权重尺度，再固定尺度优化舍入；论文报告的硬件为单张 NVIDIA H800。若迁移至机器人视频预测或自动驾驶时序模型，可将教师相邻时刻输出差纳入校准，但需要重新验证传感器域、视频长度、任务指标和目标设备上的速度及显存。

#### 总结
核心思想：量化帧间响应变化
1. 采样校准输入并取得教师去噪响应。
2. 用状态误差和相邻帧差误差塑造低比特量化格。
3. 固定量化格，优化权重舍入以恢复完整模型输出。
4. 在生成质量、时间一致性和硬件效率上联合评估。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.32942v1)
- [arXiv](https://arxiv.org/abs/2612.32942v1)

---

<a id='2612.32982v1'></a>
## [ALWM: Accessible Latent World Modeling for Video Event Prediction](https://arxiv.org/abs/2612.32982v1)

**Authors:** Daiqing Wu, Junqiao Wang, Yuman Wang, Junjie Ke, Runhao Zeng, Guiguang Ding, Sicheng Zhao

**Published:** 2026-12-20

**Categories:** cs.CV

**Abstract:**

Video event prediction requires models to infer future events from observed video contexts, demanding internal world representations that support anticipation beyond basic perception. Existing approaches express these representations through textual descriptions or synthesized visual futures, but the former may omit predictive visual cues, while the latter incurs the cost of reconstructing incidental appearance details. Latent-space reasoning offers a compact alternative, yet accompanying textual context can overshadow latent states, risking a functional collapse back into language-space reasoning. To address this limitation, we develop a three-stage training framework comprising future latent alignment, latent-to-language decoding, and joint latent prediction and decoding. This framework yields ALWM (Accessible Latent World Modeling), a model that both encodes predictive event semantics in latent states and effectively uses these representations in downstream reasoning. Extensive experiments on FutureBench and TwiFF-Bench, complemented by analyses of latent representations and model behavior, demonstrate improved latent encoding and utilization, with performance gains extending from training-aligned extrapolation to interpolation and open-ended question answering. We hope these findings inform more effective internal world modeling for visual understanding and reasoning. Code: https://github.com/wdqqdw/ALWM.

### 论文解读
#### 摘要翻译
视频事件预测要从已观察片段推断未来。文字推理容易漏掉空间和运动线索，生成未来图像又会花力气重建无关外观；连续潜变量虽紧凑，却可能被语言上下文掩盖，模型生成了它也未必真正依赖它。ALWM 以三阶段训练让潜变量对未来事件有预测性、能被语言解码，并参与最终推理。在 FutureBench 与 TwiFF-Bench 上，作者报告其外推、插值和开放式问答表现改善。

#### 方法动机分析
现有方案在语义概括和视觉细节之间取舍：语言可读但可能丢失细粒度互动，图像直观却需要昂贵合成。核心假设是，只要要求模型从预测 latent 本身恢复未来事件描述，就能迫使它把有用语义写入 latent，并在后续预测中使用；单独对齐视觉特征不足以保证这一点。

#### 方法设计详解
输入是观察视频与问题，输出为未来事件文本或选项。视觉编码器产生变长 token，TokenLearner 风格压缩器结合内容评分和时间先验，汇聚为八个目标 token。模型遇到 latent 标记后，把连续 hidden state 回灌为下一步输入，生成固定长度 latent 块，再继续生成文字。第一阶段用文本交叉熵学习观察和推理描述，并用余弦损失将预测 latent 对齐到未来片段的压缩特征。第二阶段自回归生成 latent，切换到不含原视频的解码上下文，仅凭 latent 恢复未来描述，使表示必须承载可访问的事件语义。第三阶段把观察、推理、latent、预测和答案串成任务流程，先监督微调，再用格式、答案正确性和推理质量奖励进行组内策略优化。训练用 Qwen3-VL-8B-Instruct，latent 长度为 K=8；压缩器训练一轮，第一、二阶段分别训练 2,500 与 6,000 次更新。

#### 方法对比分析
与纯语言链相比，ALWM 保留连续视觉状态；与未来帧生成相比，它不必合成全部像素外观。相对只对齐 latent 的做法，关键创新是增加“latent 单独解码未来描述”的监督，并在最终任务中联训其生成和使用。适用方向是需要从视频形成紧凑预测状态的推理任务；作者尚未证明该机制能直接承担控制。

#### 实验分析（精简版）
FutureBench 多选预测中，ALWM 总准确率为 88.54%，Future-L1 为 85.4%；插值准确率为 86.91%，高于其 85.1%。在 TwiFF-Bench 开放题上，答案、推理和平均分分别为 2.31、3.26、2.79（满分 5）。置零 latent 后，ALWM 插值准确率下降 10.87 个百分点，消融模型仅下降 1.08 点，支持模型确实利用 latent 内容。结果来自两个视频基准及有限探测、扰动分析；没有真实机器人闭环验证，TwiFF 还使用语言模型评审。

#### 实用指南
论文报告代码位于 [GitHub](https://github.com/wdqqdw/ALWM)。复现需准备经切分和审核的视频未来事件描述、结构化推理示范及多选 RL 数据，并按“对齐—单独解码—联合 SFT/RL”顺序训练；压缩器使用 batch size 16，主模型各阶段有效 batch size 为 2。迁移到机器人或自动驾驶可尝试把 latent 对齐到未来状态，但还需加入动作结果或控制目标，并用真实闭环数据检验，不能仅凭视频问答成绩推断控制效果。

#### 总结
核心思想：让潜变量带着可用的未来语义
1. 压缩视频，提取观察上下文。
2. 对齐未来 latent，并训练仅凭 latent 解码事件。
3. 联合优化预测与回答，再用扰动检查模型是否依赖 latent。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.32982v1)
- [arXiv](https://arxiv.org/abs/2612.32982v1)

---

<a id='2612.33015v1'></a>
## [PRICE: Propagation-Risk-Informed Dynamic Diffusion Caching under Exact Compute Budgets](https://arxiv.org/abs/2612.33015v1)

**Authors:** Zekai Yu, Tong Zhao, Chi Zhang

**Published:** 2026-12-20

**Categories:** cs.CV

**Abstract:**

Diffusion caching accelerates sampling by reusing features across denoising steps. Given a target compute budget, a caching policy must decide which steps should use full computation and which can reuse the cache. Existing adaptive caching methods often make this decision based on local signals, such as the difference between adjacent steps. However, the goal of caching is to preserve the final output of full computation, and a small local error does not always lead to a small final error. Our single-step caching experiments show that similar local errors can have very different final effects depending on where they occur in the denoising process. Motivated by this observation, we propose PRICE (Propagation-Risk-Informed Caching under Exact Budgets), a training-free method that estimates this final effect from the local discrepancy, solver step size, and downstream propagation. At each step, it compares the estimated risk with offline reference risks for the remaining steps and adjusts the threshold to the remaining reuse quota. On FLUX.1-dev, Qwen-Image, and Wan2.1, PRICE achieves 5.24x, 6.87x, and 3.49x acceleration, respectively, while better preserving full computation outputs than representative caching baselines and maintaining competitive perceptual quality.

### 论文解读

#### 摘要翻译
扩散缓存通过复用相邻去噪步的特征减少重复计算，但局部差异小不代表最终样本偏差小。PRICE提出无需训练的传播风险估计，并结合剩余步数和缓存额度动态安排复用，在每条轨迹上严格满足完整计算预算。它在 FLUX.1-dev、Qwen-Image 和 Wan2.1 上报告了更好的重建保真度与数倍加速。

#### 方法动机分析
缓存策略最终要保住完整推理得到的样本，而常见自适应策略主要看相邻步或当前特征的变化。误差进入数值求解后会受当前步长缩放，并继续经过后续去噪网络传播；所以相同大小的局部误差，发生在不同时间点，最终影响可能差很多。预算也改变取舍：如果后面仍需安排很多缓存步，就不能只挑眼前低误差位置。PRICE假设离线测得的时间敏感度和在线状态位移，能够近似提示误差传播风险。

#### 方法设计详解
图像模型在50步网格采样，视频模型使用50步UniPC；每个模型用32条与评估提示不重叠的校准提示构造统计量。流程如下：
1. 离线完整运行校准样本，用相邻状态与速度的中位数 secant 估计每一步敏感度 Lᵢ，并按求解器步长预计算后续传播权重 wᵢ。
2. 在线以当前状态到最近完整计算锚点的距离 dᵢ 估计局部差异 Sᵢ=Lᵢdᵢ，再组合成风险 Rᵢ=Sᵢ|hᵢ|wᵢ。
3. 对目标预算 B 建立独立风险库；每一步根据尚需复用次数与剩余可选位置，从剩余后缀风险取经验分位阈值 τᵢ。低于阈值就复用，高于阈值就完整计算。
4. 更新锚点和额度；额度规则在必要时强制完整计算或缓存，保证每条样本恰有 B 次完整计算。缓存时仍运行输入嵌入与输出头，只跳过 DiT 主干块。

#### 方法对比分析
PRICE与只依赖当前局部差异的 TeaCache 类判据相比，把求解步长及下游敏感度纳入风险，并依据剩余预算动态改变阈值；它也不同于预先固定缓存位置的日程，因为选择会随每个样本的状态变化。方法无需训练或额外搜索缓存日程，但每种模型和预算仍需离线校准。风险公式提供估计依据，不是对真实终点误差的保证上界。

#### 实验分析（精简版）
在 FLUX.1-dev 的9次完整计算设置下，PRICE 加速5.24倍、时延3.37秒，LPIPS为0.2869、PSNR为21.429 dB；同预算 SenCache 分别为0.2939和20.916 dB。Qwen-Image 7次完整计算时加速6.87倍，PRICE 的 LPIPS/PSNR 为0.3877/16.941，略优于扩展比较中的 SenCache，但 SSIM 略低。Wan2.1在13次完整计算时重建指标领先，七维 VBench 平均81.98%，低于 SeaCache 的84.19%。这些结果支持重建保真度收益，却显示该收益不保证所有感知指标提升；测试范围是三种模型及有限提示集。

#### 实用指南
论文列出实现仓库：https://github.com/Westlake-AGI-Lab/PRICE 。复现时要固定模型与 solver，按每个预算生成独立风险库，保持校准和测试提示隔离，并按逐样本 NFE 比较。论文报告图像校准与生成使用两张 A100 80GB，视频使用八张 Ascend 910B3。迁移到机器人或自动驾驶迭代模块需要用下游任务误差重定义风险，并重新验证闭环和安全指标；本文没有相关部署证据。

#### 总结
核心思想：按传播风险分配缓存
1. 校准每步敏感度与传播权重。
2. 估算当前缓存动作的终点风险。
3. 按剩余额度动态选步并精确用量。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.33015v1)
- [arXiv](https://arxiv.org/abs/2612.33015v1)

---

