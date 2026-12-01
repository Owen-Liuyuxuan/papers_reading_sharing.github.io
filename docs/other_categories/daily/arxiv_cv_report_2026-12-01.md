time: 20261201

# Arxiv Computer Vision Papers - 2026-12-01

## Executive Summary

## 2026-12-01 执行摘要

本期共收录 10 篇论文，机器人学习与具身智能占据主线，另有图像数据价值评估和几何基础模型不确定性估计两项相关工作。整体趋势是：研究者正尝试让已有策略、记忆和世界模型在部署时更能适应变化，并用更明确的物理约束或不确定性信息改善决策；与此同时，仿真效率和可复用数据评估也在推动训练与迭代。

### 主要进展

- **策略的测试时适配与恢复。** CDS 在冻结策略的去噪过程中注入从示范学习的动作方向，以引导策略选择已有能力；ROOT 则用无标签自蒸馏修复视觉外观变化下的脆弱性，并以自动规则选择适配和部署强度。RoboRAM 让机器人根据当前场景状态在记忆时间线上回退或前跳，处理共享工作区中任务进度被改变的情况。三者分别针对动作选择、视觉偏移和任务状态错位，呈现出不重训完整策略、直接改善部署行为的不同路径。
- **物理建模与长时程具身规划。** ∇PO 将梯度反传穿过接触仿真器，并结合 GPU 融合计算提升策略优化速度；STRING 从仿真接触经验抽取可复用的物理关系，再编译为真机子目标；RS-JEPA 用已执行结果修正高层规划器提出的子目标，SE-JEPA 则从部署轨迹积累可复用的潜空间动力学模型。ATLAS 进一步把人类视频、agent 任务分解与在线模型式控制组合起来，探索无需任务专属机器人演示的全身操作。
- **可靠性与数据价值。** FoundationCov 为冻结的几何基础模型预测协方差，使下游 SLAM 能利用输出的不确定性，而不改变模型的几何预测。ADEM 则估计候选图像对任务模型的实际贡献，而非只判断图像是否逼真，为数据筛选提供训练免调的评估方式。

### 值得关注的论文

ROOT 在 Faster-WAM 的 LIBERO Recolor+Flat 成功率从 9.3% 提升至 96.0%，并在 Piper 机械臂蓝/黑桌垫试验中从 36.7% 提升至 93.3%，且报告原灰垫表现保持非劣。它将无标签视觉适配与可审计的部署选择结合起来，适合关注机器人策略部署鲁棒性的读者；实机证据目前限于一台机械臂和三项任务。

∇PO 展示了仿真器接触梯度、稳定策略优化和 GPU 计算协同带来的效率潜力：在一张 RTX PRO 6000 上，LAFAN1 humanoid 跟踪达到 0.866 回报用时 5.3 分钟，16 个控制基准中有 14 个比 PPO 更快达到各自峰值回报的 80%。其实体 G1 验证覆盖较早配方的动作跟踪，地形和箱体任务仍是仿真结果。

STRING 的核心思路是从示范中学习可复用的物理关系，而非逐任务积累大量技能演示；其十项双臂任务平均成功率为 50.0%，四项难任务的单示范结果高于使用 100 条演示微调的 FACT。它为具身操作中的物理推理提供了有价值的方向，但仿真不能实时运行，跨任务复用证据仍有限。

此外，**ATLAS**（单段人类视频引导全身操作并在线修正）、**RoboRAM**（任务进度改变后的记忆定位）和 **FoundationCov**（把基础几何模型接入概率优化）各自针对重要的系统瓶颈，适合按研究方向选读。

### 新兴方向与阅读建议

本期可见的共同方向，是将适配放到推理或部署阶段：通过动作表示偏移、输入侧轻量适配、记忆检索、在线控制或轨迹驱动的模型更新，减少对任务专属演示和完整重训的依赖。另一个值得关注的方向，是让规划显式利用物理交互信息与模型不确定性，而不是只依赖视觉匹配或静态预测。现有证据仍有清晰边界：多项机器人工作主要基于仿真，实机验证常限于少量平台、任务或试次；自动驾驶等更动态场景的适用性尚未由这些结果确立。

若时间有限，建议优先通读 **ROOT、∇PO、STRING**，分别代表部署时视觉自修复、高效接触感知策略优化和可复用物理关系学习。关注长时程世界模型可读 **RS-JEPA** 与 **SE-JEPA**；关注人类示范迁移与全身操作可读 **ATLAS**；关注视觉策略方向控制可读 **CDS**。做机器人感知或 SLAM 的读者可优先看 **FoundationCov**，关注数据治理的读者则可看 **ADEM**。

---

## Table of Contents

1. [$\nabla$PO: Ultra-Efficient Policy Optimization Through Environment Gradients](#2611.39503v1)
2. [RoboRAM: Random-Access Memory for Robots under Task-Progress Shifts](#2611.39179v1)
3. [ATLAS: Agentic Harness for Whole-Body Intelligence from Human Video](#2611.39194v1)
4. [Unlocking Hidden Skills of Generalist Robot Policies by Steering Them in the Right Direction](#2611.39249v1)
5. [STRING: A Schema-Thinking Robot Agent That Learns from Embodied Experience in a Multiphysics World](#2611.39251v1)
6. [Label-free Self-repair of Visual Fragility in World Action Models](#2611.39284v1)
7. [To Add or Not to Add: Training-Free Contribution Prediction of New Images](#2611.39528v1)
8. [Recursive Self-Models for Efficient and Long-Horizon JEPA Planning](#2611.39342v1)
9. [SE-JEPA: Self-Evolving Latent World Models](#2611.39434v1)
10. [FoundationCov: Making Geometric Foundation Models Probabilistic with Predictive Covariances](#2611.39478v1)

---

## Papers

<a id='2611.39503v1'></a>
## [$\nabla$PO: Ultra-Efficient Policy Optimization Through Environment Gradients](https://arxiv.org/abs/2611.39503v1)

**Authors:** Weyl Lu, Gao Zhu, Weijie Lai, Zaishuo Xia, Yubei Chen

**Published:** 2026-11-29

**Categories:** cs.RO, cs.AI

**Abstract:**

Zeroth-order reinforcement learning methods such as PPO treat the simulator as a black box and require hours to days of compute for whole-body robot control, while existing first-order methods fail on contact-rich dynamics due to exploding gradients and slow differentiable simulators. We introduce NablaPO ($\nabla$PO), a first-order policy optimization framework built on three pillars: per-sample gradient clipping relative to the batch median, multi-step action-target regression that forms an automatic action-space trust region, and ultrafast exact adjoints in NablaEngine, our GPU physics engine that computes exact MuJoCo contact adjoints 8-12x faster and forward dynamics 5x faster than MuJoCo Warp on current GPUs. Training a single policy across all 40 LAFAN1 humanoid motion clips on one GPU, NablaPO matches the plateau return of a 6-hour PPO run in 1.5 minutes (200x faster), SuperMimic's reported 3-hour score in 5.3 minutes (34x faster), and InstantTrack's 2.6-hour plateau in 17 minutes (9x faster), while achieving a higher asymptotic return (0.929 vs. 0.890) with zero falls and 2.1-7.6x lower root drift over 200 s horizons; the tracker deploys directly from simulation to a physical Unitree G1 without real-world fine-tuning. Across 16 DeepMind Control and Brax benchmarks, NablaPO reaches 80% of peak return faster than PPO on 14 of 16 tasks, achieves the highest final return on 13 of 16, and exceeds the final return of prior first-order methods on every task they were run on (SHAC: 16, AHAC: 15). The same learner acquires humanoid velocity tracking in 3 minutes, 2 kg box lifting in 10 minutes, joint joystick-and-motion control in 11 minutes, and 10-terrain traversal in 20 minutes. By collapsing multi-hour training into minutes on a single GPU, NablaPO removes the compute bottleneck in whole-body robot learning and makes systematic scaling studies practical.

### 论文解读

#### 摘要翻译

本文提出 ∇PO，一种利用环境梯度训练机器人策略的方法。它以逐样本裁剪和动作目标回归稳定更新，并用 GPU 引擎 NablaEngine 快速计算 MuJoCo 接触动力学的精确伴随。在 40 段 humanoid 跟踪中，单 GPU 训练达到关键回报快至数分钟；在 16 个控制基准上也加快学习。作者还展示了 Unitree G1 实机跟踪。

#### 方法动机分析

PPO 等无模型方法不追踪动作如何改变后续状态，humanoid 控制因此需要大量样本。直接穿过接触动力学反传又会遇到接触切换引发的极端梯度，且可微模拟器速度可能成为瓶颈。本文假设多数样本梯度仍有用，失败主要由少数接触离群值支配；若裁剪它们并约束动作更新幅度，精确环境梯度就能发挥低样本效率优势。

#### 方法设计详解

对并行采样的 H 步状态、动作和奖励，∇PO 将终端 critic 值作为窗口回报的 bootstrap，再用动力学雅可比反向传播，得到每步动作梯度。humanoid 设置采用 H=64（50 Hz 下 1.28 秒）、2048 个并行窗口，每个更新最多包含约 13.1 万个窗口内动作样本。第一步按批次梯度中位数的 κ 倍裁剪每个样本的梯度范数，主设置 κ=3，避免单一接触异常值支配整个批次。第二步将裁剪后的梯度除以批次 RMS，并乘动作半径 δ，得到目标动作 y=a+δĝ/RMS(ĝ)。因此目标偏移不受原始梯度尺度影响；在每样本裁剪下，单个目标也有最大偏移界。第三步用 M=8 个小批次回归步骤，让策略逐渐拟合固定目标；残差随拟合自然变小，形成不需 KL 约束或线搜索的动作空间信赖域。G1 配置的 δ 初值为 0.03 rad，并随学习率衰减。

NablaEngine 使用融合 GPU 内核计算前向接触动力学，并保存反向所需中间量。它将 MuJoCo 接触求解器收敛点的一阶最优性条件视为隐式方程，利用隐式函数定理求伴随，而不对 Newton 求解的每一步反复展开。训练器还提供可替换的梯度接口：可用学习世界模型代替动力学雅可比，或在前向保持真实物理的同时，用平滑的解析 VJP 提供接触前梯度。文中 humanoid 配置包括 29 个关节、10 帧本体感觉历史和 10 帧未来参考动作输入。

#### 方法对比分析

PPO 仅由标量回报估计策略梯度，样本利用率低；SHAC 等一阶算法会受到重尾接触梯度影响；学习世界模型避免直接求解接触导数，却受模型精度制约。∇PO 的区别在于保留精确物理梯度，同时在样本级抑制离群值，并把一次窗口梯度转成可复用的动作监督。它适合能高效求导的接触丰富控制任务；对不可微环境，作者的框架允许换用世界模型梯度。

#### 实验分析（精简版）

在 40 段 LAFAN1 跟踪上，五个种子用单张 RTX PRO 6000，∇PO 达到 0.866 回报需 5.3 分钟，达到 InstantTrack 的 0.890 平台需 17.2 分钟，最终约 78 分钟达到 0.929±0.002；InstantTrack 达到其平台约需 2.6 小时。NablaEngine 对 4096 个 G1 世界每步前向用时 1.23 ms，前向加反向为 1.78 ms；MuJoCo Warp 为 6.17 ms 和 20.98 ms。16 个控制任务中，调参配置在 14 个任务上比 PPO 更快达到 80% 峰值回报。实机证据是五段动作七次跟踪（135.3 秒、零跌倒）；地形与箱体任务仍是仿真结果。

#### 实用指南

NablaEngine 代码已开源。复现 G1 需关注模型与接触几何、窗口 H、裁剪阈值 κ、目标半径 δ、回放采样和 GPU 内存；H=64 更新含大量可微窗口，引擎也需按模型编译。主跟踪时间排除编译，额外单 GPU 基准则计入 JIT。已有可微仿真器时可复现梯度统计与消融；否则可先评估世界模型梯度方向的一致性。

#### 总结

核心思想：裁剪接触离群梯度，稳定复用物理梯度。

1. 在仿真器中并行采样策略动作和短时轨迹。
2. 反向传播环境梯度，并按样本中位数裁剪极端值。
3. 把梯度归一化为有界的动作目标。
4. 多步回归策略，再用快速伴随引擎持续训练。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.39503v1)
- [arXiv](https://arxiv.org/abs/2611.39503v1)

---

<a id='2611.39179v1'></a>
## [RoboRAM: Random-Access Memory for Robots under Task-Progress Shifts](https://arxiv.org/abs/2611.39179v1)

**Authors:** Kuancheng Wang, Seungho Yeom, Yuheng Zhi, Nikhil Shinde, Sainan Liu, Michael Yip

**Published:** 2026-11-29

**Categories:** cs.RO

**Abstract:**

Robots in shared workspaces must handle other agents, who may undo completed steps of a task or complete upcoming ones. Memory policies learned by imitation degrade sharply under such task-progress shifts, and demonstrating them is labor-intensive, as shifts in either direction at any timestep form a combinatorial space. Our key insight is that such shifts need not be demonstrated, since each moves the scene to a point of the episode that the robot has already observed or can predict, so the robot can recover by moving its memory there. We introduce Robot Random-Access Memory (RoboRAM), a two-stage framework that lets a memory policy jump to any point of its own timeline instead of advancing step by step. A latent world action model extends the observed history with predicted future steps into a pseudo-memory timeline, and a self-supervised memory localizer moves the memory's pointer to the step of this timeline that matches the current observation, rewinding or fast-forwarding it. Trained only on standard demonstrations, RoboRAM is robust to shifts in both directions and competitive with state-of-the-art memory policies on unperturbed episodes. We further introduce RMBench-$Δ$ and RoboMemArena-$Δ$, task-progress-shifted extensions of two robot memory benchmarks, on which RoboRAM succeeds in 86.6% and 51.4% of shifted episodes, whereas no baseline, including state-of-the-art memory vision-language-action and world action models, exceeds 15.6% and 5.0%. RoboRAM also works as a plug-in for existing world action models, raising LingBot-VA's success on shifted episodes of two tasks from 0% to 51.5% without changing its weights. In 2,640 real-robot trials, RoboRAM succeeds in 78.3% of one-step and 61.3% of multi-step shifted trials, against at most 8.3% for any baseline, and without a shift it matches its base world action model and outperforms all other baselines.

### 论文解读

#### 摘要翻译

机器人在共享工作区中可能遇到他人撤销已完成步骤，或代做尚未完成的步骤。只靠模仿学习的记忆策略通常会沿着过时历史行动；逐种收集干预演示又会随着移位时机和方向组合而迅速膨胀。RoboRAM提出一种随机访问记忆框架：世界动作模型把已观察历史延伸为预测未来，形成伪记忆时间线；自监督局部器根据当前场景把记忆指针回退或前移。该方法仅用常规演示训练，在两套移位仿真基准及真实机器人上均优于所比较基线。

#### 方法动机分析

常见记忆策略隐含“机器人独自推进任务”的假设，因而时间步、历史记录和场景进度同步。协作者改变物体后，场景虽然对应任务中真实出现过的状态，记忆却仍停在另一时刻。论文的核心假设是移位后的场景仍落在任务自身轨迹上：若找到场景对应的轨迹位置，机器人即可从那里继续。它把难题从“如何在各种干预后重新学习动作”转换为“如何重新定位已有记忆”。

#### 方法设计详解

输入包括头部与腕部图像、本体状态、上一动作以及跟踪得到的任务物体位置和可见性。第一阶段训练潜在世界动作模型：因果Transformer用KV缓存保留每步记忆；动作头预测未来16个动作，状态头重建当前测量，世界头在训练中预测视频潜变量，时间线头预测未来物体状态与latent token，最多覆盖192步。过去的缓存与未来预测拼成伪记忆时间线，WAM训练后冻结。

第二阶段训练局部器。它读取时间线条目、当前物体状态和机械臂本体状态，不直接读取图像；输出当前观察对应的时间步，或“无匹配”。无需人为标注移位：从普通演示中组合某一时刻的记忆与另一时刻的场景，冻结WAM用自己的预测与不确定度判断匹配条目，生成训练标签。推理时每执行一段动作就检查预测误差；误差超过演示误差界限才触发修订。定位到过去便截断KV缓存，定位到未来便写入预测条目；若暂时不匹配，则把旧记忆暂存并暂以空记忆行动，随后条件满足时恢复。训练设置为WAM 30,000次更新、每批两条完整演示；局部器用每条演示合成16个移位样本，训练6,000次更新。

#### 方法对比分析

长上下文和记忆增强VLA通常只追加历史；压缩记忆难以恢复旧状态；普通WAM虽预测未来，也从最新记忆继续前进。RoboRAM直接修改策略所读取的潜在记忆：截断支持后退，预测条目支持前进。其重点是记忆访问方式。与清空记忆相比，它还能保留移位前仍有用的隐变量，例如已完成但画面无痕的步骤。

#### 实验分析（精简版）

RMBench-Δ五任务中，后退/前进移位无幽灵动作成功率为90.0%/83.2%，同一WAM去掉局部器后仅12.4%/18.8%；RoboMemArena-Δ为32.5%/70.3%，显示任务间差异明显。Franka实机六任务、每条件每任务20次，单步移位后退/前进成功率为85.0%/71.7%；两项任务的多步移位平均61.3%，所有基线均未成功。评测把空抓等“幽灵动作”排除在移位成功之外。局限是依赖外部检测和分割跟踪，且主要在桌面操作、已知任务轨迹中验证。

#### 实用指南

论文报告使用Grounding DINO检测对象、SAM 2.1逐帧分割追踪；视觉输入裁为216×216。真实系统为Franka Panda、双RealSense D435i相机和10Hz控制，在RTX 3090上单动作生成及记忆处理耗时25–26ms，加入并行跟踪后总耗时37–92ms。复现时需校准不确定度预测、保证对象跟踪可靠，并分别评估后退、前进和幽灵动作。迁移到协作机器人有吸引力；用于自动驾驶仍需把物体级轨迹提升为多主体意图与计划阶段状态，这属于待检验的扩展。

#### 总结

**核心思想：让记忆指针追上真实进度**

1. 用普通演示训练可预测未来的世界动作模型。
2. 把观察历史和预测未来接成任务时间线。
3. 根据当前场景定位时间线位置。
4. 截断、追加或暂存记忆，再继续执行。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.39179v1)
- [arXiv](https://arxiv.org/abs/2611.39179v1)

---

<a id='2611.39194v1'></a>
## [ATLAS: Agentic Harness for Whole-Body Intelligence from Human Video](https://arxiv.org/abs/2611.39194v1)

**Authors:** Junli Ren, Kaixiang Yao, Junfeng Long, Tao Huang, Huayi Wang, Yuxiao Chen, Wenhao Ding, Yan Wang, Wenjie Luo, Boris Ivanovic, Ping Luo, Masayoshi Tomizuka, Pieter Abbeel, Marco Pavone, Yuxin Chen, Ran Tian

**Published:** 2026-11-29

**Categories:** cs.RO, cs.AI, cs.LG

**Abstract:**

Scaling humanoid whole-body intelligence is often pursued through large-scale training of vision-language-action (VLA) or world action models (WAMs). We present ATLAS (Agentic Test-time Learning and Adaptation System), an agentic harness that edits human motion for humanoid loco-manipulation from one human video demonstration and one prompt. The harness splits the motion into navigation and interaction phases as specified by a pretrained agent, plans the navigation, and aligns each interaction phase with the target object by its affordance and perceived geometry; a frozen whole-body tracker then follows the edited reference. During execution, online model-based RL mitigates the tracking gap between the edited reference and the robot's motion, while a slow system lets the agent refine the harness's grounding of each scene from robot observations. To the best of our knowledge, ATLAS is the first agentic whole-body intelligence system to achieve this without task-specific robot demonstrations, VLA or WAM training, or task-specific simulation training. We demonstrate ATLAS on a real humanoid performing coordinated whole-body loco-manipulation, including tasks that combine stair traversal with object manipulation, using only onboard sensing. A force loop that estimates the contact force from the arm's joints also extends the harness to force-controlled contact. In both simulation and real-world experiments, ATLAS acquires skills from one human video demonstration and one prompt per task and transfers them across objects and scenes. On real-robot floor picks of three objects, online correction raises success from 25% to 63%. On three whole-body pick tasks of the SIMPLE benchmark, a single human video serves all three tasks, and ATLAS succeeds in 29, 28 and 30 of 30 episodes with onboard sensing, competitive with VLA, WAM and imitation policies fine-tuned on 100 robot demonstrations per task.

### 论文解读

#### 摘要翻译
ATLAS 是一种把预训练视觉语言 agent、人的动作视频与冻结全身跟踪器连接起来的测试时适配系统。它从一段视频和一句指令出发，将动作拆成导航与交互阶段，依照目标物体的可供性和几何编辑接触轨迹；执行中用在线模型式强化学习修正跟踪误差，并用机器人观测改进目标描述和成功判定。系统无需任务专属机器人演示、VLA/WAM 训练或任务专属仿真训练。真机演示涵盖楼梯拾取、物体搬运和接触书写；SIMPLE 三个拾取任务分别取得 29/30、28/30、30/30 成功。

#### 方法动机分析
单段人类视频包含蹲下、伸手、起身等全身协调，但人体参考不能直接适配新物体和机器人执行偏差。传统策略常以大量机器人数据学习任务映射，或对每项任务做仿真训练。ATLAS 假设已有 agent 可提供物体与任务推理，已有全身控制器可执行参考；只需让 agent 编辑参考的交互部分，并让机器人尝试在线纠正小范围误差，就能在不训练任务策略的条件下获得新行为。

#### 方法设计详解
流水线是“视频与指令→重定向动作→任务规格→感知与导航→轨迹编辑→跟踪执行→反馈适配”。GVHMR 恢复人体动作，GMR 将其映射到 G1；agent 标注交互阶段、目标、接触形式和成功状态。SAM 3 根据文本短语分割目标，深度估计其中心、尺寸和朝向；导航规划器把机器人带到参考交互位置附近。系统把机器人当前姿势作为参考起点，只将工作末端平滑对准目标点：$n_t=c_t^{ref}+\alpha_t(p^*-c_\tau^{ref})$，其中 $\alpha_t$ 从接近开始的 0 增到接触时的 1。其它身体动作保持不变，由冻结 ScaleBFM 跟踪。

快速系统在每个任务步骤和部署会话中从零学习肩部相对动力学模型，再用模型滚动训练 actor，在末端接近和接触保持阶段逐控制步输出受限命令增量。模型按每次尝试的数据后台更新；其每次更新 300 步、学习率 1e-3，actor 更新 200 步、学习率 3e-4；前五次作为探索。慢速系统在控制环之外检查图像与执行摘要，提出新的对象描述或成功条件，再在保留观测上回放验证。失败可原地重试。论文还将接触拆成沿表面的切向位置（快速 RL 修正）和压向表面的法向力（力环调节），在书写任务中通过关节力矩估计接触力。

#### 方法对比分析
与端到端 VLA/WAM 不同，ATLAS 不学习视觉到动作映射，而把 agent 用作参考编辑器，将执行交给既有冻结全身控制器。与直接重放人类视频相比，它感知新目标并重对齐接触位置；与固定偏移或递归最小二乘等逐次修正相比，模型式 RL 能依据身体姿态和动作阶段连续调整命令。适用于已有全身跟踪器但缺少任务专属机器人演示的操作；精细接触仍受感知精度制约。

#### 实验分析（精简版）
在 SIMPLE 仿真基准中，一段人类视频用于三个任务，ATLAS 分别为 29/30、28/30、30/30；对比策略每任务使用 100 条机器人演示训练。真机 G1 三物体拾取共 38/60 成功，无修正为 15/60。固定位置仿真中，在线模型式 RL 最终中位误差 1.3 cm，模型无关 actor-critic 为 3.5 cm。慢速系统将真实机器人观测回放中的目标召回率由 18.9% 提至 78.3%，但成功检查仍会增加持物漏判。真机实验使用一台 G1，多跟踪器比较主要在仿真中完成。

#### 实用指南
论文描述了 G1、头部 RGB-D 与关节状态；控制环在 Jetson Orin NX 以 50 Hz 运行，视觉语言 agent、SAM 3 和学习器更新在联网 PC 执行。快速学习器前五次探索，之后按每次尝试后台更新。复现依赖人体动作恢复、G1 重定向、SAM 3 与全身跟踪接口。迁移时可保留“名义动作 + 感知接触目标 + 有界残差控制”的分层结构，但需重新验证动力学、坐标系和接触传感。

#### 总结
核心思想：视频动作经在线接触适配

1. 从人类视频恢复并重定向全身动作。
2. agent 按指令标注步骤，感知目标并规划导航。
3. 编辑末端参考，冻结跟踪器执行。
4. 在线修正跟踪误差，复核失败并原地重试。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.39194v1)
- [arXiv](https://arxiv.org/abs/2611.39194v1)

---

<a id='2611.39249v1'></a>
## [Unlocking Hidden Skills of Generalist Robot Policies by Steering Them in the Right Direction](https://arxiv.org/abs/2611.39249v1)

**Authors:** Ahmet Berke Gokmen, Atakan Topcu, Fiona Ryan, Yutong Bai, Sergey Levine, Trevor Darrell

**Published:** 2026-11-29

**Categories:** cs.RO

**Abstract:**

Generalist robot policies learn manipulation skills across many scenes, but can repeatedly produce the wrong motion when a task requires reaching a different object or destination. Often the policy can produce the needed motion but does not choose it. Steering adjusts a policy toward a desired outcome at test time, interactively or autonomously, but earlier methods act on the initial noise of the policy's sampler and struggle to change the action distribution sufficiently. We show that a correct action that is unlikely in the policy's distribution is reached from the noise only by a rare sample, while a small push at every denoising step reaches it directly. We introduce Contrastive Direction Steering (CDS), an unsupervised method that learns reusable steering directions in the flow matching space from existing training data, without labels or weight updates. Each direction is an offset to the policy's action representations that changes its predictions consistently across scenes. At inference, a target position from a person or a vision-language model determines which directions are applied. Across vision-language-action policies and world action models, CDS achieves 3.7 to 7.8 times the base-policy success rate on held-out LIBERO tasks, improves task success by 25% relative on RoboLab-120, and raises the score on a real Franka arm from 32% to 79%.

### 论文解读

#### 摘要翻译
通用机器人策略能在许多场景中学会操作技能，却可能在任务要求换一个物体或目的地时反复做出错误动作。很多时候，策略并非不会做，而是没有选对动作。作者提出对比方向引导（CDS）：从已有示范中无监督地学习可复用的引导方向，不用动作标签，也不更新策略权重。推理时，根据人或视觉语言模型给出的目标位置，在策略每一步生成动作时加入相应偏移。论文报告该方法在多种视觉语言动作策略和世界动作模型上提升了仿真任务成功率，并在 Franka 实机上将得分从32%提高到79%。

#### 方法动机分析
常见引导只修改采样开始时的噪声。噪声必须穿过整个去噪过程才能改变动作，策略往往仍会回到熟悉但错误的运动；若目标动作在策略分布中概率很低，便需要搜索罕见噪声。CDS 的出发点是：在每次去噪更新中持续施加较小推动，可以更直接地改变动作选择。作者进一步假设，同一个表示空间偏移能在不同场景中产生方向一致的末端运动，因此可离线学习，再由目标位置复用。

#### 方法设计详解
离线阶段从策略训练域的示范中取观测、指令和动作块，把动作与高斯噪声混合后送入冻结策略。在同一输入下分别计算加入与不加方向偏移时的预测速度，二者差值就是该方向的作用。对比损失让同一方向在不同场景和噪声下的作用相似，同时让不同方向彼此区分；整个过程不需要动作语义标签、任务奖励或策略微调。为压缩参数并平滑时间变化，方向由动作块时间轴上的前几个离散余弦基组成；默认使用64个方向、每个方向4个基，并用示范动作的主成分子空间限制偏移。学习后，在留出观测上测量各方向造成的末端位移，存为方向字典。

在线时，用户点击、视觉语言模型点选或方向键提供目标位置。Lookup 选取位移方向最接近目标误差的单一方向，再按投影确定其强度；Grad 则穿过冻结采样器优化多个方向的强度，使预测末端接近目标，同时惩罚过大偏移。所选偏移会在动作生成的每个去噪步骤施加。仿真对比使用模拟器目标坐标，让各基线获得相同空间信息；实机目标可来自相机点击、VLM 或按键。

#### 方法对比分析
与修改初始噪声的 FRS、Flow Control 相比，CDS 直接改变去噪中的动作表示，使偏移的影响更容易累积到终端动作。它也不同于路径搜索或隐藏状态过滤：先学动作变化方向，再按目标选择。连续流分析表明，CDS 只会重新分配策略已有动作的概率，不会创造原策略完全不能生成的新动作；这也是其能力边界。

#### 实验分析（精简版）
在 LIBERO Hard-62 上，π0.5 基策略成功率为5.3%，CDS Grad 达到20.6%；在 RoboLab-120 上，π0.5-DROID 的任务成功率从26.4%升至33.1%。Franka 实机上，CDS 得分79%，对照的基策略为32%，但该分数把部分成功计作半分。方法也会在基策略原本擅长的外观或语言扰动上降低成功率，说明空间引导可能干扰已正确的动作选择。

#### 实用指南
论文给出训练和推理设定：方向字典通常训练10,000步，参考配置使用64个方向、4个时间余弦分量；π0.5-LIBERO 的方向学习约需8张 RTX 4090 GPU运行两小时，另有方向效果读出成本。实机使用15 Hz 的 π0.5-DROID，并为关节速度策略另训字典。迁移需保留策略的动作归一化和采样器，校准像素到3D目标；错误目标会导致错误引导。

#### 总结
核心思想：每步推一把，复用已学技能。

1. 从未标注示范中学习跨场景一致的动作偏移方向。
2. 测量每个方向会把末端推向哪里，形成方向字典。
3. 点击或VLM给目标，选择方向及其强度。
4. 在冻结策略的每个去噪步骤施加偏移，改变动作选择。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.39249v1)
- [arXiv](https://arxiv.org/abs/2611.39249v1)

---

<a id='2611.39251v1'></a>
## [STRING: A Schema-Thinking Robot Agent That Learns from Embodied Experience in a Multiphysics World](https://arxiv.org/abs/2611.39251v1)

**Authors:** Zhi Cao, Zesen Zhao, Zixuan Lu, Yining Hong, Peihao Li, Yin Yang, Zhuoqing Mao, Chenfanfu Jiang, Li Fei-Fei, Jiajun Wu, Huang Huang

**Published:** 2026-11-29

**Categories:** cs.RO, cs.AI

**Abstract:**

Dexterous robots usually learn deformable, contact-rich tasks from teleoperated demonstrations, and the resulting policy works only where the data reached. Robot agents built on large language models need no such data, but they accumulate skills that overfit to the task they were found on. We argue that an agent is all you need for dexterous manipulation if it learns as people do, by abstracting physical schemas from embodied experience instead of collecting skills. We present STRING, a system in which a schema-based robot agent gains this experience in STRING World, a multiphysics engine we built from scratch. STRING World gives each class of material its own solver, from elastic solids and thin shells to fracturing, granular and liquid matter, strings with audio, and air, and simulates them together with the robot in one scene, covering more kinds of matter than simulators such as MuJoCo and Isaac Sim. It returns the physical quantities it computes, such as contact reactions and solver state, to the agent as observables. From one human demonstration, the agent rehearses the task in STRING World and abstracts physical schemas, whose roles, relations, phases and force ranges are predicates over the observables. The schemas and their subgoals carry from simulation to reality, where the robot reproduces the task from a real-time 3D reconstruction of the scene, with no teleoperation data or policy network. On a bimanual dexterous robot, STRING reaches 50.0% average success over ten tasks, from knotting a rope to flying a paper plane with a hair dryer, against 2.5% for the best general-purpose agent given the same demonstration and STRING World. On the four hardest tasks it reaches 43.8%, against 27.5% for the best fine-tuned policy.

### 论文解读

#### 摘要翻译
STRING 提出从具身经验学习的机器人 agent：它观看一条人类示范，在多物理仿真中排演，并把经验抽象成角色、关系、阶段和力范围组成的物理 schema。STRING World 为多类材料配置不同求解器，并向 agent 提供接触反力、空气冲量及求解状态。机器人再依靠三维场景重建和可见子目标在真机执行，不用遥操作数据或策略网络。十项任务平均成功率为 50.0%，最佳通用 agent 为 2.5%。

#### 方法动机分析
柔性物体和丰富接触让策略容易过拟合到示范覆盖的对象与动作；LLM agent 虽可少用数据，却常累积任务专用程序或技能。作者借鉴人类把动作理解为关系模式的思路，假设机器人能在仿真中主动尝试，并将“谁支撑谁、何时受力、何时释放”等规律保存为 schema，就能比记忆一段轨迹更容易复用。这个假设要求仿真不仅呈现外观，还要暴露决定成败的物理量。

#### 方法设计详解
系统输入为三台标定相机拍摄的一次人类示范。重建手和物体，将物体载入适合其材料的模型，并把动作重定向到机器人；agent 在 STRING World 中探索、拟合材料参数，直至达到阶段目标。FEM 处理弹性体和薄壳，MPM 处理断裂、颗粒和液体，另有弦与空气求解器；薄壳与空气通过 ADMM 同步交换法向速度和压力冲量。

经验分为四层：物理量、阈值检测的事件、带角色关系和阶段的 schema、schema 组合成的任务。Schema 记录角色、观测谓词、阶段图、失败特征和参数；例如支撑关系需依据物体受力判断，不能只看手的挤压力。Harness 由主 agent 及审查、诊断、验证子 agent 组成，匹配并绑定 schema、排演检查；失败后调整参数，从最近有效子目标重试。

真机执行时，三台 RGB-D 相机重建场景，系统将排演计划注册到当前物体、拟合手部落点，再重求解轨迹并执行。模拟中的接触力等量没有真机直接传感器，因此被转换成视觉可检查的结果。真机轨迹以 30 Hz 播放，关节速度低于 45°/s，偏离命令超过 10°会停止。

#### 方法对比分析
传统模仿学习主要传递轨迹或策略；常见 agent 则保存任务程序、技能或记忆。STRING 试图保存由物理观测支持的关系和失败条件，再将其编译为当前场景中的目标。它的差异是经验表示与仿真器接口的组合，而非一个新策略网络。相比 MuJoCo、Isaac Sim、Genesis、Newton，作者强调 STRING 同场景覆盖多类材料、双向薄壳—空气耦合，并向 agent 暴露力与求解状态。适合接触丰富、材料会变形且阶段结构可辨认的操作任务。

#### 实验分析（精简版）
十项真机任务每项进行 20 次试验，STRING 平均成功率 50.0%，最佳通用 agent 为 2.5%；四项难任务中为 43.8%，使用 100 条示范微调的 FACT 为 27.5%。结果显示单示范系统具备较强任务完成能力，但难任务仍只有约 25–30%成功率。消融主要是三项任务的定性比较。作者承认仿真不能实时运行，schema 跨对象泛化尚未系统测量；其主要复用示例是绳结经验指导纸牌洗牌。

#### 实用指南
论文未说明代码或数据公开地址。复现需处理多求解器耦合、材料拟合、物体重建和手部注册；纸飞机壳—气流耦合在 RTX 5090 GPU 上每步约 102.7 ms，真机任务最长约 15.8 分钟。迁移时应为现实传感器设计可见检查，不能默认模拟力阈值在真机成立。

#### 总结
核心思想：从物理经验抽象可复用关系

1. 看一条人类示范，重建手、物体和场景。
2. 在多材料仿真中排演，读取接触力与状态变化。
3. 把事件组织为角色关系、阶段和失败条件。
4. 将 schema 绑定到真机当前场景，逐子目标执行与验证。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.39251v1)
- [arXiv](https://arxiv.org/abs/2611.39251v1)

---

<a id='2611.39284v1'></a>
## [Label-free Self-repair of Visual Fragility in World Action Models](https://arxiv.org/abs/2611.39284v1)

**Authors:** Zhiruo Zhou, Xiwen Chen, Zelin Li, Yinghao Wang, Xiaojun Zhu, Houde Liu

**Published:** 2026-11-29

**Categories:** cs.CV, cs.RO

**Abstract:**

When a world action model (WAM) drops from 147 successes to 14? It is to change only the color and texture of the table. A near-perfect WAM is paralyzed. Significantly, we find that, in most WAMs, the site where such a visual shift is "read out" tends to lie in the later half of the network. Accurately inserting a lightweight adapter at the input stage achieves a repair effect close to that of full-network fine-tuning. Building on this, we propose ROOT (Repair at the Origin with Own Targets). ROOT forces the model to shift to its original predictions on visual fragility conditions, enabling normal task completion across diverse appearances. Remarkably, ROOT is label-free without action labels, target data, or architecture modifications. Repair location, training duration, and deployment strength are all automatically configured by ROOT. ROOT lifts Faster-WAM's success on recolored, flattened tables from single digits to near-perfect. On LIBERO-Plus, ROOT achieves the largest gain to date for a post-hoc repair (+25.9pp). For Streaming-WAM, under unseen conditions, and on GE-Act on CALVIN in a second simulator, ROOT yields gains of 55.8 pp and 21.6 pp. On real robots, the success rate is raised from 36.7% to 93.3% over 180 trials.

### 论文解读

#### 摘要翻译
世界动作模型（WAM）把视频生成与动作预测结合起来，但仅改变桌面的颜色、亮度或纹理，就可能让原本接近满分的策略失效。本文提出ROOT（Repair at the Origin with Own Targets）：利用模型在原始画面上的预测作为监督，训练轻量适配器，使模型面对外观变化时仍输出接近原预测的动作。它不需要新场景数据、动作标签或改动模型结构，并自动挑选适配位置、训练检查点及部署强度。方法在多种WAM、两个模拟器和真实机械臂上改善了外观鲁棒性。

#### 方法动机分析
作者关注部署中常见的外观偏移，而非任务或物理状态变化：Faster-WAM在150个布局中，桌面重着色并压平纹理后成功率从98.0%降至9.3%。常见补救需要新环境示范、额外语义分支或目标域数据；直接用演示动作微调还可能改变原场景行为。ROOT的核心假设是：干净模型已经包含可复用的正确动作，因而它对原始观察的预测可充当无标签教师。研究还发现“偏移在哪里显现”不等于“应该在哪里修复”，所以需分别诊断读出位置与有效适配位置。

#### 方法设计详解
流程分为定位、训练和部署筛选。首先固定物理状态与相机，只重渲染桌面，构造原始帧x₀及同一状态的随机外观帧xᵣ。作者通过替换网络缓存中的特征，测量不同层恢复干净动作的能力；读出常在晚层，但输入侧适配器在三个开发模型上可达到全模型适配效果的0.84–0.91。其次，在选定的连续前缀层插入LoRA：ΔW=(κ/r)BA，冻结原权重。对共享噪声动作块和时间步τ，最小化原始视图与随机外观视图的动作流速度，与冻结模型在x₀上的速度预测之间的平方误差；梯度不经过教师。演示动作只提供加噪输入，不作回归目标，因此无需动作标签。最后，系统在原场景留出帧上估计模型自身的推理噪声包络Env，以阈值筛选适配窗口和检查点，再选取不会使预测漂移过大的最大权重缩放α；原场景闭环表现还须通过−10个百分点的非劣性检验，否则保留原模型。Faster-WAM配置使用rank-32 LoRA、AdamW学习率10⁻⁴、batch size 4×2，最多23,400步；适配器约占模型参数0.16%–1.7%。

#### 方法对比分析
数据增强或演示动作监督会把策略拉向示范者行为，未必保持原模型输出；ROOT把原模型的干净预测作为锚点，因此专门抑制由外观变化引起的偏移。颜色校正只能修颜色统计，不能恢复被纹理变化破坏的策略；直接修补晚层读出位置也不如输入侧适配。与训练期一致性方法不同，ROOT面向已发布模型做后置修复，且将自动安全检查纳入部署流程。相比动作标签微调和训练期一致性学习，ROOT无需目标域标注且可修复发布后的模型；适合外观是主要故障源、能同状态重渲染的任务，布局或照明同时变化时证据不足。

#### 实验分析（精简版）
在LIBERO Recolor+Flat上，Faster-WAM成功率由9.3%升至96.0%，原场景从98.0%变为97.3%；150个成对新布局的测试表明修复收益显著且原场景满足非劣要求。LIBERO-Plus Background由35.3%升至61.2%；CALVIN的GE-Act在未见大理石桌面上SR5由37.2%升至69.2%。Piper机械臂蓝/黑桌垫90次试验由36.7%升至93.3%，灰色训练桌垫表现非劣。限制是实体评估只有一台机械臂和三项任务，桌面外观以外的照明迁移尚未测试；单垫、单任务样本数也有限。

#### 实用指南
论文称SurfaceShift和部分训练代码将在发表后开放，复现需可控渲染或桌面图像掩码。迁移时先确认故障来自外观，再生成同状态扰动；以模型自身噪声设安全包络，并做原场景闭环非劣性检查。真实部署还需检查掩码边界、手指遮挡与曝光变化。

#### 总结
核心思想：用模型原答修复外观脆弱性

1. 固定任务状态，只改变桌面视觉外观。
2. 找到可修复的输入侧层，用原模型干净预测蒸馏。
3. 依据自身噪声选择检查点与适配强度。
4. 原场景安全检验通过后再部署。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.39284v1)
- [arXiv](https://arxiv.org/abs/2611.39284v1)

---

<a id='2611.39528v1'></a>
## [To Add or Not to Add: Training-Free Contribution Prediction of New Images](https://arxiv.org/abs/2611.39528v1)

**Authors:** Ümit Mert Çağlar, Alptekin Temizel

**Published:** 2026-11-29

**Categories:** cs.CV, cs.LG, eess.IV

**Abstract:**

Vision models rely on the volume and variety of training data, which can be expanded with further data collection and labeling new images or by generating synthetic ones. Adding data is not always beneficial and irrelevant, mislabeled or redundant images can degrade performance, so candidate data should be assessed before use. However, existing data quality metrics are not designed for this setting as they ignore labels, reward redundancy, or require training.   We introduce the Anticipated Downstream Effect Metric (ADEM), a training-free score that predicts how adding a candidate image set to a trusted training set will change test performance. ADEM scores each candidate image on task relevance, label correctness and uniqueness and then combines these three image-level properties into a single set-level score.   We compare ADEM with 20 existing metrics on 1151 candidate sets from 46 image classification, semantic segmentation and object detection tasks, measuring the gain of each set by training. ADEM ranks the candidate sets with a mean Spearman correlation of 0.85 with measured gain, compared with 0.63 for the strongest baseline, and is the best performing metric on all 46 tasks. Project page is available \href{https://caglarmert.github.io/ADEM.html}{here} and code \href{https://github.com/caglarmert/ADEM}{here}.

### 论文解读
#### 摘要翻译
增加图像数据不保证模型变好：无关、错标或重复图像都可能降低测试表现。本文提出 ADEM（预期下游效应度量），在不对候选数据重新训练下游模型的前提下，预测把候选图像加入可信训练集后性能会如何变化。它逐图估计任务相关性、标签正确性和唯一性，再汇总成集合分数。在分类、语义分割和目标检测的46个任务、1,151个候选集合上，ADEM与实测增益的平均 Spearman 相关系数为0.85，强基线 KNN-Shapley 为0.63。

#### 方法动机分析
传统 FID 等指标回答“新图像像不像参考分布”，却不回答“加入后是否有帮助”；它们忽略标签，也可能把重复图像当好数据。逐集合训练代价很高，数据价值方法则往往需要训练或只衡量特定学习器。ADEM假设手头有一小份正确标注、与测试同分布的可信集，可用它校准相关性和标签探针，并用通用视觉表示估计图像效用。

#### 方法设计详解
输入为可信集 T 和待评估候选集 D，输出单图效用及集合级 ADEM 分数。每张图分别经冻结的 CLIP ViT-B/32 与 DINOv2 ViT-S/14 编码原图、低通模糊图，拼为1792维向量；模糊视图保留粗略场景结构，原图视图保留细节。先算候选与 T 中 k=10 个近邻的平均相似度，再将其相对 T 内部相似度的排名转为 conformal p 值，以 α=0.05 得到任务相关权重 r。

标签分支在 T 的低通嵌入上训练逻辑回归探针，交叉验证选温度和正则强度，并校正类别先验，得到候选标签的探针概率。考虑到低概率也可能来自小样本，ADEM把候选集的标签正确比例 λ 作为隐变量，通过加权 EM 估计，再据此计算每图正确概率 q。唯一性分支计算候选与同类可信图像的覆盖程度，并统计候选集内部近重复数，得到 u；同一内容的多个副本分享一份新增价值。

最终图像效用为 rqu−θr(1−q)−μ(1−r)：相关、正确、新颖内容加分，相关但错标或任务外内容扣分。集合得分按类别汇总，并对新增效用使用 log(1+x) 体现边际收益递减，同时惩罚坏数据比例。固定项包括 k=10、α=0.05、θ=3、μ=1；候选集本身不参与下游模型训练。

#### 方法对比分析
ADEM直接逼近候选数据相对于 T 的下游性能变化。分布相似度指标不看标签且偏好复制数据；标签清洗指标没有衡量新信息；数据估值方法常依赖模型训练或代理分类器。ADEM把相关性、正确性、去冗余合入同一个有正负含义的单图及集合评分，既可排序，也能以零为阈值筛选。它适合需要批量比较外部或合成训练数据、但逐批训练昂贵的场景。

#### 实验分析（精简版）
基准覆盖分类、分割、检测共46个任务床，其中32个留出；每个候选集合与可信集的下游表现以三随机种子测量。ADEM平均 Spearman ρ=0.85，高于 KNN-Shapley 的0.63；仅看固定大小候选集时仍达0.82。去掉唯一性后 ρ 从0.848降至0.715，显示去重贡献显著。主要局限是小规模可信集、固定通用编码器与跨任务共享的错误代价；分割/检测的标签分支把掩码或框简化为每图主类，复杂任务差异仍可能影响判断。

#### 实用指南
论文提供代码与项目页。复现时需准备可信集及候选图像、任务标签和冻结编码器；为 T 计算嵌入、相似度参考分布并拟合探针，之后候选只需前向编码、近邻/重复计算和 EM。论文测真实增益时每个设置用三随机种子：分类 CNN 为500步、batch size 128，预训练 ResNet-18 为300步、batch size 64；分割 FPN 为1,200步、batch size 16，检测 Faster R-CNN 为2,400步、batch size 8。迁移到自动驾驶可用于筛选新地域、天气或合成图像批次；这是潜在迁移，需用目标域可信集校准，并对安全关键类别单独核验。

#### 总结
核心思想：先估数据价值再训练。
1. 用可信集校准视觉相似度与标签探针。
2. 为候选图像估计相关、正确、独特程度。
3. 合并正负效用并按类别汇总，决定加入或过滤。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.39528v1)
- [arXiv](https://arxiv.org/abs/2611.39528v1)

---

<a id='2611.39342v1'></a>
## [Recursive Self-Models for Efficient and Long-Horizon JEPA Planning](https://arxiv.org/abs/2611.39342v1)

**Authors:** Zhewen He, Junyi Hu, Jiazhao Liang, Haomian Huang, Zhenhua Li, Shuaihang Yuan, Yi Fang

**Published:** 2026-11-29

**Categories:** cs.RO, cs.CV, cs.LG

**Abstract:**

Latent world models plan by searching for actions whose imagined outcome approaches a goal, but this signal is reliable only a few steps ahead. Hierarchical planners extend reach by proposing subgoals with a coarser world model, yet the lower-level planner often cannot reach those subgoals. We argue that the upper level should model where its own lower-level planner lands when pursuing a subgoal, rather than how the world evolves under abstract actions. We call this a self-model, and the resulting recursive planner RS-JEPA. Since reach can only be measured by execution, the self-improvement loop trains the self-model only on executed pursuits and their hindsight relabels, and the hierarchy improves with use. Under deterministic dynamics, a perfect world model and exact search, we prove that an optimistic self-model collapses a hierarchy of any depth to its flat planner and that a calibrated hierarchy of depth K has the reach of a flat planner whose horizon is exponential in K at compute linear in K. Training on executed outcomes provably reaches a unique fixed point within K rounds, while training on imagined outcomes leaves an optimistic self-model in place. Because each level searches a short subproblem the level below can solve, and a prior learned from past plans warm-starts that search, the planner needs far fewer model evaluations per decision than flat search. It applies to any JEPA world model; we instantiate it on V-JEPA 2-AC and LeWM. Under the language-conditioned protocol for LIBERO and RoboCasa, with about 10,000 self-improvement episodes per suite, RS-JEPA reaches 50.7% success on LIBERO-Long, with about 44x fewer model evaluations per decision than V-JEPA 2-AC at equal success and 18x fewer at their operating points. Within the same system, a world-model upper level in place of the self-model loses most of the gain. On a real robot, self-improvement also raises success.

### 论文解读
#### 摘要翻译
潜在世界模型可搜索动作以接近目标，但预测信号通常只在短时范围可靠。层级规划能延长规划距离，却常由高层提出低层无法到达的子目标。RS-JEPA让高层预测低层规划器追逐子目标后的实际落点，并只用执行结果训练预测器。论文在理想化条件下分析逐层校准，并在LIBERO、RoboCasa和真实机械臂上报告长程操作成功率提升。

#### 方法动机分析
平面规划把潜在距离当作行动价值，遇到“先移开障碍再开抽屉”时，绕行第一步可能使目标距离变远。传统层级模型预测抽象动作后的世界状态，却不保证下层规划器能实际到达。RS-JEPA假设高层若预测下层控制器的真实落点，就能选择可达台阶；落点只能通过执行观测，故训练应依赖真实结果。

#### 方法设计详解
输入是相机观测和语言指令（也可直接给目标图像）。视觉编码器映射当前画面为潜在状态；语言目标头生成若干候选终态。Level 0用冻结JEPA动作预测器，以CEM搜索短动作片段。更高层在低维子目标码上采样序列、解码为潜在目标，再调用共享自模型预测下层落点；搜索按最终落点到目标的距离及不确定性惩罚评分。优选计划的首个子目标交给下一层；下层到达或耗尽预算后上层重规划，Level 0执行动作前缀并重新观测。自模型先用演示hindsight样本初始化，部署后只用真实起点、子目标和落点更新，并把落点重标为目标；成功率达阈值再解锁高层。实验层深3、每计划3个子目标、码维度8；上层CEM为64候选×3轮，Level 0为48×3，自模型每轮训练步数为1万步。

#### 方法对比分析
HWM、H-JEPA让高层预测抽象动作后的世界状态；RS-JEPA的新意是预测“当前低层规划器会做到什么”，把可达性直接纳入高层评分。相比Metro-WM检索既有真实状态，它可随低层能力在线修正落点模型。适合需绕障碍或分阶段的长程操作；若低层已可直达目标，分层搜索价值较小。

#### 实验分析（精简版）
仿真覆盖LIBERO四套件和RoboCasa，三随机种子；每套件5轮、每轮约2000 episodes，基线共享交互预算并用Dyna更新。LIBERO-Long成功率为50.7±2.4%，Metro-WM为37.2±3.5%；换成世界模型上层后降至27.4%。等成功率下模型评估约少44倍。B601-RS机械臂挡杯开抽屉从初始3/20升至12/20。定理依赖确定性、完美基础模型和精确搜索；实机每任务20次、单平台。

#### 实用指南
实现需冻结视觉世界模型、潜在子目标编码/解码器、共享自模型、先验网络和CEM。仿真自改进为5轮、每轮每套件约2000个episode；真实机械臂使用30条演示/任务、总计360次执行episode。复现关键是只用执行落点更新自模型，并在每轮内固定下层，避免监督目标漂移。思想可迁移到移动机器人或自动驾驶：高层选择车道、路口等子目标，学习局部规划器的实际终态，再筛选可达目标。动态障碍、安全约束和随机性须单独处理，不能直接套用本文定理。论文未给出代码链接。

#### 总结
核心思想：预测下层实际可达的落点。
1. 编码观测与目标。
2. 高层搜索可达子目标，逐层交给下层。
3. Level 0搜索并执行短动作片段。
4. 用真实落点更新自模型，扩大规划层级。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.39342v1)
- [arXiv](https://arxiv.org/abs/2611.39342v1)

---

<a id='2611.39434v1'></a>
## [SE-JEPA: Self-Evolving Latent World Models](https://arxiv.org/abs/2611.39434v1)

**Authors:** Chen Lin, Tu Yiyang, Jiacheng Zhou, Haotian Pu, Bin Li, Longtai Zhang, Shuangkang Fang, Hongwei Wang

**Published:** 2026-11-29

**Categories:** cs.AI, cs.RO

**Abstract:**

We propose SE-JEPA, a framework that turns deployment experience into reusable predictive knowledge, enabling world models to learn continually under recurring environmental changes. The method decouples fast within-episode adaptation from cross-episode learning, building predictive capabilities by replaying observed interaction trajectories rather than directly inheriting episode-specific weight updates. SE-JEPA automatically groups predictively compatible trajectories into predictive domains and trains a separate slow predictor for each domain in a fixed representation space. Prediction errors guide experience selection and predictor validation, while current interactions determine which predictor to use for planning. The framework requires neither predefined domain labels nor domain-switch signals and supports both gradient-based and sampling-based planners. Experiments show that SE-JEPA improves test success over AdaJEPA by 15.4-17.1 percentage points on unseen PushObj shapes during pretraining and 15.9-18.7 points on PushT visual shifts. In a repeated-goal stream spanning 14 shape and visual conditions, online success increases from 65.3% to 75.5% over five deployment rounds. Furthermore, with DINO-WM as the backbone, a predictor trained through a single consolidation pass reduces Chamfer distance by 47% on rope instances excluded from learning, without within-episode adaptation. These results demonstrate that SE-JEPA not only corrects current predictions but also enables world models to continually improve subsequent planning. Project Website: https://celveen.github.io/SE-JEPA-Page.

### 论文解读

#### 摘要翻译
作者提出 SE-JEPA，让潜在世界模型把部署中的交互轨迹转化为可复用的预测知识。它把 episode 内快速适应与跨 episode 慢速学习分开：轨迹按预测兼容性自动分域，各域训练自己的慢预测器；预测误差用于筛选经验、验证预测器并选择规划模型。实验覆盖未见物体形状、视觉变化、重复环境流及柔性物体模拟。

#### 方法动机分析
模型在部署环境变化时会预测失准。仅在 episode 内适应意味着每个新目标都要重学；直接继承梯度更新又可能把某段交互的局部修正带到不兼容状态。作者报告完整继承快速更新后 PushObj 成功率从 62% 降到 48%，因此选择从记录的状态—动作轨迹学习，而非累加局部权重。核心假设是：重复环境中的轨迹能揭示可复用动力学，且短期预测误差足以判断经验兼容性。

#### 方法设计详解
方法的 input-to-output 流程是：每回合从冻结参考编码器 E₀ 和预测器 P₀ 的副本输入观测与目标，执行潜空间 MPC，预测多个动作序列的未来表示并输出目标代价最低的动作。每次执行动作块后，用观察到的转移对预测器末层与编码头做一步快速 Adam 更新。最初最多三次重规划用于识别熟悉度和选择慢预测器；新轨迹不会立即进入慢模型训练，而先与参考及候选域预测器在相同行动下比较 rollout 误差。

轨迹结束后以冻结 E₀ 重新编码，避免不同快速编码器造成表示漂移。记忆按预测兼容性组织：每域维护 replay buffer 和一个从 P₀ 初始化的慢预测器，训练目标是根据历史潜变量与动作预测下一潜变量，最小化平方误差。未匹配轨迹先进入待定池，足够相似的更新指纹可提出新域；实际写入前仍由预测误差检查。候选预测器最近三次验证误差比均值不超过 0.9 后才可用于规划；部署时选早期观测误差最低者。快速适应每回合重置，慢预测器、轨迹缓冲及验证记录持续保留。默认慢学习率为 10⁻⁴，每次标准写入做 15 次更新，批次最多采样 8 条 episode、每条取最多 6 帧的窗口。

#### 方法对比分析
对比 AdaJEPA 的单回合快速适应，SE-JEPA 将轨迹跨回合重放；相比 JEPA-TTT 持续更新单一预测器，本文的创新贡献是先分域并验证再选择，避免把互不兼容经验混在一起。相对直接继承快速权重，轨迹重放学习的是动作条件状态转移规律，且成熟门控降低未验证模型干扰规划的机会。代价是需要维护多个预测器、缓冲区与阈值规则。

#### 实验分析（精简版）
在 CEM 下，未见 PushObj 形状成功率由 AdaJEPA 的 54.4% 提至 73.1%；PushT 重着色条件由 42.2% 提至 65.2%。14 种形状与视觉条件的混合部署流中，平均成功率从首轮 65.3% 升至第五轮 75.5%。DINO-WM 单轮整合后在 91 个未见 rope 实例上将 Chamfer distance 降低 47%。结果覆盖 GD/CEM 与多种模拟任务，但没有真实机器人验证；条件重复流部分重复目标，且经验门控阈值可能影响域分配。

#### 实用指南
代码与项目网站由论文提供。复现时需准备预训练 JEPA 世界模型、MPC 模拟环境和部署轨迹；固定编码器用于跨回合重编码，快速副本按回合重置，慢模型按域保存。刚体任务默认慢学习率 10⁻⁴，标准写入 15 步；DINO-WM 柔性物体实验关闭快速适应以单独评估慢整合。规划支持梯度下降与 CEM。迁移时应重新校准熟悉度、写入和成熟阈值，并监测模型数量、存储与错误检索。

#### 总结
核心思想：从轨迹学习可复用动力学

1. 规划、执行动作并快速适应当前回合。
2. 用冻结编码器整理轨迹，按预测兼容性分域。
3. 重放轨迹训练各域慢预测器，并用新轨迹验证。
4. 后续规划按早期预测误差选择成熟模型。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.39434v1)
- [arXiv](https://arxiv.org/abs/2611.39434v1)

---

<a id='2611.39478v1'></a>
## [FoundationCov: Making Geometric Foundation Models Probabilistic with Predictive Covariances](https://arxiv.org/abs/2611.39478v1)

**Authors:** Ruogu Li, Xiang Fei, Jiting Cai, Hyeokjoon Kwon, Yutian Chen, Yuchen Zhang, Sebastian Scherer, Wenshan Wang

**Published:** 2026-11-29

**Categories:** cs.CV, cs.RO

**Abstract:**

Feed-forward geometric foundation models demonstrate remarkable capabilities in recovering 3D scene geometry and camera poses from a sequence of images. However, despite their impressive accuracy, these models typically provide deterministic predictions with limited characterization of their uncertainty, making it difficult to reliably incorporate their outputs into downstream geometric estimation and sensor fusion pipelines. In this work, we introduce FoundationCov, a general covariance prediction framework for feed-forward geometric foundation models that jointly estimates dense pixelwise depth uncertainty, full 6-DoF relative pose covariance, and camera intrinsics covariance. Extensive experiments demonstrate that FoundationCov produces covariances that reflect the observed errors on unseen datasets without test-time calibration and improves downstream performance in uncertainty-aware multi-view reconstruction and visual-inertial estimation. Our work takes a step toward transforming feed-forward geometric foundation models from standalone reconstruction systems into probabilistic measurement providers for downstream 3D perception and estimation. Our code and model checkpoints will be publicly available.

### 论文解读
#### 摘要翻译
前馈几何基础模型可以从多张图像快速恢复三维结构和相机位姿，但通常只给确定性预测，缺少能直接用于估计和传感器融合的误差分布。FoundationCov 冻结几何模型，并增加轻量协方差预测头，同时估计逐像素深度不确定性、完整六自由度相对位姿协方差和相机焦距协方差。作者报告这些协方差能反映未见数据上的实际误差，并提升不确定性感知的多视图重建与视觉惯性估计。

#### 方法动机分析
后端优化需要按测量可信度权衡各项残差。深度置信图适合过滤低质量区域，却没有误差单位，也没有描述误差方向；固定噪声或点数启发式则以经验权重替代统计模型。论文的假设是：GFM为跨视角几何推理形成的内部表征已编码预测误差线索，因此可以在冻结主干的前提下学习协方差，并把输出变成标准概率因子。

#### 方法设计详解
输入图像先经过冻结的VGGT、VGGT-Ω或Depth Anything 3，原深度、位姿和内参预测保持不变。姿态头读取帧对的相机特征、相对几何和内参，输出正定的6×6协方差，表示平移与旋转各维误差及其耦合。深度头将四层视觉特征交给可训练DPT，再逐像素预测深度方差。焦距头结合相机特征、预测焦距及窗口统计，预测2×2协方差。三个头以预测误差的高斯负对数似然训练：马氏距离约束误差大小，行列式项避免靠无限放大方差降低损失。由于单目几何有尺度歧义，训练时按窗口拟合尺度并缩放真值；下游使用时需要维持与预测重建相同的尺度和坐标约定。

#### 方法对比分析
与深度置信分数或后端常数噪声相比，FoundationCov输出带单位和方向结构的协方差，可直接进入加权最小二乘。与微调几何主干不同，它不改变基础模型预测，重点是让已有预测更易与SLAM、点云配准及IMU因子融合。完整位姿协方差比单一置信分数更有表达力，但代价是更强的统计假设与训练依赖。

#### 实验分析（精简版）
在未参与训练的数据集上，校准中位ANEES为0.54–2.44，AUCE为0.04–0.16，说明预测误差量级可用但并非精确。三种模型在Sim(3)对齐、回环和视觉惯性初始化中普遍优于等权或启发式加权。完整系统中，FoundationVIO在Oxford Spires上用DA3后ATE从30.17 m降到3.23 m，相对默认设置降低约89%；KITTI与4Seasons实验也提供额外迁移证据。局限是零均值高斯边缘模型不表示像素、帧对和不同输出间相关性，且仅测试三种显式输出相机参数的模型。

#### 实用指南
训练配置为16个数据集、17,000步，使用8张NVIDIA H200 GPU。论文称代码与模型权重将公开；下游接入时，需把协方差从相机变换到后端因子坐标，并一致处理尺度、扰动定义和协方差传播。自动驾驶场景可探索把它用于视觉前端与惯性、激光雷达约束融合，但KITTI/4Seasons结果是序列重建实验，不等于量产车实时或安全验证。迁移前应在目标传感器和天气条件下独立检查覆盖率、偏差和残差白化。

#### 总结
核心思想：让几何预测携带可融合的不确定性。
1. 冻结多视图几何模型并提取融合特征。
2. 为深度、相对位姿和焦距分别预测协方差。
3. 用误差的高斯似然训练协方差头。
4. 将协方差传播到配准、回环及视觉惯性后端。

**Links:**

- [PDF](https://arxiv.org/pdf/2611.39478v1)
- [arXiv](https://arxiv.org/abs/2611.39478v1)

---

