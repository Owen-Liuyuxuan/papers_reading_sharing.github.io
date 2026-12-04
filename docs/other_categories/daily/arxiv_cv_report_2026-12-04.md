time: 20261204

# Arxiv Computer Vision Papers - 2026-12-04

## Executive Summary

## 执行摘要

本期 10 篇论文呈现出一个共同方向：研究者正把重点从单一模型能力，转向让机器人与视觉系统在真实约束下更可执行、可评估和可适配。相关工作覆盖具身模型、自动驾驶、视觉记忆与环境感知；不少结果仍来自仿真或离线评估，因此实际部署能力尚不能仅凭当前指标确认。

### 主要趋势

- **把执行管理与安全机制做成独立系统能力。** ANCHOR 将几何适配、空间记忆、执行后审计与移动操作约束纳入 VLM 运行时；SafeRoute-MoE 则把危险检测和安全专家路由从常规技能路由中分离。两者分别展示了运行时审计和安全关键通道如何补足模型本身。ANCHOR 在预建图仿真中提升了零样本导航成功率，但没有实体机器人验证；SafeRoute-MoE 的驾驶证据来自开环运动学估算，闭环和实车效果仍待验证。
- **跨本体表示与开放世界适应受到关注。** RobotZero 从人类视频学习动作与接触表示，并在五种机器人平台上测试，未进行机器人专属参数更新；EmbodiVerse 则以 143 种形态和故障扰动构建统一仿真基准。前者显示跨本体表示的潜力，后者揭示了复杂扰动下通用物理智能仍有明显差距。两项工作的现实泛化边界都需要谨慎看待：RobotZero 的部分策略评估采用离线未来轨迹回放，EmbodiVerse 完全基于仿真。
- **仿真适配和传感器建模更贴近部署条件。** SplatSlopes 将真实场景的高斯外观与带材质、摩擦属性的碰撞网格结合，用于地形上的步态策略适配；ExRaGS 将机械扫描雷达的逐束采集过程与回波伪影共同建模，以改善场景重建和复访合成。这些工作强调，保留传感器和接触几何信息有助于构造更有用的适配环境。SplatSlopes 的硬件演示以定性结果为主，ExRaGS 则主要假设静态场景及特定重复回波机制。
- **评测开始覆盖传统汇总指标看不到的问题。** 代码策略基准审计发现成功率会掩盖静默动作错误和评测管线缺陷；ES-Suite 显示置信度较高并不必然意味着选图更好，并量化了多任务相机设置的资源开销；EmbodiVerse 将模型文件缺失、观测异常与执行故障纳入测试。整体上，程序级诊断、协议可追溯性、环境变化与资源成本正在成为模型评测的重要维度。
- **效率与长时记忆仍是基础问题。** CodecMem 用预测失败区域的多尺度视觉 token 压缩历史，在其 60 秒基准上报告较低推理计算量及长上下文表现；浅层奖励微调论文则提出在较浅循环深度训练共享模块，再用于更深部署，可在部分任务上以相同 GPU 时间取得更好结果。后者的效果取决于浅层输出能否提供有用奖励信号，且多数语言和多模态结果只有一个训练种子。

### 值得优先关注的工作

- **RobotZero**：适合关注跨本体动作表示和视频世界模型的研究者。其将稠密表面法线动作与接触场从人类视频中学习，并报告多个机器人平台上的表现；阅读时应重点审视代理接触标签和离线策略评估对结论的限制。
- **ANCHOR**：适合研究 VLM 机器人执行架构的读者。它将规划、几何目标转换、空间记忆及执行审计组织为可复用运行时，并在零样本导航中报告成功率提升；预建图仿真和多秒模型延迟是重要边界。
- **SafeRoute-MoE**：适合自动驾驶 VLA 与 MoE 研究者。其将安全关键性检测接入独立安全专家，展示了如何处理稀有危险行为；需进一步验证开环指标能否转化为闭环驾驶安全。
- **SplatSlopes 与 ExRaGS**：适合关注机器人仿真和自动驾驶传感器建模的读者。前者把真实地形外观与接触属性结合用于步态适配，后者将雷达采集机制及伪影纳入场景表示；两者都提供了面向特定传感器或任务的建模思路，同时各有明确的场景假设和实测局限。
- **代码策略基准审计与 ES-Suite**：适合构建机器人或视觉评测方案的读者。两者分别揭示成功率统计和传感器选择评估中的盲点，并强调诊断性指标、跨设置可迁移性和部署成本。

总体来看，本期最值得跟进的研究方向，是将模型能力与执行状态、几何及传感器约束、失败审计和资源成本联合评估。当前多项工作给出了有价值的仿真或离线证据，但能否稳定迁移到真实机器人、闭环驾驶和开放环境，仍是下一步需要回答的问题。

---

## Table of Contents

1. [What Does the Success Rate Hide? Auditing Open-Weight Code-as-Policy Benchmarks for Deployment](#2612.02930v1)
2. [ExRaGS: Explaining Radar Observations with Gaussian Splatting for Scene Reconstruction and Synthesis](#2612.02961v1)
3. [ANCHOR: An Executive Runtime Harness for Zero-Shot Vision-Language Navigation and Mobile Manipulation](#2612.02981v1)
4. [RobotZero: Learning Embodiment-Agnostic Action-Contact World Modeling from Human Videos](#2612.03019v1)
5. [SplatSlopes: A Real2Sim2Real RGB-D Test-Time Training Framework for Humanoid Locomotion on Challenging Terrain](#2612.03074v1)
6. [SafeRoute-MoE: Safety-Criticality-Aware Deterministic Routing for Real-Time Driving Vision-Language-Action Models](#2612.03080v1)
7. [ES-Suite: A Multi-Task Benchmark and Measurement Study of Environment-Sensor Shifts](#2612.03112v1)
8. [Fast and Adaptive Visual Memory for Video and World Models](#2612.04174v1)
9. [EmbodiVerse: Benchmarking General Physical Intelligence for Open-World Embodiments](#2612.04362v1)
10. [Shallow Training, Deep Gains: Scaling Reward Fine-Tuning Across Depths in Looped Models](#2612.03067v1)

---

## Papers

<a id='2612.02930v1'></a>
## [What Does the Success Rate Hide? Auditing Open-Weight Code-as-Policy Benchmarks for Deployment](https://arxiv.org/abs/2612.02930v1)

**Authors:** Sajjad Pakdamansavoji

**Published:** 2026-12-02

**Categories:** cs.RO, cs.AI

**Abstract:**

Code-as-policy agents write programs that control robots, and benchmarks rank them by success rate. Their leaderboards focus on large frontier models, often behind closed APIs, and leave out what a deployment team needs: results for small open-weight models, what is lost by choosing a smaller one, and an evaluation the team can inspect. We re-run a published benchmark with 21 open-weight models (0.6B-32B parameters) on a machine we control, at API levels ranging from a privileged API that reads object poses from the simulator to a sensor API that offers only what a real robot provides. We find three gaps in what the success rate reports. First, it does not separate programs that raise an error, and so hand a retry loop an error message, from programs that fail silently, running to completion while moving the arm wrongly; with the privileged API, larger models fail less often, but nearly always silently. Second, the score is only as sound as the protocol behind it: seventeen bugs in our own pipeline produced plausible scores instead of errors, several of them in the serving stack that a closed API hides. Third, pass/fail is too coarse: a score of zero covers both one-line fixes and rewrites, and privileged-API scores do not transfer to the sensor API, where success falls from 26.5% to 2.8%. We turn these gaps into recommendations for deployment evaluation and will release the failing programs with verified minimal repairs, a defect taxonomy and a claims register that recomputes every number.

### 论文解读
#### 摘要翻译
代码即策略模型通过编写程序控制机器人，现有榜单多以成功率排名大型模型。作者在可控机器上重跑基准，评估 21 个 0.6B–32B 开源模型和不同 API，发现成功率掩盖静默失败、评测管线缺陷、修复难度及 API 迁移落差。
#### 方法动机分析
部署团队关心的不只是模型能否完成任务，还要知道失败会不会抛错、分数能否复现、代码离可用有多远。作者假设同一程序跨多个场景运行时，程序才是合理统计单位；而真实部署接口的传感器与动作 API，比直接读取仿真位姿更能检验系统能力。
#### 方法设计详解
实验选取 Robosuite 的抬升、堆叠、擦拭、插螺母四项单臂任务，纳入 21 个模型，其中 18 个来自 Qwen，统一以 bf16 在 NVIDIA H200 上由 vLLM 服务，贪心解码、输出上限 2,048 tokens。对每个模型、任务和 API 配置生成程序，并在 30 个固定种子场景运行。API 从可读取仿真物体位姿的特权级，过渡到提供相机、分割、抓取规划、逆运动学和关节控制的传感器级；另测去掉示例的条件及文本反馈重试环。评估不只记成功率，还区分异常与无异常但动作错误的静默失败；审查 serving、并行仿真、采样与统计单位；再由代码代理为失败程序生成最小修复、重跑验证，并按修改代码比例量化修复努力、按原因标记缺陷。作者还用 claims register 从日志重算数字，缺数据时显示待定。
#### 方法对比分析
普通榜单将失败压成一个零分，并通常按场景汇总。本文补上失败可见性、协议可信度、修复距离与部署 API 条件，使模型比较从“能否过任务”扩展到“错在哪里、能否恢复、结论是否可靠”。它是评测审计框架，不是新的机器人策略或错误恢复算法。
#### 实验分析（精简版）
21 个模型在特权 API 的成功率为 26.5%，传感器 API 降至 2.8%，去掉示例后仅 0.3%；最大模型也由 58.9% 降至 8.6%。特权 API 的失败程序中 51/70（73%）静默失败。管线审计发现 17 个会生成貌似合理分数的缺陷。证据限于四项 Robosuite 仿真任务，且 API 对照同时改变多个因素。
#### 实用指南
论文计划发布程序、运行轨迹、修复、缺陷分类和可重算声明登记表。复现时应固定模型权重、硬件、服务版本、输出停止原因、并行数及随机种子；把每个生成程序作为统计单位，并在目标部署 API 上测量。迁移到真实机器人仍需硬件验证，尤其要考察坐标变换、动作接口错误与静默失败是否预测实际恢复和安全表现。
#### 总结
核心思想：让机器人基准支持部署决策
1. 多尺寸模型在多层 API 上生成控制代码。
2. 同一程序运行于固定场景，记录成功与异常。
3. 审计 serving 与统计协议，复核结果可信度。
4. 修复失败程序，测量修复成本和缺陷类型。
5. 在部署 API 上重测，报告适用边界。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.02930v1)
- [arXiv](https://arxiv.org/abs/2612.02930v1)

---

<a id='2612.02961v1'></a>
## [ExRaGS: Explaining Radar Observations with Gaussian Splatting for Scene Reconstruction and Synthesis](https://arxiv.org/abs/2612.02961v1)

**Authors:** Shuocheng Yang, Zikun Xu, Jiahao Wang, Jianqiang Wang, Shaobing Xu

**Published:** 2026-12-02

**Categories:** cs.CV

**Abstract:**

Scene reconstruction and novel view synthesis enable realistic sensor simulation for autonomous driving, where radar is particularly valuable for its robustness in adverse weather. However, building a reusable radar scene representation is challenging because raw measurements entangle static scene geometry with imaging effects, including motion distortion and structured artifacts. We introduce ExRaGS, an end-to-end Gaussian splatting framework that explains radar observations through a unified forward model of direct-return formation and structured artifact generation. Our differentiable beamwise Gaussian rasterizer accounts for intra-scan motion and FMCW range shifts, allowing a shared scene geometry to explain direct returns across varying acquisition conditions. Within each beam, we model receiver saturation and repeated echoes from the same projected Gaussians via artifact propensities, linking artifact patterns to persistent scene sources rather than absorbing them into the underlying geometry. On Boreas and Oxford Radar RobotCar, ExRaGS achieves state-of-the-art performance in both held-out view synthesis and geometric reconstruction, and improves PSNR by $2.17$ and $2.28\,\text{dB}$ over RadarSplat, respectively, when revisiting scenes without further optimization. Evaluations on our real-world recordings further validate consistent scene-level map reuse across distinct trajectories and driving speeds.

### 论文解读

#### 摘要翻译

本文研究如何从机械扫描雷达记录中重建一个能够重复使用的场景，并合成新路线上的雷达观测。作者提出ExRaGS，把场景表示成三维高斯，同时模拟每束雷达的采集姿态、运动造成的距离变化，以及接收机饱和和重复回波。实验覆盖Boreas、Oxford Radar RobotCar和自采Nankou场景。冻结场景后复访，方法在两个公开数据集上比RadarSplat分别提高约2.17和2.28 dB的PSNR；在Nankou不同轨迹与速度下也保持较好的重建效果。

#### 方法动机分析

扫描雷达的一帧由很多先后采集的波束组成。车辆在一圈扫描期间持续运动，因此波束看见的传感器位置和速度并不相同。若把整帧当作同一时刻，重建出的地图会混入运动误差。雷达信号还会受到饱和和重复回波影响；只用几何模型拟合所有强度，容易把这些伪影错误地记成真实墙面或障碍物。这个痛点说明，仅提高图像拟合分数并不能保证地图正确。作者假设可复用地图必须让几何与观测形成过程共同解释数据。

#### 方法设计详解

ExRaGS为每个三维高斯保存位置、形状、透明度、反射强度，以及两种伪影倾向。渲染时，系统逐束查询采集时刻的位姿、方向和速度，将高斯投影到距离—方位图。距离还会按径向速度和FMCW耦合系数修正。同一几何由此适配不同速度和轨迹。

然后，形成一条从来源投影、直接回波、伪影生成到强度重建的流程。饱和模块把强回波影响扩展到该束的有效距离范围；重复回波模块在来源距离的整数倍位置生成回波，并共享来源的空间足迹。来源伪影倾向跨观测共享。训练时，伪影分支不把梯度传回几何参数，另用占据正则限制地图支持区域，减少伪影污染几何。实现上每个场景以Adam优化器执行2000次迭代。为降低计算量，系统先筛出可能相交的高斯—波束对，再做精确投影，并复用协方差与分块梯度。

#### 方法对比分析

Radar Fields提供雷达专用场景表示，RadarSplat使用高斯表示并分解直接回波和多径，但ExRaGS强调把伪影来源与产生直接回波的同一高斯绑定起来。作者还为RadarSplat增加了逐束运动和多普勒预校正，以判断性能提升是否只是来自补偿运动。held-out实验中，ExRaGS在两套公开数据的雷达合成和几何重建指标上均领先这些比较方法。冻结场景复访尤其有价值：参数不随目标轨迹更新，仍能保持较好的回波合成。

#### 实验分析（精简版）

在Boreas和Oxford上，held-out PSNR分别为27.12和26.89 dB，几何F1分别为0.811和0.775。冻结场景复访时，相对RadarSplat的PSNR优势约为2.17和2.28 dB。Nankou用低速轨迹建图，再评测中速和高速的不同轨迹，四组PSNR均超过25 dB。消融实验显示，加入逐束位姿和Doppler建模能改善复访；同时建模饱和与重复回波使几何R-CD约降低44%至45%。

#### 实用指南

复现时应先保证逐束时间戳、雷达轨迹插值、波束方向、速度坐标系和FMCW距离单位一致，再检查伪影分支的梯度隔离与占据正则。论文每个场景优化2000次，公开数据每段40帧，自采场景从50个高斯/扫描初始化；代表性场景报告单卡RTX 4090约282帧/秒渲染。迁移到其他扫描传感器时，可借鉴“逐次采样状态+共享地图+观测伪影分支”的结构，但需重新识别传感器物理效应并校准参数。实际系统应补充动态物体和非整数倍多径测试。

#### 总结

核心思想：让地图解释回波来源

1. 按每束真实采集状态投影共享高斯，补偿运动和多普勒距离偏移。
2. 从同一高斯来源建模饱和与重复回波，并限制伪影对几何的反向影响。
3. 冻结地图，在未参与训练的路线和速度下评估合成及几何质量。

方法适合探索扫描雷达场景仿真与跨轨迹地图复用。当前静态场景和整数倍重复回波假设仍限制其对动态交通与一般镜面多径的表达。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.02961v1)
- [arXiv](https://arxiv.org/abs/2612.02961v1)

---

<a id='2612.02981v1'></a>
## [ANCHOR: An Executive Runtime Harness for Zero-Shot Vision-Language Navigation and Mobile Manipulation](https://arxiv.org/abs/2612.02981v1)

**Authors:** Aathman Tharmasanthiran, Robin M. A. Eshraghi, Jayanth Srinivasa, Akshay Jajoo, Upinder Kaur

**Published:** 2026-12-02

**Categories:** cs.RO

**Abstract:**

End-to-end vision-language-action (VLA) policies entangle high-level semantic reasoning with embodiment-specific motor control, leading to severe performance drops under scene layout or robot morphology shifts. Modular tool-calling agents decouple low-level control, yet still rely on foundation models to track task state in text transcripts, judge visual groundings, and dispatch irreversible physical motions. We contend that dependable zero-shot robot autonomy depends on moving these executive responsibilities into a dedicated runtime harness. We present ANCHOR, a verify-before-commit executive harness in which stateless, interchangeable vision-language model (VLM) planners act exclusively through typed semantic primitives. Geometric adapters lift 2D images and map points into 3D metric goals for off-the-shelf mapping, navigation, segmentation, and grasping modules. To resolve the standoff mismatch between obstacle-inflated base navigation and close-range perception, a visibility-constrained whole-body inverse kinematics solver couples base placement with 6-DoF manipulation. Programmatic transition rules update task checklists and uncertainty-aware spatial memory directly from execution outcomes, while multi-stage visual gates screen flawed groundings before motion and audit trajectories afterward. Operating zero-shot without demonstrations, ANCHOR improves R2R-CE navigation success from 48.0% to 63.0% over a matched-backbone tool-calling agent and raises mean partial-completion q-scores from 26.6% to 67.3% across five embodiment-adapted OmniGibson household tasks over the demonstration-trained 2025 BEHAVIOR Challenge winner.

### 论文解读
#### 摘要翻译
端到端视觉语言动作策略把语义推理与特定机器人运动控制耦合，遇到场景或形态变化便容易退化；工具调用机器人虽然复用模块，也常让模型靠文本记录追踪任务并直接派发不可逆动作。ANCHOR提出专门的执行运行时：无状态VLM只调用类型化语义动作，几何适配器将图像和地图点转换为三维目标，程序化状态根据执行结果更新，视觉门控在动作前检查落点并在动作后审计轨迹。系统在R2R-CE导航和五项模拟家务任务中取得提升。

#### 方法动机分析
作者认为，可靠自治需要把执行纪律从提示词或神经网络权重中移出。物理机器人动作代价高，文本历史容易导致进度漂移、重复探索或目标落错；同时，避障底盘停得太远会让机械臂够不到，贸然靠近又可能让目标脱离相机视野。核心假设是：VLM负责语义决策，确定性运行时负责几何转换、状态记录和动作审查，传统机器人模块继续承担定位、导航和抓取。

#### 方法设计详解
每轮系统把当前RGB-D、任务清单和空间记忆渲染为上下文，VLM只提出一个类型化动作。经过参数/schema检查后，预执行门控可放行、修正或否决；通过后由几何适配器调用RTAB-Map、Nav2、SAM 3、cuRobo和GraspGen-X等模块，执行结果及视觉审计再更新外部状态。

像素点若深度无效，就取附近有效深度的中位数，再用相机内参和坐标变换提升到地图系；地图点则通过绘制后的占据图反投影为度量位置。空间记忆记录访问位置、观察过的朝向、三维物体ID及seen/held/placed等状态，任务谓词只在放置确认后完成。针对抓取站位，系统联合搜索底盘、躯干和机械臂姿态：14种预抓取方向、24组初值，由cuRobo求解全身IK；候选需避开障碍、保持相机视线，并在0.8米底盘移动限制内。导航落点先接受视图陈旧检查和VLM视觉复核；玻璃、门框或过门洞错误可触发重定位，运动后再用关键帧检查是否进错门。实验采用Qwen3.8-27B作为主规划器，并以Gemma 4-26B-A4B测替换性；系统零样本运行，VLM推理为多秒级。

#### 方法对比分析
端到端VLA把状态、动作与特定形态隐含在学习参数中；常规工具调用虽拆开控制，却仍依赖模型自行记忆并开放环执行。ANCHOR把工具调用约束成可验证的执行闭环，核心创新是程序化空间状态、动作前视觉门控、动作后路线审计，以及可见性约束的底盘—机械臂协同。它适合已有地图和成熟模块、但需要更可靠长时程语义执行的移动机器人系统；并不替代高频底层控制或解决规划器本身的指令理解问题。

#### 实验分析（精简版）
在R2R-CE val-unseen的100回合中，固定Qwen3.8-27B时导航成功率从匹配工具调用基线AgenticNav的48%升至63%，SPL从33.57升至43.80；两者OSR均为72%，提升主要体现在更可靠通过门口并完成终止判断。OmniGibson五项R1Pro适配家务任务平均部分完成q-score为67.3%，对比演示训练RLC的26.6%。消融中移除轨迹审计后SR降至28%。实验都在仿真中，任务经过形态适配；nDTW略降，说明恢复动作会偏离参考路径。

#### 实用指南
论文使用预建RTAB-Map占据图及一次性房间标注，导航由Nav2完成，抓取链路组合SAM 3、GraspGen-X和cuRobo。复现重点是统一相机/底盘TF与深度时间戳、记录地图与对象记忆更新来源、对VLM动作约束schema，并将门控和执行审计的消融分开。代码或模型公开情况在文中未说明。迁移到ROS 2可把类型化动作封装为action接口，将运行时状态机与Nav2/MoveIt模块解耦；但还需实体机器人测试、动态场景延迟测量和低层独立安全保护。

#### 总结
核心思想：把执行验证做成运行时。
1. VLM读任务与传感器，提出一个语义动作。
2. 几何适配器把语义目标转成地图位姿或全身抓取姿态。
3. 视觉门控审查落点，通过后调用导航、分割和抓取模块。
4. 轨迹审计与传感器结果更新外部记忆和任务清单。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.02981v1)
- [arXiv](https://arxiv.org/abs/2612.02981v1)

---

<a id='2612.03019v1'></a>
## [RobotZero: Learning Embodiment-Agnostic Action-Contact World Modeling from Human Videos](https://arxiv.org/abs/2612.03019v1)

**Authors:** Jiayi Wu, Hadi Alzayer, Botao He, Zihao He, Cornelia Fermuller, Jia-Bin Huang, Furong Huang, Ruoshi Liu, Yiannis Aloimonos

**Published:** 2026-12-02

**Categories:** cs.RO, cs.AI, cs.CV

**Abstract:**

Robot world models often rely on embodiment-specific action interfaces and robot interaction data, so they transfer poorly across embodiments. Human egocentric videos often capture more diverse, flexible, and natural interactions than robot manipulation videos collected in controlled environments, and may therefore provide a particularly effective source of experience for world modeling. The key challenge is to bridge embodiments through a shared representation. A human is one embodiment among many. If observations, actions, and contact share one representation across bodies, human interactions alone could post-train a pretrained video model that transfers directly to diverse robot embodiments. We introduce RobotZero, a world model built on a pretrained video diffusion backbone. After post-training only on human egocentric interactions, RobotZero predicts action consequences and contact for grippers and dexterous hands, including humanoid platforms, without robot-specific parameter updates. Its embodiment-agnostic, dense action--contact representation has two parts. Visual Geometry Action (VGA) describes body motion through dense surface normals in the observing camera's frame, while Visual Contact Field (VCF) represents contact in the same camera frame without fixed finger or joint indexing. Given historical RGB, VGA, and the camera trajectory, RobotZero jointly predicts future RGB and contact. It reads VCF directly from video-token features, without additional contact tokens or historical contact input. Across five robot embodiments, RobotZero ranks first on 18 of 20 dataset--metric pairs for video fidelity and action following against recent world models. It also outperforms the respective state-of-the-art contact prediction methods on human and robot videos. VLM-based ranking of predicted candidate rollouts can further improve the success rate of offline rollout selection.

### 论文解读

#### 摘要翻译

机器人世界模型常依赖特定机器人的动作接口和交互数据，因而难迁移到其他本体。RobotZero提出从人类第一视角视频中学习跨本体动作—接触世界模型：用共享表示后训练预训练视频扩散模型，再直接预测不同机器人动作的视觉后果和接触。论文报告其在五种机器人形态上无需机器人专属参数更新，并在多项视频、动作跟随与接触指标上优于对比方法。

#### 方法动机分析

人类视频包含多样场景、灵活抓取和非理想交互，可能比受控机器人演示更丰富；但手与机器人结构不同，直接共享关节动作没有意义。论文的核心假设是：若观测、动作和接触都改写为相机坐标系下的视觉量，人类就可视为一种具身形式，视频模型便能把学到的交互规律迁移到机器人。它把研究重点从“为每种机器人收集数据”转向“找到与本体无关的动作接口”。

#### 方法设计详解

给定历史RGB、历史与未来动作表示及相机运动，模型联合预测未来RGB和接触场。动作条件VGA（Visual Geometry Action）由可见身体表面法线构成：人类使用手部网格，机器人使用URDF与正运动学，将二者渲染成与图像对齐的三通道法线图。相机6DoF轨迹另行编码，以表达视点变化。接触输出VCF（Visual Contact Field）是在被操作物体图像区域上的空间热图，不依赖手指编号或接触传感器布局。

主干为预训练Cosmos3-Nano扩散Transformer。RGB和VGA各自编码后按时间对齐输入；历史RGB为已知条件，未来RGB加噪并由模型去噪生成，VGA及相机轨迹提供动作条件。接触头直接读取DiT最终视频token并回归VCF，因此不增加扩散接触token，也不输入历史接触图。训练目标是未来视频rectified-flow损失与VCF加权二元交叉熵之和。人类手—物网格距离用于构造接触监督。作者仅用HOT3D人类交互数据后训练20,000步，batch size为每卡1；两张H200约训练1.5天，推理使用UniPC 30步。机器人阶段由URDF运动学把候选动作转成VGA，模型在不更新参数的情况下生成未来视频和接触。

#### 方法对比分析

相比骨架接口，VGA还保留相机中可见的身体表面范围和朝向；相比机器人数据微调路线，它只用人类数据适配主干，再将机器人几何作为条件输入。VCF则把接触作为视频隐状态的读出，避免固定手指索引。适合研究从人类视频迁移交互模型、或在多种夹爪和灵巧手之间复用世界模型；其核心贡献是表示与训练范式组合，尚不等同于完整物理模拟器。

#### 实验分析（精简版）

评测涵盖500条机器人轨迹及五种本体。RobotZero在20个视频保真与动作跟随的数据集—指标组合中有18项排名第一，另外两项为真实世界FVD与Xp-Teleop控制IoU。接触评测中，人类数据的IoU为0.406、AUC为0.983，并在多种机器人上优于专用时序检测基线。策略排序相关性达到Spearman ρ=0.98，但策略比较与候选选择使用已记录的未来身体运动进行离线回放；它没有验证仅用名义命令的在线闭环决策。接触标注来自网格几何代理，不是力测量。

#### 实用指南

复现需准备带手/物网格与相机轨迹的人类视频，并为目标机器人准备URDF、几何模型、运动学与相机标定，以生成统一VGA。原文报告20,000步、两张H200约1.5天、每卡batch size 1，推理采用30步UniPC。方法的迁移潜力在于新本体可通过几何运动学生成条件图；但遮挡、视野外动作、名义命令与实际运动差异会影响预测，必须以目标机器人数据独立验证。论文提供项目主页与视频示例。

#### 总结

核心思想：用视觉几何连接人类与机器人

1. 从人类第一视角视频提取RGB、相机轨迹、手部法线和接触监督。
2. 以共享视觉几何动作条件后训练视频扩散模型，并从其token读出接触场。
3. 将机器人动作经URDF转为同类法线图，预测视频与接触，再离线评价候选结果。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.03019v1)
- [arXiv](https://arxiv.org/abs/2612.03019v1)

---

<a id='2612.03074v1'></a>
## [SplatSlopes: A Real2Sim2Real RGB-D Test-Time Training Framework for Humanoid Locomotion on Challenging Terrain](https://arxiv.org/abs/2612.03074v1)

**Authors:** Aneesh Chavan, Claudia Castagna, Rohan Chandra

**Published:** 2026-12-02

**Categories:** cs.RO

**Abstract:**

We aim to enable humanoid robot locomotion policies trained in simulation to generalize to unseen, real-world environments by overcoming domain shift, also known as closing the sim2real gap. A growing area of research focuses on doing so through test-time training via Real2Sim2Real environment generation. This paradigm is relatively unexplored for photorealistic RGB-based test-time training of RL locomotion policies. Most state-of-the-art Real2Sim2Real frameworks for humanoid locomotion are either limited to depth and proprioception or do not use RGB information to its full potential. In this paper, we demonstrate that 3D Gaussian Splatting can be utilized effectively to generate novel views for RGB-based test-time training and can inform terrain properties. To test the limits of our framework, we finetune and evaluate state-of-the-art humanoid locomotion policies in challenging outdoor terrain with varying geometry and terrain type. Finetuning in our environments leads to more robust locomotion, adaptation to specific scenes without catastrophic forgetting, higher generalization to out of distribution velocities up to $2.0\,\mathrm{m\,s^{-1}}$ and a 23 percentage point increase in success rate on average across a variety of policies, embodiments and environments. Finetuned policies are validated and deployed on a humanoid platform.

### 论文解读

#### 摘要翻译

SplatSlopes 面向仿真训练的人形机器人在真实复杂地形上容易失效的问题，提出一种基于 3D Gaussian Splatting 的 Real2Sim2Real 测试时训练框架。它从真实环境视频重建数字孪生，在仿真中微调已有 locomotion 策略，再部署到真实机器人。作者在三类策略、多种地形上报告了更高的成功率、对训练外速度的泛化，以及 Unitree G1 实机验证；同时研究 RGB 视觉对地形相关行为的作用。

#### 方法动机分析

仅用深度和本体感觉，策略可能忽略积水、落叶等难以从深度识别的线索；纯合成环境又难以复现真实场景的几何、外观与接触属性。本文的假设是：把真实视频变成既有逼真 RGB、又有可碰撞网格和材料摩擦的仿真场景，就能在部署前针对现场微调，而无需改动原策略的学习算法。

#### 方法设计详解

输入是一段手机视频。首先抽取图像并用 COLMAP 恢复相机位姿和稀疏关键点；随后以关键点初始化 3D 高斯并优化多视角外观。作者渲染深度，将深度融合成 TSDF，再用 marching cubes 提取与高斯场景对齐的网格。操作者逐面标注草地、人行道、土、覆盖物和压实土等类别，并赋予类别对应的摩擦系数。由此，Gaussian splat 渲染 RGB，网格提供深度、碰撞和接触动力学。

已有策略在新场景中沿随机路径接受速度命令微调；其原奖励、训练配方和超参数保持不变，20% 回合仍在原任务上训练，以减少灾难性遗忘。若策略在崎岖地面偏离目标，系统根据目标方位误差提供限幅角速度指令。一次 hayley 场景使用 1,362 帧、覆盖 243.3 平方米，从采集到可训练环境约需 93.3 分钟，其中结构光束法约 50.5 分钟。测试覆盖 0.5–2.0 米/秒，1.5 和 2.0 米/秒超出训练速度范围。

#### 方法对比分析

与只合成深度的测试时训练环境相比，SplatSlopes 保留大范围实景的 RGB 外观，并把网格面关联到不同地表摩擦；与统一摩擦的高斯仿真相比，它加入材料级接触属性。创新重点是环境构建和策略适配流程，而不是新的强化学习算法。该流程适合有可重复采集路线、希望在部署前适应具体场地的人形机器人；效果依赖场景重建、人工标注和网格质量。

#### 实验分析（精简版）

作者比较 HitW、Chasing Autonomy、GaussGym 三类策略，在合成地形和 physics、hayley、commerce 三个实景环境中测试。以 HitW 为例，在 hayley 上 RGB-D 微调的成功率为 77.0%，原始策略为 33.5%；在 commerce 上分别为 75.0% 和 48.6%。但 RGB-D 并未在成功率上稳定超过仅深度微调。RGB 训练还产生避开草地、落叶堆的行为；作者将原策略与微调后的 HitW 部署到 Unitree G1，实机结果以定性观察为主，没有报告重复试验的成功率或置信区间。

#### 实用指南

复现需采集包含多视角、覆盖充分且运动平稳的视频，完成 COLMAP、3D 高斯优化、深度融合和网格提取，再人工检查材料分区与摩擦赋值。作者指出薄障碍和锐边可能被 TSDF 平滑掉；场景生成在示例中约需一个半小时，SfM 是主要耗时。策略侧则尽量保持已有训练代码，只接入新环境、传感器模态和路径速度命令。论文未在正文提供完整开源链接或硬件量化复现实验信息。

#### 总结

核心思想：真实场景驱动策略适应

1. 手机视频恢复相机位姿并重建场景。
2. 高斯负责 RGB，带材质的网格负责深度与接触。
3. 在该场景中微调预训练 locomotion 策略。
4. 用未见地形、训练外速度和实体机器人评估迁移。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.03074v1)
- [arXiv](https://arxiv.org/abs/2612.03074v1)

---

<a id='2612.03080v1'></a>
## [SafeRoute-MoE: Safety-Criticality-Aware Deterministic Routing for Real-Time Driving Vision-Language-Action Models](https://arxiv.org/abs/2612.03080v1)

**Authors:** Zikun Guo, Chongchong Song, Minglan Chen, Jinyou Zhai, Rongjin Zou

**Published:** 2026-12-02

**Categories:** cs.CV

**Abstract:**

Driving vision-language-action (VLA) models increasingly adopt Mixture-of-Experts (MoE) routing to balance representation capacity and computational cost across diverse driving maneuvers. However, real-world driving safety depends on rare sudden hazards near physical braking deadlines, where routine cruising logs dominate router training. Empirical diagnosis on the sudden-hazard benchmark shows that semantic MoE routers misroute 77.6% to 85.3% of sudden hazards to non-emergency experts across compute tiers. Even spatially attentive semantic routers misroute 50.2% to 60.1% of hazards. On Tier M, misrouted hazards suffer more than double the collision rate of correctly routed hazards (26.00% vs. 11.79%). This paper introduces a dual-channel deterministic routing head for real-time driving VLAs across multiple compute budgets. The method decouples a multi-query spatial-attention criticality gate from semantic skill routing and deterministically overrides the skill router to activate an isolated safety expert. Post-hoc validation temperature scaling further calibrates criticality probabilities in float64 precision across shallow and deep backbone exits. We evaluate the method over nine real-time settings (Tiers S through L) across Qwen-Drive, AutoVLA, and Impromptu-VLA. It ranks first in Col@2%FB on seven real-time settings and ranks first in hazard-versus-control AUC on 9 of 12 total tier settings. It lowers collision rates by up to 8.82 percentage points on Impromptu-VLA Tier L and 7.55 percentage points on AutoVLA Tier M. Out of 72 pairwise comparisons on Col@2%FB, 48 achieve Holm-corrected significance (p < 0.05). The routing head adds 1.44 to 1.51 ms latency on routine frames and 0.66 ms on emergency overrides. It also preserves normal-driving trajectory accuracy and generalizes under physical occlusion and fog.

### 论文解读

#### 摘要翻译

驾驶视觉-语言-动作模型借助混合专家（MoE）在模型容量和计算成本间折中，但驾驶数据以常规巡航为主，突发危险稀少。作者在SHOT危险基准中发现，语义路由器会把77.6%–85.3%的危险分给非应急专家；加入空间注意力后仍有50.2%–60.1%漏路由。为此提出SafeRoute-MoE：独立估计安全关键性，超过阈值就确定性地绕过技能路由，调用隔离的安全专家；再用验证集温度缩放校准不同网络深度的概率。论文在三种驾驶VLA、多个计算档位上评估，报告碰撞率、区分能力、鲁棒性和头部延迟改善。

#### 方法动机分析

全局语义池化会把少数危险token平均进大量道路背景，均衡负载损失也可能迫使稀有危险流向常规专家；深层推理延迟又会压缩制动余量。作者的关键假设是：安全关键性和巡航、转弯等技能属于不同路由目标。把两者分开，既让安全分支专门识别局部突发物，也让常规技能专家保留轨迹精度。

#### 方法设计详解

输入为冻结驾驶VLA在某个深度输出的前视相机视觉token，模型在视觉编码器、浅层、中层和全深度设置出口。先对token归一化、投影到256维并加入位置编码；四个可学习空间查询关注不同局部区域，二分类头输出危险logit。训练时对危险标签做加权交叉熵，并对危险控制负例施加尾部margin惩罚，以压低阈值附近的误报。安全专家接收与关键性检测分离的特征，预测紧急制动轨迹和制动分数；其参数不参与常规负载均衡损失。常规分支则用独立router从巡航、转弯、跟随三个技能专家中Top-2组合输出轨迹。推理时用校准概率与阈值硬切换：危险时只执行安全专家，其他情况执行技能专家。温度参数在场景隔离验证集上以float64精度和L-BFGS拟合，阈值取验证负样本概率的98分位数。训练40轮，AdamW学习率1e-3、批量128。

#### 方法对比分析

标准MoE让同一个语义router同时承担稀有危险检测和常规专家分工；SafeRoute-MoE把安全检测提升为独立控制通道，并从负载均衡目标中隔离安全专家。相较只增加空间池化的Spat-MoE，它还加入危险触发硬覆盖、针对控制负例的尾部惩罚和跨深度温度校准。该设计适用于突发风险代价高、常规样本占比大的分层推理系统；若危险定义、负例分布或动力学变化，验证阈值仍需重新校准。

#### 实验分析（精简版）

实验使用SHOT的场景隔离训练、验证和测试拆分，测试含1,399个危险帧及匹配控制帧；另测HIDE遮挡、眩光、雾、5折场景验证和501帧真实nuScenes。三种VLA共12种骨干-深度配置中，SafeRoute-MoE在9种的危险/控制AUC排名第一；九种实时配置中有七种碰撞率最低。Qwen-Drive Tier L的Col@2%FB为14.03%，比MoD的15.94%低1.91个百分点；但Qwen Tier M的17.13%高于MoD的15.96%。头部常规路径约1.44 ms，安全覆盖约0.66 ms。消融中去除空间注意力使Tier M碰撞率由17.13%升至41.82%。局限是严重眩光退化、真实危险样本少，且碰撞率由开环运动学估算，并非闭环或实车结果。

#### 实用指南

文中未说明公开代码或权重的发布地址，复现需获取三类冻结VLA及SHOT数据，按场景隔离划分并缓存中间视觉token。重点复现危险/匹配控制帧构造、2%误制动预算的验证阈值和每个出口的端到端延迟；头部毫秒数不含骨干耗时。迁移到机器人时，可把安全通道接到紧急停车或避障策略，但需用目标设备的动力学、传感器遮挡和真实误报分布重新标定，再做闭环验证。

#### 总结

核心思想：安全路由独立于技能路由

1. 从冻结VLA的不同深度提取视觉token。
2. 空间注意力检测局部危险并校准概率。
3. 越过阈值时确定性调用隔离的安全专家。
4. 常规场景交给负载均衡的技能专家。
5. 用场景验证、退化测试和全链路时延评估边界。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.03080v1)
- [arXiv](https://arxiv.org/abs/2612.03080v1)

---

<a id='2612.03112v1'></a>
## [ES-Suite: A Multi-Task Benchmark and Measurement Study of Environment-Sensor Shifts](https://arxiv.org/abs/2612.03112v1)

**Authors:** Eunsu Baek, Hongjun Suh, Woojin Jang, Dayeon Woo, Jinmo Yang, Reeahn Kim, Taesik Gong, Hyung-Sin Kim

**Published:** 2026-12-02

**Categories:** cs.CV

**Abstract:**

Evaluating sensing choices across perception tasks requires alternative captures of the same scene, aligned annotations, and acquisition-cost measurements. We present ES-Suite, a multi-task benchmark and measurement study of environment-sensor shifts. ImageNet-ES Meta aligns annotations for detection, instance segmentation, referring expression comprehension and segmentation, and captioning with controlled recaptures. Task-specific human review and annotation audits support approximately 2.2 million annotation-capture associations. Real-ES Meta adds 15,950 captures of 36 physical scenes with acquisition records. Together, they enable matched comparisons across tasks and models. Across 66 models and six tasks on ImageNet-ES Meta, we characterize sensing headroom, near-optimal settings, selection signals, and shared-camera trade-offs. Auto-exposure leaves substantial headroom, but prediction reliability need not imply capture-selection utility: under the evaluated protocols, confidence better distinguishes successful localization and grounding predictions, yet pixel entropy matches or exceeds its mean capture-selection performance. Sensing choices transfer imperfectly across models, and single-task selectors leave gaps to a ground-truth-assisted joint-task reference. Physical-scene experiments reproduce task/model-dependent preferences under the tested conditions, while live Jetson-camera measurements quantify acquisition, inference, and energy costs under bounded capture budgets.

### 论文解读
#### 摘要翻译
评估感知任务的传感器选择，需要同一场景的多种采集图像、对齐标注和采集成本。ES-Suite以ImageNet-ES Meta对齐检测、实例分割、指代表达理解与分割、图像描述标注，形成约220万条标注-图像关联；Real-ES Meta补充36个实景的15,950次采集及记录。作者在66个模型、六种任务上测量传感器收益与共享相机权衡。置信度更能区分定位预测是否成功，却不一定更会选图；像素熵的平均选图表现可与之相当或更好。设置跨模型迁移不完全，单任务选择也达不到联合参照。Jetson实测量化了时延和能耗。

#### 方法动机分析
相机必须先决定如何成像，之后多个模型才看到输入。即使权重不变，曝光、增益、光圈和光照仍会改变结果；有利于一个任务的图像可能损害另一个任务。固定图像或分类基准无法隔离这一影响。核心假设是应在匹配场景上比较设置，并共同衡量采集成本与任务质量。

#### 方法设计详解
资源由两部分组成：ImageNet-ES Meta在控制重拍数据上对齐分类、检测、实例分割、指代表达理解/分割及描述标签；Real-ES Meta对36个物理场景采集15,950张图像，记录相机设置和转场时间。掩码支持分割并导出检测框，表达链接到实例，描述经人工评分筛选；标注经过培训、复核和跨任务检查。

输入是同场景的候选图像与冻结模型M；数据模块提供对齐标签，选择模块计算分数Q并输出最高分图像，评估模块报告任务质量与采集代价，构成“输入→候选评分→选择→效用/成本”pipeline。其选择规则为 p̂ = argmax Q(x;M)。默认比较27种手动设置，AE单独测量。AStask使用任务预测分数，ASimg计算灰度直方图熵，无需目标模型推理。二者只对已采集图像排序，不预测下一组相机参数。Oracle-S按单样本真值选图，OracleMulti优化多任务效用，均为分析参照。评测报告任务指标、选择信号可靠性、预算、时延、内存和能耗。

#### 方法对比分析
相比分类或固定图像基准，ES-Suite在匹配重拍上扩展到空间与语言任务，并连接实景采集成本。它提供测量基准，而非新的相机控制器。置信度更能区分预测对错，熵则无需运行模型；可靠性不能单独代表选图效用。Oracle量化上限，但依赖真值，不可直接部署。

#### 实验分析（精简版）
66个模型的实验中，Oracle-S比非自适应基线高13.1–18.3检测AP；跨模型迁移时，定位任务最差只保留目标模型Oracle的65–72%，描述为51–57%。45种多任务负载中，单任务策略仍落后联合Oracle 1–12点。在线测试仅有五个场景：K=27时Lens相对AE使YOLO11m延迟/能耗为1.4/1.5倍，MaskDINO为7.7/10.8倍。结果受场景和采集网格限制。

#### 实用指南
作者固定公开检查点、预处理和解码设置，但数据与代码许可需核实。复现需统一候选集、任务标注和选择评分，并区分离线缓存预测与在线计时。迁移至机器人或自动驾驶，可在固定场景采集不同曝光/HDR设置并测质量和能耗；运动目标与跨帧标签需另行处理。

#### 总结
核心思想：同场景多任务联合评估

- 同场景多设置采集并对齐标注。
- 用置信度、图像熵和真值参照比较效用。
- 在设备上测任务质量、时延与能耗。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.03112v1)
- [arXiv](https://arxiv.org/abs/2612.03112v1)

---

<a id='2612.04174v1'></a>
## [Fast and Adaptive Visual Memory for Video and World Models](https://arxiv.org/abs/2612.04174v1)

**Authors:** Liyuan Zhu, Chao Liu, Julius Berner, Tao Sun, Ying Shen, Shengyu Huang, Tianye Li, Amrita Mazumdar, Rafał Karp, Enting Liu, Haithem Turki, Gordon Wetzstein, Iro Armeni, Shalini De Mello, Alex Trevithick

**Published:** 2026-12-02

**Categories:** cs.CV, cs.AI

**Abstract:**

We present CodecMem, a fast (100+ fps) and adaptive codec for long-context video and world models. We introduce the first motion-compensated tubelet codec designed for generative video models: to encode an observation, it warps its own reconstruction of the previous frame with estimated flow and stores additional multi-scale tubelets only where this warping fails. We condition video models on this codec memory, which spans the whole history, in place of dense attention over every token of every past frame. On our benchmark that jointly tests retrieval, tracking, and spatial memory with up to 60 s of context, CodecMem ranks first among 12 compressed-memory baselines with 18$\times$ fewer inference FLOPs than dense attention, surpassing it on tracking beyond the training length. It also learns the best long-context policy among world action models (WAMs) on RoboMME, enables in-context learning over multiple trials, and preserves subject consistency better than dense attention in long video generation at lower cost.

### 论文解读

#### 摘要翻译
本文提出CodecMem，一种面向长上下文视频模型和世界模型的快速自适应视觉记忆。它用光流把上一帧重建结果变换到当前窗口，只在预测失败处保存多尺度tubelet；视频模型直接读取这套跨全历史的记忆，替代对每帧全部token做密集注意力。作者在最长60秒的检索、追踪和空间记忆基准上比较12种压缩记忆方法，并进一步测试机器人世界动作模型、多轮上下文学习和长视频生成。结果显示，CodecMem以更少推理计算取得有竞争力的记忆表现，并在若干长程任务中超过密集注意力。

#### 方法动机分析
密集注意力保真，但每来一帧都会增加KV缓存和计算；固定窗口会忘掉久远内容，检索或循环状态又可能无法一次访问完整历史。视频中的大量像素可由前一时刻推测，真正需要编码的是新出现、遮挡解除或复杂运动导致预测失败的区域。作者据此假设：若用模型原生的视觉token表示这些“预测残差区域”，便能同时减少冗余、保留完整历史并让DiT直接读取。

#### 方法设计详解
输入是连续视频窗口及上一窗口的重建帧。首先估计低分辨率光流，以同一运动场扭曲参考帧，得到窗口各帧的预测。接着在32、64、128、256像素尺度的网格候选区域中，贪心选择能最大幅度降低像素误差的tubelet；各尺度共用预算，区域达到PSNR质量门限时可提前停止。选中RGB区域缩放为32×32并经冻结视频VAE编码，加入位置、尺度及相机编码；所有历史窗口的tokens构成codec memory。重建后的末帧成为下一窗口的参考。

模型的第q个生成块读取首帧sink、此前各块的codec tokens，以及最近一个完整块；旧块的KV只需计算一次。对世界动作模型，策略生成动作后将真实观测加入记忆；对视频生成模型，则对其生成视频进行编码。论文共享基准使用Wan2.1-T2V-1.3B，任务训练采用AdamW，分别训练10k至20k步；视频生成的比较模型在Wan2.1-T2V-14B上训练，4步蒸馏版本则以1.3B模型为学生。

#### 方法对比分析
传统视频编码器保存运动向量和像素残差，CodecMem保存RGB tubelet，因而预训练视频VAE可直接编码，不要求模型解码传统码流。固定窗口、关键帧或KV裁剪依据时间、相似度或重要性分配容量；CodecMem依据重建误差自适应选择，并让密集注意力覆盖稀疏化后的完整历史。与循环状态压缩相比，它不把所有历史融合成一个固定向量，保留了可寻址的局部视觉细节。代价是压缩选择本身仍依赖通用像素误差。

#### 实验分析（精简版）
在60秒长上下文基准中，CodecMem检索fg-PSNR为21.15，超训练长度杯子追踪准确率为90.8%；作为参照，密集注意力外推追踪为85.2%。参考效率设置中，它使用0.32 PFLOPs推理计算，密集注意力为5.73 PFLOPs。RoboMME平均成功率为71.3%，高于RTP的48.6%。4步视频生成模型VBench总分84.43，高于Causal Forcing的84.04，但语义分较低。局限是记忆依靠相邻窗口预测，重复视角会重复存储；选区按像素误差而非未来任务价值选择。机器人实验为模拟评测，真实机器人泛化尚未验证。

#### 实用指南
论文使用预训练VAE和光流，不需额外训练选区网络；作者提供CUDA实现并报告H100上126 fps选区速度。复现应优先核对编码窗口、光流参考重建、各尺度共用预算和每窗口质量门限，并匹配基线的token预算及推理计算口径。迁移到机器人或自动驾驶，可测试遮挡后目标记忆、重复路段和长时相机运动，并加入相机同步、动态物体与任务相关选区；这些迁移尚需实机验证。论文说明代码实现与项目介绍，但本文未据此确认完整开源训练配置。

#### 总结
核心思想：预测可知，稀疏记忆

1. 用前一重建帧和光流预测当前窗口。
2. 只把预测失败的多尺度区域编码成tubelet。
3. 让视频或机器人世界模型读取覆盖完整历史的稀疏记忆。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.04174v1)
- [arXiv](https://arxiv.org/abs/2612.04174v1)

---

<a id='2612.04362v1'></a>
## [EmbodiVerse: Benchmarking General Physical Intelligence for Open-World Embodiments](https://arxiv.org/abs/2612.04362v1)

**Authors:** Chengyang Li, Bai Xu, Chi Su, Anqi Li, Haowen Sun, Kui Wu, Li Lin, Yiming Shi, Jinshan Ren, Fengrui Tian, Chenhao Li, Maximilian Schmitz, Zhiyang Dou, Zhen Wu, Zihan Wang, Shuangyu Xie, Kaiyuan Chen, Yuxin Chen, Thomas Tian, Boris Ivanovic, Yi Ru Wang, Kolento Hou, Yuxuan Kuang, Xiangtong Yao, Yi Xie, Jiahui Lei, Wentao Zhu, Yizhou Wang, Yueqi Duan, Mingsheng Long, Mingyu Ding, Alois Knoll, Jan Peters, Danica Kragic, Aude Billard, Robert Katzschmann, Dhruv Shah, Wojciech Matusik, Marco Pavone, Abhishek Gupta, Dieter Fox, Masayoshi Tomizuka, Ken Goldberg, Jitendra Malik, Zhaoshuo Li, C. Karen Liu, Jiajun Wu, Jianfei Yang, Shuran Song, Linxi "Jim" Fan, Ming-Yu Liu, Pieter Abbeel, Jialong Wu, Fangfu Liu, Jiangran Lyu

**Published:** 2026-12-02

**Categories:** cs.RO

**Abstract:**

Existing benchmarks for physical AI remain concentrated on a narrow range of robotic platforms and activities, limiting their ability to assess unfamiliar embodiment use in unexpected conditions. We introduce EmbodiVerse, the first large-scale benchmark focused on open-world embodiments and task scenarios. It comprises 1,000 tasks spanning 143 embodiments, derived from real-world scenarios and constructed through a comprehensive real-to-sim pipeline. Beyond ideal operating conditions, EmbodiVerse incorporates disruptions encountered in practical deployment, evaluating adaptation to missing configuration information, sensor faults, and actuator faults. Extensive experiments reveal emerging embodiment awareness and online identification as frontier foundation models perform manipulation and locomotion across diverse morphologies. Yet translating this understanding into reliable, safe action remains challenging for precise contact control and continuous dynamic stabilization. By open-sourcing EmbodiVerse, we provide a shared platform for advancing physical AI in the open world.

### 论文解读

#### 摘要翻译

现有物理智能基准集中于少数机器人平台，难以评价模型能否在陌生形态与意外条件下操作机器。EmbodiVerse 收录 1,000 项任务和 143 种具身形态，任务来自现实作业并经仿真构建，还测试模型文件缺失、传感器故障和执行器异常。实验显示，前沿模型有一定形态认知和在线识别能力，但精确接触控制与动态稳定仍困难。

#### 方法动机分析

动机是把“物理智能泛化”从固定机械臂上的换物体、换指令扩展到机器形态与运行状态变化。既有评测通常预设相机、动作空间和反馈稳定，无法回答系统遇到未知关节映射、传感器偏差或执行延迟时能否诊断并调整。作者假设，统一接口、观测和成功标准并隐藏故障配置，就能比较智能体在线理解身体、使用反馈和恢复任务的能力。关键挑战是仿真能否保留决定成败的真实物理因素。

#### 方法设计详解

基准采用分层流程：先为任务确定机器、场景、物体、初态、语言目标、观测与成功条件，覆盖工程、运输、服务、农业和科学。再根据官方描述、CAD 或真实资料建模，补全关节、碰撞体、质量惯量和驱动限制，并人工检查。随后用 Newton 仿真、Isaac Sim 渲染；刚体、布料、颗粒、液体和水下效应采用不同求解器或近似。工程控制器验证任务可行性，人工审阅指令、视野和判分规则。智能体经统一接口接收视觉、关节或力觉，控制通道包括位置、速度、开关和推力，可直接控制、写代码或调用策略。评估器逐步检查结果；隐藏故障包括缺少模型、观测异常和动作受限，任务目标保持不变以测在线适应。

#### 方法对比分析

相较 RLBench、Meta-World、LIBERO 等机械臂操作套件，EmbodiVerse 将测试扩展到 143 种现实机器，控制接口也含车辆运动、工具开关和推力。相较跨形态 VLA/WAM 工作，它让智能体根据通用接口和反馈操作陌生机器，而不只比较预训练策略在支持形态间的迁移。创新在于覆盖面及故障类型；代价是场景复杂、物理逼真度和任务难度难以统一。

#### 实验分析（精简版）

十种模型在 100 项名义任务上的最高成功率为 47%；在 500 项任务上，领先模型约为 29%。12 项扰动子集上，最强模型名义成功率超过一半，但模型文件缺失和执行器故障并发时，两种领先模型均为 16.7%。智能体会试探控制映射并结合视觉、关节和力信号推断状态，却常误判空间关系、接触与动作后果，精细装配和动态平衡尤难。各子集组成不同，成功率不可直接横比。

#### 实用指南

项目页提供基准入口。复现时固定仿真器/资产版本、任务初态、扰动参数、控制周期、智能体工具和推理设置，并按任务及故障报告成功率、运行时间、调用成本和安全失败。迁移至移动机器人或自动驾驶时，可将传感器偏置、遮挡、控制延迟和动作范围缩减设为隐藏扰动；结论仍需真实日志、硬件在环或实体平台验证。

#### 总结

论文以广覆盖仿真基准检验智能体能否在陌生身体和故障下闭环完成任务。结果显示模型有在线试探和多模态推理能力，但尚未证明真实部署可靠；物理近似、推理期间暂停仿真和缺少实体实验都是限制。

核心思想：让陌生机器在故障下接受统一闭环评测

1. 用现实作业场景设计多形态任务。
2. 通过统一接口观察、试探并控制机器。
3. 隐藏故障配置，检验适应性与任务结果。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.04362v1)
- [arXiv](https://arxiv.org/abs/2612.04362v1)

---

<a id='2612.03067v1'></a>
## [Shallow Training, Deep Gains: Scaling Reward Fine-Tuning Across Depths in Looped Models](https://arxiv.org/abs/2612.03067v1)

**Authors:** Boshi Zhang, SiYuan Ma, Yudong Gao, Yutian Zhang, Fenghua Zhang, Xiaojin Huang, Runhan Huang

**Published:** 2026-12-02

**Categories:** cs.CV

**Abstract:**

Looped models scale computation by repeatedly applying shared weights across depths, but reward fine-tuning typically pays for every pass used at deployment. We investigate whether improving a deep computation requires learning from equally deep rollouts. We evaluate mainstream open-weight looped models, including Looped-DiT, Ouro, Dory, Huginn, SenseNova-Loop, and LoopVL, across image generation, language reasoning, and vision-language understanding. Under matched training-time budgets, shallow training outperforms full-depth training in almost all primary image and language comparisons and remains competitive across additional seeds and rewards. Training at shallow depths with informative reward signals can unlock improvements at greater recurrent depths through shared weights. The effective training depth depends on whether shallow outputs provide informative reward signals. At deployment, reusing the trained core across all passes outperforms every single-position substitution on both image backbones. These gains extend across deployment depths and generalize beyond the training reward. Shallow reward fine-tuning thus offers a plug-and-play approach to depth-scalable improvement, without architectural changes or additional training objectives.

### 论文解读
#### 摘要翻译
本文研究循环模型的奖励微调是否必须使用与部署相同的循环深度。作者在图像生成、语言推理和视觉语言任务上发现：在相同训练时间内，较浅的奖励 rollout 往往能胜过全深度训练，而且经训练的共享模块可在更深部署时继续复用。收益取决于浅层输出是否能提供有区分度的奖励信号，并非所有任务或骨干都同样受益。

#### 方法动机分析
循环模型通过反复调用同一权重块增加测试时计算，参数量保持不变，但若按完整深度做强化微调，每次更新都需承担全部循环成本。作者提出的核心假设是：若浅层已经能产生部分正确或可区分的结果，浅层更新就可能改进被所有深层循环共享的参数；更便宜的 rollout 还能在同一时间预算中带来更多更新。若奖励只区分极少数浅层成功样本，这个假设便不成立。

#### 方法设计详解
给定上下文 c，编码器产生 h₀，随后循环更新 hₗ=Fφ(hₗ₋₁,c)，直到深度 d，再由读出层形成完整输出。Full 在 d=D 采样和更新，Shallow 在较小 ds<D 训练；两者都在部署深度 D 测试，优化目标仍是模型样本的期望奖励，不加入跨深度损失。图像实验使用 DiffusionNFT，语言及多模态实验使用 GRPO。主要比较固定底模、提示、奖励、随机种子和训练配方，以 GPU 时间配平。图像 GenEval 配置使用 25 个去噪步、每 GPU batch 32、学习率 3×10⁻⁵；预算按 400 次单循环更新设定，双方最终都在四循环深度评估。

作者另做共享块替换实验：在部署的多个循环位置中，只将某些位置的基座块替换为微调块，其他位置仍用原块。该设计检验浅层收益是否只来自更好的第一轮状态。所有位置都复用训练块时，图像模型和 Ouro 通常优于单位置替换。作者也比较不同浅层训练深度、不同奖励、额外更新数和独立评测器，观察收益能否延伸至训练奖励之外。

#### 方法对比分析
常规全深度微调让训练计算与部署深度同步增长；本文把奖励 rollout 的采样深度与最终推理深度分开。相比减少扩散去噪步数的方法，它仍完成整套去噪流程，只降低每次网络调用中的循环次数；相比中间状态奖励或跨深度蒸馏，它不增加新的奖励位置或训练目标。创新贡献是把“训练 rollout 深度”作为可独立调节的计算预算，并以共享块替换实验验证更新能够影响后续循环。适用场景是共享参数跨循环复用、且浅层行为已能被奖励识别的模型；若正确行为要到很多循环后才出现，过浅训练可能给出无效信号。

#### 实验分析（精简版）
在 Looped-DiT B/16、训练深度 1、部署深度 4 的 GenEval 上，Shallow 得 83.6，Full 得 81.0，基座在深度 4 得 80.1；这组评测包含 553 个提示、每个提示生成四张图，GenEval 主结果在两个训练种子上均偏向浅层。语言模型套件均值也有提升，例如 Dory 为 91.7% 对 90.4%。但结论有边界：B/32 的 DPG-Bench 上 Full 高于 Shallow；SenseNova 联合图表与几何任务的平均准确率为 Full 77.9%、Shallow 76.3%。多数语言和多模态配置只有一个训练种子，置信区间反映评测项的不确定性。

#### 实用指南
论文称所用模型为公开权重模型，代码与项目页面可由论文链接进入。复现时应固定训练时间与部署深度，并同时报告固定更新数对照；记录浅层基座正确率、奖励分布和有效组内优势，避免二元奖励下几乎全错造成无学习信号。图像配置可参考 25 个去噪步、学习率 3×10⁻⁵ 和四张 A100 的设置。迁移到机器人时，应把验证器换为动作约束、轨迹质量或闭环安全指标，并单独做跨场景和仿真器验证；论文没有提供具身或实机证据。

#### 总结
核心思想：浅层有信号，深层可受益。
1. 测量各循环深度上的基础能力。
2. 在能产生有用奖励差异的浅层 rollout 上微调共享块。
3. 恢复目标部署深度，比较质量、稳健性与安全指标。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.03067v1)
- [arXiv](https://arxiv.org/abs/2612.03067v1)

---

