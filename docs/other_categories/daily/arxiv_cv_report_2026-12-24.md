time: 20261224

# Arxiv Computer Vision Papers - 2026-12-24

## Executive Summary

## 执行摘要

这批论文显示，计算机视觉与具身学习的交汇点正从“看懂图像”转向“用可操作的表征支持行动”。研究一方面把几何、触觉和物理状态纳入机器人策略，另一方面改进世界模型与生成模型，让预测更贴近控制、三维一致性或推理速度。

### 主要趋势

- **从视觉扩展到接触与物理状态。** 4DTac尝试从视觉几何恢复接触线索；Touch-AoE把手部几何、接触和触觉响应统一到手表面表示；IBR则通过行动结果更新物理信念。这些工作共同探索如何在缺少直接传感信息时，让机器人推断交互状态。
- **世界模型开始预测对行动有用的表征。** WRP联合预测语义、时空和三维几何特征及动作，减少对未来像素重建的依赖。MIRAGE和DriveReGen也把生成目标移到视觉特征或三维重建空间，以复用已有解码器并提升几何一致性。
- **评估与数据基础设施受到更多关注。** Raiden整合双臂数据采集、数字孪生评估和仿真轨迹训练；CoMeBench用技能契约和任务图追踪记忆决策、技能成败与长任务进度，帮助定位失败来源。
- **推理效率成为部署重点。** OneFlow通过跨重规划轮次复用动作块来并行化流采样；FlashRobo则压缩推理文本、训练策略专用草稿模型并融合解码计算。两者分别从动作生成流程和视觉语言模型推理服务入手降低延迟。

### 值得关注的工作

- **WRP** 展示了把异构人类视频与机器人轨迹结合起来，并直接预测多种控制相关表征的路线。其多目标组合在仿真基准上优于单一 RGB 目标，真实机器人结果也覆盖多种操作任务；不过验证范围仍主要集中在操作场景。
- **OneFlow** 针对流匹配策略的串行采样瓶颈提出无需重训的推理框架。论文报告了显著的端到端加速和若干任务表现提升，但真实验证集中于有限的单臂操作任务。
- **DriveReGen** 将驾驶场景生成放入三维重建状态空间，并联合建模场景尺度与视场角。Waymo 离线评估显示其在视频质量、布局对齐和深度误差方面优于所比较的基线；这些结果仍不等同于真实驾驶中的闭环安全验证。
- **CoMeBench** 和 **Raiden** 的价值主要在评测方法与研究基础设施：前者细分长时程和记忆相关失败，后者为真实机器人策略比较及仿真数据利用提供统一流程。

### 新兴方向

1. **以交互监督替代昂贵传感器或像素目标：** 从视觉推断接触几何，并将触觉、三维结构和动作纳入共同建模。
2. **通过预测表征连接观察与行动：** 让世界模型生成语义、时空、几何等中间状态，而不必总是重建完整画面。
3. **让仿真承担更多数据与筛选工作：** 使用数字孪生比较策略、生成示范，再以真实机器人验证迁移效果。
4. **将推理效率纳入策略设计：** 通过跨轮复用、草稿验证和解码融合，使高质量生成策略更接近实时控制。

### 建议优先阅读全文

若关注具身世界模型，可先读 **WRP**；研究机器人部署效率，可读 **OneFlow** 与 **FlashRobo**；关注三维生成与驾驶场景，可读 **DriveReGen**；研究触觉和灵巧操作，可读 **4DTac** 与 **Touch-AoE**。若重点是基准设计、数据采集和失败诊断，建议阅读 **Raiden** 与 **CoMeBench**。

---

## Table of Contents

1. [4DTac: Imagining Touch from Visual Geometry for Contact-Rich Manipulation](#2612.36281v1)
2. [Raiden: Multi-Modal Data Collection and Digital-Twin Policy Evaluation for Bimanual YAMs](#2612.36361v1)
3. [World Representation Policy: Predictive World Modeling for Scalable Robot Learning Beyond Visual Reconstruction](#2612.36783v1)
4. [Touch-AoE: Joint Tactile and Geometric Modeling of Egocentric Hand Manipulation](#2612.37032v1)
5. [Parallelizing Flows for One-Pass Action Generation](#2612.37079v1)
6. [CoMeBench: A Contract-Structured Benchmark for Memory-Dependent Humanoid Loco-Manipulation](#2612.36576v1)
7. [Physical intelligence through interaction and unified belief-grounded reasoning](#2612.37187v1)
8. [MIRAGE: Generative Modeling Beyond Pixels with Any Pretrained Vision Transformers](#2612.37440v1)
9. [DriveReGen: Generating Driving Scenes as Gaussians in Reconstruction Space](#2612.36641v1)
10. [FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning](#2612.36461v1)

---

## Papers

<a id='2612.36281v1'></a>
## [4DTac: Imagining Touch from Visual Geometry for Contact-Rich Manipulation](https://arxiv.org/abs/2612.36281v1)

**Authors:** Haoming Li, Yezhou Yang, Taha Shaheen, Xuechao Zhang, Tingyu Zhang, Heni Ben Amor, Yu Zhang, Xu Xie

**Published:** 2026-12-22

**Categories:** cs.RO, cs.CV

**Abstract:**

Tactile sensing is critical for contact-rich manipulation, yet tactile sensors remain costly, fragile, and absent from most robot datasets. We present 4DTac, which lets robot policies perceive and predict contact without tactile hardware by treating touch as 3D geometry. 4DTac introduces three components. (i) A geometry-driven procedure that synthesizes pseudo-tactile signals from object geometry and pose. (ii) A lightweight 3D-aware renderer that infers these signals from camera-derived scene geometry and robot kinematics alone, enabling sensor-free deployment. (iii) A dedicated tactile expert that integrates the rendered signals into a world action model as a 4D tactile modality, jointly predicting tactile dynamics, video, 3D pointmaps, and actions. Without a tactile sensor, adding 4DTac raises the world action model flex-$π$ on the touch-centric UniVTAC benchmark from 78.8% to 82.8%, above the sensor-reading TacDyn-WAM, and a Code-as-Policies pipeline from 64.0% to 97.4%; flex-$π$ + 4DTac reaches 98.7% and 92.3% on LIBERO and LIBERO-Plus. On real tactile data, rendered images keep the open-loop errors of the visuo-tactile policy VTAM far closer to those with its GelSight input than with no contact. Fine-tuned only in a digital twin, flex-$π$ + 4DTac raises zero-shot success over flex-$π$ on a real UR5 arm without tactile sensors from 63.3% to 73.3%.

### 论文解读

#### 摘要翻译
触觉有助于机器人完成插入、抓取等接触丰富操作，但传感器成本高、易损，也难以覆盖现有机器人数据。4DTac把触觉近似为指垫附近的三维接触几何：先由物体网格和位姿生成伪触觉，再从相机几何与机器人运动学估计触觉，最后把它作为时序模态加入世界动作模型。作者在仿真、已有真实触觉数据和无触觉传感器的UR5上测试了这一思路。

#### 方法动机分析
相机通常看不到指尖与物体交界处；而真实触觉数据依赖特定传感器的通道、布局和采样率，换硬件就难以合并。作者的核心假设是，凝胶指垫的压痕主要由物体相对指垫的形状和位姿决定，因此可以用几何提供监督，再让视觉系统在部署时恢复接触线索。这个假设降低了对触觉硬件的依赖，但接触摩擦和将要发生的滑移无法仅凭几何得到。

#### 方法设计详解
流程分为三段。第一段在仿真中把物体网格变换到每个指垫坐标系，用虚拟凝胶相机栅格化深度。由穿入量得到接触深度，再通过近似不可压缩凝胶的薄层模型计算两个剪切通道，形成每侧指垫的三通道伪触觉画布。第二段以这些特权几何画布为教师，训练1.9M参数的轻量渲染器。它接收MoGe-3从相机图像估出的点几何、点法线及有效性，并结合前向运动学得到的两指垫姿态和夹爪开合历史，输出当前画布；在线阶段不读取触觉图像。第三段把画布编码进与视频相同的潜空间，加入专门的触觉专家，与视频、点图和动作流共同注意并用流匹配训练，同时预测未来触觉与动作。触觉专家有1.03B参数，初始化自N0-TWAM；因此系统不以触觉读数作当前输入或目标，但模型初始化确实继承了触觉预训练知识。对于Code-as-Policies，作者改为从图像估计插孔偏移、孔方向等标量接触量。

#### 方法对比分析
传统视觉触觉策略依赖传感器读数，传感器仿真则绑定具体硬件模型。4DTac把监督对象改成由几何生成的通用画布，并让部署时的相机几何估计器复现它；它更接近特权信息蒸馏与世界模型扩展。相较只在策略中隐式处理接触，这种设计能显式提供接触位置和深度；其适用条件是场景几何、相机标定和夹爪运动学足够可靠。

#### 实验分析（精简版）
UniVTAC每任务评估100个种子，flex-π成功率由78.8%升至82.8%，配对检验p=0.0004；Code-as-Policies以推断出的接触量替代固定默认值后，由64.0%升至97.4%。LIBERO-Plus的10,030个扰动任务上，4DTac为92.3%，flex-π为88.6%。真实UR5在三项任务各20次试验中由63.3%升至73.3%，但合并结果44/60对38/60并不显著（p=0.33）。消融每种配置只训练一次；画布不包含摩擦与滑移，真实触觉替换实验也使用了VTAM训练集中的片段。

#### 实用指南
复现时，策略在8张H200上训练5,000步、batch size为384；渲染器训练20,000步、batch size为48。真实部署每次推理中位耗时723 ms，需MoGe-3几何、相机标定和夹爪运动学。论文列出项目页，但正文未明确说明代码或权重是否公开。迁移到其他机械臂前，应先验证几何尺度、遮挡、不同物体材质和软物体接触；迁移到自动驾驶目前只是可研究的几何接触事件表示，论文没有提供相关实验依据。

#### 总结
核心思想：从视觉几何重建触觉
1. 仿真几何生成指垫接触与剪切监督。
2. 相机点几何和夹爪运动学恢复在线画布。
3. 触觉专家把画布与视频、点图、动作联合预测。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.36281v1)
- [arXiv](https://arxiv.org/abs/2612.36281v1)

---

<a id='2612.36361v1'></a>
## [Raiden: Multi-Modal Data Collection and Digital-Twin Policy Evaluation for Bimanual YAMs](https://arxiv.org/abs/2612.36361v1)

**Authors:**  TRI Raiden Team, Anthony Liang, Isabella Huang, Shun Iwase, Muhammad Zubair Irshad, Arsh Tangri, Chen Xu, Ge Yan, Basile Van Hoorick, Swati Gupta, Haruki Nishimura, John Shepherd, Jonathan Yao, Patrick Tree Miller, Aijia Yang, Thomas Deng, Cameron Omid Smith, Derick Seale, Rodolfo Bravo, Emma Dixon, Thomas Nong, Nicolas Espinosa-Dice, Edwardo Martinez, Pavel Tokmakov, Vitor Campagnolo Guizilini, Masha Itkina, Krishna Murthy Jatavallabhula, Sergey Zakharov

**Published:** 2026-12-22

**Categories:** cs.RO, cs.CV, cs.LG

**Abstract:**

Progress in robot learning relies on collecting demonstrations and evaluating policies, and both demand substantial engineering effort before producing results. We present Raiden, an open-source toolkit for bimanual YAM arms that lowers this cost on both sides. For data collection, it handles camera calibration, multi-modal perception, and teleoperation. For evaluation, it provides policy serving, controlled initial conditions, scoring, and statistically rigorous comparisons. We also present its counterpart, Raiden-Sim, which runs the same pipeline unchanged on a digital twin of the station, so operators can collect demonstrations without robot hardware and policies can be evaluated automatically. We release the twins already tuned to their real stations, along with a benchmark of nine bimanual tasks, each with 200 teleoperated demonstrations. We evaluate two vision-language-action models (VLAs), two world-action models (WAMs), and an agentic vision-language model (VLM) system on all nine tasks, in and out of distribution, totaling 3,150 real rollouts, each repeated in simulation from the same initial condition. Without any simulation finetuning or co-training, the twins agree strongly with real evaluation, with a mean per-task Pearson r of 0.82 for in-distribution initial conditions and 0.86 out of distribution. Pooled over all tasks, the twins also rank the five policies in the same order as the real evaluation. This suggests that Raiden-Sim can identify the most promising policies before real-robot evaluation. Beyond evaluation, the twins let slow agentic systems produce training data for fast policies. Finetuning a VLA on the agent's successful rollouts in simulation raises its real-robot success rate from 13% to 30% while running 9x faster than the agent.

### 论文解读

#### 摘要翻译
机器人学习常被采集示范和评估策略的工程工作拖慢。Raiden 把双臂 YAM 的相机标定、多模态采集、遥操作、策略服务和评分放进统一工具；Raiden-Sim 用调校后的数字孪生运行相同接口。作者提供九项任务及每项 200 条示范，并发现孪生能较好复现策略间的相对表现。进一步地，仿真智能体的成功轨迹可帮助训练更快的真实机器人策略。

#### 方法动机分析
采集一条可用示范前要安装硬件、校准相机、整理数据；真实策略比较还要反复重置场景、人工评分，有限且有噪声的 rollout 也让排序不稳。常见仿真评估需要策略先在仿真训练，或为每个场景重新调模拟器。Raiden 的核心假设是：若采集和评估共用一套站点接口，并把孪生调到足以复现关键接触，那么同一策略可在共享初始状态下低成本筛选，智能体也能在仿真中并行产出训练轨迹。

#### 方法设计详解
流程从两台六自由度 YAM 臂及场景、ego、双腕相机开始。FiDex 或 ChArUco 估计相机和手眼外参；立体深度、RGB、关节状态与控制命令被同步记录并转成带逐帧位姿的策略数据。操作者可用主从臂、SpaceMouse 或 VR 示范，策略则通过同一接口闭环执行，人工接管也留下逐步标签。

数字孪生以扫描得到的站点和物体 CAD 为几何基础，叠加真实房间的 Gaussian splat 背景，并在 MuJoCo 中模拟物理。调校先回放真实命令、检查单次接触，再在开发初始条件上运行策略，针对夹爪软指、延迟、摩擦和插入间隙修正模型。评估时，真实站点与孪生从相同 ID/OOD 布局开始；人类和仿真特权状态分别填写同一阶段式评分清单，比较成功率、任务进度、Pearson 相关及错排代价。另一路径把智能体在孪生中的完整成功轨迹转成示范，加入真实数据训练快速策略，再回到实体机器人验证。

#### 方法对比分析
相较只做遥操作或只提供仿真任务的工具，Raiden 把标定、多模态数据、闭环评估和数字孪生放在同一站点抽象中，减少真实与模拟接口差异。与仅靠 RGB 的基线相比，工具还记录深度和几何标定，方便评估 3D 输入策略。它的关键贡献是可复用的工作流、九任务真实基准和成对验证协议；孪生由人工扫描与调参获得，代表仔细调校能达到的效果，不能视作自动建孪生能力。

#### 实验分析（精简版）
五种策略在九项任务、每任务每分布 35 个共享初始条件上进行真实与仿真评估。策略未用仿真数据训练时，平均逐任务 Pearson r 在 ID 为 0.82、OOD 为 0.86，汇总策略排序一致；但孪生绝对进度通常偏低，适合比较同一任务中的策略。另在 SortUtensils 的 40 个 OOD 条件上，加入智能体仿真成功轨迹后，π0.5 真实成功率从 13%（5/40）到 30%（12/40）。证据受限于手工调校、每任务单一站点，以及只在一个任务和一个学生策略上验证蒸馏。

#### 实用指南
论文称工具、仿真和数据均有公开入口。复现要准备兼容的双臂 YAM、四路相机、标定流程和任务物体资产，并为接触与摩擦逐任务调校。训练细节因基线而异；例如 π0.5 在 1,800 条任务示范上微调 10 个 epoch，推理使用 10 个流匹配步骤。迁移到其他机械臂或移动平台时，应重做外参、动力学、接触及评分验证；其他具身领域可借鉴匹配状态和模拟排序协议，但文中没有跨站点或自动驾驶验证。

#### 总结
核心思想：同接口连接采集、仿真与验证
1. 标定并同步采集多模态双臂示范。
2. 将真实站点制成孪生并逐任务调校。
3. 用匹配布局比较真实与仿真策略。
4. 将仿真成功轨迹用于训练，再上真实站点复核。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.36361v1)
- [arXiv](https://arxiv.org/abs/2612.36361v1)

---

<a id='2612.36783v1'></a>
## [World Representation Policy: Predictive World Modeling for Scalable Robot Learning Beyond Visual Reconstruction](https://arxiv.org/abs/2612.36783v1)

**Authors:** Nan Sun, Runze Suo, Yongkun Yang, Lishan Yang, Wenxuan Song, Qinlei Xie, Ryan Ruihan Gao, Yujia Zeng, Qiwei Li, Jiaxi Song, Kangchen Lv, Jun Guo, Long Qian, Wen Ye, Mengzhen Liu, Zhengshen Zhang, Xiaoshen Han, Jiahang Cao, Hengkai Tan, Qize Yu, Hang Lai, Heyun Wang, Jihong Zhu, Xuanhan Wang, Xinghang Li, Tao Kong, Jingkuan Song, David Hsu, Huaping Liu

**Published:** 2026-12-22

**Categories:** cs.RO

**Abstract:**

Scaling robot learning requires models that can extract transferable knowledge from diverse sources of interaction experience. Yet, existing predictive world models largely rely on reconstruction-oriented visual representations, potentially allocating modeling capacity to appearance details rather than dynamics relevant to control. We argue that the key to scalable robot learning lies not in reconstructing the visual future, but in learning what aspects of the future matter for action. To this end, we introduce World Representation Policy (WRP), a unified world-action model that learns future dynamics directly in semantic, spatiotemporal, and geometric representation spaces. By shifting future prediction from visual reconstruction to action-relevant representation learning, WRP enables scalable pretraining across heterogeneous interaction data. Notably, pretraining WRP exclusively on 10,000 hours of egocentric videos achieves downstream policy performance comparable to pretraining on 1,000 hours of real-world robot trajectories, while joint pretraining on both sources yields further improvements. Extensive evaluations demonstrate that WRP achieves competitive performance on LIBERO-Plus and RoboTwin 2.0, alongside superior generalization across diverse real-world manipulation tasks. The dataset, model weights, and code will be released.

### 论文解读

#### 摘要翻译
机器人学习若要扩大规模，需要从不同交互经验中提取可迁移知识。现有世界动作模型常以未来画面重建为目标，可能把容量用于与控制关系较弱的外观细节。WRP改为直接预测有助于动作的语义、时空和几何表征，并联合学习动作。作者报告，人类第一视角视频可补充昂贵的机器人轨迹，组合训练进一步提升多任务操作表现。

#### 方法动机分析
遥操作演示能提供清晰动作标签，但采集成本高；第一视角视频丰富，却带来移动视角和人体到机器人之间的形态差异。单纯重建未来图像会追逐纹理与背景，未必抓住物体关系、交互变化和空间布局。WRP的假设是：若把这些互补状态作为未来目标，模型可以学习更贴近控制的变化，并把动作生成与完整像素生成分开。

#### 方法设计详解
输入是当前图像、语言指令和机器人本体状态。模型以预训练Wan2.2-TI2V-5B为世界预测骨干，配合DiT动作专家；未来目标分成DINO语义特征、V-JEPA时空特征和三维点图，分别在各自表征空间直接预测，不另建统一可学习潜变量。当前图像仍经Video-VAE编码，作为视觉条件锚点。人类视频先用深度与相机位姿估计做几何重投影，变成固定视角观察；人手轨迹转为相对末端执行器位姿，便于和机器人数据共同训练。Mixture-of-Transformers中的注意力按层选择：前后层保持模态内信息流，中间层交换不同未来表征，动作流可读取未来状态；当前 token 不读取未来 token，视觉流也不读取动作。模型以统一flow-matching目标加权训练各表征流和动作。预训练时保留全部未来流，后训练随机丢弃部分流，让动作专家适应不同计算预算，部署时可以不生成未来表征。主配置使用约两万小时第一视角视频和两千三百小时机器人轨迹。

#### 方法对比分析
像素重建保留信息丰富，但可能学习到与动作无关的细节；单一抽象特征更省目标，却可能丢掉几何或时序线索。WRP把语义、时空和点图作为分开的预测流，通过选择性交互取互补信息，区别于先聚合到统一潜空间的路线。它适合需要从异构视频预训练、又受推理算力约束的机器人操作研究。

#### 实验分析（精简版）
在五次独立运行的目标消融中，DINO、V-JEPA和三维点图组合在RoboTwin C2C达到85.3±0.9%，在LIBERO达到95.5±0.5%；RGB单目标对应78.6±1.2%和93.1±0.7%，前者提升6.7个百分点、后者提升2.4个百分点。主模型在RoboTwin报告93.5% C2C、74.8% C2R，超过HumanWAM的92.1%和68.9%。真实机器人实验覆盖五项操作、四种分布变化，总成功率55.6%，五项中四项领先。证据显示多目标预测有效，但真实任务范围仍集中在操作。

#### 实用指南
复现需对齐深度估计、相机位姿、固定视角重投影、点图编码及相对末端轨迹；这些预处理直接影响人类视频与机器人数据是否兼容。推理实验使用RTX 5090，但论文没有给出延迟或显存结果。作者表示将发布数据、模型权重和代码，当前文本只支持“计划公开”的说法。迁移到移动机器人或自动驾驶可以探索时空与几何目标，但还需在对应传感器、闭环任务和安全条件下重新验证。

#### 总结
核心思想：预测对控制有用的未来表征
1. 编码图像、指令与本体状态。
2. 联合预测语义、时空、几何未来和动作。
3. 用流丢弃适配推理预算，只输出动作。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.36783v1)
- [arXiv](https://arxiv.org/abs/2612.36783v1)

---

<a id='2612.37032v1'></a>
## [Touch-AoE: Joint Tactile and Geometric Modeling of Egocentric Hand Manipulation](https://arxiv.org/abs/2612.37032v1)

**Authors:** Yifan Yang, Yanlin Jin, Bowen Yang, Yunliang Wang, Zishuo Li, Zhaowen Zhou, Changtao Miao, Zhao Zhang, Qun Zhang, Yingtian Xu, Bo Zhang, Zhe Li, Kai Zhu

**Published:** 2026-12-22

**Categories:** cs.RO, cs.CV

**Abstract:**

Human egocentric video captures dexterous manipulation at scale. Robots learning from it need supervision for hand-object approach, contact onset, and changes in tactile response during contact. Touch-AoE unifies this supervision using measured geometry and touch. We define the Ego Hand Interface (EHI) to represent hand pose, a surface interaction field (SIF), contact, and relative tactile response on a shared hand mesh. We introduce FeelFormer, a model that jointly predicts these fields for both hands from four consecutive RGB frames and camera intrinsics. We train it using hand poses, object motion capture, and tactile glove measurements synchronized with egocentric video. Our public evaluation spans 14 datasets. Bidirectional appearance pairing and regional contrastive learning reduce aligned joint error by 2.0 mm on real gloved video and raise response cIoU by 9.0 percentage points on edited bare-hand video. FeelFormer improves response vIoU over tactile specialists. Two high-precision systems provide geometry and touch for Touch-AoE GT. Qualitative examples on in-the-wild egocentric video show FeelFormer generalizing to novel objects in unseen scenes. We validate the transferability and scaling effects of FeelFormer Annotations for tactile forecasting on a physical dexterous hand. We publicly release FeelFormer, Touch-AoE GT, and FeelFormer Annotations.

### 论文解读

#### 摘要翻译
第一视角视频记录了大量灵巧操作，但机器人若要从中学习，需要同时知道手如何接近物体、何时接触，以及接触后触觉响应如何变化。论文提出 Touch-AoE 和 Ego Hand Interface（EHI），把手部姿态、表面交互向量、接触和相对触觉响应放在同一手网格上；FeelFormer 从连续视频联合预测这些量。作者还用跨外观配对，将裸手几何标签和戴手套触觉标签转移到另一种外观，并用大规模视频标注预训练实体灵巧手模型。

#### 方法动机分析
已有几何数据擅长描述接近与接触，却难测握持后的载荷变化；触觉手套能测响应，但会改变外观，且往往缺少精确三维标注。作者的关键假设是：把交互统一到稳定的手表面坐标后，物体表面的方向和距离、接触状态、手套测得的相对响应可以互补。若编辑保留同一动作和时间，模型就能从成对外观中学习这些共享监督。

#### 方法设计详解
每只手的 EHI 包含姿态、SIF、二值接触和相对响应。SIF 从手网格上的固定锚点指向物体最近表面，长度表示间隙，方向表示物体所在方向；响应按传感器映射到手网格，并用有效性掩码区分“测得为零”和“没有测量”。模型输入是四帧、512×288 的第一视角 RGB 与相机内参，骨干为 V-JEPA 2.1 ViT-B/16。共享时序特征进入几何解码器，预测 MANO 手姿态与 SIF；表面解码器预测接触和响应。训练在几何与触觉数据间交替更新，只对各来源实际观测的字段计算掩码损失。

为解决标签与外观绑定的问题，Hand2Glove 将裸手画面编辑成手套外观并保留几何标签；Glove2Hand 去除手套并保留原触觉测量。编辑对齐到相同帧、内参和数据划分。模型对原画面和编辑画面共同训练，再按每只手的区域与接触状态做监督对比：状态相同的特征靠近，状态不同的特征分开。增强还要求几何输出随相机变换保持一致。论文的消融模型训练 308,256 次更新，实体手迁移则统一微调 1,000 次。

#### 方法对比分析
传统几何模型主要估计手和物体之间的距离或接触，触觉专用模型则从视频推断接触和载荷；EHI 将这些信号作为同一手表面上的不同字段联合建模。相较只用原始外观训练，双向编辑扩大了几何和触觉任务能见到的手部外观；区域对比进一步利用同一动作中的接触状态。它适合用人类视频构造机器人预训练目标，但相对响应不等于经过物理标定的力。

#### 实验分析（精简版）
评估覆盖 14 个公开数据集，并另采 24 小时、645 段的独立几何与触觉数据。跨外观实验中，手套视频上的 PA-MPJPE 从朴素模型的 20.93 mm 降至编辑模型的 17.50 mm；编辑裸手视频上的区域响应 cIoU 从 16.16% 提至完整模型的 25.20%。OpenTouch 测试中响应 vIoU 为 25.89%，高于 TactoHand 的 21.70%。作者还在 SharpaDex、Xp-Teleop、MedTac 三组实体手数据上报告视频预训练降低位置误差和活跃传感器处响应误差。独立集上各姿态和几何指标并非都由完整模型领先，且几何、触觉真值来自不同交互。

#### 实用指南
论文声明公开 FeelFormer、Touch-AoE GT 和 FeelFormer Annotations。复现需保留四帧时间顺序、相机内参与标签有效性掩码，并按参与者或父录制划分，防止编辑片段跨集合泄漏。迁移到新手型时，应重新映射传感器足迹并用实体手数据微调；论文采用 1,000 次更新作统一预算。当前结果支持作为预训练监督的价值，不能据此推断所有机器人、传感器或相机条件下都可直接部署。

#### 总结
核心思想：让人类视频联合传递几何与触觉
1. 用视频和内参观察双手操作。
2. 预测姿态、间隙方向、接触与相对响应。
3. 编辑裸手和手套外观，跨视图共享标签。
4. 用大规模标注预训练，再以实体手示范微调。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.37032v1)
- [arXiv](https://arxiv.org/abs/2612.37032v1)

---

<a id='2612.37079v1'></a>
## [Parallelizing Flows for One-Pass Action Generation](https://arxiv.org/abs/2612.37079v1)

**Authors:** Kangye Ji, Yanze Zou, Hanyun Cui, Zhijian Fang, Yuzhi Huang, Jingyan Jiang, Chenglei Wu, Yuan Meng, Zhi Wang

**Published:** 2026-12-22

**Categories:** cs.RO

**Abstract:**

Flow-based robot policies generate high-quality actions, yet iterative denoising bottlenecks their closed-loop responsiveness. Existing methods accelerate generation by reducing computation, sacrificing either generality or quality. We instead scale test-time computation within a single forward pass, denoising multiple timesteps in parallel. Such parallelism, however, conflicts with the sequential nature of denoising. Our key insight is to amortize the sequential denoising process across replanning steps, enabling the parallel computation of successive action chunks within each forward pass. In this paper, we present OneFlow, a universal framework for one-pass action generation of any pretrained flow-based robot policy. Specifically, OneFlow maintains a rolling pipeline of action chunks at staggered noise levels. At each replanning step, it advances the chunks in parallel with a single forward pass, fully denoising the final chunk for execution. As execution progresses, OneFlow introduces streaming alignment to slide the chunks along the advancing action horizon and parallel reconstruction to update them with the latest observation. To further accelerate inference, we introduce a system-level execution engine optimized for our parallel denoising pipeline. Experiments on RoboTwin, SimplerEnv, and RoboMimic demonstrate that OneFlow matches or exceeds multi-step task performance with a single forward pass across flow-matching policies, vision--language--action models, and world action models. With the execution engine, OneFlow+ delivers up to 30$\times$ end-to-end action-generation speedups relative to native implementations, reducing latency to 9.77 ms for GR00T N1.7 and 16.62 ms for Fast-WAM.

### 论文解读

#### 摘要翻译
流匹配机器人策略能生成高质量动作，但逐步去噪让闭环控制变慢。OneFlow把连续去噪摊到多个重规划轮次：每轮并行更新不同噪声级的动作块，只需一次模型前向，并输出可执行的完整动作块。它兼容多种预训练 flow 策略，无需重训；配合系统执行引擎，作者在仿真和真实操作中报告了接近或超过多步基线的任务表现，以及最高约30倍的端到端生成加速。

#### 方法动机分析
传统采样的每一步都依赖上一步，减少步数会损失积分精度；蒸馏需要针对模型训练，缓存则可能积累近似误差。作者利用机器人反复观测并滚动重规划的结构，提出核心假设：相邻预测时域大量重叠，未执行动作可跨轮保存并继续去噪。这样把串行依赖从一次推理内部移到连续控制轮次之间，让单次前向仍有足够计算量。

#### 方法设计详解
每轮保留 N+1 个处于不同噪声级的完整动作块。首次重规划沿用原生采样器初始化；后续先将每块未执行的 H−E 个动作前移，再为新露出的尾部填入按原噪声尺度构造的动作，保持位置与噪声级对应。随后把 N 个候选块和最新观测一起送入预训练速度网络，批量得到各自速度与去噪终点估计。并行重建从源块开始，按时间步比例向这些终点移动；其递推可展开成固定权重的矩阵乘法，所以中间噪声级也获得本轮观测的修正。系统最终执行输出块最前 E 个动作，保留更新后的块供下一轮使用。RoboMimic 的预测块长 H=16、每轮执行 E=4；OneFlow 在初始化后每轮一次前向，具体 N 随策略设定。

#### 方法对比分析
OneFlow不减少模型计算总量，而把多个噪声时刻并成一次批量计算，并跨轮复用完整中间动作状态。它无需改变权重或训练专用策略，区别于少步求解器和蒸馏；也区别于每轮从头求解的并行采样。方案适用于动作时域重叠、策略支持 flow 速度查询且输入形状固定的闭环控制。主要贡献是将跨步复用、时域对齐、观测更新和执行优化放进同一推理框架。

#### 实验分析（精简版）
测试覆盖 RoboMimic、SimplerEnv、RoboTwin 2.0 及四种 Franka 真实操作任务。RoboTwin 上 Fast-WAM 十步 Native 平均成功率为89.4%，OneFlow在每轮一次前向下为91.0%；单步 Native 为40.8%。A100、batch size 1 的端到端测试中，Fast-WAM OneFlow+ 用时16.62 ms，Native为503.53 ms。真实冰球任务回击率从Native的6%升至66%，但验证只涉及单臂、有限任务和桌面级GPU；多个仿真结果的置信区间并非都显著优于基线。

#### 实用指南
论文首页列出项目网站，但没有明确写明代码是否开源。复现时需保留每个 checkpoint 的噪声时间约定、动作掩码和速度定义，并确保预测时域与执行时域重叠。A100延迟测量使用batch size 1，覆盖CPU观测到CPU动作的完整路径；真实机械臂采用H=16、E=1并以RTX 4090运行。迁移到移动机器人或自动驾驶，可借鉴滚动时域复用，但须重新验证安全约束、观测突变响应与车载算力；作者也将低功耗板载部署列为未解决方向。

#### 总结
核心思想：跨重规划步摊平串行去噪
1. 保存不同噪声级的动作块，并把未执行部分对齐到新时域。
2. 用最新观测并行预测速度，重建并更新中间动作块。
3. 执行块首动作，保留其余结果，在下一轮继续细化。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.37079v1)
- [arXiv](https://arxiv.org/abs/2612.37079v1)

---

<a id='2612.36576v1'></a>
## [CoMeBench: A Contract-Structured Benchmark for Memory-Dependent Humanoid Loco-Manipulation](https://arxiv.org/abs/2612.36576v1)

**Authors:** Tianjiao Liang, Yu Huang, Kexin Zhang, Chenghao Sun, Ziyang Dong, Xiaodong Zhang, Wenhao Cui, Honggang Qi, Ji Wang

**Published:** 2026-12-22

**Categories:** cs.RO

**Abstract:**

Humanoid loco-manipulation extends robotic interaction beyond fixed workspaces, enabling everyday tasks that span multiple locations and stages. A task-level success rate alone cannot distinguish a wrong choice of destination from the loss of an object on the way there. Evaluating these failures requires specifying what information a decision depends on and what physical conditions each skill must satisfy. We introduce CoMeBench, a hierarchical benchmark for humanoid loco-manipulation that incorporates explicit planning and execution semantics. We formalize primitive skills as contracts and compose them into task graphs instantiated with concrete objects and scenes. Leveraging a human-supervised teleoperation pipeline in the G1-Dex1 embodiment, CoMeBench aggregates high-quality humanoid loco-manipulation data with three-camera images, keyframes, and fine-grained annotations. It comprises 2.8k trajectories and over 40 hours of data across 20 tasks in 3 categories, involving general loco-manipulation, memory-dependent behavior, and long-horizon execution. We evaluate 13 VLA and WAM policies on the Unitree G1, with 10 trials per policy on each of the 20 tasks. Skill contracts track valid progress toward completion, while task-specific measures record the first history-dependent decision and the fraction of goals achieved on long-horizon tasks. We expect CoMeBench to serve as a structured testbed for general-purpose humanoid loco-manipulation and support analysis of memory-dependent decisions and their physical execution.

### 论文解读

#### 摘要翻译
人形机器人会跨工作区边走边操作，但总成功率无法说明它是选错目的地、途中掉物，还是漏掉后续目标。CoMeBench把技能写成可检查的执行契约，再组合成带依赖的任务图，从而同时测量历史信息决策、物理技能是否完成和长任务进度。作者用Unitree G1遥操作采集约2.8千条、超过40小时的轨迹，形成20个任务，并在实体机器人上评测13种VLA与世界动作模型。

#### 方法动机分析
作者的驱动力是失败归因含混：同样的任务失败，可能源于早先记忆错误，也可能是抓取成功后运输失败。核心假设是把“需要记住什么”落实到具体决策，把“动作做成没有”落实到技能前提、执行约束和完成条件。记忆不只指场景线索，也包括中断前哪些子目标已完成。长时程和记忆依赖因此分开定义，二者不能互相替代。

#### 方法设计详解
输入是任务目标、初始场景、技能参数和遥操作示范；输出是可实例化的任务图、细粒度轨迹标注及分层评测。每类技能写作前提A、不变约束I、完成保证G。Pick建立抓持，Move要求持续持物，Place检查目标位置；节点依赖形成有向无环图，允许满足约束的不同执行顺序，也支持条件子任务和复合技能。系统按真实执行次序检查契约，将首个违例定位到相应技能，避免把下游失败重复归因。

方法区分场景记忆与执行记忆：前者保留物体、位置和提示关联，例如线索消失后仍找对篮子；后者记录操作结果及未完成目标，例如中断后跳过已成功翻转的积木。设计者控制遮挡、提示消失和中断时点，并在首次需要历史信息的选择处评分。采集端使用G1、头部与双腕三路摄像头，名义30 Hz记录图像和机器人状态；操作者关键帧与任务图对齐后，按躯干和双手分轨标注，视觉语言模型落地物体指称，状态与技能前后条件用于校验。

#### 方法对比分析
相较只看终局成功或单独测记忆选择的评测，CoMeBench把首次记忆决策、技能契约和任务进度连起来，能区分“选对后掉物”与“方向就错”。贡献在任务结构和诊断协议，适合研究跨工作区操作、遮挡记忆和中断恢复。跨策略差异仍不能单独证明哪种记忆机制造成了提升。

#### 实验分析（精简版）
13种策略在G1上各测20个任务、每任务10次。GR00T N1.7总体任务成功率37.0%，DM0.5为36.5%；但在40次记忆任务中，两者分别完成0次和26次，说明总体近似会掩盖类别差异。GR00T的长任务多目标分数56.0%，DM0.5为16.0%。结果来自单一机器人平台，每任务试次有限，不能据此推断跨平台泛化或记忆模块的因果效果。

#### 实用指南
复现重点是按场景定义技能契约和目标图，严格记录首次历史依赖选择，并同时报告任务成功、技能成功与有效进度。论文列出G1、Dex1、SONIC v1.1和三摄像头采集设定；每策略每任务10次是其实体评测规模。文中给出项目页，并称有数字孪生场景配置与G1远程评测；PDF未明确代码、数据许可和完整获取方式。迁移到其他机器人时应重写状态谓词与可达条件。

#### 总结
核心思想：让记忆决策和技能成败可追踪
1. 将任务目标拆为带前提、约束、保证的技能。
2. 组合技能图并用历史线索或执行状态构造任务。
3. 在实体机器人上检查首次决策、技能违例和目标进度。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.36576v1)
- [arXiv](https://arxiv.org/abs/2612.36576v1)

---

<a id='2612.37187v1'></a>
## [Physical intelligence through interaction and unified belief-grounded reasoning](https://arxiv.org/abs/2612.37187v1)

**Authors:** Zhengrong Ling, Jinzhao Yang, Tsz Ki Gao, Tianci Yin, Zhenghao Huang, Jingwen Liao, Yanjing Xiao, Yifeng Tang, Hao Ren, Ruijia Zhang, Baihui You, Yajing Shen

**Published:** 2026-12-22

**Categories:** cs.RO, cs.AI

**Abstract:**

Humans can manipulate unfamiliar objects and materials despite incomplete knowledge of their physical properties. For artificial agents, achieving such flexibility remains challenging because the physics governing their behavior is often hidden, changing and different across systems. How can an agent learn enough about the physical world to act effectively beyond familiar conditions? Here we introduce a unified belief-grounded reasoning framework that uses the observed consequences of actions to refine physical beliefs and guide subsequent decisions across different physical systems. We demonstrate this capability using reconfigurable objects with more than 100 quadrillion possible loading arrangements in total, making configuration-specific training impractical. In robotic pushing, the framework achieved 97.1% success, compared with 50.0% for a separately tested geometric heuristic. When mass distribution and surface friction changed during manipulation, the robot adapted through interaction, reducing its median maximum motion-prediction error from 15.5 to 3.1 mm after load relocation while continuing towards its goal. The framework further enabled a robot to unfold a towel in just three flings by refining its physical belief, and to adapt its wiping strategy to an unfamiliar liquid, reducing the detected residue area by 99.68% after five physical passes. These findings suggest a route towards physical intelligence in which agents can act without complete knowledge of the world, continually refine their understanding through interaction, and apply that evolving knowledge across diverse physical systems through a shared reasoning mechanism.

### 论文解读
#### 摘要翻译
本文提出交互—信念—推理框架（IBR）：机器人先观察动作造成的物理结果，再修正对隐藏物理属性的判断，并据此选择下一步。作者在刚体推送、抓取、毛巾展开和液体清理中展示了这一思路。系统能应对质量分布、摩擦和材料差异；核心目标是在物理信息不完整或发生变化时仍能边做边学。

#### 方法动机分析
外观相同的物体可能因质心、惯性或摩擦不同而产生相反运动。仅凭当前图像决策的策略无法区分这些情况；先精确辨识所有参数也可能不现实。作者的假设是：不必先得到唯一正确的物理模型，只要保留与观测相容的信念，并用它评估动作，就能将交互变成后续决策所需的信息。

#### 方法设计详解
流程是“带着先验行动—比较预测与实测—更新信念—按目标选动作”。一般形式保留多种物理假设，剔除无法解释新结果的假设，再根据剩余假设预测候选动作的后果。推送任务中，系统记录物体位姿、接触点和力，重放历史输入并以稳健残差拟合有效动力学参数；视觉语言模型结合当前图像、目标和质心估计提议接触点，模型预测控制优化力序列。机器人只执行序列的第一步，再观测、更新和重规划。抓取用更新后的质心估计决定是否换抓；毛巾用材料模型匹配形变并优化下一次抖展；液体任务则依据响应分数和污渍形状切换刮除与吸收。共同的是推理闭环，而非同一物理模型。推送评估用相同的10次记录动作、5种质心初值和146个三秒预测窗口考察辨识效果。

#### 方法对比分析
固定策略依赖训练时见过的物理条件，单独做系统辨识又未必能决定如何行动。核心贡献与已有方法的区别在于，IBR把物理估计直接接入接触选择、力优化或操作切换，并允许信念随环境变化而修正。它保留各任务自己的模型和控制器，因此可迁移的是“交互—更新—决策”的组织方式，不是开箱即用的统一策略。

#### 实验分析（精简版）
实体推送中完整系统成功率为97.1%；几何启发式单独测试为50.0%。去掉信念更新、视觉语言模型接触提议或模型预测控制后，成功率分别为79.4%、90.9%和55.9%。改变载荷后，最大平面运动预测误差中位数从15.5毫米降至3.1毫米。毛巾在三次抖展达到停止阈值，液体清理五次后检测残留面积减少99.68%。这些结果支持多任务可行性，但主文未展开若干任务的样本量与完整协议，基线也并非处处匹配。

#### 实用指南
作者说明复现仓库提供实验数据、代码、配置和复现说明。复现时应先定义任务先验、可观测响应和约束，再检查信念更新是否能改善候选动作的预测与排序；推送实验还需记录位姿、接触和力。该设计可用于其他机器人操作问题。迁移到自动驾驶中的路面摩擦估计与规划属于合理设想，论文没有验证该场景。

#### 总结
核心思想：让交互修正物理信念
1. 执行动作并测量结果。
2. 用预测误差更新物理信念。
3. 根据新信念选择并执行下一动作。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.37187v1)
- [arXiv](https://arxiv.org/abs/2612.37187v1)

---

<a id='2612.37440v1'></a>
## [MIRAGE: Generative Modeling Beyond Pixels with Any Pretrained Vision Transformers](https://arxiv.org/abs/2612.37440v1)

**Authors:** Andrew Bond, Hakan Çapuk, Riad Shahbazov, Sinemis Toktas, Ilkin Umut Melanlioglu, Erkut Erdem, Aykut Erdem

**Published:** 2026-12-22

**Categories:** cs.CV, cs.AI

**Abstract:**

Many pretrained vision transformers produce representations that can be decoded into structured outputs through their task-specific heads. For example, VGGT maps a shared representation to depth maps, camera poses, and 3D point maps. We show that these representations can themselves be generated directly, turning a pretrained transformer into a generative model whose existing frozen heads decode the generated samples. We introduce MIRAGE (Multi-modal Implicit Representation Aligned GEneration), which learns a compact latent representation of pretrained ViT features using a hybrid spherical VAE, and generates these latents with a geometry-aware diffusion transformer trained using manifold rectified flow. Self-representation alignment (self-REPA) aligns intermediate diffusion features with the target ViT to improve generation quality. For long sequences, temporal compression and per-frame flow times allow the same model to generate clips in parallel or roll forward beyond its training window. We evaluate MIRAGE on four geometric encoders. Compared with diffusion directly in the features of PAGE-4D, Depth Anything V2, and DUSt3R, MIRAGE achieves depth-FVD within 1-6% of the baselines using latents that are 16-64x smaller, while sampling 2x faster with 4-13x less peak memory beyond model weights. It also achieves lower depth-gradient divergences, indicating better preservation of local geometric structure. Controlled ablations show that combining spherical directions with log-normal radii improves depth-FVD over Gaussian and direction-only latents of comparable reconstruction quality. We also demonstrate applicability to DINOv2 features decoded to RGB and to audio. MIRAGE thus turns pretrained transformers with task heads into generative models of their own task-aware representations, covering multiple output modalities without modeling each one separately.

### 论文解读
#### 摘要翻译
许多预训练视觉 Transformer 已能把内部特征解码成深度、相机或三维点等结构输出。MIRAGE 进一步直接生成这些特征，再交给原有冻结任务头解码，让一次生成同时得到模型支持的多种结果。方法先以混合球面 VAE 压缩特征，再用几何感知 DiT 学习潜变量流，并用目标编码器自身的表示做对齐。长视频则结合时间压缩和逐帧流时间滚动生成。实验覆盖几何编码器、图像及音频表示。

#### 方法动机分析
像素生成器通常需要为深度、相机和点云等输出分别设计生成路径，输出之间可能缺少共享约束。直接在预训练特征上扩散虽可利用语义信息，但 token 维度大，成本随之增加；普通欧氏噪声轨迹也未必适合具有球面结构的特征。论文的核心假设是：若能紧凑而忠实地保留任务表征，并在其内在几何上生成，就能复用冻结任务头，让多个输出来自同一份样本。

#### 方法设计详解
流程从输入帧、视频或其他模态开始。冻结编码器先将每个元素变为 token；混合 VAE 再把每个 token 分成若干“方向与半径”子潜变量。方向落在单位球面上，半径始终为正，并通过 log-radius 保留部分幅值信息。VAE 以特征重建为主，球面方向用 Power Spherical 分布，半径用 log-normal 分布；完成训练后 VAE 固定。DiT 接收潜变量噪声及条件 token，交替计算帧内空间注意力、跨帧时间注意力、条件 cross-attention 和前馈层。方向沿球面大圆插值并学习切向速度，半径在对数空间做欧氏流，采样时方向沿球面更新、半径指数还原。这样生成轨迹保持在 VAE 能解码的空间。self-REPA 把 DiT 中间特征对齐到同一个目标编码器的干净 token，直接约束模型生成它最终需要产出的表征。推理时，生成潜变量经 VAE 解码回 token，原冻结任务头输出深度、相机或点云。长序列先把连续四帧压成一个表示；8 个压缩帧对应 32 个原始帧。后续每步保留干净历史、只去噪新槽并滚动窗口，避免独立片段拼接。

#### 方法对比分析
与直接扩散原始编码器特征的 RAE 基线相比，MIRAGE 多了针对特征的混合 VAE 瓶颈，且生成结果交由原任务头解码，不另训练逆解码器。与 REPA 常用外部语义编码器做辅助对齐不同，self-REPA 的目标就是被建模的编码器。球面方向加 log-radius 同时保留方向与受控幅值；方向流遵循球面几何。多任务输出共享一次生成，适用于已有 token 编码器和兼容任务头的场景。

#### 实验分析（精简版）
在 RealCam-Vid 前 128 个测试片段、8 帧窗口上，MIRAGE 的深度 FVD 对 PAGE-4D、Depth Anything V2、DUSt3R 分别为 7.67、6.67、3.63；RAE-matched 对照为 7.47、6.28、3.58，差距约 1–6%，只有 Depth Anything V2 的差异显著。采样每段约 5.9 秒，而对照约 11.9–12.2 秒；峰值额外显存也更低。长序列滚动采样优于独立窗口，但相机条件的长滚动仍出现明显深度尺度偏差。音频 CLAP 为 0.455，低于 VAE 重建的 0.527，显示跨模态适用性仍是初步证据。

#### 实用指南
论文使用 RealCam-Vid 官方训练/测试划分，训练数据组合 RealEstate10K、DL3DV-10K、MiraData9K。DiT 的有效 batch 为 64 段，AdamW 学习率 1e-4，采样使用 50 次 Euler 步；长序列每四帧压缩为一帧。基础编码器及任务头检查点与数据集公开，项目页有生成样例；论文没有明确说明 MIRAGE 训练代码已公开。复现时需优先核对 VAE 重建上限、头部数值精度、深度尺度和滚动边界。迁移至机器人或自动驾驶可以探索联合生成几何与相机状态，但本文未验证控制收益、动态交通或闭环安全。

#### 总结
核心思想：生成表征，复用任务头
1. 编码输入并压缩任务特征。
2. 在球面方向和对数半径上学习条件流。
3. 解码生成特征；长序列用干净历史滚动扩展。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.37440v1)
- [arXiv](https://arxiv.org/abs/2612.37440v1)

---

<a id='2612.36641v1'></a>
## [DriveReGen: Generating Driving Scenes as Gaussians in Reconstruction Space](https://arxiv.org/abs/2612.36641v1)

**Authors:** Yiyuan Liang, Changxin Gao, Nong Sang, Yang Xiao, Honglin Li, Tao Chen, Zhennan Wu

**Published:** 2026-12-22

**Categories:** cs.CV

**Abstract:**

Collecting real driving data is costly. Video models offer an alternative by generating driving scenes from text and layouts, yet they control these layouts only in 2D space and cannot ensure consistent geometry across frames and views. Recent methods generate Gaussian scenes from generated videos or video latents, but the reconstructed geometry may not fully match the generated appearance. General-scene methods instead generate in feed-forward reconstruction state space to jointly model geometry and appearance. However, metric driving layouts require scene-specific scale and decoder FOVs. We introduce DriveReGen, which generates driving scenes in reconstruction space with scene-specific scale and decoder fields of view for metric layout conditioning. Our two-stage layout control first aligns content with projected HD maps and actor tracks, then uses decoded calibration to encode metric layouts as reconstruction rays and depths. To directly constrain decoded outputs, Hierarchical Decoding Supervision (HDS) backpropagates feature, geometry, and image errors through frozen decoding. Given text, calibrated cameras, and layouts, DriveReGen generates 3D Gaussians without target images or LiDAR. On Waymo, DriveReGen reduces FVD by 58.0% and improves lane F1 by 3.77 percentage points over InfiniCube. With physical-camera export, its road/actor LiDAR AbsRel is 17.0% lower than InfiniCube.

### 论文解读

#### 摘要翻译
真实驾驶数据采集昂贵，纯视频生成虽可接受文本和布局控制，却难保证多帧、多视角的三维几何一致。DriveReGen 在前馈重建状态空间中联合生成高斯场、场景尺度和解码器视场角，并用公制地图与演员轨迹控制场景。Waymo 实验显示其视频质量、道路布局对齐和 LiDAR 深度误差优于所比较的生成基线。

#### 方法动机分析
把地图和车辆轨迹投影成二维条件，只能告诉模型元素应出现在哪里，无法约束真实尺度、纵深和视角移动后的几何。先生成视频再重建 Gaussian，也会出现重建形状与视频外观不匹配。作者的核心假设是：若能同时生成重建状态及其场景专属尺度、解码器 FOV，就能把公制布局转成解码器能理解的三维线索；再直接监督解码后的几何与图像，可减少 latent 看似匹配、实际场景却失真的情况。

#### 方法设计详解
输入为文本、已标定请求相机、HD 地图和演员轨迹。首先，tokenizer 将 DGGT 的多层重建特征压缩为 scene latent，并用尺寸/深度比损失避免高斯大小脱离其深度。随后 rectified flow 在共享注意力网络中联合去噪 scene latent、天空 atlas、米制尺度和水平/垂直 FOV。布局控制分两步：先按物理相机投影地图和演员，作为二维 patch 条件；模型预测校准后，再把公制坐标转换为 decoder 射线与深度，给地图和演员适配器提供位置、尺寸线索。冻结 DGGT 解码头将生成状态还原为 Gaussian 场；HDS 沿冻结解码器和可微渲染器回传特征、几何、图像误差。长序列通过重叠窗口共享校准与天空状态。

#### 方法对比分析
视频生成后再重建的路线主要在像素域控制布局，后续三维重建可能破坏原有外观或跨视角一致性。DriveReGen 直接生成重建模型的状态，并把未知尺度和解码器 FOV 作为联合输出，让地图与轨迹以公制深度和射线进入去噪过程。HDS 进一步把损失施加到实际解码的几何和渲染结果。该设计适合需要显式三维场景和视角复用的驾驶合成；它依赖与训练域匹配的重建骨干。

#### 实验分析（精简版）
Waymo 404 个验证片段的比较中，DriveReGen 的 FVD 为 260.77，InfiniCube 为 621.18，约降低 58%；lane F1 为 12.43%，高于 OpenDWM+DGGT 的 11.08%。全片段 LiDAR 道路/演员深度评估中，Physical-K 导出的 AbsRel 为 0.0802，InfiniCube 为 0.0966。相机横移 4 米时，lane F1 为 7.31%，InfiniCube 为 2.67%。这些结果来自离线 Waymo 基准；部分深度一致性指标使用冻结单目模型的伪深度，不能等同实车安全验证。

#### 实用指南
推理需要文本、相机标定、地图和演员轨迹，不需要目标图像或 LiDAR；训练校准仍使用 Waymo 图像及 LiDAR 深度。论文报告每个阶段训练 100,000 次迭代，使用 32 张 A800、全局 batch 64；图像尺寸 350×518，生成采样 50 步。换到新数据集时，应先验证重建骨干和相机坐标，再补齐天气、视角等目标域覆盖。论文列出项目页，但没有明确说明代码与权重是否公开。

#### 总结
核心思想：在重建空间生成可标定驾驶场
1. 压缩 DGGT 状态，联合预测场景、天空与尺度/FOV。
2. 先对齐二维投影，再用公制射线和深度控制三维布局。
3. 通过冻结解码器监督几何和渲染，输出可换视角 Gaussian 场。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.36641v1)
- [arXiv](https://arxiv.org/abs/2612.36641v1)

---

<a id='2612.36461v1'></a>
## [FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning](https://arxiv.org/abs/2612.36461v1)

**Authors:** Xiyuan Yang, Lingjie Chen, Pinxin Liu, Shentao Yang, Tianxin Wei, Chenyue Li, Xuying Ning, Yuejia Li, Jing Lyu, Jianshu Zhang, Bingxuan Li, Rui Pan, Hanghang Tong, Jingrui He, Zhenyu Liao

**Published:** 2026-12-22

**Categories:** cs.RO, cs.AI, cs.LG

**Abstract:**

Open vision-language models (VLMs) show strong performance and generalization as robot policies on embodied benchmarks such as LIBERO, LIBERO-Pro, RoboDojo, and RoboLab-120. However, they often think too much: more than 3,200 reasoning tokens per decision on average, which leads to over 4 s of latency per action even when served on a GB300. In this report, we present FlashRobo, a general framework that lets an open VLM policy reason and act in near real time. FlashRobo has three components: a post-training recipe for efficient reasoning, a recipe for training a dedicated draft model for multi-token prediction, and a decode megakernel extended to two GPUs. Post-training cuts the generated tokens per episode to 0.66x those of the base policy while raising the success rate by 4.4 points, both on average over four benchmarks and two budgets, the draft model raises the acceptance length from 3.2 to 4.06, and the megakernel runs a decoding step in 4.6 ms against 8.2 ms for SGLang. Together, they bring the thinking time per LIBERO decision from 18.2 s to 1.3 s: the VLM policy runs at about 1 Hz, and half of its decisions on LIBERO take under 0.75 s with full chains of thought. We release the whole pipeline, so that it can be applied to any open VLM.

### 论文解读

#### 摘要翻译
开放式视觉语言模型能把图像、机械臂状态和文字推理直接转成动作，但每次决策常生成数千推理 token，等待时间难以满足快速操作。FlashRobo组合三项技术：用成功门控奖励缩短推理、用策略自身轨迹训练多 token 草稿模型、把解码步骤融合并扩展到双 GPU。作者报告在仿真基准上减少生成量、提高接受长度并降低单步开销，使 LIBERO 决策思考时间从 18.2 秒降至约 1.3 秒。

#### 方法动机分析
VLM 原生策略保留通用模型的任务与机械臂迁移能力，却要在每个动作前写很长的思维链。成功奖励只区分成功和失败，不会鼓励较短的成功轨迹；通用文本 drafter 与空间推理、JSON 动作的输出分布不匹配；通用推理服务还把短 kernel 的启动和同步开销叠加起来。论文的核心假设是：只在已有较高成功率的场景压缩思考，可以少牺牲可靠性；其余延迟可分别靠策略匹配的 drafter 和融合 kernel 降低。

#### 方法设计详解
输入是摄像头画面和机械臂状态，VLM 输出推理文本及一个末端位姿、夹爪命令的 JSON；执行后，新观察追加到上下文。优化目标可写成思考时间约等于生成 token 数乘以单步时延，再除以每步接受 token 数。第一步，按场景采样多条 rollout，失败为零分，成功轨迹以该组最短成功轨迹为参照，越长扣分；当成功比例不超过一半时关闭长度惩罚，成功稳定后逐渐开启。每个额外决策还收取固定 token 成本，避免拆分推理。第二步，五层 DFlash2 草稿模型读取目标 VLM 隐状态并预测一段 token，目标模型并行验证；拒绝采样保持输出分布不变。草稿模型先学基础策略的机器人轨迹，再少量适配后训练策略。第三步，把目标模型层、采样与草稿模型放进持久 megakernel，并将计算分片到两张 GPU；NVFP4 权重减少权重开销，BF16 KV cache 保存上下文。训练使用 GRPO 和 LoRA rank 64，后训练 76 步，学习率 2×10⁻⁵，在 8 张 H100 上约 28 小时。服务端测量使用两张 B300、单请求解码。

#### 方法对比分析
与只优化提示或只用成功奖励的做法相比，长度奖励通过场景成功率门控，避免稀有成功被压缩。与通用 drafter 相比，策略 rollout 让草稿分布贴近空间推理和动作格式；它不改变目标模型输出分布。与常规多 kernel 服务相比，持久 kernel 主要去除启动、同步开销。三项分别作用于 token 数、接受长度和单步时延，因而可组合；它们是面向 VLM 原生策略的训练与推理优化，仍未证明能替代专用动作模型。

#### 实验分析（精简版）
作者在 LIBERO、RoboDojo、LIBERO-Pro 和 RoboLab-120 四个仿真基准评估。128k episode 预算下，LIBERO 成功率为 74.3%，高于 PEAR-27B 的 71.6%，每 episode token 从 38.5k 降到 22.2k；但 RoboDojo 成功率略低，为 69.5% 对 71.3%。LIBERO-Pro 上 FlashRobo 为 63.6%，高于已发表 π0.5 的 53.3%。LIBERO 解码步为 4.6 ms，对比同权重与 drafter 的 SGLang 8.2 ms。所有实验均为仿真；训练任务上仍低于 π0.5 的 96.9%，RoboLab 的成功率区间也较宽。整体趋势支持加速有效，但不同基准和预算下并非处处占优。

#### 实用指南
代码、后训练流程、推理实现和三个 checkpoint 随论文发布。复现时需注意后训练数据来自部分 LIBERO 与 RoboDojo 场景，服务比较限定在单请求和 2×B300；量化权重为 NVFP4，KV cache 为 BF16。多 GPU megakernel 依赖特定硬件通信与模型结构，迁移到其他 VLM 需要重新训练 drafter、校准量化并测量长上下文时延。真实机器人部署、较小模型和四 GPU 版本尚未验证。

#### 总结
核心思想：用更短推理换取更快动作
1. 成功稳定时奖励更短的策略 rollout。
2. 用策略轨迹训练草稿模型，批量提议并验证 token。
3. 融合双 GPU 解码步骤，缩短每次决策等待。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.36461v1)
- [arXiv](https://arxiv.org/abs/2612.36461v1)

---

