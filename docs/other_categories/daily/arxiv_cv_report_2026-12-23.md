time: 20261223

# Arxiv Computer Vision Papers - 2026-12-23

## Executive Summary

## 计算机视觉与具身智能论文执行摘要（2026-12-23）

这批论文的共同关注点，是让视觉模型更好地理解场景结构、物体交互和动作后果，并把这种理解用于机器人操作、导航或视频生成。具身方向占主导：研究者正把物理仿真、视频生成模型、多模态表示和强化学习结合起来，减少真实机器人试错，或提升策略在新视角、新物体和新任务中的表现。

### 主要进展

- **从图像表征走向显式世界状态。** PLATO 将多视角信息压缩为包含三维结构、语义和交互信息的离散状态；KRUG 从视频生成器蒸馏几何、语义与运动知识；WorldFlow 则先在表示空间生成时空状态，再渲染成视频。这些工作都在探索如何分离场景结构与像素外观，让模型更直接地处理“场景是什么、会如何变化”。

- **让模型通过闭环反馈学习行动。** PRIME 允许机器人策略编写并执行程序、读取 RGB-D 反馈，再通过稀疏成功信号学习操作。ConfluxNav 分别训练导航专家，再让学生在自身访问的状态上在线向专家蒸馏。两者分别展示了可编程控制和多专家整合的路线。

- **用仿真和生成模型降低实机试错成本。** CoSiT 由物理引擎模拟交互，再用视频扩散模型生成逼真观测；SSB-WM 从第三人称视频提取阶段变化，为机器人预测视觉子目标。这类方法把仿真、视觉预测或阶段级世界模型当作策略训练与迁移的中间环节。

- **评估开始拆解“视觉是否真的有用”。** “When Does Looking Help?” 为视觉策略配对训练盲策略，并逐回合统计视觉带来的损失与恢复。结果提醒研究者：扰动下的成功率不一定说明策略有效利用了图像；任务本身可能允许策略依赖任务身份和本体状态完成动作。

- **视觉骨干和机器人状态估计也在推进。** ViF 研究输入相关的全局频域卷积；SmartPNT-WLR 则将轮腿运动学、轮速与受载信息加入激光视觉惯性里程计，处理接触变化和惯性传感器饱和。

### 值得关注的论文

**PRIME** 的方法和实机结果尤其突出：它把多轮编程、按需感知和强化学习结合，在四个未见操作基准上超过基础模型，并在 xArm7 的 25 次配对试验中成功 23 次。实机样本仍有限，但这项工作清楚展示了“模型写代码处理传感器，再从执行反馈中学习”的操作范式。

**PLATO** 和 **KRUG** 代表两种重要的世界知识利用方式：PLATO 将几何、语义与动力学统一进紧凑状态，KRUG 则把视频生成器隐含的多模态知识蒸馏到 RGB 策略。它们都报告了真实机器人收益，适合关注视觉表征如何转化为动作能力的读者深入阅读。

**CoSiT** 针对实机试错昂贵这一实际瓶颈，将物理交互与逼真观测生成组合起来；不过实机每项任务每种条件只部署一次，结果更适合作为可行性证据。**“When Does Looking Help?”** 则对研究评测方式有直接价值：盲基线能揭示视觉策略究竟带来了恢复，还是造成额外失败。

### 新兴方向

1. **把世界模型从像素预测推进到可供动作使用的结构化状态。** 几何、语义、光流和物体交互正成为统一或可蒸馏的监督目标。
2. **让模型在自身访问到的状态上学习。** 在线强化学习、专家蒸馏和可执行程序反馈，正在补足静态示范对闭环行动的限制。
3. **将物理正确性与视觉逼真度分工处理。** CoSiT 展示了物理引擎负责交互、生成模型负责呈现的组合方式；WorldFlow 则把状态生成与视频渲染分成两阶段。
4. **改进迁移评估和具身状态估计。** 配对盲基线、真实机器人试验，以及对轮腿接触和传感器失效的显式建模，都在推动评估从单一成功率走向更细的能力诊断。

### 建议优先阅读全文

- **机器人控制与强化学习：** PRIME、ConfluxNav。
- **世界表征与视觉知识迁移：** PLATO、KRUG。
- **仿真到实机与视频世界模型：** CoSiT、SSB-WM。
- **评测设计：** “When Does Looking Help?”。
- **关注传统视觉架构或移动机器人定位：** ViF、SmartPNT-WLR。

阅读这些结果时，可重点查看实机试验规模、任务覆盖和迁移条件：若干工作报告了显著改进，但真实运行次数有限，或尚未验证到其他机器人平台与任务。

---

## Table of Contents

1. [Scaling Robotic Problem Solving Agents through RL in Programmable Physical Worlds](#2612.33800v1)
2. [CoSiT: Construct, Simulate, and Transfer for Real-to-Sim-to-Real Robot Manipulation](#2612.34071v1)
3. [Distilling World Understanding from Video Generators for Robot Control](#2612.34092v1)
4. [PLATO: A Unified World-State Representation for VLA Perception and Prediction](#2612.34276v1)
5. [When Does Looking Help? Measuring Visuomotor Policies Against a Blind Floor](#2612.34519v1)
6. [ConfluxNav: Unifying RL Specialists via On-Policy Distillation for Generalist Embodied Navigation](#2612.34907v1)
7. [SmartPNT-WLR: A Diverse-Scenario Multisensor Dataset for Wheel-Legged Robots and a Robust LIVO Framework Incorporating Leg-Kinematic and Wheel-Speed Constraints](#2612.33859v1)
8. [Third-Person Imitation without Paired Data via Grounded Subtasks and a Stage-Level World Model](#2612.34746v1)
9. [Vision Fluxer with Dynamic Global Receptive Field](#2612.35230v1)
10. [States Before Pixels: Large-scale Text-to-Video Generation in Representation Space](#2612.35523v1)

---

## Papers

<a id='2612.33800v1'></a>
## [Scaling Robotic Problem Solving Agents through RL in Programmable Physical Worlds](https://arxiv.org/abs/2612.33800v1)

**Authors:** Xiaowen Qiu, Qinhong Zhou, Diyi Hu, Keyue Jiang, Zeyuan Yang, Yuncong Yang, Jiaben Chen, Hongxin Zhang, Chunru Lin, Aneesh Sathe, Yian Wang, Sunli Chen, David Held, Jiajun Wu, Thomas L. Griffiths, Yejin Choi, Wojciech Matusik, Joshua B. Tenenbaum, Hanqing Zeng, Chuang Gan

**Published:** 2026-12-21

**Categories:** cs.RO, cs.AI

**Abstract:**

In the digital world, general-purpose coding agents devise, execute, and refine their own solutions over multiple turns. To bring that same flexibility to robot control, we introduce PRIME, a framework for multi-turn reinforcement learning (RL) in programmable physical worlds where both tasks and actions are programs. At each turn, the agent writes and executes Python to decide what to measure from raw RGB-D observations, how to compute a trajectory, and when to act. A separate coding agent builds 512 procedural environments that generate task instances and verify success, scaling the range of training objectives without prescribing solutions. Using only binary success rewards in simulation, we train an open-weight 27B vision-language model without demonstrations, supervised fine-tuning, or external learned perception models. With the same prompt and Python interface, PRIME achieves 1.8-5.6x the base model's zero-shot success rate across four held-out manipulation benchmarks (reaching 56.5% on LIBERO and 46.4% on RoboLab-120). Scaling from 32 to 512 training environments at a fixed number of RL updates raises success by 25.8 percentage points on LIBERO and doubles it on RoboCasa. Compared with the base model, PRIME completes LIBERO tasks in fewer turns on average, yet is more likely to check the scene before retrying a failed grasp. Across 25 matched trials spanning five tasks on a real xArm7, PRIME achieves 92% success, compared with 28% for the base model. Project page: https://umass-embodied-agi.github.io/PRIME/

### 论文解读

#### 摘要翻译
PRIME把多轮编程智能体的工作方式带入机器人控制：模型每轮编写并执行Python，决定从RGB-D观测中测量什么、如何计算轨迹以及何时行动。研究者用程序生成512种仿真任务，并仅以成功或失败训练27B视觉语言模型；模型无需示范或监督微调。在四个未见操作基准上，成功率达到基础模型的1.8至5.6倍；在真实xArm7的25次配对试验中，成功23次，基础模型成功7次。

#### 方法动机分析
机器人调用返回成功，不代表物体真的抓住或任务完成；失败还可能改变场景，使旧测量失效。固定动作输出也限制了模型选择观测、计算和检查时机。作者的核心假设是：通用模型已有编程与数值计算能力，只要允许它直接处理传感器数据、执行代码并读取反馈，稀疏任务奖励就能教会它把这些能力落实为可行操作。程序化任务提供多种目标与场景，避免训练只围绕少数固定布局。

#### 方法设计详解
输入是任务描述、机器人状态和多相机图像；模型在持久Python会话中调用机器人API读取RGB-D、点云、显示图像、移动机械臂或控制夹爪。输出程序可只测量和计算，也可连续执行多步轨迹。程序结果、错误与新图像会进入下一轮，模型可以复用变量、改写代码或重新观察。接口不内置学习式感知、抓取或技能模型，空间计算由模型生成的代码完成。

训练环境由程序定义任务、随机生成场景并检查仿真状态是否满足成功条件。编码智能体编写环境，人工检查指令与成功条件，并用脚本验证环境；脚本解法不提供给策略。重置时会改变物体、机器人、房间、相机姿态、标定和深度噪声。Qwen3.8-27B通过纯强化学习训练：同一实例采样8条轨迹，只用二元成功奖励；全成或全败的组不提供学习信号，丢弃后持续采样，直至每次更新得到32个混合结果组，即256条轨迹。每条轨迹的组相对优势作用于其全部生成token。训练100步，AdamW学习率为1e-6，使用4台节点、每台8张H100。

#### 方法对比分析
相较每轮预测一个末端位姿，PRIME每轮写程序，并能在多轮间保留状态、按需感知和计算；这让基础模型在训练前就更容易获得成功。与依赖外部感知工具的代码策略不同，训练接口让模型从原始RGB-D自行写感知代码。与只靠固定少数任务训练相比，512个可生成多样实例的环境扩展了目标覆盖。贡献是把可编程动作、多轮反馈和程序化任务结合起来；证据集中在机器人操作，不能直接推出对其他机器人任务都有效。

#### 实验分析（精简版）
在四个未参与训练的基准上，基础模型到PRIME的成功率分别为：LIBERO 19.0%到56.5%，RoboLab-120 25.8%到46.4%，RoboDojo 2.1%到11.7%，RoboCasa 10.4%到33.3%；两者使用相同提示和接口。固定更新数时，训练环境从32增至512，LIBERO从30.7%升至56.5%，RoboCasa从16.7%升至33.3%。真实xArm7上，五项任务各做五次配对试验，PRIME为23/25，基础模型为7/25。实机样本规模有限，且更复杂任务需要详细指令；这组结果支持特定平台与任务的迁移，尚不能证明广泛部署能力。

#### 实用指南
复现需对齐持久会话、工具接口、任务成功判定和环境随机化；训练设置包括每组8次尝试、每步32个混合组、100次更新与1e-6学习率，计算资源为32张H100。基础模型为开放权重；论文列出项目主页，但仅凭论文无法确认训练代码、环境和完整资产是否均已公开。迁移到其他操作平台时，需要重新校验相机标定、运动安全约束与任务成功条件。作者测试了未训练过的感知、抓取和避障工具，结果有所提升；把此能力迁移到其他工具仍需实测。

#### 总结
核心思想：让机器人用代码从反馈中学习
1. 观察任务与场景，编写测量和规划代码。
2. 在多样仿真任务中执行，用成功结果更新模型。
3. 读取新观测并修订程序，再测试未见基准与真实机械臂。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.33800v1)
- [arXiv](https://arxiv.org/abs/2612.33800v1)

---

<a id='2612.34071v1'></a>
## [CoSiT: Construct, Simulate, and Transfer for Real-to-Sim-to-Real Robot Manipulation](https://arxiv.org/abs/2612.34071v1)

**Authors:** Yongwei Chen, Zexin He, Zhi Hou, Xingang Pan

**Published:** 2026-12-21

**Categories:** cs.RO, cs.CV

**Abstract:**

Real-world trial and error is costly, limiting opportunities for robots to acquire experience. We present CoSiT, a real-to-sim-to-real framework in which an agent policy evolves through varied simulated trials and uses the resulting trial record to act on the real robot. At the core of CoSiT is a simulation system that combines physical fidelity with photorealistic rendering. A vision-language agent writes code to construct a 3D scene from a visual observation of the real world. A physics engine simulates robot-object interactions, which we render as physical proxy videos using simplified geometry and materials. To make these proxy videos photorealistic, we curate 3,944 paired real and simulated episodes to train and evaluate an autoregressive video diffusion renderer. On the test set of 191 episodes, CoSiT outperforms all four baselines on all six metrics for autoregressive rollouts. In our ablation, including robot-object interactions in the physical proxy improves video prediction fidelity, reducing LPIPS by 10.4% relative to a proxy that shows only robot motion. To test whether experience gained in CoSiT improves real-robot execution, we deploy the same fixed policy on four tasks with and without its simulation trial record. Using the record reduced the total number of action segments by 62.0% and total active execution time by 39.7%.

### 论文解读

#### 摘要翻译
真实机器人试错昂贵，限制了策略积累经验的机会。CoSiT提出“真实场景到仿真再回真实机器人”的流程：视觉语言模型从现场图像构造三维场景，物理引擎模拟机器人与物体交互，视频扩散模型把简化模拟画面转成逼真多视角观测。策略在多种模拟尝试中记录有效动作、失败和恢复方式，随后把记录带到真实机器人执行。作者在配对视频、代理表示消融和四项实机任务上评估，报告了视频预测与执行效率的改善。

#### 方法动机分析
现有视频世界模型画面逼真，却可能让物体穿插、变形或错误响应接触；纯物理仿真能计算接触，但画面与实机差异会削弱视觉策略迁移。CoSiT的核心假设是把两类职责拆开：物理引擎负责动作导致的运动和接触，视频模型负责把这些结果呈现成策略熟悉的真实观测。若模拟记录能忠实保留动作成败，固定策略就能在实机试错前筛选路线、学习恢复办法。

#### 方法设计详解
输入是现场图像或短视频、任务指令、机器人描述与相机标定；输出是经模拟探索形成的上下文记录，以及在实机上逐段生成的动作。首先，视觉语言模型编写场景构造代码，组合简化物体几何与机器人模型；有真实动作录像时，还可回放并调整物体初始位姿、摩擦、质量或刚度。其次，物理引擎按策略动作生成包含机器人和物体响应的三视角代理视频。视频扩散模型把代理视频编码为条件，与带噪目标潜变量拼接后去噪，联合生成两个外部视角和一个腕部视角。放大两倍编码的首帧作为固定外观锚点；多级记忆保留最近1帧、此前2帧和更早16帧，压缩历史又维持时间连续性。策略在变换初态的模拟试验中不断把动作及结果写入记录，实机阶段结合实时观测和该记录继续决策。渲染器按33帧窗口生成；训练使用AdamW、有效batch size 128、峰值学习率2×10⁻⁵。

#### 方法对比分析
与只凭动作条件生成未来画面的视频模型相比，CoSiT把物体交互显式放进物理代理；与直接使用物理仿真画面相比，它增加真实感渲染，让视觉策略获得更接近现场的反馈。关键设计不是让视频模型替代物理引擎，而是让渲染器学习呈现引擎已算出的接触结果。代理消融也显示，完整呈现物体运动优于仅呈现机器人轨迹。该思路适合接触丰富、失败尝试成本高且能构造可靠场景模型的操作任务。

#### 实验分析（精简版）
视频评估按场景划分训练与测试，在191个留出episode上比较四种基线。自回归预测中，CoSiT的PSNR为20.49 dB，GigaWorld为18.46 dB；Trajectory Accuracy为54.99，优于最强基线Cosmos的40.80。四项真实机器人任务中，模拟试错记录使动作段总数减少62.0%、主动执行时间减少39.7%，对照为同一策略不带记录。每项任务每种条件仅部署一次；真实经验条件仍更省动作和时间，因此结果支持效率改善，但不能证明不同运行或平台上的稳定泛化。

#### 实用指南
论文给出项目主页，但没有明确交代完整代码、权重和环境配置的发布情况。复现需准备同步的外部与腕部相机数据、机器人模型及标定，构建和筛查配对模拟录像，并训练视频扩散渲染器。DROID数据按场景组留出测试；作者的训练设定为有效batch size 128、峰值学习率2×10⁻⁵，推理按33帧窗口自回归生成。迁移时应先检查接触结果和生成画面是否一致，再评估真实试错成本及多次运行稳定性。

#### 总结
核心思想：物理探索配合逼真反馈
1. 从现场观测构造可交互场景。
2. 在仿真中试动作，用代理渲染反馈并记录成败。
3. 把试错记录交给原策略，在实机观测下继续执行。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.34071v1)
- [arXiv](https://arxiv.org/abs/2612.34071v1)

---

<a id='2612.34092v1'></a>
## [Distilling World Understanding from Video Generators for Robot Control](https://arxiv.org/abs/2612.34092v1)

**Authors:** Zhijing Cheng, Xuancheng Zhang, Jizhe Wang, Qianying Tang, Xuetao Liu, Yu Liu, Xun Yang

**Published:** 2026-12-21

**Categories:** cs.CV

**Abstract:**

Video generation models have shown promising results in robot control through future scene generation supported by their implicit understanding of the physical world. However, generating realistic textures does not guarantee an accurate representation of physical properties such as depth and motion, which are important for robot control. To leverage Knowledge for Robot control from the implicit Understanding in video Generators, we propose KRUG, a two-stage framework based on generation as understanding. To activate this implicit world understanding, we apply multimodal instruction tuning to a pretrained video generator using a small amount of multimodal data, yielding a single World Understanding Expert that generates depth, surface normals, segmentation masks, or optical flow conditioned on modality-specific instructions. The challenge is to transfer this understanding to a student policy that uses RGB as its only visual input. We introduce World-to-Action Distillation (W2AD), which uses the expert as a frozen teacher and aligns features retrieved from the teacher and student using the same action queries to guide action prediction. For model training, we construct a multimodal embodied AI dataset by annotating RGB videos from nine sources, with 600,000 training clips and over 1,200 hours counted across available modalities. KRUG achieves strong performance on RoboTwin 2.0 and advances the state of the art on DexJoCo with an average success rate of 60.4%.

### 论文解读

#### 摘要翻译
视频生成模型能借助对未来场景的建模辅助机器人控制，但画面逼真不等于深度、运动等物理属性准确。KRUG 分两阶段利用生成模型中的隐式世界知识：先用少量多模态数据指令微调预训练视频生成器，使单个模型按指令预测深度、表面法线、分割或光流；再通过世界到动作蒸馏，把这些知识传给只看 RGB 的学生策略。数据来自九个来源，共约六十万片段、跨模态一千二百余小时；KRUG 在 DexJoCo 报告 60.4% 平均成功率。

#### 方法动机分析
机器人操作既要理解指令，也要判断场景几何和物体运动。VLA 能迁移语义知识，但通常需要大量机器人动作配对数据；世界动作模型预测未来 RGB，可提供时间监督，却可能把像素真实感当成重点，未明确表达深度、边界和流动。作者的驱动力是把视频生成器已有但未显式表达的世界知识变成可监督信号。核心假设是：几何、物体类别和运动信息可以由同一生成器表达，而且动作查询能挑出与当前任务相关的部分，再教给 RGB 策略。

#### 方法设计详解
输入是多视角 RGB、机器人状态和语言指令，输出为一段动作。第一阶段以 Wan2.2-TI2V-5B 为骨干，把 RGB、深度、法线、语义分割和光流都可逆地编码成三通道 RGB 风格视频。共享视频模型读取当前 RGB 与指令，另用独立模态嵌入指定预测目标，在加噪未来 latent 上训练 flow matching；视频 VAE 和 T5 编码器冻结。数据总量约六十万片段、跨模态一千二百小时，第一阶段实际使用约六百小时。

第二阶段采用 Mixture-of-Transformers，把未来 RGB 生成专家和动作专家通过联合注意力连接。先冻结多模态教师并训练动作专家，让动作查询在五种模态上学会关注有用位置。随后教师预测辅助模态，RGB 学生处理配对 RGB；两侧共享当前观察、指令、时间步和噪声。相同动作查询分别读取教师与学生特征，教师读出停止梯度，再对 L2 归一化表示施加平方差蒸馏损失。训练联合动作损失、RGB 视频损失和加权蒸馏损失；推理时仅保留 RGB 学生与动作专家。报告的骨干规模为 5B；训练使用 120 张 H200，Stage 1 和动作专家学习率为 5×10⁻⁵，RGB 学生为 1×10⁻⁵。

#### 方法对比分析
与主要生成未来 RGB 的世界动作模型相比，KRUG 显式预测几何、语义和光流；与直接扩展多路教师或模态专用生成器相比，它用一个共享视频专家表达多种模态。W2AD 的重点也不同于对全部中间特征做无差别对齐：动作专家的查询先学“看哪里”，再用同一查询对齐教师和 RGB 学生表示，学习“取什么”。因此方法适合训练阶段可获得辅助标注、部署阶段希望维持 RGB 接口的操作策略；收益是否能迁移到其它机器人或任务仍需验证。

#### 实验分析（精简版）
RoboTwin 2.0 平均成功率在 Clean/Random 设置分别为 92.76%/91.82%；Random 高于 LingBot-VA 的 91.50%，Clean 略低于其 92.90%。DexJoCo rand-obj 多任务平均为 60.4%，高于 DECO 的 56.4%。真实机器人五项任务、每项十次试验的平均成功率为 76%，对照 VPP 为 46%，π0.5 为 42%。边界是物理测试集中于五项预选任务；单项世界理解并非全面领先，例如专用模型在表面法线误差及对齐深度上更好，DexJoCo 分割 mIoU 也略高于 KRUG。

#### 实用指南
论文列出项目页和代码仓库。复现需要整理多来源操作视频并生成深度、法线、分割和光流标注；Stage 1 约用六百小时数据，模型训练报告使用 120 张 H200，显存与算力门槛较高。真实机器人后训练可只用 RGB、状态、指令与动作，不依赖实时辅助模态。迁移到自动驾驶时，可尝试以深度、光流和分割作为教师目标，将查询选择的知识蒸馏到 RGB 驾驶策略；这是待验证的迁移推断，论文未报告驾驶实验。

#### 总结
核心思想：用动作查询蒸馏世界知识
1. 将多模态视频目标编码为统一表示。
2. 指令微调视频生成器，预测几何、语义与运动。
3. 用动作查询对齐教师与 RGB 学生，并输出动作。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.34092v1)
- [arXiv](https://arxiv.org/abs/2612.34092v1)

---

<a id='2612.34276v1'></a>
## [PLATO: A Unified World-State Representation for VLA Perception and Prediction](https://arxiv.org/abs/2612.34276v1)

**Authors:** Yuyin Yang, Zherui Qiu, Junhao Cai, Ran Yu, Yihong Wu, Can Zhao, Yulong Zhang, Duo Han, Tong Wang, Qingwen Luo, Ruyi Gan, Hao Wang

**Published:** 2026-12-21

**Categories:** cs.RO

**Abstract:**

As in Plato's allegory of the cave, vision-language-action (VLA) models learn from 2D visual projections, while the underlying physical world state remains implicit. We introduce PLATO (Physical Language for Action through Tokenized Observations), a unified world-state representation for VLA perception and prediction. Learned from multi-view observations with geometric, semantic, and forward-inverse dynamics supervision, PLATO preserves 3D structure, semantics, and interaction-relevant information in a compact form. Continuous features or embeddings of discrete codes provide current-state context, and 128 discrete state tokens serve as autoregressive future-state targets alongside action supervision. Both roles leverage the VLM's native conditioning and next-token prediction paradigm, without specialized dense prediction branches. Across VLA pretraining and post-training on three simulation benchmarks and four real-world tasks, PLATO improves manipulation success and robustness. Future-state supervision raises average real-world success by 11.7 and 25.4% under nominal and randomized conditions, respectively, and current-state context further improves viewpoint robustness, with a 40% gain over supervision alone in flower insertion. Beyond performance, our analyses show that PLATO reshapes VLA representations: geometry becomes more linearly accessible and RGB embeddings more consistent across viewpoints, revealing that explicit world-state inputs and targets substantially alter the physical structure learned by the VLA from robot data.

### 论文解读

#### 摘要翻译
VLA 通常依据二维图像和语言学习动作，却没有显式表示图像背后的物理状态。PLATO 将多视角观察压缩成同时保存三维结构、语义和交互信息的紧凑世界状态，并用几何重建、语义重建和前后向动力学来训练。离散状态可作为未来预测目标，连续特征或离散嵌入也可作为当前场景上下文。模拟与真实操作实验显示，未来状态监督提高成功率，上下文尤其有助于视角变化下的操作；表示分析还发现模型几何信息更易读取、不同视角特征更一致。

#### 方法动机分析
从单张或多路 RGB 直接映射到动作时，空间结构、对象关系和动作造成的场景变化都隐含在特征中，策略可能依赖训练视角下的外观对应。已有几何输入、未来图像或密集深度语义预测虽能补充监督，却需要协调不同格式和表示。作者的核心假设是：若把几何、语义和机器人交互相关因素压入统一而短小的状态词表，VLA 就能用自身的条件输入与下一个 token 预测机制学习“当前世界是什么、之后会怎样”。

#### 方法设计详解
输入是头部、左右腕部相机观察。冻结的 VGGT-Ω 提取多层视觉特征，128 个可学习场景查询跨层读取多视角信息，再由场景混合器得到槽位表示。每个槽位先形成 16 维连续特征，再按余弦相似度量化到 16,384 项码本，输出 128 个离散状态 token。相机条件解码器从恢复后的特征重建深度、点图和 DINO 语义；前向动力学预测未来场景，逆向动力学从前后状态推断机器人未来状态，另用噪声/视角丢弃一致性稳定压缩。训练先做连续场景重建，再加入量化与动力学目标。Tokenizer 冻结后有两种策略接口：预测模式把 t+32 的 128 个离散 ID 与动作共同训练，遮罩保证动作分支看不到未来目标；上下文模式把当前连续特征投影或当前 ID 嵌入后，与图像和语言一同送入 VLA。前者部署时不需要 tokenizer，后者需要编码当前观察。大规模策略预训练采用 70k 步、约 101 万多具身 episode、24 张 GPU、batch 432，未来目标间隔为 32 个动作步。

#### 方法对比分析
PLATO 预测的是动作相关的三维场景状态，不是二维外观 token、连续场景向量回归或单独的深度/语义图。它也区别于只把点云或几何特征拼入策略输入：同一编码器同时服务当前感知和未来预测。RoboTwin 对比中，PLATO 离散 3D 目标综合成功率为 73.25%，高于动作独训 70.21%、离散二维目标 71.96% 和连续预量化回归 70.17%。紧凑表示适合已有 VLM 序列接口的操纵策略，但需有多视角数据和可靠几何教师。

#### 实验分析（精简版）
真实机器人四任务平均成功率在名义设置从 73.75% 提至 85.42%，随机化设置从 47.92% 提至 73.33%，比较对象均为 π0.5 动作基线；后训练为 20k 步。花朵插入视角变化时，加入当前上下文后成功率由监督单独训练的 53.33% 升至 93.33%。几何探针和消融支持表示与目标设计的作用。边界是有限任务和 rollout；上下文的真实机器人视角实验集中在花朵插入，跨视角可视化的配对 episode 也不保证布局相同。

#### 实用指南
论文列出项目主页，但没有明确代码仓库、许可证或权重发布状态。复现需对齐三路相机与标定、VGGT-Ω 教师、采样族、未来时间间隔和注意力遮罩；策略预训练的学习率为 5×10⁻⁵，使用 DMuon、cosine 调度与 1k warmup。迁移到移动机器人或自动驾驶可尝试固定长度的几何语义状态及未来状态监督，但必须重新定义传感器坐标、状态转移和场景标签；论文未在这些任务上验证。作者承认训练场景覆盖有限，且教师误差可能传入表示。

#### 总结
核心思想：让 VLA 显式读写物理世界状态

1. 多视角视觉压成 128 个状态槽位。
2. 几何、语义和动力学共同约束状态。
3. 用未来状态教策略预测，或把当前状态作为上下文。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.34276v1)
- [arXiv](https://arxiv.org/abs/2612.34276v1)

---

<a id='2612.34519v1'></a>
## [When Does Looking Help? Measuring Visuomotor Policies Against a Blind Floor](https://arxiv.org/abs/2612.34519v1)

**Authors:** Zhenghan Song, Kai Yao, Fengshuo Liu, Zeyuan Wang, Yitao Ye, Jinghuai Lin, Zhen Chen

**Published:** 2026-12-21

**Categories:** cs.RO, cs.AI

**Abstract:**

Success under a perturbation is commonly read as a measure of how well a visuomotor policy uses its camera. We test this reading by giving each policy a blind counterpart, trained and evaluated by the same recipe but with every camera image zeroed. On LIBERO, blind MINERVA and ACT policies solve 62.5-82.1% of unperturbed episodes, a floor that no change of lighting, viewpoint, background or sensor noise can lower. Yet under lighting and background changes, sighted policies of the same families trained without augmentation solve 30.1 to 67.6 points fewer episodes than their blind counterparts; with the image unperturbed, the same policies solve most of these episodes. Moving objects is the only perturbation we evaluate that lowers the blind policy's success, and there sighted policies recover only 17-45% of the episodes it fails. Across 156 policies of three families, much of what augmentation and pretraining buy under changes of appearance is ground that a blind policy never lost. Where the blind policy fails, the two part ways: in tests registered before scoring, photometric augmentation lowers the recovery in ACT, whereas an ImageNet-initialized encoder raises it. A vision-language-action model, SmolVLA, also falls below its floor under changes of viewpoint, background and sensor noise. We therefore recommend reporting a blind floor with every LIBERO-style robustness evaluation.

### 论文解读

#### 摘要翻译
在视觉扰动下仍能成功，常被当作机器人策略会利用相机的证据。本文指出，LIBERO任务的初始状态相似，策略可能只凭任务身份和本体状态就完成许多动作。作者为每个视觉策略训练一个同结构、同数据配方、同随机种子的盲策略，把训练和测试图像都置零，并在完全相同的测试回合上比较。盲策略能完成的比例构成该策略的“盲基线”。在灯光和背景变化下，未经增强的MINERVA与ACT比对应盲策略低30.1至67.6个百分点；移动物体则是所测变化中唯一会显著降低盲策略成功率的类型。图像增强和ImageNet预训练可以改善外观变化下的成绩，但恢复盲策略失败回合的能力并不相同。作者建议在LIBERO类鲁棒性评估中同时报告盲基线。

#### 方法动机分析
单看扰动后的成功率，把两种能力混在一起：策略原本能否不看图像完成任务，以及图像是否提供了有效信息。若盲策略本来就会成功，视觉策略失败说明图像可能造成干扰；若盲策略失败而视觉策略成功，才是图像带来的恢复。核心假设是匹配训练出的盲策略能作为可操作的非视觉参照。它比直接遮挡一个已训练好的视觉模型更公平，因为盲策略从训练开始就适应零图像输入。

#### 方法设计详解
输入包含两路相机画面、8维本体状态和任务身份，输出为16步、每步7维的动作块。MINERVA用小型CNN提取空间关键点，再交给条件化动作头；ACT以ResNet和Transformer预测动作；DP以ResNet和一维去噪U-Net生成动作。对应盲策略保留本体状态、任务输入、结构和训练配方，只把相机图像置零。每个视觉模型与同家族、同动作头、同训练种子的盲模型配对，在同一批1,272个回合上评测。逐回合分成双方成功、仅盲策略成功（视觉损失）、仅视觉策略成功（视觉恢复）和双方失败，因此成功率差等于恢复比例减去损失比例。研究分别改变模型容量、光度增强和图像编码器预训练；MINERVA还测试几何增强。主训练配方为batch size 128、Adam学习率1e-4、20,000次更新，部分模型继续到100,000次。

#### 方法对比分析
盲基线把“原本不用视觉也能完成的部分”显式分离出来，并能逐回合定位损失与恢复。它是评估协议上的补充，不是新的控制器，也不能单独解释策略为何受图像误导。与只对输入做遮挡的测试相比，配对盲模型在训练阶段也不见图像，因而比较的是同配方下视觉信息是否带来净收益。适合起始状态固定且可匹配基线的模仿学习评测。

#### 实验分析（精简版）
研究覆盖156个MINERVA、ACT和DP策略，使用共同的1,272个仿真回合和分层变体bootstrap区间。盲MINERVA/ACT在基础场景成功率为62.5%至82.1%，盲DP为32.1%至42.3%。未经增强的MINERVA/ACT在灯光或背景变化下比对应盲基线低30.1至67.6个百分点；移动目标物体时，视觉策略只恢复盲策略失败回合的17%至45%。ImageNet预训练使ACT和DP在移动物体场景中的恢复比例分别提高12.3和18.2个百分点。实验限于MuJoCo仿真及LIBERO-Plus任务，初始状态变化有限，且机器人初始化扰动未能评估。

#### 实用指南
复现时应固定任务、初始状态、评测回合与随机种子，并让盲模型从训练起就接收置零图像；同时报告盲成功率、配对损失和恢复，不要只给扰动下总成功率。论文说明将发布逐回合结果、训练与评测代码及分析脚本，但正文没有提供可核实的下载位置。迁移到真实机器人时，可沿用配对评估思路，但需重新测量匹配盲基线，并加入随机起点、接触变化和真实传感器条件；这些是迁移建议，本文未验证。

#### 总结
核心思想：用盲基线拆解视觉收益

1. 同配方训练视觉策略与置零图像的盲策略。
2. 在相同任务回合上逐个配对评测。
3. 统计视觉造成的损失与带来的恢复。
4. 把盲基线和扰动成绩一起报告。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.34519v1)
- [arXiv](https://arxiv.org/abs/2612.34519v1)

---

<a id='2612.34907v1'></a>
## [ConfluxNav: Unifying RL Specialists via On-Policy Distillation for Generalist Embodied Navigation](https://arxiv.org/abs/2612.34907v1)

**Authors:** Aocheng Luo, Shaoan Wang, Shihan Kong, Xiheng Yu, Yifei Wang, Xingyu Chen, Dongyue Li, Weixin Wang, Tingxiang Fan, Junzhi Yu

**Published:** 2026-12-21

**Categories:** cs.RO

**Abstract:**

Online reinforcement learning (RL) has emerged as an effective approach to improving vision-and-language navigation beyond imitation learning. However, extending RL to multiple navigation tasks can undermine the performance of individual tasks. Empirically, a policy trained jointly on instruction following, object goal navigation and embodied visual tracking underperforms its single-task counterparts. To address this, we present ConfluxNav, a framework that decouples task specialization from policy unification. We first train a dedicated RL specialist for each task family and subsequently distill their expertise into a single generalist through multi-teacher on-policy distillation (MOPD). Each specialist provides supervision on trajectories generated by the student itself. Across three representative benchmarks (R2R, MP3D, and EVT-Bench DT), RL lifts mean success rate from 63.3% under supervised fine-tuning to 76.0% for the specialists, and the 4B generalist retains 75.8%, 1.6 points above multi-task RL. With panoramic RGB input, it achieves state-of-the-art success rates on eight of ten public benchmarks. The 2B and 0.8B students gain 13.6 and 11.7 points over supervised fine-tuning and 1.1 and 3.1 points over multi-task RL. Real-world experiments demonstrate transfer across quadruped and humanoid robots. These results highlight specialization followed by distillation as an effective strategy for learning generalist navigation policies across model scales.

### 论文解读

#### 摘要翻译
在线强化学习能让视觉语言导航策略从自身行动后果中学习，但把指令跟随、目标物导航和视觉跟踪一起训练，可能让任务彼此拖累。ConfluxNav先为三类任务分别训练强化学习专家，再用多教师在线蒸馏把专家能力汇入一个策略。学生在自己走过的状态上向对应专家学习。全景输入下，4B 学生在十项基准中的八项达到当时报告的最佳成功率，并展示了向四足和人形机器人的迁移。

#### 方法动机分析
模仿学习逐 token 复现示范，难以判断长轨迹里一次转向或停止对最终成败的影响；在线强化学习可直接用任务结果纠正策略。但三类导航目标与奖励不同，共享更新会出现负迁移。作者的核心假设是：先让每个专家在自己的回报下充分优化，再让一个学生按任务来源接受专家监督，可以保留多种能力而不必折中多个奖励。要成立，学生还需在自身访问到的状态上学习，避免只模仿专家状态分布。

#### 方法设计详解
模型以视觉语言骨干读取指令和单目或全景 RGB 历史，每次决策自回归输出七个 token：可通行位置与任务目标的两组图像坐标，随后是三个残差向量量化动作码。三个 256 项码本逐层细化动作，解码为机体系下十个相隔 0.1 秒的 SE(2) 路点；停止由特定码组合表示。这样既能表达连续运动，又能从语言模型输出直接取得精确 token 概率。历史按时间新近程度抽帧并压缩旧帧，保留近期细节与较长上下文。

训练分三步。首先用导航和视觉问答混合数据做监督微调，强化少量关键动作 token 的损失权重。其次从该策略初始化指令导航、ObjectNav、跟踪三个专家，各自在线采样并按任务终止回报更新；组内回报标准化，全成功组丢弃，较长轨迹只保留停止、碰撞、转向等事件附近的决策。最后，学生自己在环境里行动，每条轨迹按数据来源只路由给一个冻结专家。专家在学生访问的状态上为已采样 token 提供分布，学生以截断的逐 token 反向 KL 接近它。学生因此整合专家行为，无需把三种任务奖励混成一个目标。

#### 方法对比分析
创新点是按任务来源路由教师，并在学生自身访问的闭环状态上蒸馏；离线蒸馏常让学生复现专家轨迹，多任务 RL 则共享竞争性奖励。RVQ 将连续路点编码为语言模型 token，兼顾精细运动与可用概率，统一 SFT、RL 和蒸馏。适合目标不同但共享感知运动能力的具身任务；若任务难以可靠路由，收益仍待检验。

#### 实验分析（精简版）
全景相机的 R2R Val-Unseen 上，4B 学生成功率为 79.5%，高于同骨干监督微调的 73.6%；RxR 上为 85.3%，监督微调为 78.1%。在 R2R、MP3D 和跟踪 DT 的平均成功率上，学生为 75.8%，多任务 RL 为 74.2%，三个专家各测自身任务为 76.0%。结果显示蒸馏保留了接近专家的表现，且高于该多任务基线。仿真覆盖十项基准；实机在 Go2 与 G1 上进行小规模试验，Go2 从摄像头输入到收到计划平均 269.6 毫秒。每种学生尺寸只报告一次训练，多任务基线未联合调参，实机试验数量也有限，结论应限于这些协议与场景。

#### 实用指南
复现需有导航数据、几何标签与终止回报仿真器，并训练三类专家后按来源蒸馏。SFT 用 16 张 H100、学习率 1.5×10⁻⁵ 训练约 22 小时；RL 与蒸馏用 10⁻⁶ 学习率和八 GPU 节点。论文提到项目网页，未明确代码或权重是否开放。迁移机器人需适配相机、动力学、机身碰撞和安全控制；实机推理依赖远端 GPU。

#### 总结
核心思想：专家分练，学生在线汇流
1. 统一视觉指向与连续路点的 token 动作接口。
2. 按任务回报分别训练导航专家。
3. 学生在自身轨迹上向对应专家蒸馏。
4. 用基准和机器人试验检查能力保留与迁移边界。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.34907v1)
- [arXiv](https://arxiv.org/abs/2612.34907v1)

---

<a id='2612.33859v1'></a>
## [SmartPNT-WLR: A Diverse-Scenario Multisensor Dataset for Wheel-Legged Robots and a Robust LIVO Framework Incorporating Leg-Kinematic and Wheel-Speed Constraints](https://arxiv.org/abs/2612.33859v1)

**Authors:** Yanlai Yan, Feng Zhu, Jiarui Lv, Haitao Yu, Zhichao Tian, Kaihong Chen, Xiaohong Zhang

**Published:** 2026-12-21

**Categories:** cs.RO

**Abstract:**

Wheel-legged survey robots can roll along paved roads and step across obstacles or between floors. Mapping these environments requires a continuous sensor trajectory through changes in wheel contact and shocks at touchdown. We introduce SmartPNT-WLR, a multisensor dataset comprising 17 mixedterrain surveys with 12.54 km of reference trajectories. A MID-360 LiDAR, two fisheye cameras, two onboard 96-channel LiDARs and IMUs record the scene and platform motion alongside measurements from all 12 leg joints and four driven wheels. Raw rover and base-station GNSS observations and separate handheld laser surveys support georeferencing and map-based localization. We evaluate against 200 Hz POSMind reference trajectories. POSMind applies bidirectional smoothing to tightly coupled GNSS/SINS outdoors and to loosely coupled scan-to-map positions and HG4930 IMU measurements indoors. Benchmarking FAST-LIVO2 revealed displacement errors after touchdown and vertical drift on a multilevel route. To constrain motion through these transitions, we developed WLR-LIVO, which estimates the MID-360 IMU velocity from loaded wheels. Supported velocities before and after a clipped landing recover the missing velocity increment. During rolling and stepping, the same contact model supplies directional velocity observations or bounds the predicted threedimensional velocity. In real-time runs, WLR-LIVO reduced route-mean aligned position RMSE by 71.5% relative to FAST-LIVO2, with lower error on 11 of the 17 routes.

### 论文解读
#### 摘要翻译
论文提出 SmartPNT-WLR 数据集与 WLR-LIVO 方法。数据集包含轮腿机器人在室内外混合地形中的 17 条测绘路线，总参考轨迹长 12.54 公里，并同步记录激光雷达、鱼眼相机、惯性测量、十二个关节和四个驱动轮的信息。针对落地冲击造成的加速度计饱和，以及楼梯上轮腿接触不断变化的问题，WLR-LIVO 从受载车轮估计测绘惯导单元的速度，并据支撑状态约束轨迹。相对 FAST-LIVO2，路线平均对齐位置误差降低 71.5%。

#### 方法动机分析
轮速只有在车轮受载且接触关系正确时才能说明机身运动。轮腿机器人的轮毂会随关节摆动，空转轮也会产生编码器读数；在台阶边缘，实际接触点还可能偏离理想位置。落地冲击会使加速度计削顶，丢失的速度增量会传递到后续扫描和楼层高度。这些痛点构成方法动机：作者把关节运动、轮速、陀螺仪与电机负载放进同一接触模型，并假定多个受载车轮若给出一致速度，就能提供机身运动的有效约束。

#### 方法设计详解
输入是 MID-360 的激光、图像和惯性数据，以及四轮转速、关节角速度和电机力矩。首先用腿部运动学求轮毂位置变化，再结合轮半径、轮轴方向和陀螺仪角速度，逐轮反推出同一个 IMU 的候选速度。电机力矩用于估计车轮是否受载，候选速度之间的一致性进一步筛选支撑轮，并形成加权速度及离散度。随后根据运动状态切换约束：持续滚动时，沿滚动和横向方向加入速度观测；腿部换撑时，将惯性预测限制在支撑速度附近的三维容许球内；静止时加入零角速度约束。若落地过程发生加速度削顶，则保存冲击前后受支撑的速度，在共同坐标系中减去已记录的惯性积分和重力影响，估计缺失速度增量，再正则化分配给削顶样本。修正后的统一轨迹继续用于扫描去畸变、点云配准和图像对齐。

#### 方法对比分析
FAST-LIVO2依赖激光、视觉与惯性观测；WLR-LIVO保留其前端和轨迹流程，额外利用轮腿本体运动信息，专门覆盖滚动、换撑与落地冲击。与把轮速直接换算成车体平移不同，它显式补偿轮毂的关节运动，并用受载证据判断何时相信接触速度。与固定脚点约束相比，车轮接触点随轮转动，方法只使用瞬时滚动关系。多轮共同打滑仍可能产生一致但错误的速度，这是接触筛选无法消除的歧义。

#### 实验分析（精简版）
评估在 17 条路线进行，每条轨迹与 200 赫兹 POSMind 参考按固定尺度的刚体变换对齐；WLR-LIVO 与 FAST-LIVO2使用相同激光、右相机、惯性数据和时间点，并关闭回环。路线平均 ATE 从 5.796 米降至 1.651 米，减少 71.5%，其中 11 条路线误差更低；剔除收益最大的两条路线后，剩余路线平均仍下降 13.1%。在 620 段接近加速度计量程的一秒区间内，三维速度增量 RMSE 从 0.960 降至 0.723 米每秒。不同基线的完整路线覆盖差异较大，且六条路线没有改善，结果应结合逐路线数据理解。

#### 实用指南
复现时需校准轮半径、轮腿运动学、机身到 IMU 的外参，并检查电机力矩方向、时间同步和关节命名。支撑判定和换撑容许范围会受轮胎打滑、楼梯边缘接触及负载估计影响。论文称数据集与源代码可从项目网站获取；迁移至其他轮腿平台时，应重建接触几何，并单独测试多个车轮同时打滑的情况。论文没有给出跨平台验证或定量运行时数据，因此不能仅凭本组实验断言普遍适用。

#### 总结
核心思想：用受载接触约束轮腿轨迹
1. 由关节、轮速和陀螺仪求各轮对应的 IMU 候选速度。
2. 按负载与速度一致性筛选支撑轮，生成状态相关约束。
3. 修复削顶冲击并限制换撑漂移，再执行激光视觉里程计更新。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.33859v1)
- [arXiv](https://arxiv.org/abs/2612.33859v1)

---

<a id='2612.34746v1'></a>
## [Third-Person Imitation without Paired Data via Grounded Subtasks and a Stage-Level World Model](https://arxiv.org/abs/2612.34746v1)

**Authors:** Zihao Wang, Chuanyi Zhang, Wenxin Fang, Junming Zhang

**Published:** 2026-12-21

**Categories:** cs.CV, cs.RO

**Abstract:**

Recent third-person imitation methods for multi-stage robot manipulation often rely on paired demonstrator and robot data, which are costly to collect for each new demonstrator and camera. While a multimodal large language model (MLLM) can generate a language plan from the demonstration video without such data, the plan lacks the precise positions needed to distinguish similar objects and to determine where each object is placed. To address both of these limitations, we propose the Semantic-Stage Bridged World Model (SSB-WM), a framework that imitates a task from a single demonstration video by reproducing the state change of each manipulation stage. At the core of SSB-WM is a stage-level world model that imagines the robot's scene after each state change. The imagined scene serves as the subgoal of a goal-conditioned policy. Since the world model needs nothing from the video except the state changes, SSB-WM is trained only on the robot's own data and requires no paired data. We further design a parser that converts each state change in the video into a subtask grounded in the robot's scene, without using a large language model. To the best of our knowledge, SSB-WM is the first framework that uses a stage-level world model trained only on the robot's own data to imitate third-person videos. On unseen LIBERO-10 tasks demonstrated by four robot arms, SSB-WM achieves over twice the success rate of a language-plan baseline and outperforms MimicPlay and UniSkill. SSB-WM retains 95% of its success rate when the demonstrator or the camera changes, while the language-plan baseline retains only 80%. SSB-WM also completes over three times as many tasks as the language-plan baseline when imitating the real-world human videos of the WatchAct benchmark. Ablation studies show that the subgoals imagined by the world model generalize better to unseen scenes than subgoals from other sources.

### 论文解读

#### 摘要翻译

第三人称模仿常需为不同演示者和相机采集配对数据；语言模型计划则容易混淆相似物体，也说不清摆放位置。SSB-WM从一段视频恢复每个操作阶段的场景变化，把变化定位到机器人场景，再预测该阶段结束后的机器人视角供策略执行。整个框架只用机器人自身数据训练，不需要演示配对。

#### 方法动机分析

作者要同时解决配对数据昂贵和语言计划缺少空间细节的问题。核心假设是，多阶段操作可表示为一串物体状态变化；只要识别“哪个对象变到哪里”，这一描述就不依赖演示者身体或拍摄视角。机器人可在自己的场景中定位变化，再从自身数据预测结果，免去跨本体动作对应。

#### 方法设计详解

输入是一段单目RGB视频和机器人观察。解析器用YOLO11检测、SAM2跟踪对象并分割演示者，以桌面边界框归一化位置；再利用两侧共有的同类对象拟合二维相似变换，将演示桌面映射到机器人桌面。对象移动后停住或进入容器时生成抓放子任务，关节物体则识别状态改变。输出包含对象、目标位置和阶段类型。

执行端遮去机器人手臂，以冻结的DINOv2-S提取65个384维特征token。19.7M参数的阶段级Transformer结合当前特征、对象与目标框、阶段类型及模板文本，预测操作完成后的特征作为视觉子目标；每阶段重新预测，减少误差累积。抓放任务会以0.5概率丢弃文本条件，使模型依赖位置框。

116M参数的flow-matching策略根据当前观察、想象目标及其特征差预测8步动作块。critic判断当前状态是否达到子目标：完成分数超过0.5连续三次且夹爪张开后切换阶段；200步未完成则重试一次，最后再核验全任务。执行网络训练集含9,475个机器人数据episode，世界模型训练使用14,994对阶段状态；测试阶段顺序和WatchAct测试视频未用于训练。

#### 方法对比分析

相比语言计划缺少对象身份和落点、跨本体模仿要学习演示与机器人动作对应，SSB-WM以接地子任务连通视频解析与机器人执行，再由世界模型提供明确的视觉目标。它适合桌面多阶段操作，特别是相似对象需去不同目标的任务；持续遮挡、几何匹配失败或新交互类型是否可处理仍未验证。

#### 实验分析（精简版）

在1,900个未见LIBERO-10 episode中，SSB-WM成功率为37.9±0.7%，MLLM计划加LCBC为17.1±3.1%；更换机械臂或相机后相对成功率保留95%，语言基线为80%。174段WatchAct人类视频上，成功率分别为23.8%和6.9%。去掉阶段目标后成功率仅4.0%。WatchAct解析使用了首次解析后编写的四条专用规则，需据此理解其迁移范围。

#### 实用指南

世界模型与策略分别为19.7M和116M参数，前者每阶段一次预测，耗时约为一次策略查询的三分之一。复现重点是物体跟踪、桌面坐标对齐、阶段状态数据和critic停止条件；文中未提供代码仓库。换机器人时应先检查相机投影和目标定位。向自动驾驶迁移只是设想，本文没有道路数据或驾驶实验支持。

#### 总结

核心思想：分阶段预测场景变化以迁移模仿

1. 从视频识别变化并定位到机器人场景。
2. 预测各子任务完成后的机器人视角。
3. 策略逐阶段执行，critic判断完成并核验。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.34746v1)
- [arXiv](https://arxiv.org/abs/2612.34746v1)

---

<a id='2612.35230v1'></a>
## [Vision Fluxer with Dynamic Global Receptive Field](https://arxiv.org/abs/2612.35230v1)

**Authors:** Chenheng Xu, Dan Wu, Ying Nian Wu, Yixin Zhu

**Published:** 2026-12-21

**Categories:** cs.CV

**Abstract:**

A token mixer should provide a global receptive field and input-dependent mixing at tractable cost: convolution, with its local, static kernel, offers neither, and self-attention offers both at a cost quadratic in the number of tokens. Frequency-domain convolution attains a global receptive field at $O(N\log N)$, but its filter is fixed after training. Conditioning the filter pointwise on the input admits two constructions: the filter may be generated in frequency from the spectrum, or in space from the signal and then transformed. A linear generator cannot distinguish the two, and the choice between them has gone unexamined. Here we show that once the generator is nonlinear the two constructions are no longer interchangeable, and adopt the spatial one: Fluxer generates a full-resolution kernel as a pointwise projection of the input, so that the mixing amounts to a bilinear interaction between two nonlinear views of a single feature map. Three separations position Fluxer relative to static spectral filters, local convolution, and frequency-pointwise masks; our experiments bear most on the last: in the same backbone, a frequency-pointwise generator recovers only a small part of the gap between a static filter and Fluxer on ImageNet-1K. As a drop-in backbone, Vision Fluxer (ViF) achieves the most favorable accuracy--compute trade-off among representative single-stream hierarchical backbones on classification, detection, and segmentation, indicating that convolution, once equipped with a dynamic global kernel, constitutes a competitive foundation.

### 论文解读

#### 摘要翻译
论文提出 Vision Fluxer（ViF），将卷积的二维结构、全局感受野与输入相关混合结合起来。Fluxer 从当前空间特征生成卷积核，再用傅里叶变换执行全局卷积；相较固定频域滤波器，它能随图像改变，相较自注意力则避免随 token 数平方增长的两两交互。作者在分类、检测和分割上报告了有竞争力的精度与计算量权衡。

#### 方法动机分析
痛点是视觉混合难以同时兼顾全局上下文、输入适应性和高分辨率成本。普通卷积高效且保留网格结构，但核局部、固定；自注意力全局且动态，成本却随 token 数平方增长。静态频域卷积覆盖全图但不随输入改变；逐频率生成的动态掩码也难以让一个核系数整合多处频率信息。核心假设是：非线性生成器会打破空间生成与频域逐点生成之间的等价性，因此从空间特征生成核更有表达力，并能保留相位中的位置线索。

#### 方法设计详解
输入特征经线性投影分成信号、核和门控三路。信号路经过深度卷积、SiLU 与归一化；核路只做逐点投影、SiLU 与归一化；门控路产生调制信号。对信号和核做二维 FFT 后逐点相乘，再逆变换得到覆盖整张特征图的圆周卷积。门控调节结果，归一化与线性投影生成输出，并加上可学习的逐通道直通项。于是同一特征图既提供被混合的信号，也生成动态核。ViF 将 Fluxer 与门控卷积 MLP 放入四阶段层级骨干，以重叠卷积逐级降采样，并用条件位置编码补充局部偏置。FFT 混合成本为 O(N log N)，连同投影的总时间为 O(NCD + ND log N)，内存为 O(ND)。

#### 方法对比分析
相比固定频谱滤波，Fluxer 增加输入依赖；相比局部卷积，它在单层覆盖全图；相比逐频率掩码，空间非线性可耦合频率；相比丢弃相位的做法，它保留位置线索。它仍是受循环卷积结构约束的混合器，不等同于任意两两注意力。总成本还包括生成三路特征的投影，不能只看 FFT 项；因此优势要结合实际模型规模和硬件测量判断。

#### 实验分析（精简版）
ImageNet-1K、224 分辨率下，ViF-T top-1 为 83.9%，Swin-T 为 81.3%；参数/FLOPs 分别约 29M/4.8G 与 28M/4.5G，规模接近但非完全等算力。同一 ViF-T 训练配方的消融中，静态核为 83.2%，逐频率动态核 83.3%，空间移位不变核 83.5%，Fluxer 83.9%。ViF 在 COCO、ADE20K 的多数报告设置领先，但 ViF-T 检测为 287G FLOPs，对照模型为 262–271G。ImageNet 从头训练 300 epochs，batch size 1024，AdamW，峰值学习率 1e-3，20 个 warm-up epochs 后余弦衰减。证据来自所列标准视觉基准，未验证机器人或自动驾驶部署。

#### 实用指南
复现时固定骨干和训练方案，再替换核生成器，能更直接检查设计差异。检测采用 Mask R-CNN 与 COCO 的 1×/3× 日程，分割采用 UPerNet 与 ADE20K 的 160K iterations；两项微调均用 batch size 16。作者称代码将在论文接收后发布，文中没有当前可获取的代码仓库。迁移到其他任务时需单独测量边界处理、显存和端到端延迟，并验证目标数据上的效果。

#### 总结
核心思想：让卷积核随整幅输入动态生成

1. 投影出信号、动态核与门控。
2. 频域相乘并逆变换，实现全局混合。
3. 嵌入层级骨干，在多种视觉任务上评估。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.35230v1)
- [arXiv](https://arxiv.org/abs/2612.35230v1)

---

<a id='2612.35523v1'></a>
## [States Before Pixels: Large-scale Text-to-Video Generation in Representation Space](https://arxiv.org/abs/2612.35523v1)

**Authors:** Tianxing Wu, Yuanzheng Ci, Kaixin Ding, Xin Tao, Pengfei Wan, Ziwei Liu

**Published:** 2026-12-21

**Categories:** cs.CV

**Abstract:**

Video representations learned by vision foundation models encode scene semantics and dynamics as spatiotemporal world states beyond pixel appearance. While representation autoencoders have shown promise for image generation, representation-space video generation remains largely underexplored, with the higher dimensionality of video representations posing additional challenges. In this paper, we demonstrate that native video representations can serve as effective modeling targets for large-scale, open-domain text-to-video generation. Our approach, WorldFlow, separates world-state modeling from visual rendering: a text-conditioned flow model first generates latent world states directly in native V-JEPA space, and a second-stage flow model then renders these states into high-quality videos in VAE space. This design retains the learned semantic structure of pretrained video representations as the basis for generation, while allowing fine visual details to be synthesized in a space designed for reconstruction. To enable effective diffusion-transformer denoising in this high-dimensional representation space, we systematically study its geometry and prediction parameterization. We find that by conducting Riemannian flow matching on the native representation manifold with $v$-prediction, high-dimensional video representations can be effectively modeled without introducing additional compression. Extensive experiments demonstrate that WorldFlow achieves high-quality text-to-video generation. Beyond RGB, the same generated world states can be readily rendered into well-aligned multimodal outputs such as depth, optical flow, segmentation, and human pose. These results demonstrate the feasibility of generating unified world states containing appearance, semantics, geometry, and dynamics within a shared representation.

### 论文解读

#### 摘要翻译
视觉基础模型学到的视频表示不只记录颜色纹理，也压缩了场景语义与运动关系。本文提出 WorldFlow：先依据文字直接生成 V-JEPA 2.1 表示中的时空“世界状态”，再把状态渲染成高质量视频。作者针对高维表示的几何结构采用流形流匹配和速度预测，使模型无需额外压缩也能生成原生表示；同一状态还可解码为深度、光流、分割和人体姿态等对齐结果。

#### 方法动机分析
视频 VAE 适合还原像素细节，但其重建目标未必维持对象语义、几何布局和长程运动一致性。V-JEPA 的预测式学习更重视语义结构，代价是忽略难预测的细节，直接解码 RGB 可能不够逼真。作者的核心假设是：把“场景是什么、怎样运动”与“它看起来怎样”交给不同空间处理，再用生成状态连接二者。论文还指出额外压缩虽降低维数，却可能损伤表示原有的对象关联。

#### 方法设计详解
输入视频先按每四帧取一帧并缩小空间尺寸，编码成不池化、不压缩的 V-JEPA 状态 token；完整视频另编码为 VAE latent。第一阶段以文本为条件，用 DiT 在状态空间从噪声生成语义与时序结构。由于每个表示 token 的通道均值为零、范数近似固定，它落在球面上；作者沿球面测地线做 Riemannian flow matching，预测切向速度并投影回切空间，以免欧氏直线把样本带离表示流形。第二阶段将固定状态投影后，与带噪 VAE token 拼接并联合注意力，文本也参与条件；模型只预测视频 latent，再由 VAE 解码。训练期间扰动状态条件，减少生成状态误差传给渲染的影响。两阶段均用 LTX-2.3 初始化，文本由冻结的 Gemma3-12B 编码。

生成时先采样世界状态，再以状态及提示词采样视频 latent，最后解码成帧。实验主设置输出 768×448、5 秒、24 fps；状态生成用球面 Euler 30 步。固定状态而改变第二阶段提示词，可重渲染颜色、材料或风格；轻量调整渲染器还能从同一状态生成深度、光流、分割、DensePose 与骨架。

#### 方法对比分析
像素或 VAE latent 生成把结构和外观混在一个目标里；压缩表示生成先缩短序列，却可能让语义相似度退化。WorldFlow 的创新区别在于保留原生稠密状态、再以第二阶段补足纹理，也不把多种输出一起塞进联合分布，而让各模态渲染器共享状态。适合关注跨帧结构、多模态解码或可控外观的生成研究；状态本身不是已验证的动作规划器。

#### 实验分析（精简版）
在相同训练数据和 100k 步设置下，关闭 CFG 计算的留出集 FVD 从 LTX-2.3 同数据继续训练基线的 103.25 降到 83.57，约降 19.1%（越低越好）；VBench 的结构与时序分数也提高，外观质量大致相当。去掉渲染提示的 DINO 相似度为 0.98，去掉状态则为 0.36，支持状态主导场景结构的解释。验证集 caption 分布与训练相同，且没有真实机器人或闭环控制实验；多模态质量主要由可视化和自动标注数据验证。

#### 实用指南
复现实验需两阶段 LTX-2.3 视频 DiT、冻结 V-JEPA/VAE 编解码器及 Gemma3-12B；状态生成训练 100k 步、batch 32，渲染器先训练 10k 步再以噪声增强训练 60k 步，渲染批量为 8。完整流程采样成本约为单阶段基线的 3 倍。论文列出项目页，但正文没有明确说明代码或权重的开放状态。迁移到机器人可探索动作条件的状态预测和共享感知解码，不过要另测真实传感器、动力学及闭环任务。

#### 总结
先生成结构，再渲染外观。
1. 文字生成原生语义状态。
2. 球面流匹配维护高维表示结构。
3. 条件渲染补细节并解码多模态。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.35523v1)
- [arXiv](https://arxiv.org/abs/2612.35523v1)

---

