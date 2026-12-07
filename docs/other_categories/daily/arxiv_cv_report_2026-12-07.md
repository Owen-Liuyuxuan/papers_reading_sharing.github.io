time: 20261207

# Arxiv Computer Vision Papers - 2026-12-07

## Executive Summary

## 2026-12-07 执行摘要

本期 10 篇论文的共同脉络，是让视觉与多模态模型更可靠地服务于行动和空间理解。具身智能方向从多个环节处理这一问题：GRACE-VLA 用几何信息控制动作生成步数与重规划时机；Clutch 根据候选轨迹及模型激活，决定是否采用显式思维链；World Model Predictive Safety Filtering（WMPSF）用世界模型预测筛选动作并选择回退策略；DrillMem 则通过分层检索为长时操作规划提供所需证据。它们分别改进动作执行、推理路由、安全过滤和历史记忆，体现出从“生成动作”转向“依据风险、结果与上下文管理行动”的趋势。

另一条主线是以结构化先验和更合适的训练目标提升视觉表示。PhyMulti3D 将语义分区、场景几何与稀疏雷达或 LiDAR 测量结合，用于稠密深度恢复；AffineUp 通过跨尺度监督和仿射特征重建改善冻结视觉特征的上采样；ProbeBench 与 SLIM 则揭示语言建模对视觉任务的影响并探索多层特征融合。PUFO 将候选动作的效用与邻近约束用于流策略训练，IRIS-OPD 则把理解、生成和编辑教师的监督整合到统一的多模态学生中。整体上，论文尝试把几何、效用、分层特征和教师信号转化为可操作的训练或决策机制。

**值得重点关注的工作。** GRACE-VLA 展示了同一几何锚点如何同时支持低步数动作生成和自适应执行长度；其 ToolHang 零样本路由在所报告设置下比固定步数基线成功率更高、速度更快。Clutch 对驾驶 VLA 的重要启示是，思维链的价值取决于它是否改善实际轨迹，并可通过候选结果选择推理路径。WMPSF 把世界模型预测接入可检查的安全过滤流程，在平面车与机械臂仿真中均改善了安全和任务表现，同时也展示了模型误差与奖励利用带来的风险。SpecMotion 对可组合运动规格和分层故障恢复提供了另一种开放式控制接口。

**新兴方向与证据边界。** 多篇工作采用选择或路由机制，按接触风险、轨迹质量、未解事实或候选效用分配计算与行动；结构化几何和语义先验也被用于补足学习表示的不足。评测仍以仿真、单一数据集或有限硬件演示为主：驾驶闭环证据来自 HUGSIM，PhyMulti3D 评测限于 View of Delft，WMPSF 在道路环境中的有效性尚未验证；PUFO 的实地拦截演示也没有重复成功率统计。因此，跨场景泛化、真实系统时延与安全表现是这些方向走向部署时需要继续检验的问题。

**建议优先阅读全文：** 研究驾驶或具身 VLA 的读者可先读 GRACE-VLA 与 Clutch，比较几何引导和结果驱动路由如何影响动作；关注安全规划者可读 WMPSF，并结合 SpecMotion 理解回退与约束式控制；研究长时操作和多模态记忆者可读 DrillMem。视觉深度与表示方向则可优先阅读 PhyMulti3D、AffineUp 和 SLIM；对生成策略优化感兴趣的读者可进一步看 PUFO。

---

## Table of Contents

1. [GRACE-VLA: Geometry-Guided Rapid and Adaptive Contact-Aware Execution for Flow-Matching Vision-Language-Action Models](#2612.06802v1)
2. [Clutch: Reasoning by Consequence with Selective Chain-of-Thought for Driving VLAs](#2612.06901v1)
3. [PhyMulti3D: Physics-Guided Multimodal 3D Reconstruction via Explicit Radar-Camera Geometric Association](#2612.06674v1)
4. [World Model Predictive Safety Filtering](#2612.06735v1)
5. [DrillMem: Progressive Retrieval over Hierarchical Memory for Long-Horizon Robotic Manipulation](#2612.06747v1)
6. [PUFO: Proximal Utility-Guided Flow Optimization for High-Speed Visual Interception](#2612.06760v1)
7. [AffineUp: Rethinking Feature Upsampling through Supervision and Representation](#2612.06770v1)
8. [SpecMotion: Toward Open-Ended Robot Motion Control](#2612.06860v1)
9. [Learning to See Through Language: An Exploration of Language Modeling's Effect on Visual Representations](#2612.06676v1)
10. [Unifying Expert Distillation for Multimodal Understanding and Generation](#2612.06875v1)

---

## Papers

<a id='2612.06802v1'></a>
## [GRACE-VLA: Geometry-Guided Rapid and Adaptive Contact-Aware Execution for Flow-Matching Vision-Language-Action Models](https://arxiv.org/abs/2612.06802v1)

**Authors:** Zhuolun Zhong, Yaolin Wang, Fengyuan Zuo, Minquan Zhang, Runchen Lin, Qixiang Jiang, Hao Li

**Published:** 2026-12-04

**Categories:** cs.RO, cs.AI, cs.LG

**Abstract:**

Flow-matching Vision-Language-Action (VLA) models largely address 3D grounding, fast denoising, and execution cadence in isolation: external 3D modules add latency and complicate short post-training, while few-step denoising hits a Vision-Language Model (VLM) prefill bottleneck under fixed horizons. We propose GRACE-VLA, a unified geometric guidance framework in which a single observation-only 20-step forward-kinematics anchor--learned in 3,000 frozen-VLM steps without depth encoders or flow distillation--jointly guides high-precision contact manipulation, few-step flow generation, and adaptive execution. Injected via a zero-initialized additive residual, this 3D anchor sharpens contact precision and guides few-step denoising from the first Euler step; at inference, a lightweight CPU HorizonRouterMLP reuses the same anchor with the step-1 Euler draft to shorten horizons near contact and lengthen them in free space. Across SmolVLA and $π_{0.5}$, GRACE-VLA ranks first in overall success among five baselines on $π_{0.5}$ RoboMimic with negligible head overhead and improves four-seed Square success by +5.25 pp. On ToolHang's 1.25 mm per-side clearance, zero-shot LIBERO-calibrated HorizonRouterMLP sustains +13.50 pp over fixed $h=10$ across four SmolVLA seeds while cutting VLM calls by over a third, and on default-seed Clean LIBERO $π_{0.5}$ reaches 5.52x speedup and 211.1 Hz amortized throughput at 98.25% success rate (100% on LIBERO-Long) on a single RTX 4090.

### 论文解读

#### 摘要翻译
流匹配视觉—语言—动作模型（VLA）常把三维定位、快速去噪和动作执行节奏分开处理。外接三维模块会增加推理成本，少步去噪又会受视觉语言模型（VLM）前缀计算限制；固定执行长度也难兼顾自由移动与接触操作。GRACE-VLA提出共享几何引导：从RGB观测预测未来20步末端位移，用离线正运动学监督，在冻结VLM的3000步训练中学得，不需深度编码器或流蒸馏。该锚点既在动作生成时提供三维约束，也在推理时帮助判断是否应缩短执行长度。在RoboMimic、LIBERO仿真任务上提升了接触成功率。

#### 方法动机分析
精密插入要求准确的三维位置和及时重规划。流模型逐步预测动作速度，微小偏差可能沿开环动作块累积；与此同时，短执行块需要频繁重算VLM前缀，长执行块又可能错过接触边界。去噪步数N影响生成成本，执行长度h影响前缀计算的摊销。核心假设是，预测与最大执行长度对齐的未来末端位移，能同时校准动作空间位置、检测草稿偏差，并据此分配执行跨度。

#### 方法设计详解
输入包括多视角RGB、自然语言指令和机器人状态。冻结VLM将其编码为缓存前缀；流匹配动作专家接收带噪动作块，按Euler法从噪声逐步生成动作。方法另设观测侧几何头，通过隔离的注意力查询读取VLM前缀，输出潜变量和三维位移预测。训练标签由演示关节状态经正运动学离线计算：Δp20=pEE(t+20)−pEE(t)，并以0.15 m归一化。几何预测使用SmoothL1监督，与流匹配损失加权联合训练；VLM冻结，后训练预算为3000步。几何潜变量通过零初始化的线性加性残差注入动作专家，使初始策略保持原样，避免随机条件扰动预训练表示。

推理时，每个动作块只计算一次VLM前缀及几何锚点。第一步Euler预测得到动作草稿，累积其前20步平移，与预测位移比较形成锚点—草稿残差；结合位置、速度、转向曲率和夹爪变化构成26维特征。轻量CPU MLP根据该特征从h∈{4,8,12,16,20}选执行长度：自由空间低风险时延长，预计接触或草稿不一致时缩短。N固定为1、2或4；多步场景下，路由使用的首步速度直接复用于剩余积分。几何监督由此成为在线控制信号，无须多样本采样。

#### 方法对比分析
本质区别在于，GRACE-VLA从观测前缀预测可复用的三维位移：外接深度模型需额外参数和计算，仅训练期几何损失又不能支持在线路由。其创新是用零初始化残差保持初始动作路径，并把锚点与首步动作差异作为路由信号；相较流蒸馏无需教师—学生训练，相较纯运动学或注意力熵路由增加显式几何参照。适用场景是依赖VLM、需兼顾接触精度和调用成本的单臂增量控制。

#### 实验分析（精简版）
作者在RoboMimic四任务及Clean LIBERO上测试SmolVLA和π0.5，后训练均为3000步，并有四种子验证。π0.5 RoboMimic Square成功率四种子均值较Vanilla FT提高5.25个百分点（p=0.0036）。ToolHang仅有1.25 mm单侧间隙，LIBERO校准的路由零样本迁移后，在N=4达到42%成功率，相比固定h=10、N=10的34%基线快2.88倍。Clean LIBERO中π0.5单步去噪加路由取得98.25%成功率和5.52倍加速。所有实验均在MuJoCo，真实接触、触觉和硬件时延尚未验证。

#### 实用指南
复现需由演示关节状态计算20步末端位移，冻结VLM并训练几何读出和动作专家3000步；论文报告π0.5几何头约增加0.50 ms、CPU路由器约0.16 ms，SmolVLA几何头则约20.41 ms。路由器离线用按回合隔离的LIBERO及合成图像扰动校准，跨基准测试使用相对几何特征。作者称代码、配置与检查点将在发表后发布。迁移需核对控制接口、运动学精度和目标时域；小模型还需降低几何头时延。

#### 总结
**一个几何锚点兼顾精度与节奏**

1. RGB、语言和状态编码成冻结的VLM前缀。
2. 预测未来20步末端位移，并用演示正运动学监督。
3. 将几何潜变量以零初始化残差注入流动作专家。
4. 比较首步动作草稿与几何锚点，按风险选择执行长度。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.06802v1)
- [arXiv](https://arxiv.org/abs/2612.06802v1)

---

<a id='2612.06901v1'></a>
## [Clutch: Reasoning by Consequence with Selective Chain-of-Thought for Driving VLAs](https://arxiv.org/abs/2612.06901v1)

**Authors:** Jacob Yeung, Wenyuan Zhang, Nadine Chang, Michael J. Tarr, Deva Ramanan, Jose M. Alvarez, Pichao Wang, Ke Chen

**Published:** 2026-12-04

**Categories:** cs.CV

**Abstract:**

Embodied agents must decide when explicit reasoning improves an action, and then carry out the action the reasoning states. Driving vision-language-action models (VLAs) write their reasoning as a chain of thought (CoT) before they output a trajectory, yet always using CoT yields small gains over never using it and can even degrade driving performance. Across six VLAs, we find that CoT improves driving performance when the car must act, such as passing a stopped car or taking a turn, and degrades it when the car should keep going in its lane. CoT degrades driving performance for two reasons: the CoT can be wrong, or the trajectory can fail to `listen' to a right CoT. We train a router, Clutch, that decides whether to execute the trajectory generated with CoT or the one generated without it, so that the car does not act on a wrong CoT. The trajectory fails to listen because its decoder learns to rely on the high-dimensional sensor input, which predicts the driver's action in most scenes. Counterfactual supervision removes this shortcut: we train the decoder on CoTs that state a different action, each paired with a trajectory that carries it out. Clutch outperforms always and never using CoT for every VLA in every evaluation and achieves over $7\times$ the gain of a prior router. With counterfactual supervision, CoT improves driving performance over $4\times$ more when the car must act, and Clutch achieves its largest closed-loop gain. These findings echo a lesson from human cognition: the value of reasoning depends on both its influence on action and the judgment to use it selectively.

### 论文解读
#### 摘要翻译
驾驶视觉语言动作模型（VLA）通常先生成思维链（CoT），再输出轨迹，但始终使用 CoT 的收益有限，甚至会降低驾驶表现。作者在六种 VLA 上发现：需要转弯、绕行等改变动作时，CoT更有帮助；应沿车道继续行驶时，CoT可能引入多余操作。失败有两类：CoT判断错误，或轨迹没有执行正确CoT。Clutch选择有、无CoT时生成的轨迹；反事实监督则让轨迹解码器更遵循CoT。
#### 方法动机分析
只看数据集平均分，会让改善和退化场景相互抵消。已有路由器在CoT生成前决策，必须预判模型会说什么、又会如何行动。Clutch的思路是先观察两种实际候选轨迹，再按预期后果选择。另一痛点是模型主要从传感器模仿驾驶者，而多数场景只是沿车道行驶，因此遇到不同动作的CoT时可能忽视它。反事实配对打破传感器与目标轨迹之间的捷径，让文字指令成为必要信息。
#### 方法设计详解
输入为摄像头、车辆历史和路线指令。VLA并行生成有CoT与无CoT的轨迹；路由器读取CoT前后激活及两条轨迹，通过小型MLP估计有CoT轨迹得分更高的概率，并选择执行。训练采用二元交叉熵，按两轨迹的分数差加权，使明显好坏的场景提供更强监督。推理时每个规划步都重新选择。第二部分只微调Alpamayo 1.5的轨迹解码器，冻结视觉语言模型：从其它录制片段检索安全且执行目标动作的轨迹，为当前场景配上相应人工CoT，组成反事实样本；训练数据各含约5万条原CoT、空CoT和反事实CoT样本，LoRA rank为64、batch为64、峰值学习率2×10⁻⁴，训练一遍后再用GRPO优化轨迹误差与碰撞。反事实训练提升指令遵循，Clutch避免执行有害CoT，两者互补。
#### 方法对比分析
BLUE等方法在模型生成CoT前路由；Clutch在生成前后读取激活，并直接查看两条动作候选及其差异，按后果选择。反事实监督借鉴反事实指令配对思想，但针对模型自身生成的驾驶CoT，专门训练其轨迹解码器。适用于“推理可能有用也可能添乱，且可生成两种候选”的驾驶系统。
#### 实验分析（精简版）
在HUGSIM闭环以及NAVSIM、nuScenes、PhysicalAI-AV三个开放环基准上，Clutch在八种VLA配置的每项评测中均优于或不差于始终使用、始终不用CoT。开放环24项中Clutch全胜，消融显示其oracle收益占比37.3%，BLUE为4.9%。Alpamayo-CF遵循反事实CoT的比例为44.5%，原模型为15.1%。闭环仅在HUGSIM仿真验证，真实道路表现尚未确立。
#### 实用指南
论文给出了模型、数据划分、LoRA、优化器和批量大小等关键信息。Clutch在开放环训练后直接用于HUGSIM；Alpamayo 1.5并行生成两条轨迹的墙钟时间只比总是启用CoT增加3%。复现需实现轨迹动作一致性判断、跨片段安全轨迹检索及对应基准评分。迁移到机器人时，可将路线/语言指令替换为任务约束，比较遵循指令和直接策略的候选动作；这属于待验证的推广。
#### 总结
核心思想：按行动后果选择推理
1. 同一观测下生成有、无CoT两条轨迹。
2. Clutch读取候选动作和模型状态，选择得分更可能高的一条。
3. 反事实指令—轨迹配对训练模型真正执行CoT。
4. 在多种驾驶基准上验证收益，并保留闭环与真实部署的验证空间。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.06901v1)
- [arXiv](https://arxiv.org/abs/2612.06901v1)

---

<a id='2612.06674v1'></a>
## [PhyMulti3D: Physics-Guided Multimodal 3D Reconstruction via Explicit Radar-Camera Geometric Association](https://arxiv.org/abs/2612.06674v1)

**Authors:** Chi-Shiang Gau, Konstantinos D. Polyzos, Amirhosein Javadi, Tara Javidi

**Published:** 2026-12-04

**Categories:** cs.CV, cs.AI

**Abstract:**

Dense and reliable depth is essential for 3D scene understanding in intelligent vehicles and provides geometric conditioning for novel-view synthesis (NVS) from limited observations. However, recovering dense depth from a single image and sparse automotive range measurements remains challenging due to sparsity, noise, and multipath interference, particularly in radar. We propose PhyMulti3D, a training-free, physics-guided framework that reconstructs depth from a single image and sparse radar or LiDAR measurements through explicit geometric modeling rather than a trained network. PhyMulti3D filters sparse measurements, partitions the scene into semantic segments, and fits class-specific geometric priors using positivity-constrained planes or constant-depth models, which it then refines through a segmentation-gated local Gaussian process using only measurements from the same segment. We evaluate PhyMulti3D on 50 autonomous driving scenes from the View of Delft dataset, assessing both raw depth accuracy and downstream NVS quality. It achieves mean absolute errors (MAEs) of 5.42 m with radar and 3.08 m with only 1,000 LiDAR points per scene, reducing the MAE relative to RadarCamDepth and CompletionFormer by 7.7% and 44.4% with radar and by 54.2% and 17.3% with sparse LiDAR. For the downstream task of NVS, conditioning the GEN3C video diffusion model on its geometry improves PSNR and SSIM by 22.8% and 11.7% and reduces LPIPS, FID, and temporal LPIPS by 32.3%, 58.8%, and 61.5%, respectively, compared with monocular depth conditioning. Furthermore, we show that using only a single image and sparse radar measurements, PhyMulti3D outperforms NVS conditioning on ten multi-view RGB images collected across space and time.

### 论文解读

#### 摘要翻译
PhyMulti3D 是一种无需训练的物理引导多模态重建框架，利用单张图像与稀疏车载雷达或 LiDAR 深度测量恢复稠密深度。方法过滤异常量测，将场景划分为语义区域，按类别拟合平面或常深度几何先验，再用只在同一语义段内工作的局部高斯过程细化。作者在 View of Delft 的 50 个驾驶场景上评估深度和新视角合成：雷达输入 MAE 为 5.42 m，1,000 个 LiDAR 点输入为 3.08 m；以其几何条件驱动 GEN3C，相比单目深度条件可提升图像质量并改善时间一致性。

#### 方法动机分析
单目深度常缺乏可靠尺度，雷达虽提供度量距离，却稀疏、角分辨率粗且受多径和鬼点影响。作者的核心假设是：语义区域内部存在可利用的简单结构，例如道路和墙面可近似平面，小型目标可近似常深度；测量稀疏时，这类先验比直接学习稠密映射更稳健。分割边界同时作为证据隔离线，减少相邻物体深度互相污染。

#### 方法设计详解
输入是标定的单帧 RGB 与雷达或稀疏 LiDAR 点。首先依据固定相机下的像素深度统计删除全局异常点；统计均值和方差由训练帧计算，评估场景排除在外。接着，预训练 SegFormer 输出类别图，系统删除过小连通块、拆分区域并腐蚀边缘，降低错分边界和雷达角分辨率带来的关联误差。每个区域按类别进入四种几何处理：道路、地面用深度/空间检查和三维 RANSAC 拟合一般平面；建筑、墙面等用俯视聚类和线 RANSAC 估计直立平面；杆、行人等紧凑或细长物体用聚类选最近簇并赋常深度；其余类别以支持度较强的线拟合直立平面。点数不足六个时改用类别相关常深度。

平面以归一化像素坐标中的逆深度 ρ=1/Z=a x+b y+c 拟合。参数优化除贴合稀疏点外，还约束区域包围盒四角的逆深度至少为 10⁻³ m⁻¹；由于逆深度是仿射函数，角点约束即可保证区域内预测为正且有限。随后计算量测与先验的深度残差，在方位/俯仰角空间做局部高斯过程回归，只使用同一语义段中 2° 范围内的点，最多取 10 个邻居，并按量测可靠性设噪声。推理阶段不对评估场景训练模型；SegFormer 使用固定预训练权重，局部 GP 的长度尺度在 [0.1°,10°] 内搜索，邻域半径 2° 且最多 10 个点。没有同段邻居时残差修正为零。最终深度是几何先验与局部残差估计之和。

#### 方法对比分析
与端到端深度补全网络相比，该方法不训练稠密映射，而将表面形状和正深度要求显式写入模型；与既有平坦先验局部 GP 相比，它先拟合语义类别相关几何，再回归局部误差。优势是低数据需求、组件可解释，并能限制跨边界传播；代价是依赖分割正确性和简化几何成立。适用于稀疏测距辅助建图或视角合成；复杂曲面与动态遮挡仍待验证。

#### 实验分析（精简版）
在 50 个 View of Delft 场景中，三帧雷达下 MAE 为 5.42 m，低于 RadarCamDepth 的 5.87 m 和 CompletionFormer 的 9.75 m；1,000 点 LiDAR 下为 3.08 m。消融显示移除全局滤波后雷达 MAE 增至 8.01 m，移除几何先验则增至 11.02 m。GEN3C 使用 0.045% 雷达密度时，相比 MoGe 单目深度条件，PSNR 提高 22.8%，时间 LPIPS 降低 61.5%。证据来自单一数据集；论文未报告端到端运行时间，且跨传感器/天气泛化尚未验证。

#### 实用指南
方法不需针对评估场景训练，但依赖标定、像素深度统计和预训练 Cityscapes SegFormer。复现需保持三帧雷达累积、分组 RANSAC/DBSCAN 与 GP 设置一致。GP 每像素最多使用 10 个点，但未报告实测延迟。迁移车辆需重算统计或采用无数据地面滤波，并检查平面先验是否适用。

#### 总结
核心思想：语义分段约束稀疏几何
1. 过滤雷达或 LiDAR 异常点，并从图像得到独立语义段。
2. 按类别选择平面或常深度先验，拟合时保证深度为正。
3. 仅用同段邻近量测，以局部 GP 修正先验残差。
4. 输出稠密深度，作为感知或 GEN3C 新视角合成的几何条件。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.06674v1)
- [arXiv](https://arxiv.org/abs/2612.06674v1)

---

<a id='2612.06735v1'></a>
## [World Model Predictive Safety Filtering](https://arxiv.org/abs/2612.06735v1)

**Authors:** Madison Bland, Albert Lin, Joseph Bruno, Somil Bansal, Jaime Fisac

**Published:** 2026-12-04

**Categories:** cs.RO

**Abstract:**

Model predictive safety filters certify proposed actions by simulating their potential consequences and intervening to preempt downstream failures. While effective and auditable, they traditionally require access to accurate system models and safety constraints in closed-form or black-box representations. Generative action-conditioned world models offer a promising avenue to extend safety filters to open-context settings. Existing latent-space safety filters compress predicted outcomes into an opaque scalar value tied to a particular safety policy. We introduce World Model Predictive Safety Filtering (WMPSF), which uses the world model's imagination as the runtime simulator of a model predictive safety filter. At each decision, WMPSF imagines applying a candidate action followed by hypothetical downstream fallback behaviors to determine whether to intervene. Because the monitor reasons over rollouts, it can evaluate multiple fallbacks without retraining and provide directly inspectable explanations of predicted failures. We evaluate WMPSF on a simulated planar car and a 7-DoF robotic manipulator performing a bottle-disposal task under a semantic safety specification. In simulation, relative to the unfiltered nominal policy, WMPSF reduces collisions by approximately 56% and increases task success by over 80%. On hardware, it halves the failure rate and increases success by over 60%. Across both settings, WMPSF outperforms value-based safety filters while providing directly inspectable rollout explanations for its decisions.

### 论文解读
#### 摘要翻译
模型预测安全过滤器通过模拟候选动作可能造成的后果，并在下游失败发生前介入。传统方法需要准确动力学模型和明确安全约束。本文提出世界模型预测安全过滤（WMPSF），用动作条件世界模型想象候选动作及后续回退策略，沿预测轨迹直接判断安全。它可在运行时比较多种回退方案，并通过渲染预测未来解释介入原因。作者在平面车仿真和7自由度机械臂瓶子处置任务中验证方法：相较无过滤策略，仿真碰撞减少约56%，成功率提高超过80%；硬件失败率约减半，成功率提高超过60%。
#### 方法动机分析
学习式安全价值函数计算高效，却把未来压成不透明标量，且通常绑定特定回退策略。传统轨迹过滤器更易审查和替换回退方案，但依赖手工动力学。WMPSF的核心动机是摆脱手工动力学这一瓶颈；其假设是从观测—动作数据学得的世界模型能够承担预测器角色；再配合能到达安全不变集的回退库，就能沿用有限时域安全过滤的递归设计。
#### 方法设计详解
输入是当前观测和名义策略提出的动作块。世界模型为该动作块之后的每个候选回退方案预测潜变量序列；安全裕度函数为轨迹各步打分，整条计划分数取最小裕度：(J(p)=\min_j\ell^p_{k+j})。名义计划得分是所有“名义动作→回退策略”组合中的最大分数。若至少一个计划高于阈值，执行名义动作；否则从当前时刻评估回退方案，选择预测更安全者并执行。机械臂策略由100段、约19分钟的遥操作演示微调。对于机械臂，观察为三相机224×224拼接图，NOv3 ViT-L/16编码为14×14、1024维潜变量网格，六层Transformer预测未来；每块名义动作取16步，控制循环15 Hz。解码器可把想象结果渲染成图像，供人审查介入原因。
#### 方法对比分析
相比价值过滤器将未来压缩为一个标量，WMPSF显式比较多条轨迹；其创新是保留轨迹级依据，且回退策略改变时无需为每种策略重训价值函数。它能观察预测失败；，能检查多个回退方案并观察预测失败；代价是模型推理成本随候选计划数增加。论文的递归安全推理要求模型和裕度准确，并要求回退策略最终到达安全不变集，因此学习误差下不构成形式安全保证。
#### 实验分析（精简版）
平面车在1,000个留出场景中，WMPSF-H碰撞率为36.3%，无过滤基线为85.6%；成功率从14.4%升至51.7%，监视器AUROC为0.973，对比价值基线0.873。机械臂硬件每种方法测试27个布局：WMPSF-H成功率66.7%，无过滤为40.7%；失败率由51.9%降至25.9%，每次决策耗时0.37秒。扩展出的学习回退会利用世界模型错误，想象中满瓶消失，导致风险漏检。硬件样本量有限，且学习模型仍出现安全违规。
#### 实用指南
论文未说明代码公开。复现需准备动作条件世界模型、安全裕度、名义策略及可抵达安全不变集的回退库；报告中的机械臂世界模型由100段、约19分钟遥操作演示训练，并混入约半数短时离策略探索片段。迁移到自动驾驶可研究以减速、停车等策略组成回退库，检查预测轨迹中的碰撞或越界；需额外验证动态交通中的预测误差与实时算力。
#### 总结
核心思想：用可视化想象检查安全
1. 名义策略提出动作块。
2. 世界模型续接多个回退方案并预测轨迹。
3. 按最危险一步的安全裕度评分。
4. 接受安全动作或执行更安全的回退，并检查预测解释。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.06735v1)
- [arXiv](https://arxiv.org/abs/2612.06735v1)

---

<a id='2612.06747v1'></a>
## [DrillMem: Progressive Retrieval over Hierarchical Memory for Long-Horizon Robotic Manipulation](https://arxiv.org/abs/2612.06747v1)

**Authors:** Haoyue Zhang, Xuanzhi Feng, Hanyong Wang, Ruolan Jiao, Weiheng Gao, Yongjiang Liu, Xiaoyi Pang, Jingcai Guo, Jie Zhang, Song Guo

**Published:** 2026-12-04

**Categories:** cs.RO

**Abstract:**

Long-horizon robotic manipulation often depends on past events that are no longer observable, yet the evidence required to resolve them varies across decisions. Existing memory approaches either compress or preselect interaction history (\ie, keyframes), potentially discarding details needed later, or repeatedly invoke a costly vision-language model (VLM) planner to search past observations. We propose \textbf{DrillMem}, a framework for decision model-based progressive retrieval that decouples memory inspection from high-level planning. DrillMem retains interaction history in an event-aligned hierarchy, comprising event summaries (L1), object and action records with keyframes (L2), and full event videos (L3). Guided by unresolved information needs tracked in working memory, a lightweight Memory Driller locates relevant events and progressively retrieves finer-grained evidence only when necessary, stopping when the evidence is judged sufficient for the next decision or the retrieval budget is exhausted. The resulting compact evidence packet is provided to the VLM planner in a single planning call to direct a frozen vision-language-action (VLA) policy. Across five-seed evaluations on RoboMemArena, DrillMem achieves the highest task and cumulative success rates, improving task success by 5.4--11.6 percentage points over full-context and direct search-tool baselines while cutting total planning latency by 41.2\%--59.6\% and 21.7\%--64.5\%, respectively. These results show the benefits of matching memory granularity to decision needs while reducing costly planner calls.

### 论文解读

#### 摘要翻译
长程操作依赖已离开视野的历史事件，但不同决策需要不同粒度证据。压缩记忆会丢细节，规划器反复搜索又耗时。DrillMem保留事件摘要（L1）、对象/动作与关键帧（L2）、完整视频（L3），由轻量Memory Driller按未解问题逐级检索，再把证据包交给VLM规划器一次规划并指导冻结VLA。RoboMemArena五种子评测中，任务成功率较基线提升5.4–11.6个百分点，规划延迟下降。

#### 方法动机分析
物体被放入关闭的抽屉后，机器人仍须知道其中已有何物；写入时无法预知未来要核验哪项细节。文本缺少几何，关键帧可能错过动作转变，原始视频会挤占上下文；自由搜索也可能取回错误粒度并触发多轮规划。核心假设是完整保存历史、按当前不确定点决定读取深度，可同时控制证据缺失和调用成本。

#### 方法设计详解
输入包括任务指令、第三人称与腕部RGB、本体状态和动作。记忆写入器按语义事件切分轨迹，L1记事件和结果，L2记对象、动作、状态变化及双视角关键帧，L3保留视频和动作索引。工作记忆记录子目标、已观察/推断/未知的进度、跨阶段事实及执行反馈；近期记忆提供最新观测。

当下一步依赖未确认历史或执行停滞时，Driller用文本匹配选事件，先检查L1；不足时看L2，若动作顺序或接触动态仍不明才读取有限L3视频片段。每层均判断证据充分性，预算耗尽则标记未知。证据包含文字、图像、时间片与事件引用。规划器单次调用后输出一个原子子任务，冻结VLA按实时观测闭环执行。推理设定：事件窗口160控制步、重叠20步，每轮最多检索3个事件，Driller最多接收8张图。

#### 方法对比分析
相较压缩记忆，DrillMem保留完整历史；相较固定预加载，可按问题选择文本、关键帧或视频；相较主规划器直接搜索，它将检索控制交给专用决策模型。贡献在于解耦证据粒度选择与任务规划，并以充分性门控早停，适合历史状态消失且证据需求不均的长时任务。

#### 实验分析（精简版）
三项仿真基准使用冻结π0.5执行器。RoboMemArena五种子中，任务成功率在GPT-6-luna下为45.4%，比直接搜索高7.7个百分点；gemini-3.8-flash下同为45.4%，高5.4个百分点。总规划延迟较全上下文低41.2%–59.6%。RoboMME紧凑4B规划器下为22.6%（181/800），高于全上下文20.6%和直接搜索14.9%；LIBERO-Pro-Long约50%，与基线接近。效率消融为单种子，遮挡仍难，历史未记录的事实无法恢复。

#### 实用指南
Driller采用开源OmniJev-4B，但论文未说明完整系统代码发布。复现需实现事件切分、带引用的工作记忆、L1–L3路由与充分性判断，并固定执行器比较。迁移到真实机器人或自动驾驶，需验证时间同步、分段错误、端到端时延及错误检索的安全影响。

#### 总结
核心思想：按需逐级取证

1. 按事件保存摘要、关键帧和视频。
2. 根据未解事实从粗到细检索，够用即停。
3. 将证据包交给规划器，再由VLA闭环执行。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.06747v1)
- [arXiv](https://arxiv.org/abs/2612.06747v1)

---

<a id='2612.06760v1'></a>
## [PUFO: Proximal Utility-Guided Flow Optimization for High-Speed Visual Interception](https://arxiv.org/abs/2612.06760v1)

**Authors:** Zhongkai Chen, Xiaojia Xiang, Jiali Liu, Chao Yan, Han Zhou, Jie Jiang

**Published:** 2026-12-04

**Categories:** cs.RO

**Abstract:**

Autonomous high-speed interception with aerial robots is vital for security-critical applications. However, achieving fast and reliable interception with onboard monocular vision remains challenging, as it requires coordinating perception and high-speed control under partial observability and target uncertainty. In this article, we propose Proximal Utility-Guided Flow Optimization (PUFO), a flow-based online reinforcement learning framework for high-speed visual interception. PUFO models the action distribution using a conditional continuous normalizing flow that transforms Gaussian noise into actions conditioned on onboard observations, and updates the policy through a velocity-field proximal surrogate. To further shape the flow policy toward desirable behavior, we introduce a utility-guided matching mechanism to prioritize actions sampled from a reference policy using a utility critic and a behavioral proximity penalty. This mechanism guides policy improvement during training without adding deployment overhead. Extensive simulations demonstrate that PUFO outperforms state-of-the-art baselines in interception success, efficiency, and generalization under both in-distribution and out-of-distribution target motions. Outdoor flight experiments further validate zero-shot deployment on a physical quadrotor against moving ground and aerial targets, including interception of a cruising aerial target at 17.63 m/s.

### 论文解读
#### 摘要翻译
本文提出PUFO，一种用于高速视觉拦截的在线强化学习框架。它以条件连续归一化流把高斯噪声变成由机载观测条件化的动作，并以速度场近端代理更新策略。效用引导匹配机制借助效用critic和行为邻近惩罚，为参考策略采样动作排序并形成训练目标，不增加部署开销。仿真显示其在拦截成功率、效率及未见目标运动泛化上优于基线；室外四旋翼实现零样本部署，巡航空中目标拦截速度达17.63米/秒。
#### 方法动机分析
高速追击需要兼顾快速接近、目标不出视场和终端机动可行。单目视觉有延迟且部分可观测，固定图像误差控制难以统一这些目标；高斯策略又难表达歧义观测下的多种合理机动。作者假设流策略可以提供多样动作，但必须把候选动作的相对效用转化为训练信号，才能让多模态表达改善策略。
#### 方法设计详解
输入包括机体系姿态方向、速度、角速度、上一动作，以及目标框、可见标志、机体系LOS误差和视觉历史；输出为归一化总推力与三轴角速度。条件流将高斯噪声经速度场积分成动作，训练时叠加可学习高斯噪声探索。对每个观测，冻结的参考流采样K个动作，效用critic评估回报，并扣除候选动作与实际rollout动作之间的距离惩罚；温度softmax产生匹配权重。策略在噪声到动作的插值路径上拟合速度场，让高权重候选得到更强学习信号。同时以沿流路径的速度场差异构造近端代理，结合PPO裁剪、GAE及价值critic稳定更新。训练用1024并行环境、K=8、流积分10步；推理时流积分10步；部署输入YOLOv11n跟踪结果和机体状态，50 Hz输出CTBR命令。
#### 方法对比分析
相较状态估计再制导或IBVS，PUFO从视觉和本体观测端到端优化闭环行为；相较单峰高斯PPO/TACO，流策略能表示多条动作分支。与既有流策略优化相比，关键增量是利用critic加行为邻近惩罚筛选匹配目标，而非只把流匹配作为策略参数化或代理损失。它适合存在多模态控制选择且可以从在线回报评价候选动作的任务。
#### 实验分析（精简版）
悬停、上升、巡航三类ID运动各测500回合，PUFO成功率均为100%；巡航平均拦截4.69秒、闭合速度16.17米/秒。三类未见OOD运动的成功率相对ID平均仅下降6.07%，低于PolicyFlow的13.27%。实飞展示地面目标11.74米/秒拦截和空中巡航目标17.63米/秒拦截；但户外重复次数和统计成功率未给出，且场景无障碍、目标不对抗。
#### 实用指南
论文链接页提供项目材料与补充信息，正文未说明代码或模型权重已公开。复现需实现条件CNF、动作效用critic、邻近惩罚和异步感知仿真；关键设定包括相机30 Hz、控制50 Hz、640×480图像、90°水平视场和10步流积分。作者用系统辨识与随机化推力、阻力、风、检测误差及延迟来做sim-to-real。迁移至其他机器人时，应重设候选动作距离、效用模型和安全约束，并验证真实传感器延迟。
#### 总结
核心思想：用效用引导流策略学习
1. 从单目视觉和机体状态读取局部观测。
2. 条件流生成多样拦截动作候选。
3. critic评估效用并以邻近惩罚加权匹配。
4. 结合近端代理更新策略，随机化仿真后直接部署。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.06760v1)
- [arXiv](https://arxiv.org/abs/2612.06760v1)

---

<a id='2612.06770v1'></a>
## [AffineUp: Rethinking Feature Upsampling through Supervision and Representation](https://arxiv.org/abs/2612.06770v1)

**Authors:** Yiming Ma, Lixu Wang, Jianzhi Teng, Xiongwei Zhao, Peng Gao, Xinjie Li, Yudie Liu, Lionel Z. Wang, Bin Chen

**Published:** 2026-12-04

**Categories:** cs.CV

**Abstract:**

Vision foundation models (VFMs) provide strong representations for dense prediction tasks, yet their coarse patch grids require feature upsamplers to recover pixel-level spatial detail. Existing self-supervised upsamplers face two fundamental limitations in how training supervision is constructed and how features are reconstructed. First, extracting high-resolution proxy targets from local image crops alters global self-attention context and positional encodings, causing the same pixel to receive conflicting target features across different crop windows. Second, mainstream reconstruction operators aggregate coarse source tokens using nonnegative, unit-sum weights, which confines every upsampled feature to the convex hull of the source tokens and blurs sharp semantic boundaries. We propose AffineUp to address both limitations. To construct spatially detailed training supervision, we combine native-grid features, cross-scale features, and density-matched local-crop features from a frozen backbone. This hybrid reference combines full-image context with local spatial detail. To break the convex-hull barrier while preserving the frozen VFM embedding space, we introduce a lightweight bounded affine reconstruction head that pairs dual positive and negative attention branches over the same frozen value tokens, relaxing nonnegative interpolation into a bounded affine combination. Extensive experiments across frozen-readout and task-trained benchmarks show that AffineUp consistently improves semantic segmentation, monocular depth estimation, and visual correspondence across diverse vision backbones.

### 论文解读

#### 摘要翻译
视觉基础模型能提供优质视觉表示，但 ViT 的 patch 网格较粗，难以直接完成像素级预测。现有特征上采样方法有两类瓶颈：局部裁剪产生的高分辨率监督会因上下文和位置编码变化而不一致；非负、和为一的特征加权又把输出限制在源特征凸包内，容易模糊语义边界。AffineUp 将全图原生特征、跨尺度特征和局部裁剪特征融合为训练目标，并用有界仿射重建替代单纯凸组合。实验覆盖分割、单目深度、视觉对应及多种视觉编码器。

#### 方法动机分析
冻结 VFM 没有真实的高分辨率特征标签，只能从自身构造代理监督。局部裁剪保留细节，却改变 Transformer 的全局注意力上下文和位置坐标，同一像素可能出现不同目标。另一方面，即使监督完美，非负归一化注意力也只能在已有 token 之间插值，无法抵消混合进来的背景成分。作者据此提出两个假设：融合保留全局上下文的参考与高密度局部参考，可减轻监督冲突；允许小幅负权重，可在仍保留特征通道的前提下越过凸包恢复边界。

#### 方法设计详解
训练时，冻结编码器从同一张448×448图像生成三种64×64特征图：原生网格插值、将整图放大后重新编码的跨尺度特征、以及四个局部裁剪编码后拼接的特征。三者按1/4、1/2、1/4加权，权重在独立多任务开发集上选定。推理时不再生成这些参考。

输入粗特征与高分辨率RGB引导，RGB产生稠密查询，RGB和粗特征共同产生键。两组查询共享键和值，各自对全部源 token 做注意力，得到 F⁺ 与 F⁻。输出为 F̂=(1+g)F⁺−gF⁻，其中 g=0.5σ(γ)，故负权重总量不超过0.5，权重和仍为1。两分支相减可做受控外推，但不会变换原特征通道。新增参数16,385个。主损失匹配融合参考，另有回到粗网格的特征一致性和RGB外观变化下的一致性约束。训练冻结 DINOv2-S/14，使用无标签 ImageNet 图像训练100,000步，batch size 4，学习率2×10⁻⁴；16×16输入特征与448×448引导图生成64×64输出。

#### 方法对比分析
双线性插值不学习图像内容；JAFAR、AnyUp 等凸重组方法学习非负归一化权重，但无法离开源特征凸包；坐标解码器能合成新值，却可能扰动冻结模型的嵌入空间。AffineUp 在两者之间：直接复用原值通道，允许有界负系数；其监督也不同于只用局部裁剪或单一跨尺度目标。它适合需要复用冻结特征空间、又希望改善稠密边界的场景。

#### 实验分析（精简版）
评估使用 ADE20K、COCO-Stuff、VOC、NYUv2 和 SPair-71k，包含冻结读出与任务训练读出。冻结 DINOv2-S/14、448×448条件下，ADE20K mIoU 为42.84%，优于最强列出基线 NAF 的41.60%；PCK@0.01从双线性基线4.78%升至6.72%。匹配参数量的消融中，有界仿射重建 TRER 为7.08，双分支凸组合为3.51。跨编码器与分辨率结果支持迁移性。效率测试在 RTX A6000、FP32、batch size 1 下测单次上采样；448×448耗时122.432 ms，低于 AnyUp 的258.883 ms，但不含编码器和任务读出。局限是输出仍处于源特征的仿射包内，且全局注意力与训练期监督生成有额外成本。

#### 实用指南
论文描述了实现结构和训练配置，但本文未给出可核验的代码仓库链接。复现需固定 DINOv2-S/14、三类参考生成流程、融合权重及读出协议，并区分冻结读出与任务训练读出；基线有部分数字取自原论文或作者复现。若迁移到机器人视觉，可先在已有冻结 VFM 分割或稠密对应模块上替换上采样层，再按目标相机分辨率测完整流水线延迟、显存和边界精度。论文尚未验证时序一致性、车载域变化和安全指标。

#### 总结
核心思想：有界外推恢复稠密特征

1. 冻结 VFM 提取粗特征。
2. 融合全图、跨尺度与局部参考作监督。
3. 两路注意力读取相同源特征。
4. 有界负权组合生成稠密特征并做多任务评估。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.06770v1)
- [arXiv](https://arxiv.org/abs/2612.06770v1)

---

<a id='2612.06860v1'></a>
## [SpecMotion: Toward Open-Ended Robot Motion Control](https://arxiv.org/abs/2612.06860v1)

**Authors:** Banghai Zhang, Borui Xu, Wenyuan Shao, Xiaoyu Ma, Hantao Mei, Lianyu Hu, Zhanxi Wang, Yang Liu

**Published:** 2026-12-04

**Categories:** cs.RO

**Abstract:**

Open-ended applications involve tasks and scenarios that cannot be exhaustively specified in advance. Robots must therefore autonomously formulate and jointly execute new motion requirements. Existing vision-language-action (VLA) and world-action models (WAMs) struggle to generalize to motions beyond their training distributions. Robot-Use Agents (RUAs) leveraging vision-language models (VLMs) expand robots' ability to formulate and execute motions. However, their interfaces rely on predefined skills, programmatic control, or specific motion representations, limiting unified specification of objectives and constraints across controlled entities and physical quantities, and continuous adjustment during execution. We propose SpecMotion, an open-ended motion control framework built around parameterized motion specifications (PMS), extending foundation-model generalization to motion control. PMS uses a six-dimensional structure to specify and combine fine-grained behaviors. The unified motion solver coordinates specifications through a common evaluation interface and receding-horizon optimization. Hierarchical motion refinement (HMR) uses per-specification execution residuals to adjust internal solver targets through rule-based compensation and triggers VLM-based reconstruction of specifications and their temporal organization when local adjustments cease to improve execution. Experiments show that SpecMotion enables VLMs to autonomously specify and execute complex control objectives in a zero-shot setting, achieving a goal success rate 43 percentage points higher than the strongest baseline in complex open-ended tasks and demonstrating strong cross-task and cross-scene adaptability on public manipulation benchmarks. Real-robot experiments validate fine-grained contact manipulation, multi-part coordinated control, and support for newly introduced constraints during execution.

### 论文解读
#### 摘要翻译
开放式任务无法预先列举所有情境，机器人必须现场提出并联合执行新的运动要求。VLA/WAM 的动作泛化受训练数据限制；现有机器人使用智能体虽能借助 VLM 生成动作，但接口多依赖固定技能、程序控制或特定运动表示，难以统一表达不同机器人部位、物理量、优先级和执行时序，也难以在动作过程中持续调整。SpecMotion 用参数化运动规格（PMS）统一描述需求，以共享评估器和滚动优化联合执行，再用分层运动细化（HMR）按规格残差补偿；局部补偿失效时，才由 VLM 重构规格及其时序。
#### 方法动机分析
开放任务的难点不仅是生成一个目标位姿，而是同时满足笔尖轨迹、速度、接触力、连杆避障等互相影响的要求，并能在某项偏差出现时只改那一项。端到端策略通常把语言作为条件输入，未提供可编辑的物理控制接口；技能调用与单一几何目标又难覆盖任意部位和力学量。作者的核心假设是：把目标拆成有物理含义的独立规格，并让规划与执行共用残差定义，就能实现可组合、可归因的控制与反馈。
#### 方法设计详解
输入为任务文本、场景观测和实时机器人状态。VLM 生成分阶段规格，每条规格包含六个维度：受控实体（关节或连杆局部点/面）、参考基准、物理属性、目标形式、约束层级、激活时序。静态检查确认实体、坐标系和物理量可评估后，规格按时序激活。统一评估器从预测/测量状态中提取对应物理量，以窗口统计和目标容差形成归一化残差，|eᵢ|≤1 表示满足。
求解器每个周期采样关节速度和接触方向力前馈，经前向模型预测候选轨迹，再逐项评分。其分层聚合优先惩罚固定硬约束违规，其次是规格级硬约束，最后考虑普通目标与软约束；MPPI 根据候选得分更新控制序列，只执行首段并滚动重算。在线推理求解频率为 50 Hz。执行中 HMR 记录每条规格的残差，估计内部目标偏移对实测结果的局部灵敏度，按限幅规则调整求解器目标；若补偿不再改善、冲突持续或当前规格不可行，则让 VLM 重构规格和后续时序。
#### 方法对比分析
与固定技能接口相比，PMS 允许在不同身体部位和物理量上组合约束；与平坦加权代价相比，分层求解显式保留硬约束优先级；与直接失败后全局重规划相比，HMR 先按残差修正局部偏差，只在结构性问题出现时调用 VLM。它适用于需要同时控制接触、速度、姿态、局部安全间隙且目标可能在线改变的任务。代价是必须提供各类物理量的感知、预测和残差定义。
#### 实验分析（精简版）
在五类仿真开放任务中，VLM 生成规格时 PMS 的联合满足率为 48.0%，高于 CoRAL†（15.8%）、L2R†（12.4%）和 FSM†（5.2%）；任务目标成功率则为 71.0%，二者差距表明完成任务不等于满足全部约束。HMR 在 75 个故障试验中恢复率为 88.0%，直接重规划为 45.3%。作者还在三种仿真机械臂、各五项 LIBERO/LIBERO-PRO 任务及 Franka FR3 上验证。物理验证只有一台机械臂的三类任务；作者指出快速动态场景仍受 VLM 生成、感知速度和物理量预测限制。
#### 实用指南
论文未在正文明确提供可复用代码入口。复现需实现 PMS 字段解析与静态校验、按机器人模型提取位置/速度/力等量、预测和执行共享的规格评估器、层级候选评分、MPPI 控制更新及 HMR 灵敏度估计。实验使用 MuJoCo 中的 Franka FR3、iiwa 14、xArm7；公开基准为零样本 VLM API 调用，每项任务 50 次。迁移到其他平台时，优先核对坐标系、接触传感、目标容差和各约束的硬软层级。
#### 总结
核心思想：规格化目标，按残差闭环细化
1. VLM 把指令拆成带实体、量、优先级和时序的规格。
2. 统一评估器计算各项预测残差，层级 MPPI 联合求解。
3. 机器人执行首段控制并更新状态。
4. HMR 先补偿单项偏差，失效后重构规格。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.06860v1)
- [arXiv](https://arxiv.org/abs/2612.06860v1)

---

<a id='2612.06676v1'></a>
## [Learning to See Through Language: An Exploration of Language Modeling's Effect on Visual Representations](https://arxiv.org/abs/2612.06676v1)

**Authors:** Mark Endo, Shiye Su, Yuhui Zhang, Serena Yeung-Levy

**Published:** 2026-12-04

**Categories:** cs.CV

**Abstract:**

Does language modeling on image-text data truly improve vision, or does it merely adapt visual features for language alignment? Despite rapid progress in multimodal large language models (MLLMs), this question remains poorly understood. We present the first systematic analysis of visual representations in MLLMs by probing popular model families across a broad suite of dense visual tasks and comparing each MLLM to its exact pre-MLLM vision encoder. We find that language modeling largely improves visual representations for semantic tasks but can degrade performance on fine-grained geometric tasks, such as monocular depth. We further show that scaling the language model consistently improves the quality of visual representations. Given the improved MLLM representations, we next examine how to best extract and aggregate these features. Since no single layer provides a universally strong representation and concatenating features across layers is impractical, we propose a lightweight adapter that efficiently combines features across MLLM layers, turning frozen MLLMs into competitive visual backbones. Finally, we study whether MLLM representations can improve downstream applications, including image generation and inverse dynamics modeling, and show that they can outperform pre-MLLM visual features as general-purpose representations. Together, our results provide a representation-centric perspective for understanding and leveraging MLLMs as visual foundation models.

### 论文解读
#### 摘要翻译
多模态大语言模型（MLLM）在图文数据上训练后，视觉能力究竟真的增强，还是只是适配语言对齐？作者系统探测多个 MLLM 的内部视觉表征，并与各自训练前的视觉编码器精确比较。语言建模通常提升语义任务，却可能损害单目深度等细粒度几何能力；更大的语言模型会改善表征。作者进一步提出轻量适配器 SLIM，融合 MLLM 多层特征，并在图像生成和逆动力学预测中验证其迁移潜力。

#### 方法动机分析
通常以最终回答评测 MLLM，分数混合了视觉特征、语言推理和答案表达，无法定位问题。作者的核心假设是：若冻结内部表征后训练简单任务头，就能更直接测出模型“看到了什么”。因此提出 ProbeBench，以同一视觉骨干的 MLLM 前后版本比较，覆盖五种空间任务；再研究语言模型规模、层间融合，以及特征能否服务生成和动作预测。

#### 方法设计详解
ProbeBench 对四个 MLLM 家族在五阶段取特征：视觉编码器、投影层、LLM 早/中/晚层。任务包括 ADE20K 150 类分割、NYUv2 深度和法线、SPair-71k 语义对应、NAVI 几何对应；前几项训练轻量 probe，对应任务也含零样本协议。单 tile、相同输入分辨率及匹配初始化控制了比较条件。为避免固定拼接维度随层数增长，SLIM 在每个空间位置维护 512 维 latent，跨注意力读取该位置多层特征；同维输入共享线性投影，逐层 FiLM 参数保留来源身份。经过视觉层融合后，任务门控选择哪些位置继续读取投影层和 LLM 特征，并通过稀疏正则学习剪除冗余 token。骨干冻结，只训练适配器和任务头。作者还用冻结图像编码器加 ViT 解码器和扩散 Transformer 测生成表征；逆动力学则从 16 帧 Minecraft 片段预测每帧 22 维动作，以注意力池化、双向时序 Transformer 和 MLP 为头。

#### 方法对比分析
ProbeBench 与常规 VQA 的区别在于测内部特征而非模型是否会利用特征回答；与只挑某一层或直接拼接相比，SLIM 学习任务相关的多层融合，并对空间位置自适应剪枝。它不替代 DINO 等视觉骨干：作者发现当前 MLLM 表征经常优于自身初始化，但仍落后 DINOv3。适合诊断多模态训练造成的语义/几何变化，或把冻结 MLLM 用作密集视觉任务的候选骨干。

#### 实验分析（精简版）
四家族结果显示，语义分割和语义对应常改善，深度常变差；多数任务编码器输出最强，分割例外，常在早中层 LLM 达峰。SLIM 在三模型五任务中无门控版均胜各自最优单层，门控版 15 项胜 14 项。例如 PerceptionLM-8B 的分割从单阶段 45.8 mIoU 升至剪枝 SLIM 的 50.6，同时剪去 60% LLM token；DINOv3-7B 为 53.2，仍领先。图像生成 80 epoch gFID 为 23.7，对比 PE-Core 的 26.8，但训练配置缩小。Minecraft 逆动力学只显示 +1.8 AUROC，区间 [-0.9, 3.0] 跨零，控制任务证据有限。

#### 实用指南
论文比较的四类模型和任务定义明确，probe 训练用四张 L40S 或 A100、有效 batch 16；分割训练 32 epoch，深度/法线 25 epoch。SLIM 的冻结骨干降低改造成本，但每个任务仍需训练适配器，且对应任务的训练协议与零样本基线不完全相同。作者未在真实机器人或自动驾驶系统上验证；迁移时应增加时序、相机几何、多传感器及闭环评价，并报告延迟、显存和跨域鲁棒性。

#### 总结
核心思想：语言训练会重塑视觉表征

1. 匹配训练前后骨干，抽取视觉编码器至 LLM 各层特征。
2. 用五种密集任务探测语义与几何能力的变化。
3. 以空间 latent 融合多层，并按位置剪除无用 LLM 计算。
4. 在生成和逆动力学任务检查表征迁移，同时保留几何与部署局限。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.06676v1)
- [arXiv](https://arxiv.org/abs/2612.06676v1)

---

<a id='2612.06875v1'></a>
## [Unifying Expert Distillation for Multimodal Understanding and Generation](https://arxiv.org/abs/2612.06875v1)

**Authors:** Quanfeng Lu, Yike Wang, Yuheng Lei, Haotian Liang, Jiayuan Guo, Sijun He, Ping Luo

**Published:** 2026-12-04

**Categories:** cs.CV, cs.AI

**Abstract:**

Can a model that already understands, generates, and edits images improve all three capabilities together? We introduce \emph{IRIS-OPD}, a joint on-policy distillation method that consolidates task-specific teacher knowledge in one unified multimodal student. Each task is routed to its corresponding teacher, which predicts at states sampled by the current student. The student matches next-token distributions at autoregressive answer prefixes for understanding and flow velocities along diffusion trajectories for image generation and editing. These objectives jointly update the student without requiring dataset-provided reference answers or target images as training targets. The updated student supplies the states for the next iteration. Across 22 benchmarks, IRIS-OPD improves BAGEL on average in both general and reasoning evaluations across all three tasks. Controlled state-source comparisons show stronger performance than three off-policy controls on representative reasoning benchmarks across the three tasks. Compared with understanding-only and generation-and-editing distillation on their respective tasks, IRIS-OPD approaches their mean relative gains over BAGEL on general evaluations and exceeds them on reasoning evaluations in all three tasks.

### 论文解读
#### 摘要翻译
IRIS-OPD 将理解、图像生成和编辑的专家知识蒸馏到同一个多模态学生中。理解任务上，教师在学生自己生成的答案前缀处提供下一词分布；生成和编辑任务上，教师在学生图像轨迹的中间状态处提供流速度。联合训练使 BAGEL 在 22 个基准上整体提升，推理类任务的收益尤其明显。

#### 方法动机分析
统一模型同时承担感知、推理、生成和编辑，直接用标注答案或目标图像做 SFT，容易受目标质量及其与学生分布差异影响。作者的核心假设是：让专家在学生实际访问的状态上反馈，比只拟合固定参考输出更利于知识迁移。方法仍使用训练样本提供问题、提示词和编辑条件，只是不把数据集答案或目标图像当作蒸馏目标。

#### 方法设计详解
学生为 BAGEL-7B-MoT；任务分别路由到 Qwen2.5-VL-72B-Instruct、Z-Image、FLUX.1 Kontext。理解流程是图像与问题输入学生，学生自回归生成答案前缀，教师在相同条件和前缀上预测全词表分布，学生以对称 JSD 匹配。生成与编辑流程是学生从噪声采样连续图像轨迹，在选取的中间状态与时间上查询对应教师速度，再以 MSE 对齐速度场。损失为 L=λU LU+λV LV，实验取两权重均为 1；每步更新时固定采样状态和教师目标，更新后的学生负责下一轮采样。训练 800 步，联合批量为 192（理解/生成/编辑分别 96/48/48），使用 48 张 H20，教师推理另用 16 张 GPU。

#### 方法对比分析
SFT 将固定参考答案或教师生成结果作为监督；IRIS-OPD 则让教师评价学生自己的前缀和图像中间态。与只训练理解或只训练生成编辑的专用 OPD 相比，它用同一个学生共享三类能力，并在推理组上取得更高平均增益。其关键条件是预测空间可对齐：文本需共享词表，图像教师需映射到学生的 VAE 潜变量、时间和速度约定。

#### 实验分析（精简版）
论文在 22 个理解、生成、编辑基准上比较 BAGEL、SFT 和蒸馏变体。理解侧 MMMU-Pro 提升到 39.1（BAGEL 为 37.0），MATH-Vision 提升到 31.3（基线 24.3）；生成侧 GenEval 2 提升到 28.7（基线 22.6），编辑侧 ImgEdit 提升到 3.68（基线 3.45）。状态来源消融中，IRIS-OPD 在 MMMU-Pro、WISE-Verified、RISE 三项推理指标均胜过三种 off-policy 控制。限制是只验证 BAGEL，训练资源需求高，且个别通用指标提升有限；跨架构效果仍未知。

#### 实用指南
论文提供代码链接 https://github.com/Lqf-HFNJU/IRIS-OPD。复现需要三类任务数据、冻结的任务教师、BAGEL 兼容的词表与 VAE 表征，以及较大的训练和教师推理算力。迁移到其他多模态模型时，应先验证状态、时间和速度映射，再单独测量在线采样与教师查询成本；迁移到机器人策略是可探索方向，本文没有闭环机器人验证。

#### 总结
核心思想：在学生自身轨迹上蒸馏专家。
1. 按理解、生成、编辑将样本路由到专属教师。
2. 学生生成答案前缀或图像轨迹状态。
3. 教师在相同状态反馈分布或速度，联合更新学生。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.06875v1)
- [arXiv](https://arxiv.org/abs/2612.06875v1)

---

