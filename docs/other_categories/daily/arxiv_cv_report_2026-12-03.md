time: 20261203

# Arxiv Computer Vision Papers - 2026-12-03

## Executive Summary

## 2026-12-03 计算机视觉论文执行摘要

本期 10 篇论文集中在视觉感知与机器人行动的结合：世界动作模型、跨具身预训练和触觉反馈推动具身智能；场景流、动态 4D 重建与手机车道定位关注真实环境中的几何和运动；另有工作研究轨迹优化、仿真资产生成，以及世界模型规划在动力学变化下的鲁棒性。整体趋势是把视觉表示、动作决策和可执行性放进同一评估框架，并更明确地报告跨域表现与部署边界。

### 值得关注的进展

- **可操控的具身预训练。** *Kairos3.2* 将任务、子任务与原子动作指令组织成层级，并联合潜在动作与物理动作训练；真实机器人 few-shot 平均成功率随预训练数据从 50K 增至 200K 小时，由 46.4% 提升至 75.0%。*JAM* 则让视觉世界流与动作流在每层双向交互，在固定步数消融中优于解耦和单向变体。两者分别从数据组织与架构角度推进跨具身世界动作预训练，但真实任务覆盖仍有限。
- **几何、语义与接触信息融合。** *FoundationFlow* 以光流和逆深度变化直接表示场景流，在六个未参与微调的基准上评估，显示合成数据补充与冻结视觉特征结合的跨域潜力；同时，深度误差会传入光流。*4RROW* 用统一前馈模型联合动态几何、点跟踪和实例语义，在 Waymo 深度感知 AP 与 ScanNet++ 3D mIoU 上超过所比较的静态基线。*Contact-WAM* 将点图几何和触觉纳入世界动作模型，插入任务结果支持二者对精细接触控制的互补作用；无触觉输入时表现明显下降。
- **更可检验的规划与仿真闭环。** *FLINT* 将受约束轨迹优化与有限步收敛界结合，在所测 Digit 任务中报告 15 ms 中位规划时间。*ShiftWM-Bench* 显示，面对回合内动力学变化，依据交互残差恢复潜在响应类别可提升仿真规划成功率；但收益因任务而异，且抵达变化事件本身需要单独衡量。*ORCAs* 让编码代理构建并验证可复用的任务与运动规划专家，再批量生成演示；*RoboSimReady* 则把 Real2Sim 评价从视觉相似度扩展到加载、物理稳定性和可操作性，指出资产外观逼真并不足以保证机器人交互可用。
- **定位评测开始拆分误差来源。** *Camera-Free Lane Determination and Carrier-Phase Lane Tracking on Smartphones* 分别比较定位引擎、车道地图和决策滤波，并结合 HMM 与无基站载波相位跟踪。其结果强调，相对位移精度的改善不必然转化为更少的总错车道时间，绝对车道判断仍受慢变偏差限制。

### 研究方向与阅读建议

值得继续关注的方向包括：以层级指令和多模态动作表征提升具身预训练的可控性；将几何、语义、触觉与动作统一建模，同时评估缺失模态、深度误差和推理成本；以及建立能区分事件覆盖、事件后恢复和真实可执行性的规划与仿真基准。本期多项方法在仿真或有限实机任务上表现突出，跨设备、长时在线运行和真实场景迁移仍是共同待验证环节。

若时间有限，建议优先通读 *Kairos3.2*、*FoundationFlow*、*ShiftWM-Bench* 与 *Contact-WAM*：它们分别代表可操控预训练、跨域稠密运动估计、变化条件下的世界模型规划，以及几何与触觉融合控制。关注规划优化可读 *FLINT*；关注数据生成和仿真验证，则可选择 *ORCAs* 与 *RoboSimReady*。

---

## Table of Contents

1. [Kairos3.2: Steerability-Centric Scaling of World-Action Pretraining for Reliable Embodied Agents](#2612.00978v1)
2. [FoundationFlow: Simple, Direct, and Zero-Shot Scene Flow Estimation](#2612.02196v1)
3. [Camera-Free Lane Determination and Carrier-Phase Lane Tracking on Smartphones](#2612.00987v1)
4. [Reciprocal World-Action Pretraining for Action-Only Control Across Embodiments](#2612.00657v1)
5. [FLINT: Finite-Time Heat-Flow Integration for Nonconvex Trajectory Optimization](#2612.00757v1)
6. [ORCAs: Orchestrated Coding Agents for Scalable Demonstration Generation via Planning Program Synthesis](#2612.00846v1)
7. [One 4RROW, Every Target: Unified 4D Reconstruction and Recognition](#2612.01686v1)
8. [RoboSimReady: Can Coding Agents Construct Simulation from Real Observation for Robot Interaction?](#2612.00957v1)
9. [Contact-WAM: Unifying Geometry and Touch in World Action Models](#2612.01086v1)
10. [ShiftWM-Bench: Planning with Frozen Latent World Models under Hidden Within-Episode Dynamics Shifts](#2612.01237v1)

---

## Papers

<a id='2612.00978v1'></a>
## [Kairos3.2: Steerability-Centric Scaling of World-Action Pretraining for Reliable Embodied Agents](https://arxiv.org/abs/2612.00978v1)

**Authors:** Shan You, Fei Wang, Wenhao Li, Ruixuan Zhang, Feng Lv, Qiming Zhang, Pu Li, Zheng Zhang, Zeyu Liu, Yuwei Zhang, Kangkang Zhu, Zhi Tao, Cong Wan, Zhisheng Zheng, Qiao Tang, Ziyi Zhang, Qiang Wu, Xiaoming Wu, Xuzeng Fan, Shaopeng Yin, Bixuan Jin, Xiu Su, Tao Huang, Chen Change Loy, Dacheng Tao, Xiaogang Wang

**Published:** 2026-12-01

**Categories:** cs.AI, cs.RO

**Abstract:**

General-purpose agents excel at reasoning, planning, and tool use, yet reliable physical task completion remains challenging. World-action models (WAMs) can bridge this gap, but physical capability alone does not make them reliably accessible to an agent. We identify steerability as a core WAM requirement in agentic systems: correctly executing the current instruction across temporal granularities and under instruction updates. Pretraining steerable WAMs at scale faces two challenges: episode-level supervision rarely covers multi-granularity instructions, and missing action labels and embodiment heterogeneity hinder capability transfer. We present Kairos 3.2, a steerability-centric foundation WAM that scales egocentric pretraining to 200K hours. Hierarchical instruction trees align behaviors with instructions spanning atomic motions, subtasks, and long-horizon goals. We extract complementary 32-dim latent actions and 256-dim Omni Unified Action Space (OmniUAS) actions, and introduce Latent2Real to transfer large-scale motion priors into cross-embodiment control. A nested MoT-in-MoT architecture combines selective parameter sharing, single-pass future video prediction, and latent-physical action co-denoising; an action-conditioned world model guides action selection in the agent loop. Scaling pretraining from 50K to 200K hours raises real-robot few-shot success from 46.4% to 75.0% (vs. 50.0% real-only) and sequential-subtask success from 46.7% to 63.3%, with strong out-of-distribution, zero-shot, and one-shot transfer. As a shared-checkpoint generalist, Kairos 3.2 outperforms all prior generalists on four benchmarks and surpasses every specialist on RoboCasa50. Paired with an agent averaging 1.09 calls per episode, it achieves state-of-the-art results on LIBERO-Plus (96.5%), RoboTwin 2.0 (90.6%; 91.3% with world-model selection), and RoboCasa50 (84.2%).

### 论文解读
#### 摘要翻译
通用智能体已能推理和规划，却难以稳定完成真实物理任务。世界动作模型（WAM）能连接规划与执行，但“会做”不代表能按当前指令做。作者将可操控性定义为：模型能依不同粒度的指令执行，并及时响应改令。Kairos 3.2 将第一视角预训练扩展到 200K 小时，用层级指令树改善理解，以 32 维潜在动作和 256 维 OmniUAS 物理动作联合学习，并通过 Latent2Real 跨本体迁移；动作条件世界模型还能在执行前筛选候选动作。
#### 方法动机分析
大规模视频通常只有整段 episode 的粗任务描述，缺少局部动作边界；人类视频也没有机器人控制标签，各本体动作格式不一。只扩大数据未必让语言成为选择行为的有效条件。论文假设：把行为片段与多层次指令对齐，并联合学习无标签视频动作先验和可执行物理动作，可提升指令响应与跨本体执行。
#### 方法设计详解
流程如下：
1. 提取 V-JEPA 2 视频特征，以时间邻接约束的 Ward 聚类构造嵌套区间并自适应剪枝。
2. VLM 为各区间生成详细描述及八组指令变体，改变动作细节、抽象程度和对象指称。
3. 冻结 CD-LAM 从相邻帧提取 32 维潜码；人手重建和机器人轨迹映射进 256 维 OmniUAS，缺失通道用掩码忽略。
4. Latent2Real 让潜在动作与物理动作共享注意力和条件调制，各自保留 FFN 与输出头，以共享时序上下文、分开处理不同动作结构。
5. 推理时视频 DiT 对历史和带噪未来只运行一次并缓存 K/V；动作 DiT 默认去噪 5 步，联合更新两类动作并输出 OmniUAS。动作条件世界模型预测候选结果，由评估器筛选后再闭环执行。

模型约 15.41B 参数；训练将 3–15 秒片段均匀采样为 81 帧，并逐步增加真实动作监督。
#### 方法对比分析
与仅用真实动作或仅用潜在动作的方案相比，前者可能受限于标注量，后者又缺少可执行控制锚点；OmniUAS 和潜码组合补上两端。与全参数共享或双模型完全隔离相比，共享注意力、分域 FFN 试图兼顾迁移与表示差异。核心创新是把指令可控性本身作为扩展轴，适合高层 agent 在线发多粒度指令的机器人。
#### 实验分析（精简版）
真实 Unitree G1 十项任务各用 100 个演示适配、每项测 50 次；预训练由 50K 扩至 200K 小时后，Latent2Real 成功率从 46.4% 升至 75.0%，real-only 为 50.0%。RoboCasa50 消融中，去掉联合去噪下降 4.00 点。加 agent 后，LIBERO-Plus 为 96.5%、RoboTwin 2.0 为 90.6%、RoboCasa50 为 84.2%；世界模型筛选使 RoboTwin 达 91.3%。第一视角数据 86.8% 来自内部，组件消融仅用 5K 小时，外部复现与泛化仍需验证。
#### 实用指南
论文提供 GitHub、Hugging Face 与 ModelScope 链接；开放内容以仓库为准。复现要处理动作通道、坐标变换、时钟同步、掩码与指令区间标注。迁移新机器人需定义本体槽位并校准动作；自动驾驶可借鉴层级指令和多源监督，但车辆动作空间与安全验证须重新设计。
#### 总结
**核心思想：让大规模经验听从当前指令。**
1. 切分视频行为并构造树状指令。
2. 提取潜在动作，同时对齐物理动作。
3. 共享时序注意力、分离动作 FFN，联合训练。
4. 预测未来与候选动作，闭环执行并按反馈改令。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.00978v1)
- [arXiv](https://arxiv.org/abs/2612.00978v1)

---

<a id='2612.02196v1'></a>
## [FoundationFlow: Simple, Direct, and Zero-Shot Scene Flow Estimation](https://arxiv.org/abs/2612.02196v1)

**Authors:** Tianwei Shen, Aleksandr Efitorov, Zixi Liu, Daniel Zou, Soha Pouya, Stan Birchfield, Bowen Wen, Hesam Rabeti

**Published:** 2026-12-01

**Categories:** cs.CV

**Abstract:**

Scene flow for embodied systems has to be precise, metric, and generalizable. Currently, no method achieves all three. We present FoundationFlow, a scene-flow model that, trained only on simulated data, performs strongly on out-of-distribution (OOD) benchmarks it was never trained on. To achieve this, we build the recurrent coarse-to-fine refinement over correlation volumes on top of frozen vision foundation models. To close the data gap in the missing regimes, we create the FoundationFlow Synthetic Dataset (FFSD), which covers robot manipulation and moving people. Together, this model and data let FoundationFlow predict each pixel's image motion and depth change directly, instead of the per-pixel rigid-body motion that previous methods estimate. The result is simpler and faster, with no loss in accuracy or generalization. To thoroughly evaluate the generalization of our model, we introduce a benchmark suite that covers domains including egocentric video, autonomous driving, robotics and human motion. Across the existing and additional benchmarks, FoundationFlow achieves leading performance, outperforming previous baselines while running 1.7x faster than MS-RAFT-3D. We will release the code, the model, and the dataset. Project page: https://nvidia-isaac.github.io/FoundationFlow/

### 论文解读

#### 摘要翻译

FoundationFlow提出一种只用仿真数据训练、可直接迁移到未见领域的场景流模型。它在冻结视觉基础模型上构建由粗到细的循环匹配网络，并用新的合成数据补足机器人操作和人体运动。模型直接预测像素光流和深度变化，避免把每个像素的运动限制为刚体变换。作者报告其在六类基准上取得有竞争力的零样本结果，并比MS-RAFT-3D快约1.7倍。

#### 方法动机分析

自动驾驶中的道路与车辆大多近似刚体，但机器人手臂、人和可变形物体并非如此。以稠密SE(3)场为输出的场景流方法带有强刚性先验；通用动态重建模型虽能跨域，却常因几何估计误差而缺少精确的像素级运动对应。作者假设应直接学习通用运动，再把相机运动作为可选择的提示，而非强制约束。

#### 方法设计详解

输入为两帧RGB、各自深度及相机内参。每像素输出`(Δu, Δv, Δρ)`，即二维光流和逆深度变化，结合首帧深度即可反投影成度量三维位移。冻结的DINOv3 ViT-L提取跨域特征：上下文金字塔提供不同尺度的信息，匹配金字塔则将DINO特征与浅层CNN细节融合。ConvGRU在stride 16、8、4、2四个尺度逐级更新相关性和深度一致性，迭代次数为4/5/5/6。每轮以鲁棒Gauss–Newton拟合一个相机刚体运动，并将拟合残差与权重作为额外输入；网络可在背景处利用它，也可在动态区域偏离它。推理时再通过训练无关的方差加权，融合网络预测与相机运动推得的逆深度变化，减轻两帧深度不一致引起的漂移。该融合不修改光流。训练使用AdamW、学习率1e-4、batch 8和352×768裁剪，500k步，8张H100约550 GPU小时。

#### 方法对比分析

RAFT-3D及MS-RAFT-3D估计稠密刚体运动，适合刚性场景且可利用平滑约束；FoundationFlow沿用相关性与循环细化思路，但改为直接回归流和深度变化，并把刚性运动退为输入提示。相比先估光流再抬升到3D，它联合处理深度变化，因此二维精度更容易转化为三维精度。其优势预期在机器人、人体等非刚性运动，刚性场景则可能失去显式SE(3)先验的好处。

#### 实验分析（精简版）

模型在KITTI、Spring、ADT-Flow、Dynamic Replica、Panoptic Studio和DROID-Flow上零样本评估。Dynamic Replica动态物体EPE3D为1.48 mm，较表中最佳基线3.44 mm约低2.3倍；KITTI场景流离群率为5.51%，接近使用过评测数据的专用模型4.92%。单张RTX 6000 Ada上处理KITTI图像对耗时0.55秒，比MS-RAFT-3D快1.7倍。局限是仍需深度输入，错误深度会损害光流；例如Depth Anything 3深度使KITTI光流离群率从4.23%升至12.03%。该速度也不足以证明实时部署能力。

#### 实用指南

训练数据由五个公开合成源和Isaac Sim生成的FFSD构成，FFSD含机器人操作及人体运动。复现重点是DINOv3特征提取、各尺度循环次数、统一深度输入和相机内参，以及新数据集的标签构造。机器人迁移可先把模型用于离线运动估计、动态物体分离或抓取前状态分析，再针对传感器深度噪声、标定、遮挡和延迟做本域评估。论文称代码、模型和数据将发布，当前摘要未提供具体版本或复现仓库信息。

#### 总结

核心思想：直接回归运动，刚性作提示

1. 输入双帧图像与深度。
2. 冻结基础特征，循环匹配多尺度运动。
3. 用拟合出的相机运动辅助难匹配区域。
4. 融合深度变化，输出稠密三维运动。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.02196v1)
- [arXiv](https://arxiv.org/abs/2612.02196v1)

---

<a id='2612.00987v1'></a>
## [Camera-Free Lane Determination and Carrier-Phase Lane Tracking on Smartphones](https://arxiv.org/abs/2612.00987v1)

**Authors:** Zhaohui Yang, Baoyi Huang

**Published:** 2026-12-01

**Categories:** cs.CV, eess.SP

**Abstract:**

Showing a driver which lane they are in, without a camera, requires deciding the lane from smartphone positioning alone. Published results are promising but rest on private data, incompatible definitions and a single positioning engine each. We make four contributions. (i) The first public, reproducible benchmark for camera-free lane determination, to our knowledge: lane ground truth for the Google Smartphone Decimeter Challenge data (47 freeway drives, 791 km), three real-time positioning engines and three lane-map tiers under one metric. (ii) An engine-agnostic lane filter that cuts wrong-lane episodes by 31% to 71% and lifts a base-station engine to 98.8% on the most confident half of epochs. (iii) A lane tracker driven by time-differenced carrier phase, which needs no base station: it measures lateral displacement over 10 s to 0.11 m at the 95th percentile, follows the lane from a known position for minutes while phase lock lasts, and in the 5 s after a lane change is correct 64% of the time against the filter's 39% (83% against 69% with a base station). (iv) An explanation of what remains: without a base station the slow position bias is half a lane wide and shared by phones in the same car, so the lane index is ambiguous by an integer that neither layer resolves; accuracy stays near 70%, and a lane fix supplied once holds for two to five minutes. Every hypothesis was pre-registered and tested once on frozen code, and the two main effects recur on held-out drives from a different data release. Code, protocols and pre-registrations are public.

### 论文解读
#### 摘要翻译
不用摄像头判断车辆所在车道，需要单靠手机定位。本文针对既有结果依赖私有数据、定义不统一和定位引擎单一的问题，建立公开基准，并比较三种实时引擎和三档车道地图。作者提出跨引擎 HMM 车道滤波，以及不依赖基站的时间差分载波相位（TDCP）车道跟踪。滤波可减少错车道事件；TDCP 能精准跟踪横向位移和响应换道。作者同时指出，无基站定位的慢变偏差约半个车道宽，绝对车道号存在无法靠手机自身观测消除的整数歧义。
#### 方法动机分析
车道宽约 3.7 米，若要持续报出正确车道，横向误差需小于 1.85 米。单历元 GNSS 误差会让最近车道判断频繁闪跳；简单平滑虽能稳定输出，却会拖慢换道响应。既有工作常用不同数据、真值和引擎，难以区分性能来自定位、地图还是决策层。本文假设短时载波相位差可提供远准于绝对位置的相对位移，但这种相对精度本身不能确定绝对车道编号。
#### 方法设计详解
基准以 GSDC 2023 的测量级 GNSS/INS 轨迹构造车道真值：按 200 米路段拟合横向轨迹簇，得到约 3.70 米间距的车道格网；部分路段能确定绝对车道号，其余只评相对车道。测试 47 次高速行驶、111 个手机行程、791 公里，比较最小二乘、多普勒辅助滤波、基站差分浮点三种引擎，并设置真值格网、OSM 和其他车辆轨迹格网三种地图。
第一层是前向 HMM：车道编号为状态，仅允许相邻车道转移；横向定位偏移按车道中心附近的高斯分布建模，方差由引擎不确定度缩放。后验概率既用于抑制短时错跳，也用于低置信度时拒绝显示。第二层流程是 TDCP tracker：连续载波相位差先解算相对位移；卡尔曼滤波联合估计二维锚点偏移与慢变定位偏差，再按似然给候选车道加权。换道直接表现为轨迹横移；载波相位断链时回退到 HMM。实验采用 42 个车辆单元：37 个主单元嵌套留一验证、5 个调试；每折训练集为其余 36 单元，冻结代码后每项主检验运行一次。
#### 方法对比分析
最近车道法逐点决策，易闪烁；HMM 以转移约束稳定状态，但换道时响应较慢。TDCP 用高精度相对位移恢复响应，却继承起始车道，不能独立解出绝对车道号。本文的创新贡献是将引擎作为黑盒，对比不同地图和决策层；基站差分可减小偏差，无基站仍需外部绝对锚点。
#### 实验分析（精简版）
HMM 将每小时错车道事件数相对最近车道法降低：最小二乘引擎 70.7%、多普勒辅助引擎 31.2%、基站引擎 48.1%；另一数据发布版本留出行程复现了相近幅度。基站引擎只显示置信最高的一半历元时正确率为 98.8%。TDCP 在 10 秒横向位移上的 95 分位误差为 0.11 米，相比多普勒的 3.14 米；但可用窗口约 85.9%。tracker 将多普勒辅助引擎换道后 5 秒内正确率从滤波器的 38.8% 提到 63.6%。研究仅覆盖加州、车速至少 80 km/h 的高速路；真值绝对车道编号只在部分路段确定，且载波可用性依赖手机型号。tracker 降低总错车道时间的预注册假设未获支持。
#### 实用指南
代码、评估协议和预注册公开于 GitHub（Direction-Validation）。复现时应按车辆而非历元划分训练和评估，保留道路地图层级，并分别报告错车道事件、错车道持续时间与换道后正确率。可先将 HMM 接入横向定位输出，再用原始载波相位测试 TDCP 与断链回退。迁移至车载 GNSS 或 Autoware 地图匹配时，需复测遮挡、周跳、地图拓扑及绝对车道锚点。
#### 总结
核心思想：相对位移精准，绝对车道仍需锚定。
1. 多车高精轨迹拟合车道格网，建立统一基准。
2. HMM 平滑 GNSS 车道判断，并可按置信度拒识。
3. TDCP 跟踪换道与短时横移，断链时回退；定期补入绝对车道锚点。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.00987v1)
- [arXiv](https://arxiv.org/abs/2612.00987v1)

---

<a id='2612.00657v1'></a>
## [Reciprocal World-Action Pretraining for Action-Only Control Across Embodiments](https://arxiv.org/abs/2612.00657v1)

**Authors:** Lixuan He, Howard Ji, Howard Xiao, Chenyuan Zhou, Yang You, Yi Ma, Yining Hong, Gordon Wetzstein, Leonidas Guibas

**Published:** 2026-12-01

**Categories:** cs.RO

**Abstract:**

World Action Models (WAMs), which jointly predict future observations and robot actions, have emerged as a promising paradigm for generalist robot control. Their effectiveness is closely tied to how world and action predictions are coupled during pretraining. Existing WAMs condition one modality on the other, merge both into a shared token sequence, or use multi-stream joint attention between world, action, and text. However, these designs restrict information to one direction or let the high-dimensional world signal dominate the compact action signal. We introduce JAM (Joint World-Action Modeling), a WAM pretraining framework in which world and action streams exchange information through MM-DiT-style joint attention, while text conditions both streams. JAM further uses 2D Motion Tracks to provide an embodiment-agnostic image-space target that makes world-action correspondence explicit and extends supervision to action-free human videos. Pretrained primarily on action-labeled robot data, JAM scales consistently with compute and model capacity. Across six simulation benchmark families and real-world experiments, the same pretrained JAM model adapts to single-arm, bimanual, mobile, and humanoid embodiments. The benefit of coupling comes from pretraining, not from generating the future at test time: coupling in both directions improves closed-loop success over decoupled streams, whereas either direction alone does not, and without retraining the adapted weights act as an action-only policy that matches or exceeds joint sampling on humanoid and mobile manipulation. Clamping the world stream to an observed future yields an inverse-dynamics model whose advantage over the policy grows with pretraining.

### 论文解读

#### 摘要翻译
世界动作模型（WAM）同时预测未来观测与机器人动作，能学习动作如何影响环境。JAM提出双向耦合的世界流和动作流，并用二维运动轨迹（Motion Tracks）作为跨具身的图像空间监督，使没有动作标签的人类视频也可参与预训练。模型适配到多种机器人后，测试时可只输出动作；论文在仿真和真实机器人上验证了这一点。

#### 方法动机分析
已有模型常采用单向条件化、共享token，或把视觉、动作、文本一起做多流注意力。作者认为单向传递不完整，共享残差可能让高维视觉信号主导紧凑动作信号。另一方面，不同机器人的关节和控制坐标无法直接对齐，人类视频又没有机器人命令。JAM的核心假设是：动作和世界变化应在预训练中双向塑造表征；相较本体动作坐标，图像中的点运动更适合作为跨身体共享的监督。

#### 方法设计详解
输入当前图像、语言和可用状态，预测未来视频潜变量、原生动作及Motion Tracks。视频主干与动作流保留各自投影和残差计算；每层中两流的查询都读取两边的键和值，语言分别条件化两流。视频、动作、轨迹独立加噪，并通过rectified-flow速度匹配训练。状态和当前观察保持干净，提供条件信息。
Motion Track将锚点到未来的归一化像素位移与可见性编码为目标。机器人样本同时监督视频、动作和轨迹；人类样本监督视频和轨迹。它让不同具身共享“可见运动效果”，但不把其原生控制坐标混为一谈。推理时可改变世界流噪声：保持全噪声得到动作策略，夹定实测未来得到逆动力学，或联合生成未来和动作。动作策略仍运行世界流，所以不等于减少计算。
训练规模为6.02B参数，使用140K步共享基础检查点作主要下游适配。附录称预训练混合真实机器人、仿真和第一人称视频，仿真数据采样占46.97%。

#### 方法对比分析
与单向跨注意力相比，JAM让世界和动作目标同时影响对方；与共享残差联合注意力相比，它保留模态专属投影和残差。作者采用MM-DiT式联合注意力，这个算子并非本文新发明；贡献重点是将双向交换与独立噪声、原生动作及Motion Track共同用于跨具身预训练。适用方向是希望保留多种执行接口、又从人类或异构机器人视频中学习可见运动规律的策略。

#### 实验分析（精简版）
固定140K步的VLA-Arena消融中，JAM成功率53.0%，解耦为46.6%；仅保留任一方向的模型为45.2%和41.9%，说明双向同时存在才带来闭环增益。Franka五项桌面任务每项用50条示范并评测20次，JAM成功71/100，π0.5为52/100。边界是RoboTwin随机场景JAM为28.2%，低于π0.5的45.2%；实机只覆盖一台机械臂及有限任务。

#### 实用指南
代码公开于github.com/lixuan27/JAM-official。复现时应区分基础预训练与每个基准的适配数据和协议，保留本体动作适配器与相机坐标归一化，并单独核验Motion Track的可见性标签。模型采用Wan2.2视频主干，世界/动作流总计约6.02B参数。测试动作单独采样时，世界流仍运行；应实测端到端时延与显存，而不能仅因不生成未来画面就推断推理更省。

#### 总结
核心思想：双向学习动作与可见变化
1. 以当前视觉、语言和状态为条件。
2. 双向耦合地去噪预测视频、动作与图像轨迹。
3. 用跨具身轨迹监督预训练，再适配目标机器人。
4. 测试时按需要选择动作策略、逆动力学或联合生成。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.00657v1)
- [arXiv](https://arxiv.org/abs/2612.00657v1)

---

<a id='2612.00757v1'></a>
## [FLINT: Finite-Time Heat-Flow Integration for Nonconvex Trajectory Optimization](https://arxiv.org/abs/2612.00757v1)

**Authors:** Ram Vasudevan, Ryan Tsai, Seth Isaacson, Cesar E. Ramos Chuquiure

**Published:** 2026-12-01

**Categories:** cs.RO, eess.SY, math.OC

**Abstract:**

Trajectory optimization can synthesize highly dynamic robot behaviors, but computing these trajectories under collision, contact, and input constraints can take seconds to minutes. Reducing solve times to milliseconds could enable robots to replan as their environment changes and would allow trajectory optimization to run inside control loops or learning pipelines. To address this gap, this paper introduces FLINT, a trajectory optimizer based on the Affine Geometric Heat Flow, a partial differential equation whose evolution drives trajectories toward low-cost solutions. FLINT uses an adaptive step numerical simulation scheme to construct a solution to the affine geometric heat flow and an augmented-Lagrangian method to handle constraints. Motivated by the theory of finite-time gradient flows, this paper bounds the steps FLINT needs to reach a chosen stationarity tolerance for each augmented Lagrangian subproblem. In addition, this paper shows how to compute control inputs from the planned trajectory and bound how closely those inputs reproduce the planned motion in the robot model. Experiments on a 7-joint arm, a mobile manipulator in point-cloud scenes, and a 22-joint humanoid demonstrate FLINT computes constrained trajectories in tens of milliseconds, between one and four orders of magnitude faster than other trajectory optimizers while maintaining comparable or better success rates. The project page can be found at https://roahmlab.github.io/FLINT/.

### 论文解读

#### 摘要翻译
机器人操作和行走需同时满足动力学、碰撞、接触与输入限制，传统轨迹优化可能耗时数秒以上。FLINT用仿射几何热流降低轨迹代价，以增强拉格朗日处理约束，并按梯度及约束残差自适应选择隐式步长。论文分析了固定子问题达到指定驻点精度的步数，并界定计划曲线与模型实际运动的误差。机械臂、移动操作和人形机器人仿真显示求解可达数十毫秒。

#### 方法动机分析
高维非线性动力学、非凸碰撞、接触和力矩限制会拖慢常规局部优化。已有热流方法可从不满足动力学的初始曲线出发，但高约束残差会使积分变硬，驻点所需步数也缺少界。FLINT的动机是让轨迹优化进入控制循环：惩罚不可由控制产生的速度偏差，使整条曲线沿作用量下降方向变形，并在残差降低时增大隐式步长。

#### 方法设计详解
输入为机器人动力学、代价、边界状态、障碍与路径约束，以及任意初始状态曲线；输出为候选轨迹和控制。先分解曲线速度与控制仿射动力学，提取控制并计算不可控偏差；再构造作用量，以偏差平方乘一致性权重并加运行代价，沿仿射几何热流使其不增。随后将时间离散为等距节点，用Hermite插值与Simpson积分近似曲线和代价，在指定时刻采样碰撞、状态、力矩、接触及端点约束。增强拉格朗日处理等式和不等式，外层更新乘子与惩罚权重；内层按联合残差自适应选择隐式Euler近端步，用Newton法和回溯求解。端点固定时Hessian为带状结构。每个固定约束子问题有到达给定梯度容差的步数上界；额外局部条件下梯度超线性下降。论文还给出提取控制后仿真运动与曲线之间的误差界。

#### 方法对比分析
相比CHOMP、TrajOpt、cuRobo等运动学避障器，FLINT同时优化动力学与控制输入，可纳入力矩和接触约束；相比acados、Aligator等直接离散最优控制法，它在曲线空间变形，不要求初猜满足动力学。相较既有AGHF，新增增强拉格朗日、自适应隐式近端求解、步数分析及轨迹实现误差界。适合动态机械臂和步态规划；纯几何避障是否值得采用完整动力学建模，需按需求权衡。

#### 实验分析（精简版）
实验使用Ryzen 9 5950X与RTX A6000，FLINT最多用4个CPU线程，结果主要是仿真跟踪。Kinova的10个球体与8个箱体场景全部成功；Digit三项任务中位时间15 ms，PHLAME为408 ms，约慢27倍。Talos通过六种平地步态及一个楼梯步态，楼梯耗时263 ms。多个对照只优化运动学而FLINT规划动力学，比较难度并非完全一致；所有结果仍为仿真。

#### 实用指南
代码为C++实现，使用Pinocchio并提供Python接口。复现需记录节点数、时间跨度、一致性权重、约束惩罚与容差、碰撞采样、Newton设置、线程和跟踪参数。点云以有限近邻平滑聚合，近邻切换可能不可微，离散采样间也可能漏检。实机迁移前应检查模型误差、执行器限制及连续碰撞；论文尚无硬件实验。

#### 总结
**核心思想：自适应热流快速优化可执行轨迹**

1. 给定初始曲线，分解可控速度与动力学误差。
2. 用作用量驱动曲线变形，并以增强拉格朗日处理约束。
3. 按残差选隐式近端步，快速优化离散轨迹。
4. 提取控制并积分模型，检查约束与执行误差。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.00757v1)
- [arXiv](https://arxiv.org/abs/2612.00757v1)

---

<a id='2612.00846v1'></a>
## [ORCAs: Orchestrated Coding Agents for Scalable Demonstration Generation via Planning Program Synthesis](https://arxiv.org/abs/2612.00846v1)

**Authors:** Makoto Sato, Nobuaki Fukuchi, Kei Kase

**Published:** 2026-12-01

**Categories:** cs.RO

**Abstract:**

Generalist robot policies require large, diverse datasets, but collecting real-world demonstrations that cover many tasks and environments is costly. Simulation complements real-world collection through parallel execution and automatic resets. Producing successful demonstrations in simulation still requires task experts, which existing pipelines obtain from source demonstrations or manually written task programs. We present ORCAS (Orchestrated Coding Agents), a framework that constructs reusable task and motion planning (TAMP) experts from language instructions and privileged simulator state without source demonstrations. Coding agents inspect scene geometry, consult documentation, and use planning and execution tools to develop and repair each expert's task model, predicate tests, motion samplers, and trajectory checker. Archived code supports program authoring for new tasks, while validated programs generate demonstrations without further coding-model calls. ORCAS achieves 92.7% mean program success on LIBERO-PRO and higher success than CaP-Agent0 and RATs on four deformable manipulation and assembly tasks. Archive reuse improves final task coverage under both position and task perturbations with a fixed token budget. In a simulation reconstructed from a real-world workspace, ORCAS generates 1,000 demonstrations per task end to end in 110 min on average. Policies trained on the generated demonstrations achieve a mean success rate of 85% across two real-world manipulation tasks.

### 论文解读
#### 摘要翻译
ORCAS（编排式编码代理）从语言指令和仿真器特权状态自动构造任务与运动规划（TAMP）专家，无需源演示。代理检查场景、查询文档，并通过规划和执行反馈开发任务模型、谓词测试、运动采样器与轨迹检查器。验证代码可归档复用；冻结程序在并行仿真中生成演示，不再调用编码模型。作者报告 LIBERO-PRO 平均程序成功率 92.7%；档案复用提高固定 token 预算下的任务覆盖；真实工作区重建后，平均每任务生成 1,000 条演示约需 110 分钟。基于这些演示训练的策略在两项真实任务上平均成功率为 85%。

#### 方法动机分析
仿真可并行运行并自动重置，却仍需一个“专家”跨场景完成任务。已有流程依赖人类演示、手写任务程序、人工关键点或预定义技能，新任务仍需人工建模。ORCAS 假设编码代理可利用特权状态和执行工具构造、验证专家；代码固化后，模型调用集中在开发阶段。

#### 方法设计详解
输入是自然语言任务、机器人仿真器及只读状态/几何接口。输出包含 PDDL 领域与问题，以及 Python 谓词测试、运动采样器和轨迹检查器。符号规划器按前置条件与效果生成动作骨架；采样器根据模拟状态提出末端目标和夹爪命令。编排代理依失败与进度派发角色：课程代理安排任务，领域/问题代理写 PDDL，接地代理实现谓词测试，采样代理生成连续参数，检查器代理制定轨迹验收规则。代理还可检索旧代码、检查几何、规划并运行仿真。

若动作候选导致故障或目标未满足，运行时在固定计划下回溯并重试，按状态效果吻合度排序；诊断代理帮助区分运动错误与谓词误判。程序通过开发状态和所有验证状态后冻结，再在随机场景并行运行并筛选演示。真实场景实验使用 64 个并行环境和单张 96GB RTX PRO 6000 Blackwell GPU，每项任务生成 1,000 条演示。

#### 方法对比分析
相比 CaP-Agent0 在每个评估回合生成或修复低层动作代码，ORCAS 的创新贡献是将模型调用用于构造并跨状态验证 TAMP 程序，再复用冻结程序。GenSim2、RoboTwin 2.0 依赖预定义技能或人工关键点；ORCAS 也自动开发任务模型和运动采样器。相比 CLIMB，它还开发运动采样器；相比 PDDLLM，它无需源演示。适用于仿真状态和几何可查询的演示生成场景。

#### 实验分析（精简版）
LIBERO-PRO 三套任务的 3,000 次扰动评估中，Opus 5 平均成功率为 92.7%，Opus 4.6 为 79.2%，论文引用的 ASPIRE 为 71.7%；但 ORCAS 直接读取仿真位姿和几何，对照主要依靠 RGB-D。20M token 下，档案复用使任务扰动覆盖从 7 项增至 9 项。真实验证中，SmolVLA 在 StackCube、StackBowl 分别成功 15/20、19/20；范围仅两项任务，且相机遮挡导致部分抓取失败。方法依赖特权状态和匹配目标场景的仿真。

#### 实用指南
论文未说明代码是否公开。复现需有仿真状态接口、可回滚执行环境、符号规划器和可靠成功判据，并分别验证谓词、采样器与轨迹检查器。真实场景使用 Isaac Lab、FANUC CRX-10iA、ZED 双目相机和 64 路并行仿真。迁移时先检查场景重建误差、状态接口质量及检查器误收失败轨迹的概率。

#### 总结
核心思想：先合成专家，再批量造数据。
1. 输入任务指令与仿真器状态。
2. 多代理协作开发并测试 TAMP 程序。
3. 根据执行反馈修复，跨状态验证后冻结。
4. 并行运行程序并筛选演示，训练真实策略。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.00846v1)
- [arXiv](https://arxiv.org/abs/2612.00846v1)

---

<a id='2612.01686v1'></a>
## [One 4RROW, Every Target: Unified 4D Reconstruction and Recognition](https://arxiv.org/abs/2612.01686v1)

**Authors:** Jasper Uijlings, Stefano Pellegrini, Anthony Sherbondy, Victor Barberteguy, Guillaume Le Moing, Sebastian Koch, Cordelia Schmid, Mehdi S. M. Sajjadi

**Published:** 2026-12-01

**Categories:** cs.CV

**Abstract:**

Feedforward models have recently advanced 4D geometric reconstruction from dynamic video, while separate lines of work incorporate semantics into static 3D scenes. However, unifying dynamic geometry, tracking, and object recognition in a single feedforward network remains unaddressed. We introduce 4RROW, a unified model that jointly performs 4D reconstruction, 3D point tracking, and video instance segmentation from a single monocular video. By tightly coupling dense point trajectories with sequence-level instance masks across variable frame counts, 4RROW isolates dynamic objects and aggregates their visible observations over time into dense, multi-view 3D reconstructions frozen at any chosen timestamp. On joint geometry and instance recognition, 4RROW establishes a dynamic benchmark on the Waymo Open dataset, more than doubling the performance of a prior joint architecture, while also improving 3D mIoU on static ScanNet++. Furthermore, our single unified model improves upon prior state-of-the-art 3D point tracking (TAPVid-3D) while maintaining competitive 4D reconstruction and rivaling specialized 2D video instance segmentation systems across OVIS and YouTube-VIS.

### 论文解读
#### 摘要翻译
本文提出4RROW，单次前馈地从单目视频联合完成4D场景重建、3D点跟踪和视频实例分割。模型把稠密点轨迹与序列级实例掩码结合，在不同帧数的视频中分离动态对象，并把多帧可见表面聚合到任意选定时刻。作者在Waymo建立动态几何与实例识别评测，在ScanNet++评估静态3D语义重建，并测试点跟踪和视频分割能力。

#### 方法动机分析
动态重建方法可追踪点，却通常不知道点属于哪个对象；静态语义重建则难以处理运动对象和遮挡。仅按运动分割会漏掉静止物体部分，或把一起运动的多个实例合并。4RROW的核心假设是，若共享时空表示同时维持对象身份与点轨迹，就能把遮挡前后的可见点汇集成对象级、参考时刻冻结的3D形状。

#### 方法设计详解
输入任意长度视频，首先切成patch并送入TimeDINO：它从DINOv3初始化，在全局时空注意力中加入时间RoPE，并将空间/时间位置编码分配给不同通道。对象查询插入编码器最后四层，跨帧聚合为序列级实例表征。每个点查询指定源帧像素(u,v)、源时刻、目标时刻和目标相机视角。为适配训练时未见的帧数，模型不再用固定帧索引查表，而是对每帧特征做空间均值池化，再经三个线性映射得到源、目标、相机时刻嵌入；查询还加入连续坐标Fourier编码及源位置的9×9局部patch特征。两个各8层的交叉注意力解码器分别预测几何和实例嵌入。点级实例掩码由查询嵌入与对象查询内积得到，类别分数则用CLIP文本嵌入计算。训练分三阶段：500k步、batch 64、256分辨率；再以384分辨率训练100k步；最后加入实例模块联合训练100k步。

#### 方法对比分析
相较D4RT，4RROW沿用按需点查询的高效接口，但增加内容感知时间嵌入以支持可变帧数，并加入实例身份。相较常见视频分割架构，它不另接重型像素解码器与跨帧记忆模块，而让对象查询直接参与视频编码。适用场景是需要同时获得动态几何和对象级语义的离线视频理解；在线部署仍需因果化和资源优化。

#### 实验分析（精简版）
ScanNet++验证集3D mIoU为31.5，高于Pano3D的20.6；Waymo新提出的深度感知AP为9.0，对比适配Pano3D的3.8；该指标要求掩码重叠像素的相对深度误差不超过25%，同时衡量分割和几何。TAPVid-3D跟踪AJ为0.225，高于D4RT的0.212。另一方面，Sintel点云L1为0.962，差于D4RT的0.768；Waymo只评20段验证视频中的汽车和行人，DAP尚缺多方法基准，因此动态驾驶结果仍属初步证据。

#### 实用指南
训练数据混合几何重建与公开视频分割集，COCO图像通过裁剪和平移构造伪视频；模型使用ViT-H+/16编码器和8层解码器，训练片段为24帧、384×384，推理可按原生帧数一次处理（VIS实验最多292帧）。论文未明确说明代码和权重发布情况，也未报告推理延迟或显存；复现时需关注不同视频数据集类别词表、时间戳间隔和稀疏标注对联合训练的影响。其对象查询与点查询共享时空表示的思路可迁移到自动驾驶视频几何和机器人遮挡补全，但实时性与传感器融合需另行验证。

#### 总结
核心思想：对象语义引导动态几何
1. 视频切成时空patch，由TimeDINO提取特征。
2. 对象查询跨帧聚合，建立实例身份。
3. 点查询结合内容感知时间嵌入，分别解码几何与实例。
4. 融合多帧点轨迹，得到对象级运动和选定时刻的3D重建。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.01686v1)
- [arXiv](https://arxiv.org/abs/2612.01686v1)

---

<a id='2612.00957v1'></a>
## [RoboSimReady: Can Coding Agents Construct Simulation from Real Observation for Robot Interaction?](https://arxiv.org/abs/2612.00957v1)

**Authors:** Bingxuan Li, Siqi Song, Rui Yang, Jiarui Yao, Yizhuo Wu, Hanyang Chen, Chenyu Wan, Ziwen Chen, Mingru Zhu, Chinar Deshpande, Nan Huang, Yifan Shen, Huan Zhang, Tong Zhang

**Published:** 2026-12-01

**Categories:** cs.RO

**Abstract:**

Simulation is a proving ground for robot learning and evaluation, yet building high-fidelity simulated worlds still demands costly manual effort. Despite rapid gains in coding agents, it remains unclear whether they can turn real observations into physically valid environments where robots can reliably act. To address this gap, we introduce RoboSimReady, a benchmark for Simulation-Ready Real2Sim, spanning three tracks in two simulation engines: Scene Real2Sim, Object Real2Sim and Demonstration Real2Sim. Given a room video, object references or a robot demonstration, an agent builds native simulator assets, which we evaluate for loading, stability under contact and robot interaction. We develop a reusable test protocol that turns simulation readiness into explicit, executable requirements and identifies defects that prevent robot use. It combines deterministic physical checks with robot tests of articulation, grasping and demonstration replay, while measuring reconstruction fidelity separately. Known-good assets and deliberately broken counterparts test whether the evaluator accepts functioning simulations and detects specific defects. Across six coding agents evaluated on all items, the highest composite score is 43 out of 100. Our analysis shows that agents fail at different readiness checks, from loading and physics failures to inconsistent object manifests, and that robots can rarely operate the rooms agents build. By making readiness requirements explicit and identifying where assets fail, RoboSimReady provides a testbed for developing coding agents that construct simulations robots can use.

### 论文解读

#### 摘要翻译

仿真对机器人学习与评测很重要，但搭建高保真世界仍需大量人工。编码代理能否从真实观察构造机器人可用的物理环境尚不清楚。作者提出 RoboSimReady，面向 Simulation-Ready Real2Sim 建立基准，包含房间、物体和演示三条任务，覆盖 MuJoCo 与 Isaac Sim。给定房间视频、物体参考图或机器人演示，代理输出原生资产；评测加载、物理稳定、机器人交互，并独立统计外观/几何。六个代理最高总体分为 43/100，常在加载、物理或对象清单门槛失败，机器人很少能操作生成的房间。

#### 方法动机分析

仅有视觉相似度不足以判断模拟场景是否能支撑机器人学习：柜子看着正确，可能没有可动关节；物体表面逼真，可能没有碰撞体；静态画面正确，也不意味着机器人能抓取。以往方法多聚焦特定资产，代理基准也常只看图像或几何。作者的核心假设是“模拟就绪”可以写成可执行、可复用的规则，并通过已知正确资产与故意破坏的版本检查评测器是否可靠。

#### 方法设计详解

整体流程是：真实观察输入 → 编码代理在限定沙箱中编写资产 → 目标模拟器加载 → 自动执行物理与机器人测试 → 独立计算重建保真度。三个任务覆盖不同尺度：房间由视频和尺寸锚点重建；物体由照片重建刚体或由图像、视频和材料描述重建软体；演示根据双视角视频恢复桌面并开环回放机器人日志。资产包含可见/碰撞几何、物理参数、关节、交互点和对象清单。清单将物体映射到刚体与抓取/把手位置。

评测先检查是否可无界面、无网络加载；再做 3 秒静止测试和抬高 5 cm 后释放的稳定性测试，检查穿透、有限状态、速度、碰撞体、质量、可动部件和清单映射。通过门槛后才进行交互：房间用固定控制器执行接近、接触、推动、开门、抓取、倾倒、导航和多步任务；对象做抓取、抬升 10 cm、释放；演示依次检查 M1 抓取位置与宽度、M2 对无关场景的接触力、M3 最终物体关系是否正确。外观指标包含 SSIM/PSNR/深度误差，几何指标包括点云 Chamfer 距离与 F-score；它们不替代就绪门槛。所有任务运行在两种模拟器，预算为 15、30 或 45 分钟。

#### 方法对比分析

RoboSimReady 不试图提供一种新的重建算法，而是固定输入和验收协议，让通用编码代理自行选择工具与建模方式。相比只看渲染/形状，它加入物理稳定、对象清单和机器人任务；相比单一场景基准，它覆盖房间、刚体、软体和演示回放，并支持两种模拟器。价值在于定位资产工程失败环节。

#### 实验分析（精简版）

六个代理在全部项目上评估，45 分钟时 MuJoCo 总体最高为 Claude Opus 5.5 的 43.4/100（95% 区间 40.5–46.5），Isaac Sim 最高为 42.3；与 GPT-6.1 Sol 的区间重叠。房间会话中只有 27% 通过就绪门槛，而通过者中仅 12% 能完成至少一半任务；可抓取 YCB 对象中 76% 达到就绪，但其中只有 56% 抓取成功。刻意损坏资产的控制实验大多按预期被识别；刚体控制 Isaac Sim 有一项漏检，说明协议仍有边界。难点在稳定物理、正确碰撞和可操作关节/抓取点。评测用脚本规划、辅助安装和开环回放，尚未验证策略收益或真实机器人迁移。

#### 实用指南

作者计划发布公开数据、评测器、控制程序和会话日志，私有集不公开。复现需准备两种模拟器资产规范、输入观察、参考标注、固定控制器与故障 twin。关键实现是对象/交互点清单、先测碰撞与动力学、保留失败原因。机器人 CI 可接入加载、静止、掉落和交互冒烟测试；自动驾驶仿真需改用传感器、交通参与者和闭环规划指标，本文未验证。

#### 总结

核心思想：先验明仿真可用，再评价外观

1. 输入视频、照片或演示，代理构建模拟器原生资产。
2. 自动检查加载、物理稳定、碰撞与对象清单。
3. 仅对合格资产测试抓取、操作或轨迹回放。
4. 单独报告外观/几何保真，按失败门槛诊断能力。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.00957v1)
- [arXiv](https://arxiv.org/abs/2612.00957v1)

---

<a id='2612.01086v1'></a>
## [Contact-WAM: Unifying Geometry and Touch in World Action Models](https://arxiv.org/abs/2612.01086v1)

**Authors:** Arman Akbari, Fan Zhang, Christopher Hazard, Haoming Li, Mahimana Bhatt, Cheng Fei, Yu Ding, Jian Zheng

**Published:** 2026-12-01

**Categories:** cs.RO, cs.CV

**Abstract:**

World action models learn how the world responds to a robot's motion by generating future observations together with actions. Most of them, however, predict only future camera images, while contact-rich manipulation also depends on the 3D geometry needed to align parts and on contact that only touch reveals. We present Contact-WAM, a 10.5B-parameter unified world action model that jointly predicts the future appearance, 3D geometry, semantic features and touch of a scene together with actions. To give touch its own capacity, a tactile expert is connected to a shared transformer through a Mixture of Transformers, and touch remains an optional input. To train it at scale, we curate visuotactile demonstrations from open-source datasets through our filtering pipeline, mid-train Contact-WAM on 1,354 hours of multi-embodiment data, and continue training it on contact-rich data with diverse tactile sensors. To reduce the latency of generating actions, Contact-WAM is trained with an ODE decoder that generates each action chunk in a single forward pass, 4.3x faster than few-step flow decoding. With a single checkpoint for all tasks, Contact-WAM reaches 90.3% on UniVTAC and 77.1% on OpenViTac, outperforming prior methods that train a separate policy for each task. On UniVTAC, the ODE decoder also raises success over flow decoding of the same model from 82.2% to 90.3%. In the real world, Contact-WAM succeeds in 90% of USB and 80% of Ethernet insertions against 23% and 13% for $π_{0.5}$, and removing touch lowers its success to 30% and 27%.

### 论文解读

#### 摘要翻译

接触操作需要三维几何对齐零件，也需要触觉判断是否卡住或就位。Contact-WAM 联合预测 RGB、点图、语义、触觉和动作，触觉输入可选。模型经 1,354 小时多机器人数据中训练及 88 小时接触数据继续训练；单次前向 ODE 解码器生成动作块，比十步 flow 解码快 4.3 倍。

#### 方法动机分析

视觉世界动作模型难以从遮挡图像推断精细几何，也看不到接触本身。已有方法多分别增加几何或触觉。作者假设两者互补：接近时靠几何对位，接触后靠触觉纠偏。为避免稀疏触觉干扰视觉表征，模型让触觉走独立专家。

#### 方法设计详解

输入是指令、RGB、本体状态、可选触觉，以及由图像得到的点图和 DINO 特征。模型联合生成视频、点图、语义、触觉未来和动作块，各流独立加噪，以 flow matching 训练；RGB 与点图 token 对齐，动作统一为末端位姿和夹爪开度。宽度 3072 的共享 Transformer 处理非触觉流，宽度 1024 的触觉专家处理触觉；各流先过五个私有层，再经 28 层联合注意力交互。观测不能读取含噪未来，且 15% 训练样本移除触觉。文本、视频、DINO 和触觉编码器被冻结。

常规 flow 解码要多次调用大模型。Contact-WAM 单次前向提取动作条件，再由宽度 512 的 ODE 解码器逐 tick 积分 32 步动作块；控制频率 30 Hz，每次执行前 8 步后重规划。训练保留动作的 flow-matching 目标。中训练数据缺深度，用 Depth Anything 3 估计点图，并以 41 类规则清理记录。

#### 方法对比分析

它比视觉模型多预测几何与触觉，也比直接融合触觉的方案保留更多专属容量。ODE 解码减少推理调用。随机挑选动作可读取的未来流，降低策略依赖单一预测目标的风险。与仅在执行时加入触觉相比，联合预测触觉未来也让模型学习动作造成的接触结果。点图是估计值，模型有 10.4B 可训练参数。

#### 实验分析（精简版）

单检查点在 UniVTAC 达 90.3%，高于 N0-TWAM 的 84.5%；OpenViTac 为 77.1%，高于 OpenVTLA 的 68.7%。UR5e 实机 USB/Ethernet 插入成功率为 90%/80%，同演示微调 π0.5 为 23%/13%；去掉触觉后降至 30%/27%。B300 上动作块耗时 0.31 秒，十步 flow 为 1.34 秒。实机仅一台机械臂、两种任务、每项 30 次；仿真对照多为逐任务策略，因此单检查点成绩是在任务共享上的优势，但跨机器人结论仍有限。50 个固定种子下的基准标准误约 1–2 个百分点，作者也在第二组种子上复核主要趋势。

#### 实用指南

训练使用 24 张 B300、batch 768、50,000 步中训练，再以 8 张 B300、batch 256 继续训练 8,000 步。实机 taxel 力被映射为 240×320 合成触觉图以复用编码器，并不复现凝胶物理响应。复现需多机器人触觉数据、点图生成和大模型算力。

#### 总结

核心思想：几何触觉共同建模

1. 多模态观察并预测未来。
2. 专家与共享主干融合信号。
3. 单次 ODE 解码动作并快速重规划。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.01086v1)
- [arXiv](https://arxiv.org/abs/2612.01086v1)

---

<a id='2612.01237v1'></a>
## [ShiftWM-Bench: Planning with Frozen Latent World Models under Hidden Within-Episode Dynamics Shifts](https://arxiv.org/abs/2612.01237v1)

**Authors:** Xu-Jing Ye, Yuan-Gen Wang

**Published:** 2026-12-01

**Categories:** cs.RO, cs.CV

**Abstract:**

Pretrained latent world models are typically evaluated under fixed within-episode dynamics, although changes during execution can invalidate the action-outcome relationships used for planning. We introduce ShiftWM-Bench, a benchmark of four task-specific, state-triggered dynamics changes in manipulation and navigation, with event timing and response parameters hidden from the planner. We study a planning stack with two complementary components and no test-time parameter updates. Proposal Shift combines latent retrieval, cross-entropy method (CEM) initialization, and reliability-weighted action-prior scoring to strengthen candidate search. Latent Belief Recovery infers a distribution over predefined response hypotheses from recent prediction-observation residuals, allocates candidate plans according to this distribution, and ranks them under the most probable hypothesis. The belief model is trained on nominal trajectories and synthetic response perturbations, without real shifted training trajectories. Across 300 scenarios per task and three planner seeds per scenario, Proposal Shift raises four-task mean success from 47.7% with native LeWM to 64.8%, and Recovery further raises it to 72.7%. Controlled post-trigger success gains are established on Cube under particular handoff protocols and control budgets; command-delay gains remain trajectory-dependent, and the current contact-friction approximation can degrade planning. These evaluations measure candidate-search improvements and conditional post-shift benefit separately, characterizing the operating boundary of the complete response-conditioned planner.

### 论文解读

#### 摘要翻译
冻结的潜在世界模型常在单回合动力学固定时评估，但执行中途变化会破坏规划依赖的动作—结果关系。ShiftWM-Bench在操作与导航中设置四种状态触发变化，事件时间和响应参数对规划器隐藏。作者提出检索增强的候选搜索及残差驱动的响应信念；测试时不更新模型参数。每任务300个场景、每场景三个种子，四任务平均成功率由原生LeWM的47.7%提高到Proposal的64.8%，再到Recovery的72.7%。触发后收益只在特定Cube交接协议和预算下明确，摩擦近似会损害规划。

#### 方法动机分析
全程成功混合了两种能力：找到会抵达变化状态的计划，以及变化后重新判断动作效果。由于事件由实际状态触发，单看成功率无法区分两者。作者假设变化可由有限响应类别描述，并可从近期预测误差辨认；这让冻结模型仍能条件化规划，但限制了集合外泛化。

#### 方法设计详解
输入为当前图像、目标图像、名义动作库及执行后的观测。第一步，潜在编码器表征起终图像，检索相似名义轨迹并取25步动作作为参考。第二步，Proposal Shift用该序列初始化CEM高斯分布，并将动作与参考序列的距离作为可靠度加权评分项；检索只引导候选，不强制回放。第三步，执行动作后，每五步比较观测潜在终点与各响应假设预测，形成相对残差。第四步，三个两层、每层128单元的MLP集成读取最近五个动作块的残差和有效位掩码，输出响应类别概率。第五步，Recovery按概率把每轮300个候选分到响应专属CEM分支，再在最可能类别下用统一归一化成本比较候选并重规划。响应算子随任务而异：缩放潜在变化、旋转动作映射或将延迟命令前置。信念网络仅由名义轨迹和合成扰动训练，使用AdamW、学习率1e-3、批量256、训练80轮；模型及参数在测试时冻结。

#### 方法对比分析
Native只用常规CEM；Proposal增加检索初始化和动作先验评分；Recovery再增加残差分类、分支分配和响应条件评分。与在线系统辨识不同，它不更新动力学模型，只在预设响应算子间选择。因此适用于响应家族可枚举的场景；若变化连续或组合，规划器可能只能在错误假设中搜索。

#### 实验分析（精简版）
Recovery四任务平均成功率72.7%，比样本预算覆盖的高迭代Proposal（66.4%）高6.28个百分点；但任务结果不一，Cube和TwoRoom改善，Reacher区间含零，PushT下降3.2点。Cube触发覆盖率从Native的7.0%升至Proposal的79.7%，说明全程提升部分来自更常抵达事件。共享前缀仅在特定Cube协议证实触发后收益；所有结果均为仿真。

#### 实用指南
主要设定为每回合最多50个控制步、每轮300候选、30轮CEM和10%精英；通常执行25步后重规划，信念每五步更新，但不打断缓存动作。Recovery求解约为Proposal的1.68–1.76倍。迁移时应分别测量事件覆盖与事件后控制，并为目标系统重新定义触发状态及响应假设。

#### 总结
核心思想：残差引导冻结模型重规划
1. 检索名义动作，初始化并引导CEM。
2. 用近期预测残差估计响应类别。
3. 按信念分配候选并条件评分。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.01237v1)
- [arXiv](https://arxiv.org/abs/2612.01237v1)

---

