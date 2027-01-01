time: 20270101

# Arxiv Computer Vision Papers - 2027-01-01

## Executive Summary

## 2027年1月1日 ArXiv 计算机视觉论文摘要

本期论文呈现出一个共同趋势：视觉研究正从单纯提升识别或生成指标，转向把视觉能力接入具身操作、持续记忆、空间推理和可验证执行。方法上，研究者一方面让模型利用更丰富的数据与共享表示，另一方面通过分层控制、候选排序和运行时监控处理部署中的可靠性问题。

### 主要进展

- **视觉与机器人操作结合更紧密。** WeaveWAM 将公开视频与机器人轨迹统一训练，以稀疏视觉目标支持实时闭环动作生成；RoGeTA 则把语言规划、导航和局部操作技能分层组合，并用数字孪生扩增示范。两者分别代表大规模动作模型与模块化机器人系统两条路线。
- **空间理解和长期视觉记忆受到关注。** Game as Environment 利用游戏世界生成带精确几何真值的空间问答数据；PEBA 用惊讶度触发场景记忆，并将场景语境与外观细节分开保存，面向长视频回访检索。
- **系统可靠性成为重要课题。** ChronoTube-4D 在候选截断前估计匹配质量，并借助轨迹记忆延续遮挡中的目标身份。DeSimplex 让安全自主栈在线检查学习策略动作是否可恢复。OpenMotion 则通过统一物理接口和任务定义改善腿式控制器的可比较性。
- **共享表示与计算效率持续探索。** BasisMerge 保护策略更新中的重要奇异子空间，以支持低秩策略持续合并；R-DiT 在扩散去噪过程中递归复用 Transformer 块；UniPR 将多模态内容写成可执行程序，试图减少不同输出之间的语义和时间不一致。

### 值得重点关注的论文

**WeaveWAM** 的亮点是把公开视频先验、机器人数据与动作条件下的未来视觉预测纳入同一训练框架，同时在执行时省去完整视频生成。论文报告了双臂仿真和真实机器人结果，但长程操作仍较脆弱，部分基准结果也有评测限制。

**PEBA** 在长间隔场景回访检索上报告了明显提升，并展示了记忆路由对视频分割系统的帮助。它提出的场景寄存器、惊讶度触发和多外观原型机制，适合关注在线视觉记忆的读者进一步研究。

**Game as Environment** 提供了可扩展的空间监督数据生成思路。游戏数据提升了多个空间基准表现，且与真实数据呈现互补性；其结果主要是离线评测，尚不能证明模型具备真实机器人交互能力。

**DeSimplex** 值得安全自主系统研究者细读：它以不确定性感知和有限步可恢复性决定何时允许学习策略执行。四旋翼实验中，碰撞或外部干预率从学习策略单独运行时的 35% 降到 5%，但安全栈单独运行仍实现了零碰撞，说明效率与安全之间的取舍需要结合任务判断。

### 新兴方向

值得继续观察的方向包括：用公开视频或程序化世界扩展具身训练数据；将稀疏目标、长期记忆和场景几何接入实时视觉系统；以显式程序或低秩子空间管理跨模态、跨任务的一致性；以及把不确定性估计、轨迹身份维护和恢复能力纳入部署时的决策环节。多篇论文也显示，仿真成绩、基准均分与实机可靠性之间仍有距离，任务覆盖和评测条件需要仔细核对。

### 建议阅读顺序

若时间有限，可先读 **WeaveWAM、PEBA、Game as Environment 和 DeSimplex**，分别了解视觉驱动机器人操作、流式场景记忆、空间数据扩增和运行时安全保障。研究腿式机器人评测可读 **OpenMotion**；关注策略持续学习可读 **BasisMerge**；关注生成模型计算设计可读 **R-DiT**。若重点是多模态内容一致性或真实环境长时序服务任务，再读 **UniPR** 与 **RoGeTA**。

---

## Table of Contents

1. [WeaveWAM: Weaving Public Human and Robotic Data into a Causal World Action Model](#2612.48085v1)
2. [ChronoTube-4D: Ray Localization and Pre-Selection Ranking for Sparse Multi-Camera 3D Detection](#2612.47779v1)
3. [BasisMerge: Continual Merging of Vision-Language-Action Policies with Protected Singular Subspaces](#2612.47872v1)
4. [OpenMotion: Open Infrastructure for Building and Benchmarking Legged Controllers](#2612.47947v1)
5. [DeSimplex: Uncertainty-Aware Runtime Assurance Architecture for Learning-Enabled Autonomy](#2612.47515v1)
6. [RoGeTA: A Hierarchical Real-to-Sim-to-Real Agentic AI Framework for General-Purpose Robotic Tasks](#2612.47917v1)
7. [Predictive Energy-Based Attractors for Open-Ended Streaming Visual Memory](#2612.47753v1)
8. [R-DiT: Recursive Diffusion Transformers](#2612.48479v1)
9. [Compiling Omni-Modality via Unified Programmatic Representation](#2612.48314v1)
10. [Game as Environment: Advancing Spatial Reasoning in VLMs with a 3D Open-World Game](#2612.47971v1)

---

## Papers

<a id='2612.48085v1'></a>
## [WeaveWAM: Weaving Public Human and Robotic Data into a Causal World Action Model](https://arxiv.org/abs/2612.48085v1)

**Authors:** Guanjie Chen, Runjia Qian, Zile Wang, Kai Zou, Jiaxing Li, Fan Wu, Yuhan Zhou, Boyi Jiang, Yunyi Li, Yuzhong Wu, Fan Xie, Yaokun Li, Xingyu Lai, Jihai Zhang, Zidong Wang, Ping Liu, Jingqi Tong, Yurong Mou, Zexiang Liu, Fei Kang, Mengyin An, Jiancheng He, Hua Xue, Bolun Wang, Yu Cheng, Yang Liu, Yaohui Wang, Yangguang Li

**Published:** 2026-12-30

**Categories:** cs.RO, cs.AI, cs.CV

**Abstract:**

Scaling generalist world action models (WAMs) has outgrown robot teleoperation alone, making public human, handheld, and robotic videos a compelling foundation. Yet weaving them faces moving head versus fixed robot cameras, unstructured narrations and articulated hands versus grippers and heterogeneous actions, and future-video latency before acting. We present WeaveWAM, a ~31B causal WAM pre-trained and mid-trained exclusively on publicly available open-source and open-access data, coupling a sparse video backbone with a compact action expert under asymmetric block-causal attention that separates self-generated visual goals from action-conditioned future dynamics for sparse goal reuse and video-free closed-loop updates. Anchored at the sequence origin without task duration upfront, this self-generated goal decouples horizon from refresh rate, unifying episode-terminal and periodic local guidance while staying robust to imperfect goals via noisy and dropout training. Across four stages, a curated data engine processes 60,000+ hours of egocentric video via camera-jump filtering, 3D hand-camera reconstruction, and VLM-audited anti-hindsight captions with radial tanh PRoPE, then bridges low-motion hands to grippers and unifies filtered robot logs into observed end-effector trajectories. Downstream, WeaveWAM reaches 96.37% on RoboTwin 2.0 (highest overall among baselines), 28.53% bare (31.48% with low-touch harnesses) in exploratory RoboDojo evaluation, and 90.0% / 80.0% real-world dual-arm success on one RTX 5090 under W4A16 (37.8 to 50.0 actions/s). Together, weaving public human and robotic data builds a scalable foundation for generalist manipulation without proprietary teleoperation fleets.

### 论文解读

#### 摘要翻译
WeaveWAM 探索如何将公开视频和机器人经验编织成世界动作模型。约 31B 参数的因果模型先学习第一视角人类操作，再逐步接入手套、仿真、UMI 与机器人轨迹。训练时联合学习视觉目标、动作和动作导致的未来变化；执行时复用视觉目标与实时观测，只生成动作，以缩短闭环推理。作者报告了双臂仿真、长程操作诊断和真实机器人结果。

#### 方法动机分析
遥操作采集昂贵、场景覆盖有限；公开视频更丰富，却有头戴相机运动、事后叙述、人手与夹爪形态不同等问题。逐步生成未来视频再求动作也会增加控制延迟。作者的核心假设是：先把几何、语言和动作接口对齐，公开视频学到的操作先验就能与机器人经验共同训练，并通过因果结构保留实时反馈。

#### 方法设计详解
模型由稀疏视频 MoE 和较小动作 MoT 构成，在 48 层共享注意力中处理指令、初始画面、历史、动作和后续视频。Stage 1 使用超过 60,000 小时公开视频，过滤突然相机跳变，重建双手与相机几何，构造 58 维双手运动目标。字幕以首帧为边界，记录左右手角色、动作过程和可见终态，经过事实审查以减少事后信息泄漏。块起点坐标分离腕部运动与头部相机运动；径向 tanh PRoPE 限制长距离位移引起的数值不稳。

之后将视觉目标 g 放在序列起点：动作依赖历史、指令和 g，未来视频依赖历史、g 与当前动作。注意力掩码不让动作读取未来视频，但允许未来视频读取动作，使模型学习动作如何改变场景。执行时从初始观测稀疏生成 g，当前相机画面写入 KV cache，动作专家多步生成 16 步动作块；控制期间跳过未来视频生成。目标训练混合常规噪声、低噪声和目标丢弃，增强对错误或遮挡目标的适应。

Stage 2 接入 27 个公开接口、约 12.84M 窗口，将人类指尖运动映射为夹爪开度；Stage 3 把 17 个机器人和 UMI 来源统一成每臂 10 维的观测末端轨迹。四阶段依次为人类视频预训练、跨具身预训练、EEF 中训练和仿真/实体后训练。连续目标用 rectified flow matching 训练；部署使用 W4A16 NVFP4，让视频专家主要负责目标生成和缓存预填充，后续积分步骤交给动作专家。

#### 方法对比分析
相较于先生成完整未来视频再反推动作，WeaveWAM 保留训练期的视觉动态预测，却用稀疏目标支持执行期高频反馈。与仅把目标图像作为动作输入的方案相比，它还显式训练未来视觉受动作条件约束。PRoPE 先补偿人类头动，再在固定相机机器人阶段移除。该设计适合视频推理成本高的操作任务；复杂长程任务仍可能需要额外子目标规划。

#### 实验分析（精简版）
RoboTwin 2.0 的 50 项任务、10,000 个不重叠测试 episode 上，整体成功率为 96.37%，高于 WorldBridge 的 96.23%；clean 与随机化场景分别为 96.68% 和 96.06%。RoboDojo 裸成功率 28.53%，轻量执行保护后 31.48%，但因使用补充内部示范且按测试集选择设置，只能作为探索性结果。真实双臂每项任务 20 次，成功率为 90% 和 80%；窄间隙接触与长程操作仍易失败。

#### 实用指南
复现需处理相机跳变、手部重建、字幕审查和跨来源动作归一化，并保留具身适配器。论文说明数据来源、损失和关键推理设置，但未明确承诺代码或权重公开。部署配置为 30 Hz、单张 RTX 5090、W4A16 NVFP4；每七个动作块刷新目标时报告 37.76 actions/s。迁移到移动机器人或驾驶感知还需重做传感器和动作接口、加入安全约束并进行实体验证，现有双臂结果不能直接证明迁移有效。

#### 总结
核心思想：稀疏视觉目标驱动因果闭环操作

1. 从公开视频提取几何、动作和可核验描述。
2. 对齐人手、夹爪与末端轨迹，学习目标和动作因果关系。
3. 稀疏刷新目标，用实时观测连续生成动作。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.48085v1)
- [arXiv](https://arxiv.org/abs/2612.48085v1)

---

<a id='2612.47779v1'></a>
## [ChronoTube-4D: Ray Localization and Pre-Selection Ranking for Sparse Multi-Camera 3D Detection](https://arxiv.org/abs/2612.47779v1)

**Authors:** Xiehe Huang, Jian Qin, Feng Ding, Donghao Zhang, Shan Tian

**Published:** 2026-12-30

**Categories:** cs.CV

**Abstract:**

A multi-camera detector can localize a car accurately and still discard that estimate in favor of a higher-scoring duplicate along the same viewing ray. We present ChronoTube-4D, an online 3D detector and tracker that uses sparse queries to estimate object depth, rank competing boxes and maintain identities across frames. We seed queries by adding a learned surface-to-center offset to the estimated surface depth. The decoder accounts for camera exposure times and compares overlapping views at seven positions along a ray to refine depth. Before selecting 300 query-class pairs, a learned head estimates how well each candidate will match an object at four distance thresholds. Gaussian transmittance provides a visibility cue for ranking the retained pairs. Across frames, the detector gives established tracks priority over nearby proposals and carries them through brief gaps in visibility. On nuScenes validation, enabling the learned match score on fixed candidates raises mAP from 48.76 to 49.86, with a 3.86-point gain in pedestrian AP. Track priority and persistence improve mAP across four configurations. At $256\times704$, YOLO26l reaches 50.48 mAP and 60.47 NDS at 158.3 GMACs per six-camera sweep. With ViT-L, single-pass inference reaches 59.46 mAP and 66.43 NDS on the test server using detector weights trained on 700 scenes. A separate ViT-L model achieves 60.14 AMOTA on validation without an external tracker. After supervised fine-tuning, ViT-L reaches 27.6 mAP on Argoverse 2 and 33.29 mAP on TruckDrive.

### 论文解读
#### 摘要翻译
ChronoTube-4D 是一种在线多相机 3D 检测与跟踪方法。它沿视线估计物体深度，在候选被截断前预测匹配质量，并在连续帧中维持身份。跨视角采样帮助修正深度；匹配头和可见性线索共同决定候选先后；轨迹优先级与短暂遮挡期间的保留策略则改善跨帧连续性。论文在 nuScenes、Argoverse 2 和 TruckDrive 上评估检测与跟踪。

#### 方法动机分析
一个目标可能对应多个沿同一相机射线的 3D 框。分数较高的框未必更接近真实中心；若它抢先被贪心匹配或挤进有限候选名额，定位更准的框就可能被丢弃。单纯扩大 NMS 区域不能修正错误排序。另一个痛点出现在遮挡后：新提案可能替换已有轨迹，连同运动历史和身份一起丢失。方法的核心假设是重叠相机的基线能提供额外深度证据，而邻近候选及历史轨迹可帮助判断哪个框值得保留。

#### 方法设计详解
输入是六路标定相机图像、曝光时间与自车位姿。图像特征位置先生成沿视线分布的稀疏 3D 查询：表面深度加预测厚度初始化中心，并辅以较远的遮挡后假设和静态锚点。五层解码器联合更新新查询和跨帧记忆；投影时按曝光时刻、自车运动和预测目标速度校正。随后在第二相机上沿同一射线的七个位置采样特征，以相似度预测米制径向位移，修正模糊深度。匹配头为四种距离阈值预测候选命中质量，训练时用一对一分配和难负样本排序，减少贪心访问顺序带来的偏差。推理先从全部查询—类别对中选出 300 个，再按分类分、匹配质量、定位质量及高斯透射率重排，最后进行圆形 BEV NMS。每帧还会优先保留活动轨迹、衰减保留短时不可见目标，并在新旧查询之间转交 ID。

#### 方法对比分析
常见稀疏检测器也会传播跨帧查询或调整定位质量；本质区别与创新贡献在于，ChronoTube-4D 把重复框比较放到候选截断之前，并让同一匹配因子影响入选与后续抑制顺序。沿射线的七点跨视角对照针对单目深度歧义；轨迹记忆则把遮挡处理并入检测器。它适合已有多相机标定、稳定时间戳和可复用历史特征的车载感知系统。相对只做 NMS 后校准，它能影响原本会被 top-K 丢弃的候选。

#### 实验分析（精简版）
在 nuScenes 验证集同一组缓存候选上，12 epoch 时加入匹配分数使 mAP 从 48.76 升至 49.86，行人 AP 增加 3.86 点；这是单次训练内的消融，尚未报告多次运行方差。固定权重下，轨迹优先与 coasting 在四种配置均提升 mAP，256×704 YOLO26l 从 49.68 升至 50.48。700 场景训练的 ViT-L 单流 test-server 为 59.46 mAP、66.43 NDS；更大骨干参考结果较高。跨数据集总分提升也有远距反例：TruckDrive 150–250 米上 ViT-L mAP 低于 YOLO26l。

#### 实用指南
论文未说明代码开放情况。复现时需准备标定、曝光时间戳、连续图像和自车位姿；训练可用 LiDAR 深度/厚度与教师模型监督，但推理不需 LiDAR。匹配头消融微调用 AdamW 训练 12 epoch，有效 batch size 64、基础学习率 6×10⁻⁵。历史窗口、相机同步及长距离分桶值得先核对；作者只给出估算 GMAC，没有端到端延迟，跨数据集参考的帧采样和划分也不完全一致。

#### 总结
核心思想：沿射线定位并提前比较候选
1. 多相机与历史特征生成稀疏 3D 查询。
2. 跨视角七点采样修正深度，匹配头在截断前筛选和排序。
3. 轨迹记忆延续短时遮挡中的对象身份。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.47779v1)
- [arXiv](https://arxiv.org/abs/2612.47779v1)

---

<a id='2612.47872v1'></a>
## [BasisMerge: Continual Merging of Vision-Language-Action Policies with Protected Singular Subspaces](https://arxiv.org/abs/2612.47872v1)

**Authors:** Weidong Wang, Yifan Han, Ruojiang Bai, Lu Yin, Hanqing Wang, Weiyu Guo, Qianyi Cai, Keyu Zhu, Weiqing Shen, Wenzhao Lian

**Published:** 2026-12-30

**Categories:** cs.RO, cs.LG

**Abstract:**

Merging multi-task vision-language-action (VLA) policies adapted from a common base lets a robot acquire new skills without jointly retraining its backbone on earlier demonstrations. Under a fixed rank budget, however, each new update can displace directions that earlier policies rely on. Even when a direction is preserved, the shared backbone's response along it may already differ from the response an earlier action head was trained to use. We propose BasisMerge, a framework that uses the accumulated update as the reference for merging and each source update as the reference for execution. During merging, BasisMerge protects the dominant left and right singular subspaces of the accumulated update. For these fixed subspaces, we derive the compatible residual that minimizes Frobenius reconstruction error within the remaining rank budget. To construct each execution branch, we use the source update's right singular vectors as input directions and retain the shared response wherever its weighted reconstruction cost is lower than the cost of suppressing it. A prototype router selects the resulting branch from the initial images and instruction. Extensive evaluations on LIBERO, LIBERO-Plus, RoboTwin 2.0, and real-world multi-task manipulation demonstrate that BasisMerge integrates skills into a shared weight update while maintaining strong performance across tasks, embodiments, and environments.

### 论文解读
#### 摘要翻译
BasisMerge 面向从共同基座逐批适配的视觉语言动作策略。在每层秩预算固定时，新更新可能挤掉旧策略依赖的方向；保留下方向也不代表共享骨干的响应仍适合旧动作头。方法在合并阶段保护累计更新的主导奇异子空间，在执行阶段依据每个来源更新的输入方向筛选共享响应，并用原型路由器从初始图像和指令选择分支。作者在仿真基准、跨机器人设置和 Franka 真机任务上进行了评估。

#### 方法动机分析
常见的相加后截断主要优化矩阵近似误差，不直接保护过去策略使用的响应；逐任务保存完整骨干又会重复占用模型。即使历史方向未被截断，更新后的表示仍可能和来源动作头不匹配。BasisMerge 的核心假设是：累计更新的主奇异方向可作历史重要性的代理，而来源更新的右奇异方向适合作为检查执行响应兼容性的坐标。前者服务持续合并，后者服务来源分支执行。

#### 方法设计详解
输入是共同预训练权重、当前累计低秩更新，以及一个新来源的 LoRA 更新。首先对累计更新做 SVD，按比例保护若干主导左右奇异子空间；把新更新投影到保护子空间的正交补，再与未保护历史相加，并在剩余秩预算中做截断 SVD。这样每轮合并都限制层更新秩，并精确保留指定子空间上的旧响应。实验设保护比例为 0.125，骨干层秩预算为 64，跨模态投影层为 128。

合并结束后，针对每个来源分解其更新。对来源的每个右奇异方向，分别计算关闭共享响应造成的来源信息损失，以及保留共享响应造成的重建误差；按阈值加权比较，决定该方向使用或抑制累计更新。所得方向投影与来源动作头和归一化统计组成执行分支。初始图像及指令经过冻结候选模型和注意力读出，得到查询后与来源原型比对；选择结果在一回合内缓存。主要实验阈值 λ=0.6。这个流程把模型合并、方向级兼容筛选和分支路由串联起来。

#### 方法对比分析
与直接相加再截断相比，BasisMerge 显式保留累计更新的主导方向，并只让新信息进入自由子空间；与逐参数的二值掩码相比，EM 在来源右奇异方向上选择整段响应，更贴合来源更新的重建目标。它仍保留来源动作模块，因而没有消除所有来源特定参数。方向门的元素数量明显减少，但双精度投影因子实际占用字节多于位打包的逐元素掩码。适用于共同基座、低秩更新且需逐批整合技能的策略；来源差异很大时仍可能需要私有动作层。

#### 实验分析（精简版）
LIBERO 给定正确来源时，BasisMerge+EM 平均成功率为 92.25%，KnOTS 为 91.00%。LIBERO-Plus 使用同一原型路由与合并权重控制执行掩码时，EM 为 65.19%，逐元素 TM 为 63.75%。在 Franka 真机八项任务中，EM 平均 75.00%，TIES 为 70.63%，未合并专家为 79.38%；抽屉任务一项提升、一项下降。实验覆盖多个基准与真机，但任务均来自来源专家训练范围，且真机结果并未全面超过单独专家。

#### 实用指南
复现需要保存共同基座、累计更新的低秩因子、每个来源更新与动作头，并按层设置秩预算；论文给出的起点是骨干秩 64、投影层秩 128、保护比例 0.125、方向阈值 0.6。原型路由器还需要带来源标签的演示观察，论文用 AdamW、批量 32、学习率 10⁻³ 训练读出器，并为每来源建立 32 个原型。迁移到新机器人时要重新评估动作头、归一化统计与来源路由；论文没有测量延迟和常驻内存，且未验证未见任务上的直接复用。文中提供项目网站，但本文信息不足以确认可用代码包或具体开源许可。

#### 总结
核心思想：保护历史方向，按源筛选响应
1. 将来源策略更新写成低秩矩阵。
2. 保护累计更新主子空间，在余量内吸收新更新。
3. 按来源输入方向重建分支，并由图像和指令路由。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.47872v1)
- [arXiv](https://arxiv.org/abs/2612.47872v1)

---

<a id='2612.47947v1'></a>
## [OpenMotion: Open Infrastructure for Building and Benchmarking Legged Controllers](https://arxiv.org/abs/2612.47947v1)

**Authors:** Philip Niu, Xiaofeng Han, Sylvie Pan, Yang Wang

**Published:** 2026-12-30

**Categories:** cs.RO

**Abstract:**

Choosing a controller for a legged robot requires knowing how it performs on the intended task. Comparing controllers is difficult when each study uses a different robot model, command interface or definition of success. We present OpenMotion, an open framework for building, reusing and evaluating legged controllers under common test conditions. For analytical feedback, model-based optimization, reinforcement learning and motion imitation, OpenMotion specifies what each controller observes and how its outputs drive the robot. These specifications let researchers exchange compatible controllers on the same robot, repeat trials from matched initial states and compare the resulting trajectories. We used OpenMotion to evaluate walking policies in 4,500 simulation trials across 6 tasks on 8 bipeds. On Unitree G1, two policies shared the same steering rule, yet the policy with the higher overall completion rate completed fewer trials on rough terrain. To identify training choices suited to different tasks, we varied the training budget and sensing for velocity control and the prediction horizon for whole-body tracking on G1. On a walking sequence, extending the policy horizon reduced the root mean square error in joint angles by 74.5%. From these comparisons we derived reference training configurations for velocity control and motion tracking. We reused the tracking configuration to train a separate policy for each of 6 motions, including turns, crouches and jogging, and G1 completed all test trials on each motion. These findings support selecting controllers by task and reusing training settings across motions.

### 论文解读

#### 摘要翻译
腿式机器人控制器是否合适，要看它在目标任务中的表现；但不同研究常使用不同机器人模型、指令接口和成功标准，结果难以直接比较。OpenMotion把模板反馈、模型优化、强化学习和动作模仿控制放进共同的物理接口与评测流程，使兼容控制器可以在同一机器人、相同初始状态和任务条件下运行。作者在八种双足机器人、六类任务和4500次仿真试验中比较控制器，并进一步考察训练预算、感知输入和预测时域。总体通过率高的策略仍可能在特定地形落后，选择应结合任务而非只看总分。

#### 方法动机分析
控制器评测容易把接口差异误当作算法差异：同一组数字可能代表关节绝对位置、相对站姿的偏移或力矩，关节顺序和控制周期也会改变实际动作。只统计机器人是否站立，还可能把“保持平衡但走偏”算成成功。论文的核心假设是，先把身体模型、观测、动作语义、时钟和成功条件写成明确契约，再匹配初始状态比较轨迹，才能分辨控制器本身与外层指令规则各自的作用。

#### 方法设计详解
OpenMotion由三个部分组成：Zoo登记机器人和控制方法；Infra负责适配、执行前检查、记录和重放；Study按统一任务与指标分析结果。控制器仍可使用各自算法，接口只规定它读什么、输出如何作用到机器人。标准观测包括具名关节状态、机身坐标系下的重力和速度、任务指令及元数据；适配器负责策略专属归一化和历史堆叠，并把输出解码成具名关节命令。运行层检查关节映射、单位、坐标系、驱动模式和整数物理子步，避免在第一步仿真前就带入静默错误。六层结构再把机器人、控制器、任务、训练、实验和资源发现分开维护。

任务速度与行程按机器人躯干高度进行弗劳德缩放。六项测试覆盖平地、坡道、台阶、粗糙地面、停走和侧向推力；每种配置用相同定义记录完成、跟踪误差、抗扰、计算时间和机械功，并保留失败试次。训练研究将速度策略训练步数设为20M或98.3M，并组合两类地形和两种感知输入；动作跟踪则用可微动力学模型展开未来动作，分别调整策略时域H与模型监督时域Hwm。

#### 方法对比分析
创新贡献是用同一物理契约连接不同范式、机器人和可重放评测，并保留各控制器内部设计。适用场景是腿式控制组件复用与成对比较；接口兼容不代表策略已能迁移到新身体。

#### 实验分析（精简版）
T1策略固定时，加入走廊转向引导后，六任务总完成数由开环的0/300升至245/300；这说明外层指令规则可显著改变完整部署的评分，但剩余失败仍集中在台阶。G1上的动作跟踪把策略时域从8步延至32步，关节RMSE由0.151降至0.038弧度，下降74.5%。这些结果来自仿真；整体通过率也不能代替逐地形选择，例如G1的Playground策略粗糙地面通过45/50，高于AGILE的13/50，尽管AGILE总通过数更高。

#### 实用指南
论文称核心库、机器人与方法目录、示例、训练配置及六任务材料已公开在[OpenMotion仓库](https://github.com/Philip-Niu/OpenMotion)；完整重跑还需另行取得机器人模型、策略权重和仿真环境。G1速度参考用98.3M步训练；跟踪参考采用H=32、Hwm=4、四步观测历史、均匀片段采样和广义坐标。迁移时先核对关节名称、执行器类型、控制频率和观测权限，再用匹配初态及独立测试种子验证；文中没有实体机器人验证。

#### 总结
核心思想：用物理契约统一控制器评测
1. 登记机器人、控制器和任务的输入输出约定。
2. 执行前检查语义与时钟，并记录可重放轨迹。
3. 在统一任务上比较结果，再按任务复用经验证的训练设置。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.47947v1)
- [arXiv](https://arxiv.org/abs/2612.47947v1)

---

<a id='2612.47515v1'></a>
## [DeSimplex: Uncertainty-Aware Runtime Assurance Architecture for Learning-Enabled Autonomy](https://arxiv.org/abs/2612.47515v1)

**Authors:** Ran Tao, Minkyung Kim, Xiangyu Zeng, Keisuke Ogawa, Henry Che, Shenlong Wang, Xiaofeng Wang, Naira Hovakimyan

**Published:** 2026-12-30

**Categories:** cs.RO

**Abstract:**

Learning-enabled autonomy achieves strong empirical performance but can violate safety constraints under uncertainty in real-world. We present Data-enabled Simplex (DeSimplex), a runtime assurance architecture that supervises a learned policy with an uncertainty-aware autonomy stack. Within this stack, chance-constrained planning accounts for perception uncertainty through a belief calibrated from data, while robust control handles bounded disturbances in the dynamics. Feasibility of the resulting optimization problem provides a safety certificate for the stack's next control input and defines the region in which the stack can take over. The decision logic allows the learned policy to operate beyond this conservative region when a safe return can be certified, and a safety margin governs when the policy may resume control after an intervention. Under the stated assumptions, we prove that DeSimplex preserves recoverability and satisfies a prescribed collision-risk bound at each step without requiring a safety proof for the learned policy. In simulation and hardware experiments on ground navigation, aerial navigation, and contact-rich manipulation, DeSimplex reduced the rate of collisions or external flight-safety interventions by 86-100% relative to the learned policy alone. Mean completion time on successful trials was 12-51% shorter than with the uncertainty-aware stack alone.

### 论文解读

#### 摘要翻译
学习自主系统在真实环境中会因感知不准、分布变化或动力学误差触发安全约束。DeSimplex 将追求任务性能的学习策略与考虑不确定性的安全自主栈并行运行，由监视器判断当前动作能否安全执行。论文在地面导航、空中导航和接触式操作的仿真及硬件实验中，报告相对单独学习策略减少碰撞或外部安全干预，并比单独安全栈更快完成成功试次。

#### 方法动机分析
学习策略难以仅凭训练表现证明部署时安全；若每一步都由保守备份接管，又会牺牲速度和任务效率。核心假设是：虽然学习策略内部不必可证明，但可以由另一个显式建模感知和动力学误差的栈，持续认证它的动作是否仍可恢复。这样安全边界由在线可行性和恢复能力决定。

#### 方法设计详解
输入包括机器人状态、传感器历史形成的障碍信念，以及 HPA 提出的动作。HAA 用障碍信念建立概率约束，用 Tube MPC 把有界动力学误差包进轨迹管，再收紧状态与控制约束、扩大障碍物边界。对预测时域内的碰撞事件施加联合风险上限 ε；优化有可行解即可为下一控制步提供证书。监视器进一步划分安全包络、有限步可恢复区和安全余量区：HPA 动作的所有有界扰动后继必须仍在可恢复区；否则先恢复到 HAA 可行区，再由 HAA 控制。系统进入足够深的安全余量区且新动作通过检查后才让 HPA 恢复。形式证明依赖静态障碍、校准信念、有界扰动、感知更新一致和 HAA 递归可行等条件。

#### 方法对比分析
与只检查控制约束或学习器置信度的安全过滤器相比，DeSimplex 将障碍感知不确定性、概率规划、鲁棒控制和运行时切换连成一个可恢复性判据。它的主要贡献是把有限步恢复证书用于自主栈层级的交权决策；学习栈可端到端，也可模块化，且无需自身安全证明。障碍、状态和动力学模型仍需依机器人任务定制。

#### 实验分析（精简版）
四旋翼硬件的 20 个匹配场景中，HPA-only 的碰撞或外部干预率为 35%，DeSimplex 为 5%，HAA-only 为 0%；DeSimplex 成功率为 95%，低于 HAA-only 的 100%。在成功试次上，DeSimplex 平均 24.6 秒完成，HAA-only 为 28.1 秒。地面仿真 70 个布局中，HPA-only 碰撞率为 12.9%，DeSimplex 无碰撞但有 4.3% 紧急停止。结果显示切换能兼顾效率与安全，但并未在每项实验中完全达到 HAA-only 的安全结果。

#### 实用指南
实现时先校准障碍误差并验证 Tube MPC 的扰动界，再针对平台近似计算可行区和恢复区。推理与规划方面，四旋翼实验让 HAA 与监视器以约 10 Hz 更新，并用 MPPI 采样规划；其他平台使用不同的占据图和清障规则。论文未提供 DeSimplex 独立代码仓库或完整复现包。迁移到移动机器人或自动驾驶时，应补充动态障碍预测、定位误差、实时求解失败和硬件停止机制。

#### 总结
核心思想：用可恢复性守护学习动作
1. 感知并校准障碍不确定性。
2. HAA 规划并给出安全可行证书。
3. 监视 HPA 动作，必要时恢复或接管。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.47515v1)
- [arXiv](https://arxiv.org/abs/2612.47515v1)

---

<a id='2612.47917v1'></a>
## [RoGeTA: A Hierarchical Real-to-Sim-to-Real Agentic AI Framework for General-Purpose Robotic Tasks](https://arxiv.org/abs/2612.47917v1)

**Authors:** Dooyeol Koh, Yeong Sang Park, Jieyeon Woo, Yerin Kim, Sungho Jung, Chang-Hyun Kim, Byungtae Ahn, Jae-Won Im, Jeong-Jung Kim

**Published:** 2026-12-30

**Categories:** cs.RO

**Abstract:**

Deploying general-purpose service robots in everyday environments requires solving diverse, long-horizon tasks reliably with practical amounts of demonstration data. Monolithic end-to-end policies struggle with long-horizon compounding errors, whereas purely symbolic pipelines lack perceptual and execution adaptability. We present RoGeTA(Robot General Task AI), a hierarchical Real-to-Sim-to-Real agentic AI framework that integrates task data acquisition, physics-based scene virtualization, and physically grounded execution. Rather than relying on a single end-to-end policy for every decision, RoGeTA combines large language and vision-language models (LLMs/VLMs) for high-level recognition, planning, and monitoring with a hybrid primitive skill library integrating conventional robotics (navigation, kinematics, motion planning) and vision-language-action, imitation, and reinforcement learning (VLA/IL/RL) policies, guarded by an agentic physical harness. Three core modules-Task Extraction, Scene Virtualization, and Task Execution-form a closed loop connecting a full-scale daily Living Lab with articulated, domain-randomized digital twins. In simulated mobile manipulation evaluations, hierarchical decomposition substantially outperforms end-to-end visuomotor policies in both reliability and execution efficiency, enabling even compact learned skills to succeed consistently. On a physical mobile bimanual manipulator in the Living Lab, the integrated system achieves over 90% success across table clearing and multi-stage long-horizon recycling and fetch-and-deliver tasks.

### 论文解读
#### 摘要翻译
RoGeTA 面向日常环境中的多样长时序服务任务，提出连接真实示范、物理数字孪生和机器人执行的分层框架。它用大语言及视觉语言模型识别意图、规划和监控，再由导航、运动规划与学习到的操作技能协作，并设置物理可行性检查和失败恢复。作者在仿真中报告层级方案可靠性和效率优于端到端策略，在实体移动双臂机器人上，桌面清理、回收与取送任务成功率超过九成。

#### 方法动机分析
日常任务同时包含跨房间移动、物体识别、双臂操作和多步顺序。单一视觉动作网络把这些尺度不同的决策混在一起，导航误差会一路传到抓取；纯符号程序又难应对物体外观、位置和接触变化。RoGeTA 的核心假设是把语义规划与可复用运动技能分层，并将真实部署场景建成数字孪生来扩增示范、提前筛除不可执行配置。这样既保留视觉适应能力，也让系统在执行前检查工作空间、抓取能力和路线。

#### 方法设计详解
输入是自然语言指令、语义地图、机器人状态及多视角 RGB-D 观测。Task Extraction 用全身遥操作和移动手持设备采集演示；Scene Virtualization 从真实空间扫描建立含关节家具、物理参数和传感器视角的孪生，并随机化纹理、灯光、物体位姿和动力学。训练先扩增仿真演示，再做模仿学习，可选特权强化学习，随后混合真实与模拟数据训练，并可用真实交互继续微调。

执行时，高层 LLM/VLM 将指令转成技能序列；实体 harness 检查可达性与夹爪限制，可补充导航、选择左右臂或拒绝任务。低层技能库结合传统导航、逆运动学、避碰规划和学习到的局部操作。左右手持物记忆用于避免双重占用；监控器综合接触信号、动作后条件及视觉进度，失败时先恢复，仍失败则重规划。策略输入为三个 120×212 RGB 视流、本体状态和指令；预测 40 步动作块并执行 10 步。作者在 RTX 5080 Mobile 上本地运行 Gemma 或 Qwen 系列模型进行规划、识别和进度监测。

#### 方法对比分析
RoGeTA 的重点不是扩大单个端到端模型，而是把房间级导航和局部抓取拆给不同控制模块，并让高层组合技能。相比纯符号流水线，学习技能能处理视觉变化；相比单一 VLA，传统模块承担地图导航，物理 harness 可在动作落地前拒绝或修正计划。可迁移贡献是分层接口、场景匹配的仿真和执行监控，适合技能可被明确封装的移动操作任务。

#### 实验分析（精简版）
洗衣机取香蕉仿真中，每种策略测试 10 次：π0.5、GR00T N1.7 与 DiT 端到端均为 0/10；加入常规导航和局部学习抓取后，三者均为 10/10。层级方案平均步数分别为 289、237、206，DiT 比 GR00T 少 13.1%。实体实验报告桌面清理及多阶段回收、取送任务成功率超过 90%，但未给出试验数量。仿真对照支持分层设计，当前证据仍受单一仿真任务和实体实验统计细节有限的约束。

#### 实用指南
复现需准备目标场景地图、相机与深度标定、关节家具孪生，以及导航、抓取和恢复技能；跨遥操作设备和机器人本体还需动作重定向。作者称已有部分演示数据及虚拟环境发布，但正文未列完整代码入口和训练超参数。迁移到其他平台时，应先检查技能前后条件、可达性与接触监控，再逐步扩充变形物体和未建图空间能力。

#### 总结
核心思想：规划与操作分层协作
1. 采集目标场景示范并构建数字孪生。
2. 扩增数据、训练可复用的局部技能。
3. 规划器组合技能，安全检查、监控并恢复。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.47917v1)
- [arXiv](https://arxiv.org/abs/2612.47917v1)

---

<a id='2612.47753v1'></a>
## [Predictive Energy-Based Attractors for Open-Ended Streaming Visual Memory](https://arxiv.org/abs/2612.47753v1)

**Authors:** Qing Su, Jiaxin Yuan, Shihao Ji

**Published:** 2026-12-30

**Categories:** cs.CV, cs.AI, cs.LG, cs.RO

**Abstract:**

Long-horizon perception from monocular RGB streams requires organizing observations online into persistent, content-addressable scene memories--without 3D sensors, camera pose, segmentation masks, or a preset scene count. Existing memory mechanisms face three structural bottlenecks: (i) competitive slot models fix the slot count under zero-sum softmax, diluting co-visible scenes and preventing quiescence on unseen places; (ii) flat key-value and Hopfield stores grow linearly as $O(T)$ without scene-level grouping or explaining away shared objects across scenes; and (iii) binding distinct co-occurring landmarks into a shared representation averages retrieved features into blurred "feature soup." We introduce Predictive Energy-Based Attractors (PEBA), an $O(1)$-state streaming visual memory atop frozen backbone patches. Online, PEBA infers non-exclusive scene activations via gradient-free, closed-form relaxation of a Noisy-OR Predictive Energy and spawns new scene registers when unexplained visual surprise remains high. By decoupling learned contextual place keys and foreground weights from frozen appearance values, PEBA routes memory writes across multi-facet registers by visual similarity--preventing feature soup while waking dormant memories across long excursions--and trains its lightweight adapter self-supervised across video streams. Across indoor (ScanNet, HM3D, ScanNet++), egocentric (EPIC-KITCHENS), and urban driving (KITTI) streams, diverse frozen visual backbones, and plug-and-play memory routing for SAM 2.1 and StreamVGGT, PEBA consistently improves long-horizon revisit recall and downstream tracking and 3D consistency.

### 论文解读

#### 摘要翻译
本文提出 PEBA：从单目 RGB 视频在线形成可按内容寻址的场景记忆，不依赖深度、相机位姿、分割标注，也不预设场景数。它用非互斥激活与惊讶度触发新记忆，并把场景语境和外观细节分开保存。在室内、第一人称厨房和城市驾驶序列上，作者报告其改善了长间隔回访检索，并能为视频分割和流式三维模型提供记忆路由。

#### 方法动机分析
长视频记忆有三类困难：固定槽位遇到新地点也被迫分配激活，多个同屏场景互相稀释；逐帧键值库随时间增长，缺少场景级组织；把同一地点的不同物体平均进一个向量，会让物体外观变模糊。PEBA 的核心假设是：每个场景可作为一个独立解释原因，当前帧未被解释的部分能衡量新颖性；同一地点的语境线索可以共享，而外观原型必须按相似度分别保存。

#### 方法设计详解
输入是冻结视觉骨干提取的图像 patch。默认将每帧表示成 8×12 共 96 个 DINOv2 patch；轻量 Transformer 适配器从 patch 和二维布局产生场景键及显著性，在线稀有度权重再压低墙面、地面等常见背景。每个 patch 的外观值仍保持冻结，供检索使用。

记忆由场景寄存器组成，每个寄存器容纳多个外观 facet。键与已存场景匹配得到 patch 共振度，系统以 Noisy-OR 计算未解释比例，并最小化该惊讶度、稀疏惩罚和二次阻尼的和。逐坐标闭式更新让已解释的共享物体不再唤醒相似场景，同时允许所有寄存器都保持静默。若剩余惊讶度超过阈值，就创建一个新寄存器；只更新当前激活场景的 facet，并按冻结外观值相似度分配写入，避免不同物体被键空间压成同一原型。查询时在全部 facet 上统一归一化权重，再以 Noisy-OR 汇总检索结果。

在线推理不做梯度下降；每帧进行 5 轮松弛。默认上限是 32 个寄存器、每个 64 个 facet。离线适配器使用无标注视频做跨流对比学习：训练批次含 4 条互不重叠环境的流，截断反向传播窗口为 32 帧，训练 3 轮并按自监督损失选检查点。

#### 方法对比分析
与固定槽位相比，PEBA 不要求激活和为 1，因而能表达“都不是”和多个场景共存；与平铺 Hopfield 库相比，它通过寄存器解释掉共享证据，并把场景分组；与单向量记忆相比，多 facet 外观写入减少特征混合。其创新重点是把非互斥 Noisy-OR 场景推断、惊讶度出生和外观锚定写入组合成有界在线状态。它适合长序列回访检索及既有视频或三维模型的记忆筛选，不等同于完整建图或物体跟踪系统。

#### 实验分析（精简版）
在未参与训练的 ScanNet 测试流上，Dormant Recall@10 为 0.673，对比平铺 Modern Hopfield 的 0.491；至少间隔 150 帧的回访召回为 0.562，对比 0.375。HM3D 多房间测试的 Dormant Recall@10 为 0.348，对比 0.218。实验还覆盖 49 个 ScanNet++ 场景、五种冻结骨干、EPIC-KITCHENS 与 KITTI。接入 SAM 2.1 时，阈值 0.15 的寄存器门控将多房间 hijack 从 826 降到 130、帧耗时从 760 ms 降到 242 ms；作者同时指出急转视角会有短暂唤醒延迟。室内训练的显著性门控在第一人称视频上会低估手和器具，且寄存器上限可能限制超长路线粒度。

#### 实用指南
论文给出了关键训练设定：72 条 HM3D 训练漫游、约 3.6 万帧，AdamW 学习率由 1.5×10⁻⁴ 衰减至 10⁻⁵。作者未说明代码是否公开。复现时应先固定 patch 骨干、网格和匹配阈值，再核对回访掩码、跨环境负样本及空间隔离划分；只比较短片段聚类不足以检验其主张。迁移到机器人或自动驾驶可把寄存器作为导航或三维系统的回访锚点，这属于基于论文接口的推断；动态人物和物体变化仍需专门训练与验证。

#### 总结
核心思想：用惊讶度管理可唤醒场景记忆
1. 冻结视觉编码器，把视频帧变成带语境键、显著性和外观值的 patch。
2. 用 Noisy-OR 解释当前画面，静默旧场景，并在剩余惊讶度高时新建寄存器。
3. 按外观写入多个 facet，再用场景激活路由下游检索与模型记忆。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.47753v1)
- [arXiv](https://arxiv.org/abs/2612.47753v1)

---

<a id='2612.48479v1'></a>
## [R-DiT: Recursive Diffusion Transformers](https://arxiv.org/abs/2612.48479v1)

**Authors:** Hojung Jung, Youngrok Park, Sihyun Yu, Jaehyeong Jo, Sangwon Jang, Juhyeong Kim, Sangmin Bae, Se-Young Yun

**Published:** 2026-12-30

**Categories:** cs.CV

**Abstract:**

Diffusion models have primarily scaled along two axes: increasing the number of model estimations and increasing the capacity of the denoiser. The former exhibits diminishing returns as sampling depth grows, while the latter improves generation at the cost of increasingly large parameter and memory footprints. We introduce Recursive Diffusion Transformer (R-DiT), which introduces recursion depth as an additional compute-scaling axis. R-DiT repeatedly refines its hidden representation through shared Transformer blocks, increasing within-step computational depth without a proportional increase in the number of unique parameters. To make shared computation effective, we introduce recursion modulation, which conditions the denoiser jointly on diffusion time and recursion time. We further propose time-adaptive recursion, allocating different amounts of recursive computation across the denoising trajectory under a fixed compute budget. Remarkably, R-DiT achieves FIDs of 2.25 and 1.65 with only one and three Transformer blocks, respectively, on ImageNet $256\times256$. For text-to-image generation, scaling recursion within a single multimodal Transformer block improves GenEval from 13.46 to 81.12. Across image, language, and molecular diffusion, R-DiT consistently improves the quality-compute-parameter trade-off.

### 论文解读

#### 摘要翻译
扩散模型通常通过增加去噪次数或扩大去噪器来提升生成质量：前者收益会递减，后者带来更多参数和显存。R-DiT提出递归深度这一计算轴，在一次去噪调用中反复使用共享Transformer块精炼隐表示；它以扩散时间和递归轮次共同调制共享计算，并按去噪阶段分配递归次数。在图像、文本和分子扩散任务中，作者报告其质量、计算量与参数量折衷更好。

#### 方法动机分析
增加采样步数不一定继续改善样本，扩大网络深度则把计算与独立参数绑在一起。作者希望在每个噪声时刻投入更深的内部处理，同时控制参数与内存增长。核心假设是去噪器的中间隐状态仍含有可利用的信息，而且每一轮递归的职责会随噪声水平和精炼进度改变；因此简单重复同一变换不够，需要显式告知模型当前处于哪个扩散时刻、哪一轮递归。

#### 方法设计详解
输入噪声潜变量先做patch嵌入，再进入由L个共享Transformer块构成的骨干。在固定扩散时刻t内，模型运行R轮；每轮用(t,r)的二维时间嵌入和类别条件调制块，使共享参数能执行阶段不同的精炼。首轮建立隐状态，后续轮次产生候选残差，经条件控制器调整后乘以sigmoid门，再加回持久隐状态：直观上是“保留已有表示，只写入本轮认为有用的改动”。预测头只在最后一轮把状态映射回去噪目标，训练损失也只监督最终预测。时间自适应递归令早期噪声阶段少算、后期低噪声阶段多算；其线性深度表从平均深度的一半增至一点五倍，并取整保持整条轨迹总轮数不变。主图像配置训练80,000步、全局batch 1,024，评估使用50,000个生成样本。

#### 方法对比分析
标准DiT通过增加采样步数T或独立层数L增加计算；R-DiT在固定噪声水平内增加共享块的重复次数R，参数量不随R同比增长。相对ELT，R-DiT给每轮加入递归索引条件、门控持久状态，并只监督最终预测；ELT也训练中间循环预测。本质区别在于计算发生的位置：递归适合参数或显存紧张、仍有额外顺序计算预算的生成任务，不能消除额外计算本身。

#### 实验分析（精简版）
ImageNet 256×256中，7层基线有173M参数、FID为4.18；平均递归深度4时，FID降至2.55、参数为186M、实测推理计算约24.5 TFLOPs。28层模型在相近计算下FID为2.47，但有674M参数。单层模型在80K更新下递归深度从1增至24，FID由79.60降至5.67。文本到图像的GenEval由13.46升至81.12；MOSES分子有效率由56.0%升至95.4%。这些结果跨多个任务，但更大规模尚未充分检验；文本到图像比较也让自适应模型使用了更多计算。

#### 实用指南
论文首页列出GitHub代码仓库`github.com/cosmosjhj/R-DiT`。复现主图像实验需固定VAE、采样器和CFG，再比较T、L、R；报告FID时同时记录唯一参数、FLOPs、显存与延迟。作者的VA-VAE设置用AdamW学习率2×10⁻⁴、全局batch 1,024、BF16和EMA。递归会增加顺序执行，实际速度取决于硬件、批大小和检查点策略。迁移到机器人或自动驾驶的生成式预测模块是可检验的架构设想，论文没有闭环控制或实机证据。

#### 总结
核心思想：共享骨干递归加深去噪
1. 将噪声输入编码成初始隐状态。
2. 用扩散时刻与递归轮次条件化共享块，门控写入每轮残差。
3. 按去噪阶段分配轮数，最终状态生成预测并计算损失。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.48479v1)
- [arXiv](https://arxiv.org/abs/2612.48479v1)

---

<a id='2612.48314v1'></a>
## [Compiling Omni-Modality via Unified Programmatic Representation](https://arxiv.org/abs/2612.48314v1)

**Authors:** Yanlin Li, Hongzhan Lin, Meng Luo, Mong-Li Lee, Wynne Hsu

**Published:** 2026-12-30

**Categories:** cs.CV, cs.CL, cs.MM

**Abstract:**

Multimodal large language models are moving toward omni-modality, where a system comprehends and generates content across arbitrary combinations of modalities. This requires understanding and generation to work in synergy, so that content inferred from the inputs carries over into every output. However, unified models leave the two semantically misaligned, while agentic systems connect them through prompts whose unspecified details are sampled from each generator's learned distribution. To fill the gap, we introduce UniPR, a Unified Programmatic Representation that expresses omni-modal content as one executable program shared by understanding and generation. Its declarative layer specifies facts, entities, relations and timed events, which its realization layer renders in each modality through code. We build a training-free system that decompiles inputs into the program, compiles it into omni-modal outputs and revises it across turns with one pretrained multimodal model. Experiments show that UniPR matches systems with dedicated generative models in semantic quality, achieves stronger synergy than existing unified models and preserves content across modalities, turns, inputs and time. Overall, executable programs serve as a unified representation for omni-modality and make multimodal generation transparent, controllable and editable. The project website is https://Omni-Galaxies.github.io/UniPR

### 论文解读

#### 摘要翻译
论文提出 UniPR：把多模态输入中理解到的事实、对象、关系和时间写进一个可执行程序，再由这份程序统一生成文字、图像、视频、声音、文档及三维内容。作者报告，它在语义质量上接近使用专用生成器的系统，并改善跨模态、跨轮次和随时间变化内容的一致性。

#### 方法动机分析
共享骨干把理解与生成交给同一网络，却把中间语义藏在难以检查的特征里；代理系统虽能调度专用生成器，自然语言提示仍留有大量未指定细节，各生成器可能各自补全。由此出现数量、位置、事件时刻不一致。论文的驱动力是让理解结果能直接约束每种输出；核心假设是，同一组显式事实与事件若同时驱动文字和媒体实现，就能减少各模态独立生成造成的偏差。

#### 方法设计详解
UniPR 把程序分为声明层、实现层和有序输出项。声明层保存事实、实体属性、关系及共享时钟上的事件；实现层用代码描述场景、声音和版面。流程先读取输入并建立实体与事件，再按问题抽取准确数量或读数；接着规划答案，将媒体占位符和事实写入程序；最后由文字模板、场景渲染、声音合成和文档排版从同一声明派生输出。视频使用八个等间隔关键帧跟踪实体，事件时刻可在 0.3 秒范围内对齐声音起点或运动峰值。编译器先生成低分辨率预览并给出运行、数量、关系和同步诊断，模型据此提出局部代码补丁，最多审阅五轮后完成渲染。后续指令修改已有程序中相关声明和代码，保留其余内容。系统不做任务专属微调；预训练多模态模型负责读、写、审阅，Blender、绘图/网页代码、LaTeX 和声音工具执行程序。

#### 方法对比分析
与端到端统一模型的隐式潜变量相比，UniPR 把共享语义写成可读变量，便于定位和编辑；与代理系统分别向生成器发送提示相比，它把约束落实为共享事实和可执行渲染逻辑。其贡献是统一内容表示和实现过程，而非提出新的多模态骨干。它适合数量、几何关系、事件时间或多轮修改必须跨输出一致的任务；对难以用程序表达的自然形态和含糊输入，显式代码仍受感知与建模能力限制。

#### 实验分析（精简版）
在 RealUnify 的 Stepwise 设置中，UniPR 总准确率为 84.6%，高于 GPT-6.2 Sol 加 Nano Banana 3 的 79.3%。在 UniM-90 上，Gemini 4 Neon 版相对 SQCS 为 80.7，略高于同表 Omni-IO 的 79.9，但 ICS 为 89.4，低于 Omni-IO 的 91.7，说明优势不是所有指标通吃。定向多米诺测试中，请求数为 6 至 48 时 UniPR 计数误差为零，四个神经视频生成器在 48 个请求时为 37%–66%。这些结果支持程序化一致性；基准覆盖和案例测试仍不能证明开放环境部署效果。

#### 实用指南
论文列有项目网站，但 PDF 没有足够信息确认代码仓库及许可。复现需预训练多模态模型、Python 程序生成、Blender 场景渲染、排版和声音工具；默认最多五轮审阅，图像长边 512 像素，视频 854×480、24 fps，音频 48 kHz。迁移时应先把关键对象、关系、数量和事件定义成共享状态，并分别核对读取误差与渲染误差；机器人或自动驾驶可借鉴这种表示来同步解释、地图和仿真输出，但属于待验证的迁移推断。

#### 总结
核心思想：让多模态共享可执行事实

1. 从输入提取实体、关系、数量和时间。
2. 把答案计划写成声明与渲染代码。
3. 编译成多种输出，并用诊断修补程序。
4. 后续修改只更新相关部分并重新生成。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.48314v1)
- [arXiv](https://arxiv.org/abs/2612.48314v1)

---

<a id='2612.47971v1'></a>
## [Game as Environment: Advancing Spatial Reasoning in VLMs with a 3D Open-World Game](https://arxiv.org/abs/2612.47971v1)

**Authors:** Zecong Tang, Qing Zong, Junhao Shen, Haoran Li, Li Luo, Xingjian Ran, Guozheng Li, Yue Guo, Zhanqiu Zhang, Yiwen Guo, Bo Dai

**Published:** 2026-12-30

**Categories:** cs.CV

**Abstract:**

Spatial reasoning is essential for vision-language models (VLMs) in 3D scene understanding and embodied interaction, yet scalable data with exact 3D ground truth and diverse geometry remains scarce. Unlike costly real-world captures and bounded or slow 3D simulators, 3D open-world games offer deterministic geometry and expandable indoor-outdoor worlds via fast, low-cost rendering. We introduce Game as Environment to test whether a low-photorealism game can advance real-world spatial reasoning and complement real and simulated data. Our lightweight, CPU-only Minecraft data engine integrates procedural 3D world construction, exact geometry and visibility extraction, spatial VQA synthesis, and verification and quality control. On six benchmarks, 500K game examples lift 7B/8B VLMs by 12.8-15.5 percentage points without regression, beating untuned models up to 72B and matched-backbone specialists on average. Accuracy scales log-linearly from 10K to 500K examples, with larger backbones yielding steeper slopes and stronger transfer even at similar in-domain fit. Ablations show transfer relies primarily on coarse 3D scene layout, occlusion structure, and multi-view geometry rather than texture, requiring two-stage anti-shortcut control and a frozen visual front end to avoid domain drift. In joint training, game data acts as a geometric multiplier alongside retained real images, raising MindCube to 85.0%, and adds scene diversity to overcome indoor-simulator overfitting, reaching 83.7% on SAT-Real. These results establish Game as Environment as a verifiable, scalable, and complementary paradigm for VLM spatial reasoning.

### 论文解读

#### 摘要翻译
空间推理关系到VLM理解三维场景和参与具身交互，但兼具准确3D真值与丰富几何变化的大规模数据很少。真实采集昂贵，常见模拟器场景有限或渲染较慢。作者提出把Minecraft开放世界用作空间数据引擎：在CPU上生成程序化世界，读取精确几何和可见性，合成空间问答并筛查质量。用50万条游戏样本训练后，模型在六个空间基准上明显提升；真实图像和室内模拟数据实验还显示，游戏监督可补充多视角几何覆盖。

#### 方法动机分析
现有真实数据保留真实外观，却难以持续获得无噪声的深度、物体朝向和跨视角对应；室内模拟器可控，但封闭房间和有限资产容易造成几何分布偏窄。作者假设迁移的关键是场景布局、遮挡和多视角几何关系，而非纹理逼真度。开放世界游戏兼具可查询状态、快速渲染和可扩展地形，因此能低成本反复生成带精确标签的监督。

#### 方法设计详解
输入到输出的流程是“种子与任务设定→三维世界及相机帧→精确几何和可见性→空间问答→筛查后的训练样本”。引擎先按独立种子生成地形、室内外结构和体素物体，再用任务程序布置相机，采集单图、多视图或动作前后帧。随后读取实际体素网格，以3D DDA射线遍历记录每个像素的首个命中实例和轴向深度；结合物体完整投影与可见区域，求遮挡比例、可见框和朝向可读性。系统生成四类问答：空间关系与朝向、深度/定位/可见性、多视图透视、运动与反事实动作。名称有歧义时改用材质或视觉标记，并过滤模糊几何。质量控制包含可见度与亮度检查、去重、答案均衡、对象词去偏和不看图的文本捷径审计。训练时冻结视觉编码器和多模态投影器，只微调语言骨干一轮，默认保留640×360原图。

#### 方法对比分析
相较真实采集，它提供更便宜、可复查的几何真值；相较封闭室内模拟器，它扩展到室内外与跨空间布局；相较从图像估计深度或伪标签，它直接从游戏状态取几何。其贡献不在更逼真的渲染，而在把体素状态、像素可见性、问答生成和反捷径控制连成数据流程。适用范围主要是相对几何、视角变换和多帧空间推理，不能据此推断已具备真实机器人交互能力。

#### 实验分析（精简版）
在六基准平均准确率上，Qwen2.5-VL-7B由48.9%升至64.4%（+15.5个百分点），Qwen3-VL-8B由52.6%升至65.4%（+12.8个百分点），两者各项均无回退。MindCube保留Real-10K再加Game-100K达到85.0%，高于Real-10K的78.3%；SAT全量混合使SAT-Real达到83.7%，而SAT-166K单独为67.3%。这些结果支持互补性，但实验是离线VLM基准评估，并未验证机器人实机或主动感知。

#### 实用指南
论文列出项目页 https://github.com/zecongtang0410/Game-as-Environment；完整代码、生成器和训练配置是否均可直接复现，应以项目页实际内容为准。复现重点是保持按世界隔离的数据划分、冻结视觉前端、使用原生分辨率，并实现两阶段去捷径审计。迁移到机器人或自动驾驶时，可将相对几何和视点监督作为补充，再用真实传感器标定与交互数据校准；这是迁移设想，论文没有给出实机证据。

#### 总结
核心思想：游戏生成可验证几何监督

1. 程序化构造多样三维世界与视点。
2. 从体素状态计算可见性并生成空间问答。
3. 控制文本捷径后微调模型，以真实基准检验迁移。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.47971v1)
- [arXiv](https://arxiv.org/abs/2612.47971v1)

---

