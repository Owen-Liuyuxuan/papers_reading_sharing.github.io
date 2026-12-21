time: 20261221

# Arxiv Computer Vision Papers - 2026-12-21

## Executive Summary

## 计算机视觉论文执行摘要（2026-12-21）

这批论文呈现出一个共同趋势：研究者正把视觉模型从“识别当前画面”扩展到“预测世界如何变化”，并让预测结果直接服务于机器人动作、三维重建或协同感知。方法上，论文不只追求更大的模型，也在探索更有针对性的监督信号、几何约束和计算管理策略。

**主要主题与趋势**

- **预测未来以改善行动。** Drift-WAM、DexPrism 和 EventVLA 分别利用未来视觉特征、特权信息蒸馏和交互事件位置，帮助策略生成更合适的动作；Masked Video-Action Prediction 则尝试用同一模型兼顾未来预测、动作反演与规划。这些工作共同表明，未来信息可以作为训练监督，部署时再移除额外分支或切换预测目标。
- **几何成为稳健表征的核心。** GeoFirst 用未来深度预测和跨视角一致性塑造操控特征；ViRaD 先用度量深度筛选相机与雷达的可靠对应，再蒸馏视觉语义；C4RT 从像素射线补全可见与隐藏表面，并追踪其运动。它们都在减少对外观纹理的依赖，但仍受深度质量、相机标定或隐藏几何不确定性的影响。
- **效率问题从推理扩展到记忆管理。** Drift-WAM 把动作生成压缩到一步；SampleVGGT 通过均衡采样和动态锚点控制长视频几何模型的缓存；CoWM-Forecast 则将占用信息编码成紧凑索引以供车辆间传输。效率优化开始涉及动作采样、长时记忆和通信表示等不同环节。
- **数字孪生走向可交互预测。** Memento 将稳定材料属性与每次交互的初态、载荷分开建模，并让渲染表面随物理状态变化，为柔性物体操作提供了更具体的预测基础。

**值得重点关注的论文**

- **Drift-WAM**：直接针对机器人策略的实际瓶颈——动作生成延迟。其一步模型在 RoboTwin 2.0 上接近十步基线的成功率，同时报告更低延迟；逐动作分量的漂移目标也针对多峰动作分布设计。实机结果积极，但覆盖的任务与机械臂范围有限。
- **GeoFirst**：几何优先训练在 LIBERO Plus 上带来明显提升，并以课程式训练支持“先学几何、再联合学动作”的设计。跨基准表现并不一致，适合关注几何鲁棒性及其边界的读者。
- **C4RT**：把完整形状生成、像素对齐的多层表面查询和点运动追踪整合进一个潜表示框架，在多个动态几何基准上取得较好结果。其主要限制是推理开销较大，且户外表现较弱。
- **SampleVGGT**：提出无需训练的长时 KV 缓存管理策略，覆盖重建、深度与相机轨迹等任务，并在另一几何主干上展示了可复用性。对在线三维感知和长视频建模尤其值得细读。
- **Memento**：通过分离材料与交互状态改善形变物体预测，并在机械臂操作实验中展示应用价值。它提供了连接物理建模、可微渲染与机器人操作的一条清晰路线。

**新兴研究方向**

未来监督正从“预测下一帧”扩展为更有任务结构的信息：未来潜变量、动作速度修正、交互事件位置和未来度量深度。与此同时，几何约束开始承担跨视角、跨传感器和长时记忆对齐的角色。另一条值得观察的方向，是训练期使用更丰富的教师或特权状态，部署时删去这些信息，只保留轻量策略组件。对这些方法的后续评估，应重点检验真实机器人表现、传感器与标定误差、环境变化以及长期运行稳定性。

**阅读建议**

若关注机器人控制，优先阅读 Drift-WAM、DexPrism 和 EventVLA，并比较它们分别如何利用未来特征、特权监督和事件目标；若关注三维视觉，阅读 C4RT 与 SampleVGGT；若研究多模态或跨视角鲁棒性，阅读 GeoFirst 和 ViRaD。CoWM-Forecast 适合关注协同感知与未来场景预测的读者，Memento 适合关注柔性物体和数字孪生的读者。Masked Video-Action Prediction 则值得作为统一预测、动作反演和规划的探索性工作阅读，尤其要留意其在不同任务上的表现差异。

---

## Table of Contents

1. [Drift-WAM: Tailoring Video and Action Objectives for One-Step World-Action Models](#2612.29867v1)
2. [DexPrism: Decoupling Demonstration Futures into Latent Anticipation and Flow Correction for Dexterous VLAs](#2612.29869v1)
3. [GeoFirst: Learning World-Consistent Geometry for Robust Robot Manipulation](#2612.29886v1)
4. [ViRaD: Learning 4D Radar Semantics from Vision Foundation Model with Geometric Consistency](#2612.29900v1)
5. [CoWM-Forecast: A Collaborative Occupancy World Model for Dynamic 4D Scene Forecasting](#2612.29959v1)
6. [C4RT: Complete 4D Reconstruction and Tracking, No Surface Left Behind](#2612.29812v1)
7. [SampleVGGT: Breaking the Eviction Bias for Accurate and Efficient Long-Horizon Visual Geometry Streaming](#2612.29870v1)
8. [Memento: Separating the Object from the Moment in Deformable Digital Twins](#2612.29875v1)
9. [Masked Video-Action Prediction](#2612.29977v1)
10. [EventVLA: Where Actions Meet the World](#2612.29910v1)

---

## Papers

<a id='2612.29867v1'></a>
## [Drift-WAM: Tailoring Video and Action Objectives for One-Step World-Action Models](https://arxiv.org/abs/2612.29867v1)

**Authors:** Juil Koo, Jia-Wei Liu, Fu-Jen Chu, Shengyi Qian, Minhyuk Sung, Zhaoen Su

**Published:** 2026-12-18

**Categories:** cs.RO, cs.CV

**Abstract:**

We introduce Drift-WAM, a method for training one-step world-action models (WAMs) without a pretrained multi-step teacher. Recent efficient WAMs compute video features in a single pass, but iterative action sampling still dominates latency, and sampling actions in one step lowers the success rate on RoboTwin 2.0 from 93.1% to 68.9%. We address this drop by tailoring each branch's objective to its role in one-step control. For the video branch, we find that action prediction depends on how much of the future its single-pass features capture rather than on the quality of the generated video, and propose Future Video Alignment (FVA), which aligns these features with those computed from the ground-truth future. For the action branch, a drifting loss applied separately to each action component samples from a multimodal action distribution in one step. Drift-WAM outperforms prior one-step WAMs on RoboTwin 2.0, LIBERO, and LIBERO-Plus and achieves the highest average success rate across four real-robot tasks, reaching 92.6% on RoboTwin 2.0 at 45.5 ms per action chunk, 3.9x faster than its ten-step base model.

### 论文解读
#### 摘要翻译
Drift-WAM 面向一步式世界—动作模型训练，不依赖预训练的多步教师。高效模型虽然把视频特征压到一次计算，动作采样仍常需迭代；直接改为一步会让 RoboTwin 2.0 成功率从 93.1% 跌至 68.9%。作者为视频和动作分支分别设计目标：未来视频对齐让单次特征含有真实未来信息，逐动作分量的漂移损失则让一次生成保留多峰动作分布。方法在仿真与实机任务中改善一步控制表现。

#### 方法动机分析
WAM 借助未来视频线索辅助动作，但反复采样会拖慢闭环；蒸馏可加速，却需多步教师和额外训练。关键假设是动作预测需要单次视频特征中包含多少未来信息，而不要求生成视频看起来逼真；动作输出则需要建模示范中的多种可行动作，不能用单点回归简单平均。

#### 方法设计详解
输入当前图像、语言指令和可选本体状态，冻结 VAE 编码当前画面及未来潜变量槽。推理时未来槽置为高斯噪声，视频 Transformer 只运行一次并把中间键值特征交给动作 Transformer。FVA 的在线分支仍读纯噪声未来，EMA 目标分支读取部分加噪的真实未来；两者对齐选定层的未来 token 键和值，使在线特征学会预测动作相关的未来表征。动作分支从独立噪声一次输出整个动作块，并在训练时对每个动作维度的整段轨迹分别计算吸引与排斥漂移，减少关节和夹爪等异质分量彼此干扰。辅助 flow matching 帮助漂移目标早期收敛。模型采用 Wan2.2-TI2V-5B 视频骨干；RoboTwin 训练使用 32 张 H200，LIBERO 使用 8 张。

#### 方法对比分析
相较保留多步动作采样的方法，两个分支均只需一次前向；相较一致性蒸馏的一步模型，训练时不需要多步教师或单独蒸馏阶段。FVA 监督的是动作读取的中间特征，不是像素级未来质量；逐分量漂移则保留动作分布的多样性，区别于会平均多个有效模式的均方误差回归。两种损失职责互补。

#### 实验分析（精简版）
RoboTwin 2.0 的 50 个任务上，Drift-WAM 一步达到 92.6%，单步 Faster-WAM 为 68.9%，十步 Faster-WAM 为 93.1%；前者每动作块 45.5 ms，较十步版本约快 3.9 倍。LIBERO 平均成功率为 98.9%，LIBERO-Plus 七类扰动零样本平均为 73.2%。四项 Franka 实机任务平均成功率 91%，十步 Faster-WAM 为 84%。实机每任务仅测试 10 或 15 次，且只用一台机械臂，跨平台表现仍待验证。

#### 实用指南
复现时需匹配基准的数据、动作块和评估重规划节奏；作者在 RoboTwin 训练 29,355 步、全局 batch 1024，在 LIBERO 训练 21,700 步、batch 128。推理路径仅需当前观测、一次视频特征计算和一次动作生成；EMA 目标网络及多样本漂移计算只用于训练。论文提供项目主页，但未明确代码仓库状态。迁移到不同机械臂时要适配状态、视角和动作接口，论文证据只覆盖 Franka 的四类任务。

#### 总结
核心思想：让未来特征服务单步动作
1. 当前观测与噪声未来经视频分支一次计算，得到动作可读特征。
2. 用真实未来的 EMA 表征训练特征对齐，并按动作分量学习漂移分布。
3. 部署时一次生成动作块，按控制节奏执行并重规划。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29867v1)
- [arXiv](https://arxiv.org/abs/2612.29867v1)

---

<a id='2612.29869v1'></a>
## [DexPrism: Decoupling Demonstration Futures into Latent Anticipation and Flow Correction for Dexterous VLAs](https://arxiv.org/abs/2612.29869v1)

**Authors:** Zhibo Zhang, Dongming Han, Changhong He, Jiahao Xie, Si Liu, Huaxia Xia, Xuetao Xing

**Published:** 2026-12-18

**Categories:** cs.RO

**Abstract:**

Dexterous manipulation requires coordinating arm transport, wrist rotation, and finger articulation through contact, where minor pre-contact errors often cause grasp misses or stalls. Standard vision-language-action (VLA) policies trained with behavior cloning supervise only current actions from current observations, giving the policy no explicit signal about how motions unfold or how contact shifts the required action velocity. We present DexPrism, a training framework that decouples demonstration futures into two complementary supervision paths over a shared dexterity-adapted V-JEPA 2 latent space. First, action-conditioned future-latent alignment supervises training-only query tokens in the vision-language model (VLM) so that its causal features anticipate arm-hand dynamics. Second, multimodal privileged flow distillation evaluates the same flow policy with and without recorded future visual latents and physical object state, and trains a lightweight causal residual adapter to predict the resulting velocity correction. At deployment, all future queries, visual predictors, and privileged inputs are removed, leaving only the residual adapter on top of OpenPI $π_{0.5}$ with standard RGB, proprioception, and language inputs. Across 11 DexJoCo tasks, DexPrism raises rand-obj mean success from 52.0% to 62.6% (+10.6 pp), outperforming both single-path variants on 10 of 11 tasks while also improving full scene randomization (39.4%) and multi-task training (52.8%). Trained separately on two additional hands, DexPrism transfers across embodiments and simulators, raising DexJoCoX LinkerHand L20 success to 33.9% (+3.9 pp) and VTLA-Bench LinkerHand O6 placement in IsaacSim to 87.5% (+15.0 pp).

### 论文解读

#### 摘要翻译
灵巧操作要同时控制机械臂、腕部和多指；仅模仿当前动作，容易因遮挡或预接触误差而抓空、偏位或停滞。DexPrism把示范未来拆成两种训练监督：预测未来视觉潜变量来塑造表征，再利用未来图像和物体状态蒸馏动作速度修正。部署时移除未来信息，只保留基础VLA和轻量纠偏器。

#### 方法动机分析
行为克隆只监督当前动作，没明确教策略接触将如何改变动作速度。遮挡和小接触面会放大预接触误差，造成指尖偏位或抓后停滞。未来表征方法未必教会动作如何修正；特权蒸馏又可能缺少判断修正时机的因果特征。DexPrism假设两者互补：表征学习预测未来，适配器学习实际未来带来的速度差。

#### 方法设计详解
训练读取多视角RGB、语言、机器人状态、示范动作和离线未来帧；仿真还提供未来物体状态。先用LoRA适配V-JEPA 2，让当前帧特征靠近冻结编码器的未来帧特征，再丢弃预测头并冻结编码器。随后预测器读取视觉历史、状态及分组后的平移、腕部旋转和手指动作，预测未来潜变量，并结合教师强制与短自回归训练。

表示路径在VLM前附加64个训练用未来查询token，预测动作条件下的未来潜变量并对齐这些token。注意力遮罩阻止普通观测和Action Expert直接读取查询token，因此训练信号通过共享VLM权重改变因果动作特征。动作路径在相同噪声动作与flow时间下运行因果分支和特权分支；后者多看未来视觉潜变量及物体位姿、关节状态。两者速度差作为停止梯度的目标，由零初始化的轻量残差适配器根据因果动作特征、噪声动作和时间嵌入预测。训练联合基础flow损失、特权flow正则、残差回归和潜变量对齐。上线后删除未来查询、视觉编码器、预测器与特权输入，只将适配器输出加到π0.5速度上；论文的DexJoCo设定使用10个Euler积分步。

#### 方法对比分析
相较只做未来表征对齐，DexPrism增加真实未来条件下的速度纠偏；相较只做特权蒸馏，它也调整因果VLM表征，帮助判断修正时机。创新在于分别监督未来预期与动作差，并在部署时移除未来分支。适用场景是接触敏感、遮挡明显且有未来示范的操作。配对条件可平滑监督目标，但不保证每项任务都获益。

#### 实验分析（精简版）
在DexJoCo的11项任务中，每项用3组、每组50次闭环评估；rand-obj平均成功率从π0.5的52.0%升至62.6%，比仅做表征对齐的55.6%和仅做flow纠偏的57.5%都高，并在11项中的10项超过两种单路方法。LinkerHand L20六任务均值从30.0%升至33.9%；IsaacSim中LinkerHand O6球入盒成功率从72.5%升至87.5%。这些是仿真闭环结果；柔性纸杯测试仅10组布局且使用共享参考正则控制器，尚不能证明真实机器人部署。

#### 实用指南
复现需准备带未来帧的演示、动作分组和训练期特权状态。DexJoCo前视0.5秒，batch size为32，单臂训练30K步、双臂60K步，每任务用4张A100。先预训练视觉编码器与未来预测器，再冻结并微调π0.5。部署仍用RGB、语言和本体状态；论文未说明公开代码仓库。跨手结果来自分别训练的策略，不是零样本迁移。

#### 总结
核心思想：把未来拆成预期与纠偏

1. 从示范中编码当前状态、动作和未来。
2. 用未来潜变量塑造因果表征，并蒸馏速度修正。
3. 丢弃特权分支，仅用轻量适配器执行动作。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29869v1)
- [arXiv](https://arxiv.org/abs/2612.29869v1)

---

<a id='2612.29886v1'></a>
## [GeoFirst: Learning World-Consistent Geometry for Robust Robot Manipulation](https://arxiv.org/abs/2612.29886v1)

**Authors:** Hongxiao Yu, Tianyi Yan, Zhenxin Zhu, Bing Wang, Guang Chen, Hangjun Ye, Lue Fan, Zhaoxiang Zhang

**Published:** 2026-12-18

**Categories:** cs.RO, cs.CV

**Abstract:**

World-action models (WAMs) have shown promise for embodied intelligence, but their core value lies in the latent representations learned through prediction rather than explicit future imagination. Existing WAMs rely on RGB video prediction, which lacks 3D geometric structure, while depth-based approaches treat depth as an auxiliary task from limited viewpoints---yielding representations that lack cross-view consistency and degrade under observation perturbations. We present \textbf{GC-WAM} (Geometry Consistent World-Action Model), which replaces RGB video prediction with metric depth prediction as the primary future-state supervision signal, encouraging the video foundation model to learn geometry-grounded latent representations rather than appearance-centric ones. GC-WAM introduces per-view depth normalization to preserve geometric detail across camera views, cross-view world consistency via an InfoNCE-based loss for viewpoint-invariant representations, and a geometry-first curriculum that first learns geometry then jointly learns geometry and action. Experiments on LIBERO Plus show that GC-WAM achieves \textbf{79.7\%} average success rate (\textbf{+29.8 pp} over the RGB baseline) and \textbf{82.3\%} with embodied pre-training, and reaches \textbf{85.4\%} Clean2Clean on RobotTwin; controlled analyses show that frozen-feature geometry readouts track policy success and that the gains stem primarily from our objective design rather than pretraining initialization. \textbf{Different Views, Same World.

### 论文解读

#### 摘要翻译
世界—动作模型可把视频预测与机器人动作学习结合起来，但预测彩色画面容易让特征依赖纹理、光照；仅在少量视角加入深度，也未必能让不同相机看到的同一物点对应起来。本文提出 GC-WAM，把未来度量深度作为主要预测目标，并用跨视角一致性约束学习更适合操控的三维表征。LIBERO Plus 上，从头训练的平均成功率为 79.7%，比 RGB 基线高 29.8 个百分点；加入具身预训练后为 82.3%。

#### 方法动机分析
抓取和摆放依赖物体形状、接触面及空间关系，而机械臂换一个相机视角后，任务动作仍应针对同一个物理世界。RGB 预测的痛点是外观像素可能占据学习重点；逐视角深度监督虽提供几何，却没有直接约束跨视角特征。作者的核心假设是：若未来预测迫使视频模型编码度量几何，再让校准后对应同一表面点的特征相互匹配，动作头就能获得更易读取、对视角更稳定的表示。

#### 方法设计详解
输入是一张当前 RGB 图像、语言指令和本体状态。共享的 Mixture-of-Transformers 中，视频专家预测未来深度序列，动作专家同时输出分块动作，两者通过联合注意力交换信息。深度只在训练时作为预测目标，推理仍只需 RGB 与上下文，不要求深度传感器或生成未来深度。

不同相机的深度分布先按相机参数做对数归一化，再编码为视频潜变量；当前 RGB 潜变量作为干净条件输入。对同一演示状态，训练时取得原始视角和扰动视角。利用相机内外参把源视角像素反投影到三维，再投影到目标视角，采样对应局部特征；双向 InfoNCE 将对应点作为正样本、其他有效位置作为负样本。该几何约束只施加在当前帧特征上，未来帧继续承担深度预测。总损失由深度、动作和几何一致性组成。

训练分两段：先冻结动作专家，只学习深度预测与跨视角一致性；再加入动作监督，同时保留两个几何目标。论文采用 λ_action=1.0、λ_Geo=0.1，两个阶段各训练 20k 步；视频主干初始化自 Wan2.2-TI2V-5B，优化器和学习率调度遵循 Fast-WAM 设置。这样安排是为避免动作梯度过早干扰几何表示形成。

#### 方法对比分析
相较于预测 RGB 的 Fast-WAM，GC-WAM把主要未来监督改为度量深度；相较于把深度作为附加目标的做法，它还显式对齐跨视角局部特征。多视角监督提供不同相机下的学习信号，一致性损失要求相同世界点形成可匹配表示，几何优先课程则安排两类目标的训练顺序。适用方向包括需要相机变化鲁棒性的模仿操控及具备标定信息的多视角机器人任务。该方法仍依赖可用的深度训练目标与相机标定。

#### 实验分析（精简版）
在 LIBERO Plus 七类扰动评测中，GC-WAM 从头训练平均成功率 79.7%，RGB Fast-WAM 为 49.9%，提升 29.8 个百分点；带具身预训练的版本为 82.3%。课程消融中，20k+20k 两阶段达到 79.6%，而同预算 40k 步联合训练为 63.4%，支持先学几何的设计。结果仍有边界：预训练版本在 Camera 维度为 63.3%，低于 GAM 的 83.1%；RobotTwin 的 Clean2Random 从头训练仅 4.7%，预训练后为 27.5%。这些是基准结果，论文未报告实体机器人验证。

#### 实用指南
复现时应保留同一演示状态的原视角和扰动视角、准确内外参、深度归一化参数及有效投影掩码；同时核实深度潜变量训练、第一阶段无动作损失和第二阶段保留几何损失。论文给出了各阶段 20k 步和损失权重，但未给出具体学习率数值，并说明沿用 Fast-WAM 的优化设置。文中没有提供代码仓库地址。迁移到真实操控前，需要检查传感噪声、遮挡、标定漂移和随机背景下的效果。

#### 总结
核心思想：让动作特征对齐真实几何
1. 从 RGB、语言和状态开始，预测未来深度并编码几何。
2. 用标定投影匹配不同视角的同一表面点。
3. 先学几何与一致性，再联合训练动作，推理只输出动作。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29886v1)
- [arXiv](https://arxiv.org/abs/2612.29886v1)

---

<a id='2612.29900v1'></a>
## [ViRaD: Learning 4D Radar Semantics from Vision Foundation Model with Geometric Consistency](https://arxiv.org/abs/2612.29900v1)

**Authors:** Samuel Harding, Abdelwahed Khamis, Sagun Singh Shrestha, Saimunur Rahman, Peyman Moghadam

**Published:** 2026-12-18

**Categories:** cs.CV, cs.AI, cs.LG, cs.RO

**Abstract:**

4D radar is attractive for robust perception under adverse weather and lighting, particularly when radar-only inference is required. Yet learning per-point semantics is difficult because radar point clouds are sparse and noisy, while annotations are scarce. Synchronized camera images provide dense training-time supervision without requiring vision at inference, motivating the transfer of vision foundation model representations to radar. However, we show that direct point-to-pixel distillation fails to outperform training from scratch, even when pre-training is scaled across multiple datasets. The key challenge is geometric inconsistency: a projected radar return may not correspond to the image region depicting the same physical surface, resulting in unreliable visual supervision. We present ViRaD, the first framework to distil a vision foundation model into 4D radar at per-point granularity. ViRaD combines a point-preserving sparse radar backbone with a geometric consistency filter that uses monocular metric depth to reject unreliable radar-image correspondences during pre-training. Across View-of-Delft and MAN TruckScenes datasets, ViRaD consistently improves radar-only semantic segmentation and exceeds fully supervised baselines while using only half of the labelled data.

### 论文解读
#### 摘要翻译
ViRaD研究如何让4D雷达从视觉基础模型获得逐点语义。雷达点云稀疏、含噪且标注有限；相机可在训练期提供密集监督，但投影到图像的雷达回波未必对应同一物体表面。作者以点保持雷达骨干和度量深度一致性筛选来处理错配，在训练后移除相机相关模块，使模型仅凭雷达完成推理。

#### 方法动机分析
直接把图像像素特征蒸馏给雷达点，隐含了投影位置与雷达回波物理来源一致的假设。雷达角度和高度误差、多径反射及穿透会破坏这个假设，错配监督甚至可能比从头训练更差；增加预训练数据本身也不能消除问题。ViRaD的关键假设是：同步图像的单目度量深度虽不完美，但能结合雷达相机轴深度的稳健关系识别明显不可信的对应点。

#### 方法设计详解
输入为同步相机图像与雷达回波。雷达先按地面平面坐标柱化，以点相对柱心等偏移和径向速度编码局部信息，再由稀疏二维U-Net建模占用柱间上下文。池化前的点嵌入另行保留，并与柱特征融合，使每个回波仍有独立的96维表示。相机端的冻结DINOv2生成图像特征，冻结UniDepth v2生成度量深度；融合雷达点经外参变换和投影后，取像素特征作为候选教师目标。过滤器在对数深度空间用Huber迭代重加权拟合雷达深度与预测深度关系，再以残差中位绝对偏差剔除离群对应。保留点的归一化特征以L2损失对齐。预训练15轮，四张GPU、每卡batch size 8，AdamW学习率为2×10^-3。完成后删除教师、投影和过滤模块，接分割头并只用雷达微调与推理。

#### 方法对比分析
以往视觉到点云蒸馏多建立在较稠密、几何更准的LiDAR上；ViRaD把重点放在雷达对应关系可靠性，并针对稀疏输入以占用柱建模、同时保留逐点信息。本质区别在于，它属于训练期跨模态监督，不要求部署时融合相机；与只扩大预训练数据相比，几何过滤直接约束哪些视觉目标可以监督雷达。该方法适合相机与雷达同步、标定可用且希望雷达独立运行的逐点感知任务。

#### 实验分析（精简版）
在View-of-Delft上，ViRaD全标注训练的mIoU为32.6，稀疏柱从头训练为29.7；使用一半标注时ViRaD为32.7，仍高于该从头训练基线。MAN TruckScenes上，一半标签时为32.3，对比全标签从头训练的30.9。几何消融表称多数据集预训练加过滤达到32.6，而摘要和引言写31.8，论文内部数字不一致，需复核。下游雷达标签由3D检测框生成，边界和多径点可能有歧义；对比现有方法的部分数字引用自先前工作。

#### 实用指南
论文未说明代码是否开放。复现需准备同步且有外参的雷达—相机数据、训练期图像特征与度量深度，并实现坐标融合、逐点投影、稳健深度拟合和点保持骨干。作者以四个数据集预训练，在两个数据集评估；验证集不参与预训练或微调。迁移到机器人或自动驾驶的其他点级任务有可行性，但需重做标定、检查深度误差和标签协议。论文没有报告端侧延迟或恶劣天气分组结果。

#### 总结
核心思想：先筛对应，再蒸馏雷达
1. 对齐同步相机与雷达回波
2. 用度量深度筛掉不一致投影
3. 学习逐点特征并移除视觉模块

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29900v1)
- [arXiv](https://arxiv.org/abs/2612.29900v1)

---

<a id='2612.29959v1'></a>
## [CoWM-Forecast: A Collaborative Occupancy World Model for Dynamic 4D Scene Forecasting](https://arxiv.org/abs/2612.29959v1)

**Authors:** Jingliang He, Xiongwei Zhao, Hanye Li, Jinwen Xie, Zihao Zhang, Baiyu Pan, Yiming Ma, Yanqun Tang, Xu Zhu

**Published:** 2026-12-18

**Categories:** cs.CV

**Abstract:**

Occupancy world models (OWMs) forecast future 3D semantic occupancy grids over time by propagating latent states from an ego vehicle's observation history. However, ego-only forecasting is fundamentally observation-bounded: occluded or out-of-range scene elements cannot be reliably predicted even when they are visible to neighboring connected automated vehicles (CAVs). To address this gap, we propose CoWM-Forecast, a collaborative occupancy world model for communication-constrained 4D occupancy forecasting. CoTokenizer compresses dense semantic occupancy grids into discrete bird's-eye-view (BEV) token maps using a codebook shared across CAVs, enabling neighboring CAVs to transmit only compact token indices. CoFormer then performs collaborative latent forecasting through a Cross-Agent Context (CAC) Encoder and a Spatio-Temporal Propagation (STP) Decoder. The CAC Encoder aggregates pose-aligned current token representations from neighboring CAVs, while the STP Decoder leverages current and historical collaborative evidence to forecast future ego-centric occupancy states. Experiments on Co3SOP and CoHFF show that CoWM-Forecast consistently outperforms both single-vehicle world models and the multi-vehicle forecasting baseline given ground-truth future ego trajectories. Compared with the state-of-the-art occupancy forecasting baseline, CoWM-Forecast achieves relative improvements of 9.17% and 12.52% in semantic mean intersection over union (mIoU) averaged across the 1-, 2-, and 3-second forecasting horizons on Co3SOP and CoHFF, respectively. At the 3-second horizon, the corresponding relative improvements are 9.86% and 13.72%, respectively.

### 论文解读

#### 摘要翻译
占用世界模型根据自车历史观测，预测未来连续时刻的三维语义占用。但只看自车会受视野限制：被遮挡或超出距离的目标可能已被邻车看到。CoWM-Forecast让联网车辆传递压缩后的占用信息，并将多车当前与历史证据融合到自车未来场景预测中。在Co3SOP和CoHFF上，作者报告其语义占用预测优于所比较的单车及多车基线。

#### 方法动机分析
关键痛点是“未来预测继承了过去观测的盲区”：自车从未看到的区域，单车世界模型缺少依据；已有协同方法多改善当前帧感知，尚未充分利用邻车历史来预测未来。核心假设是邻车的互补视野能补充自车记忆，只要先压缩通信内容，再按相对位姿和未来自车运动对齐，就能在有限带宽下形成更完整的未来占用状态。

#### 方法设计详解
流程分两阶段。第一阶段，CoTokenizer把256×256×16语义占用编码成64×64 BEV特征，映射到CAV共享的512项码本；邻车发送9-bit token索引，自车用共享码本恢复特征。第二阶段，CoFormer先用CAC Encoder聚合当前跨车上下文：动态掩码屏蔽邻车当前帧中的运动目标区域，减少不稳定内容；多尺度跨车注意力按相对位姿投影自车查询，并从邻车特征中稀疏采样；跨动作注意力把场景上下文与自车运动规划关联。随后STP Decoder把邻车当前及历史特征变换到未来自车坐标，作为带时间信息的虚拟邻居，通过时空跨车融合提取证据，再与自车历史记忆融合，逐步预测未来BEV token，最后由Occ Head解码成三维语义占用。训练先学习占用重建与向量量化，再冻结Tokenizer训练CoFormer。模型取当前和四个历史帧，间隔0.5秒，预测六个未来帧；每步最多融合距离38.4米内的两辆邻车。

#### 方法对比分析
单车占用世界模型只能从自车观测历史滚动未来；CoWM-Forecast把邻车当前上下文和多时刻记忆一起送入未来坐标系。它也区别于只做当前帧协同补全的方法，目标是未来自车中心的4D语义占用。相较简单的未来对齐MLP融合，CoFormer分别设计了当前多尺度注意力和历史时空传播，实验显示两类信息都有贡献。离散BEV索引让通信与预测共享同一紧凑表示，适合需要利用邻车视野且带宽受限的协同感知系统。

#### 实验分析（精简版）
在给定真值未来自车轨迹时，Co3SOP平均语义mIoU为54.14%，对比I2-World的49.59%，相对提升9.17%；CoHFF为41.34%对36.74%，提升12.52%。这些数据来自两个OPV2V衍生数据集，结论适用于所测数据与设置。预测自车轨迹时，Co3SOP mIoU为34.18%，高于OccWorld的29.13%，但二值IoU略低，说明收益并非每个指标都一致。附录发现邻车延迟和丢包影响较小，持续的自车位姿偏差却会明显损害预测。

#### 实用指南
论文列出CoWM-Forecast代码仓库。复现需保持数据集划分、历史帧采样、未来轨迹条件和类别统计规则一致；论文报告50轮训练、总batch size 64、四张H100。机器人迁移可复用共享离散BEV编码与未来坐标对齐思路，但要重新评估传感器标定、自车运动误差和通信协议开销。数据集均源于OPV2V，尚不能据此断言真实道路或实车部署表现。

#### 总结
核心思想：邻车记忆补全自车未来

1. 编码占用并发送紧凑BEV索引。
2. 对齐邻车当前与历史证据。
3. 融合自车记忆，滚动解码未来占用。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29959v1)
- [arXiv](https://arxiv.org/abs/2612.29959v1)

---

<a id='2612.29812v1'></a>
## [C4RT: Complete 4D Reconstruction and Tracking, No Surface Left Behind](https://arxiv.org/abs/2612.29812v1)

**Authors:** Tuan Duc Ngo, Ahan Shabanov, Adam W. Harley, Jonathon Luiten, Peter Hedman, You Xie, Tuotuo Li, Lei Luo, Chuang Gan, Evangelos Kalogerakis, Bo Zhu, Numair Khan

**Published:** 2026-12-18

**Categories:** cs.CV

**Abstract:**

Recovering complete, pixel-aligned geometry and motion from images and videos is challenging. Existing methods address only part of this task: depth estimators and point trackers recover only the visible surface, while 3D and 4D generators are not pixel-aligned. We present C4RT, whose Generative encoder samples a camera-space 3D latent set per frame, encoding one plausible complete geometry that stays consistent across frames. Two lightweight query decoders read this shared representation. The Ray decoder predicts as many surface crossings as each pixel's ray has, from the visible surface to those hidden behind it. The Motion decoder tracks any reconstructed point, visible or hidden, between any two frames. C4RT achieves the lowest geometry and motion errors on Objaverse-Anim, ActionBench, and Motion80, and is competitive with dedicated 2D trackers without 2D supervision. This design generalizes to single-image 3D reconstruction, achieving strong results on object and scene reconstruction benchmarks.

### 论文解读

#### 摘要翻译

从图像和视频恢复完整、与像素对齐的几何及运动并不容易：深度估计和点追踪多只覆盖可见表面，三维生成结果又未必能直接对应输入像素。C4RT 在每帧相机坐标系中生成一组潜变量，表达一种跨帧一致的完整形状；射线解码器预测各像素上的可见与隐藏表面交点，运动解码器追踪任意重建点。论文评估了动态几何、点追踪和单图物体与场景重建。

#### 方法动机分析

核心挑战是遮挡区域没有直接观测，可能对应多种形状；各像素射线穿过的表面数也不同。回归容易把多种补全取平均，造成模糊面或漂浮点；固定层数则会漏掉复杂物体的深层交点，增加层数又让简单射线也多花计算。C4RT 先生成连贯的完整三维潜表示，再围绕像素和三维点按需查询，试图兼顾合理补全、像素对齐与可变几何复杂度。

#### 方法设计详解

视频帧先由冻结的 MoGe 提取几何特征，并与 RGB patch 特征拼接。24块 DiT 接收这些特征与高斯噪声潜变量：空间注意力融合单帧信息，时间注意力协调各帧。训练先做单帧空间学习，再冻结空间主体训练时间层；时间残差只在较高噪声阶段启用。Shape VAE 从网格表面点和法线学习潜变量目标，监督 flow matching 生成完整形状。

Ray decoder 针对像素射线先预测交点数，再并行查询各交点的深度和法线。查询编码像素位置与交点序号，并读取当前帧潜变量；射线内注意力帮助区分近远表面。深度经相机内参反投影为三维点，混合高斯减少边界处的漂浮点。Motion decoder 将点坐标、源/目标帧时间和交点特征组合成查询，再读取全片段潜变量并预测位移。交点特征帮助分辨起初位置接近、随后分离的表面。潜变量生成一次后缓存复用，可回答不同像素和点的查询。

#### 方法对比分析

相较只估计第一层深度或可见轨迹的方法，C4RT 还补出射线后方的隐藏表面并追踪它们。相较在物体规范坐标系生成形状的方法，它直接在输入相机坐标组织点，保留像素接口。WorldTracing 等方法给每条射线固定交点预算；C4RT 按内容预测数量，只为实际交点生成查询。贡献在于共享生成式潜表示，以及职责分开的几何与运动解码器；隐藏面仍是学习到的合理假设，不能由单目证据唯一确定。

#### 实验分析（精简版）

在三个16帧动态几何基准上，Objaverse-Anim 的 CD-4D 从 WorldTracing 的4.10到C4RT的2.25，相较基线降低1.85；ActionBench 为5.01对6.96，Motion80 为6.08对8.24，均越低越好且数值乘100。生成式方法报告每段八次采样中的最佳结果，并按首帧拟合 Sim(3) 对齐。单图物体实验也报告较低完整形状误差。证据覆盖多任务，但视频几何主要依赖有完整网格真值的动画资产，户外表现较弱。

#### 实用指南

训练使用约69万静态与4.9万动画资产、AdamW和10⁻⁴学习率；评估为504×504分辨率。推理采样50步，单张 H200 上16帧约44秒，单图约1.8秒，实时应用需降低采样成本。论文给出模型和训练细节，但未明确说明代码开放情况。机器人可探索把完整表面和点运动用于抓取或避障输入；落地仍要校验尺度、相机标定、隐藏面可信度及物理约束，论文未报告实体部署。

#### 总结

核心思想：共享潜变量补全并追踪表面

1. 视频生成跨帧三维潜变量。
2. 射线查询可变数量的表面交点。
3. 查询点与时间，预测三维运动。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29812v1)
- [arXiv](https://arxiv.org/abs/2612.29812v1)

---

<a id='2612.29870v1'></a>
## [SampleVGGT: Breaking the Eviction Bias for Accurate and Efficient Long-Horizon Visual Geometry Streaming](https://arxiv.org/abs/2612.29870v1)

**Authors:** Tho Mai, Yi Chen, Gyeongrok Yang, Adiwena Putra, Joo-Young Kim

**Published:** 2026-12-18

**Categories:** cs.CV, cs.AI

**Abstract:**

Reconstructing 3D geometry from streaming video requires accurate predictions and efficient processing over long sequences. Recent advances, such as StreamVGGT, enable high-quality online 3D geometry prediction through causal attention and key-value (KV) caching, but its continuously growing cache increases memory consumption and computation, limiting long-horizon scalability. Recent methods therefore employ importance-based eviction, assuming that retaining high-scoring tokens preserves the most useful geometric information. In this work, we argue that this assumption introduces selection bias by repeatedly favoring certain visual regions over others, reducing geometric diversity, while importance scoring and ranking impose additional computational overhead. To address these limitations, we propose SampleVGGT, a training-free framework that combines score-independent, unbiased token sampling with temporally balanced retention to preserve diverse geometric information under a fixed KV cache budget. We further introduce Prospective Anchor Registration that leverages temporal continuity to preserve complementary geometric references without retroactive KV cache updates. Extensive evaluations demonstrate state-of-the-art performance under bounded memory consumption. Compared to the strongest baselines, SampleVGGT reduces reconstruction accuracy error by up to 38% and camera trajectory error by 24%, while supporting ultra-long sequences and having lower latency and memory usage, demonstrating its effectiveness for long-horizon 3D geometry streaming.

### 论文解读
#### 摘要翻译
从连续视频恢复三维几何，需要模型随帧到达持续更新，同时控制显存与计算。StreamVGGT 用因果注意力和 KV 缓存支持在线预测，但缓存随时间增长；已有重要性淘汰又会反复保留相似区域，并增加打分、排序成本。SampleVGGT 提出无需训练的分数无关采样、按时间平衡的保留策略，以及前瞻式锚点注册，在固定缓存下维护多样几何信息。作者报告其在长序列重建、深度和相机轨迹任务上兼顾精度与效率。

#### 方法动机分析
稠密几何输出依赖场景各处的历史观测，不像单一查询那样只需要少数显著区域。注意力或特征分数可能持续偏爱某些物体，导致其他区域的几何线索逐渐消失；而每轮随机淘汰虽不按分数偏选，却让经历更多轮淘汰的旧帧越来越稀疏。论文的核心假设是：相邻帧彼此重叠，分散且均衡地保留不同帧中的 token，能让它们互补并覆盖更多空间；少量随视角变化更新的完整锚点则能延续几何参照。

#### 方法设计详解
输入是逐帧到达的视频，输出仍由 StreamVGGT 产生相机位姿、深度与点图；改变的是历史 KV 的管理。第一步把缓存分成受保护锚点、普通历史帧和当前帧，先从总预算扣除锚点 token。第二步为旧 token 与新帧分别计算保留率：历史帧已多次经历淘汰，分配更高的期望留存率；再按预算取整、裁剪数量，并在两组内无放回均匀抽样。这样不需要预测 token 重要性或执行 top-k 排序，同时减轻缓存向近期帧倾斜。第三步用几何重叠管理锚点：抽取部分预测三维点并投影到当前相机视角，与最新锚点比较；重叠低于阈值时，将后续帧直接登记为锚点，避免回头修改已写入缓存的状态。锚点数量设上限，旧锚点可降级回普通历史池。默认每帧约对应固定 token 数，整体缓存按帧预算封顶。

#### 方法对比分析
与重要性淘汰相比，SampleVGGT 不用分数选 token，减少对特定视觉区域的系统偏好，也省去排序和缓存反馈。与朴素随机采样相比，它对旧帧和新帧使用不同保留率；与固定步长采样相比，它不总选固定空间位置。PAR 也不同于永久保留首帧或按分数挑零散 token：它根据观测重叠动态添加完整参考帧。方法保留原有几何主干，作者还把采样策略接入 LingBot-Map，说明缓存管理可能跨几何架构复用。

#### 实验分析（精简版）
在 7-Scenes 与 NRGBD 上，SampleVGGT 的平均重建准确误差相对 OVGGT 分别降低 21% 和 38%；Bonn 深度任务的 Abs Rel 为 0.074，对比 OVGGT 的 0.080。TUM 与最长约 8,500 帧的 ScanNet 轨迹任务中，ATE 相对 OVGGT 分别降低 14% 和 24%。12、24 帧预算下的消融也优于随机与步长采样。主实验默认缓存为 24 帧、约 60 万 token，并在单张 48 GB RTX 6000 Ada 上运行。实验覆盖多个基准、消融和另一种几何主干，但尚未展示真实机器人或室外驾驶部署；设备迁移表现仍需实测。

#### 实用指南
复现时先对齐 StreamVGGT 主干、每帧 token 数和固定缓存预算，再实现锚点扣除、历史/当前帧分组采样及预算裁剪。作者默认从预测三维点中随机取 10%，重叠阈值设为 0.2，最多保留三个锚点，注册间隔至少 100 帧。效率实验使用 A100 80 GB，补充材料另报告 Jetson AGX Orin 的 GPU 内核耗时；论文没有说明代码发布地址。迁移到移动机器人或自动驾驶，可把它当作在线几何缓存方案候选，但应重新验证动态物体、快速转向、室外光照及轨迹闭环条件下的覆盖与稳定性。

#### 总结
核心思想：均衡采样保留长时几何多样性
1. 逐帧提取几何并写入因果 KV 缓存。
2. 锚点先占预算，其余历史帧与新帧分组均衡抽样。
3. 重叠不足时前瞻注册新锚点，持续输出几何与相机轨迹。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29870v1)
- [arXiv](https://arxiv.org/abs/2612.29870v1)

---

<a id='2612.29875v1'></a>
## [Memento: Separating the Object from the Moment in Deformable Digital Twins](https://arxiv.org/abs/2612.29875v1)

**Authors:** Xinying Guo, Yuhang Han, Ying Sun, Jianfei Yang

**Published:** 2026-12-18

**Categories:** cs.RO, cs.AI, cs.CV

**Abstract:**

A recording of a deformable object shows more than the object. Its first frame also holds a moment: the pull of a grasp, the weight that presses it onto a table, the creases of earlier handling. Digital twins store this moment in the object: a twin that copies its rest shape from the first frame matches the observed surface more closely than one that fits its own, yet learns a stiffness scattered over orders of magnitude. We present Memento, a twin that separates the object from the moment. Every quantity is learned for the span over which it stays fixed: a law of how appearance follows deformation shared across objects, the material for all interactions of an object, and the rest shape, contacts and initial look for one interaction, read from its first frames. A Power Foam bound to the simulated matter renders the twin. One method leads two benchmarks, cutting the best published tracking error on PhysTwin by 61% in reconstruction and 13% in prediction, and the error on PGRD by 12%, and renders stretching and cutting beyond any recording. Kept apart, the moment leaves a cleaner object, of more uniform stiffness on both benchmarks, while one rest-shape correction for all interactions stores their moments in the object and predicts every object worse. The correction of one interaction is spring-scale detail that fades over seconds. The object lasts: the twin plays with it without recordings. On a real robot, a policy trained on this play proposes actions that the twin imagines: on three new objects, it imagines closer to reality than PhysTwin and PGRD even without this correction, and with the moment re-taken reaches the most goals.

### 论文解读

#### 摘要翻译
一段形变物体记录同时呈现物体与抓取、支撑和旧褶皱留下的状态。若把首帧直接当作静止形状，模型虽能贴合画面，却可能把载荷吸收到材料参数中。Memento 将跨交互稳定的材料和外观规律，同每次交互独有的初态、接触和视觉状态分开估计，并用与物质绑定的 Power Foam 渲染。论文还展示孪生体辅助机械臂操作新物体。

#### 方法动机分析
首帧常带拉力、支撑和既往褶皱。把它当天然静止形状，会让刚度代偿载荷：画面拟合更近，弹簧参数却更分散，未来预测也可能变差。作者假设材料跨交互稳定，而载荷、接触和初态随交互改变，应按各量保持不变的跨度分配参数。

#### 方法设计详解
输入是多视角 RGB-D 表面点、控制信号和交互初段。物理载体约含千个节点与弹簧；刚度、阻尼、静止尺度按物体、长度类别、单弹簧三级表示。交互弹簧静止长为 ℓ=Lρexp(δ)：首帧长度 L 作参考，共享材料尺度 ρ 描述物体，交互偏移 δ 修正当前载荷与永久形变。固定材料后，模型在可微模拟器中回放历史并优化 δ，以弱平滑和收缩项抑制多余修正；桌面接触从支撑足迹估计。

外观部分将首帧表面点设为 Power Foam 站点并绑定邻近节点。站点随所属物质移动，系统重建有界幂图，让细胞拼成形变表面；渲染梯度可回传至物理模拟器。学习优化器用64次渲染比较读出交互初始外观，共享外观网络再按形变调整细胞颜色、密度、尺寸和位置。后续点云与图像损失联合训练各模块；推理时固定材料，只按新观测重估交互初态。

#### 方法对比分析
常见做法把首帧长度和渲染图元当作物体定义；PGRD学习速度残差，但仍复制每段首帧长度。核心区别是，Memento显式识别共享弹簧材料，把载荷修正留在交互级，并让渲染单元随物理载体重建。相比所有交互共用一个修正，它保留单次交互的弹簧细节；相比刚性随动的高斯图元，Power Foam在测试的拉伸和切割中更能保持闭合表面。适合有连续观测、可追踪形状且材料相对稳定的柔性物体。

#### 实验分析（精简版）
PhysTwin未来跟踪误差为13.1毫米，PhysTwin为22.0毫米；PGRD平均点距离误差为2.05厘米，对照PGRD为2.33厘米。消融中，复制首帧的误差为1.86厘米，Memento为1.74厘米；交互偏移使最初0.6秒误差降低40%，2.4秒后仍降低16%。机械臂在绳、毛巾和毛绒熊的90个目标上成功56次，PhysTwin为51次、PGRD为40次。证据限于指定基准、对象和接触协议，不能推出任意材料或长时操作都能泛化。

#### 实用指南
论文列出项目页和 GitHub 代码仓库。复现需对齐点云配准、弹簧邻接、桌面接触和历史窗口；PGRD用第0、3、6帧作0.2秒历史并训练10轮，PhysTwin训练300轮。迁移到其他机器人，可先检验材料跨交互稳定性，再重估抓取与支撑状态；这仍是研究建议，论文只验证一台机械臂和三种物体。

#### 总结
核心思想：把物体属性与交互初态分开
1. 从多次交互识别稳定材料与外观规律。
2. 用每次交互的短历史修正载荷、接触和初始外观。
3. 让绑定于物理载体的渲染模型预测新动作，再用观测更新初态。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29875v1)
- [arXiv](https://arxiv.org/abs/2612.29875v1)

---

<a id='2612.29977v1'></a>
## [Masked Video-Action Prediction](https://arxiv.org/abs/2612.29977v1)

**Authors:** Zihan Jin, Dongze Ye, Shawn Li, Yuehan Qin, Defu Cao, Yue Zhao

**Published:** 2026-12-18

**Categories:** cs.CV, cs.AI

**Abstract:**

Actions are not merely conditions of a world model; they are part of the world being modeled. Today's latent world models learn a single mapping: given the current frame and an action, predict the next frame. Inferring the action behind a transition then needs a separate inverse dynamics model, and planning needs a policy head or thousands of sampled rollouts. We introduce the Video-Action Joint Predictor (VAJP), which writes a trajectory as one interleaved sequence of frames and actions and trains a single bidirectional Transformer to fill in whatever is masked. Masking the future gives forward prediction, masking the actions gives action inference, and keeping only the start and the goal gives planning: one model, different masks. Planning thus becomes masked inference rather than search. Naive joint training, however, collapses into action blindness: the model predicts frames accurately while its predictions become insensitive to the actions. We identify two causes of this collapse and eliminate both with block-span masking and visual-only regularization. The resulting 1.15M model plans in a single 1.8 ms forward pass without CEM, and this search-free plan already beats the CEM planners of matched and larger baselines on 3D Cube (76-78% vs. at most 66%) and on a Navier-Stokes fluid task (98% vs. 74%); when more accuracy is needed, the same plan warm-starts CEM. Overall, VAJP beats a matched forward-only predictor on three of four core domains and outperforms the 17x larger DINO-WM by 11% on average. It reaches 94% under a moving camera and 100% under brightness and noise shifts, and, trained from raw pixels with the same ViT-Tiny encoder as LeWM at less than half its size, beats LeWM on both tested domains.

### 论文解读

#### 摘要翻译
VAJP 将连续观测和动作交错成一串 token，由同一个双向 Transformer 补全遮挡内容：遮住未来帧可预测状态，遮住动作可反推动作，只给起点和目标则可生成计划。朴素联合训练会出现“动作盲”：帧预测准确，结果却不随动作改变。作者用连续块遮挡和视觉专属正则缓解这一问题。论文报告仿真任务与视觉变化测试中的收益，同时也显示高频随机动作、物理参数变化和不可见障碍仍是难点。

#### 方法动机分析
常见潜空间世界模型只学“当前观测与动作→下一观测”，动作只是条件。逆向解释动作要另训模型，抵达目标则靠策略头或大量候选动作搜索。作者假设把帧、动作一起建模后，三类问题都能化成序列补全。难点是模型可能忽略动作：共同正则使两类表示分离，随机遮挡又允许从相邻帧插值。因此，视觉预测分数高不代表学到了可控动力学。

#### 方法设计详解
视觉编码器把观测变成帧 token，动作编码器把控制量变成动作 token；序列加入模态和时间信息后交给四层双向 Transformer。线性读出分别恢复视觉 latent 与标准化动作。训练混合四种遮挡：40% 隐去整段未来帧，20% 隐去全部动作，20% 只保留起点和终点，另 20% 遮住连续边界或跨度。这样分别训练前向预测、动作反演与目标条件规划，并减少邻帧插值。

损失由视觉重建、半权重动作回归及只作用于视觉 token 的 SIGReg 构成。作者认为拼接帧与动作共同正则会造成子空间分离；独立随机遮挡会留下插值捷径。测试时仅切换 mask，即可用同一权重预测未来、反推动作或一次生成计划；需要时再以该计划初始化 CEM。冻结特征设置为 D=128、窗口 T=6；从原始像素训练用 ViT-Tiny、D=192、T=4。

#### 方法对比分析
相较单向前向世界模型，VAJP 把动作也作为预测目标，使预测、逆动力学与规划共享参数；相较靠大量 rollout 搜索的规划器，planning mask 直接训练从起点和目标补全路径。核心贡献是结构化遮挡配合视觉专属正则来恢复动作敏感性。适用前提是观测包含动作线索且离线轨迹覆盖充分；多模态控制可能被均方误差平均，单向量视觉表示也可能缺少精细接触信息。

#### 实验分析（精简版）
主实验每域 300 条离线轨迹、50 个测试任务、seed 42、训练 3,000 步。3D Cube 上 VAJP 一次前向约 1.9 毫秒、成功率 78%；匹配 forward-only CEM 为 62–66%，LeWM CEM 为 64%。但 Reacher 上 VAJP CEM 只有 50%，低于 forward-only 的 86%。像素端到端 BallInCup 为 78% 对 LeWM 的 16%，不过只测两个域。流体仿真对相机与外观变化较稳；物理参数改变和画面不可见障碍仍导致失败，结果不能外推为真机能力。

#### 实用指南
作者提供[代码](https://github.com/Zihan-Zoe/VA-Joint-Predictor)和[数据集](https://huggingface.co/datasets/Zihan-Zoe/VA-Joint-Predictor)。像素实验使用 224×224 RGB、N=300、3,000 步、T=4、batch size 64。复现需对齐轨迹长度、frameskip 动作表达和遮挡比例。迁移到机器人或自动驾驶可将观测与控制统一成可遮挡序列；这只是方法层面的推断，仍需验证部分可观测、反馈、执行约束和真实动力学偏移。

#### 总结
核心思想：**换遮挡统一推演与规划**
1. 交错编码帧和动作。
2. 结构化遮挡训练预测、反演与规划。
3. 推理时换 mask，必要时用 CEM 优化。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29977v1)
- [arXiv](https://arxiv.org/abs/2612.29977v1)

---

<a id='2612.29910v1'></a>
## [EventVLA: Where Actions Meet the World](https://arxiv.org/abs/2612.29910v1)

**Authors:** Dian Zhou, Yipeng Tang

**Published:** 2026-12-18

**Categories:** cs.RO, cs.AI

**Abstract:**

Continuous vision-language-action (VLA) policies have scaled imitation learning to large manipulation datasets, yet training them solely on short-horizon action chunks spends most supervision on repetitive free-space transit rather than physical contact. In practice, a manipulation episode is organized around a small sequence of discrete spatial interactions: reaching a 3D point and closing or opening the gripper to grasp, place, insert, or fasten, while intermediate frames simply connect one endpoint to the next. We introduce EventVLA, which brings these gripper transitions directly into continuous VLA training as auxiliary spatial targets. For each arm independently, EventVLA identifies the next demonstrated gripper event and trains a lightweight head (528k parameters, 0.023% of the policy, zero added prefix tokens) to predict its world-frame 3D tool-center-point (TCP) position from the shared multimodal prefix. The flow-matching action expert is left unchanged, and the auxiliary branch is removed at inference for zero deployment overhead. Across 14 controlled configurations on 9 RoboDojo bimanual task categories (approximately 18,900 primary rollouts), EventVLA (G-next-mask) reaches 31.73 macro task score and 23.47% binary success rate (32.34 and 23.77% on an independent re-evaluation). It outperforms unmodified $π_{0.5}$ (29.44 / 22.52%) in 7 of 9 categories and fixed-offset $t+50$ TCP supervision (29.99 / 22.01%) in 7 of 9 categories, while an event-aligned dense DINOv2 baseline drops to 19.54 under the tested setup. Full-dataset analyses of the detected gripper events show why three target-selection choices matter: searching past the 50-step action horizon, masking post-interaction tails, and anchoring events at settling endpoints rather than motion onsets.

### 论文解读

#### 摘要翻译
EventVLA 针对连续视觉—语言—动作策略提出一种辅助空间监督：从演示中找出每只手臂下一次夹爪开合事件，并预测该事件对应的三维工具中心点。它不改变原有动作生成器，额外预测头只在训练时使用。作者在 RoboDojo 的九类双臂操作任务上报告了优于原始策略与固定时间偏移目标的宏平均表现，并分析事件搜索范围、片段尾部处理和事件锚点如何影响结果。

#### 方法动机分析
动作块中的多数帧用于接近、搬运和回撤，接触位置却常由少数抓取、释放或插入时刻决定。均匀模仿整段轨迹，容易学到局部运动规律，却没有明确提示“这段运动最终要到哪里”。论文的核心假设是：夹爪状态变化可以从演示中自动定位交互事件，事件发生时的末端位置能成为长程运动共享的、任务相关的空间目标。

#### 方法设计详解
输入是多视角 RGB、语言指令和双臂本体状态，经 Gemma-2B 编码为共享多模态前缀；原有 flow-matching 专家仍输出 50 步动作块。训练标签从演示关节状态经正运动学换算为世界坐标 TCP。左右臂分别向前查找有效轨迹段内最近的夹爪稳定事件，因此两臂可有不同目标；无限搜索范围让接近或搬运早期也能指向同一未来交互点。没有后续事件时，mask 取消该臂的空间损失，或用固定 t+50 位置作 fallback。一个标量注意力池化器读取已有前缀，再由 D→256→6 的小型 MLP 预测双臂三维坐标；有效目标上的 MSE 以 0.05 权重加入动作损失。新增头约 528k 参数，不增加前缀 token，部署时删除；动作分支保持原样。

#### 方法对比分析
固定时间偏移预测“过两秒手臂在哪里”，目标会随接近、搬运或回撤阶段漂移；事件目标则把多个观测对齐到下一次真实交互点。与关键帧策略相比，它仍以连续动作执行，并不要求推理时输入三维传感器或规划关键帧。与未来图像特征预测相比，它只监督紧凑的三维几何，减少背景外观变化的干扰。适用前提是能从演示状态可靠识别任务相关事件并计算末端坐标；该条件在其他机器人和任务上需要另行建立。

#### 实验分析（精简版）
在九类 RoboDojo 双臂任务上，EventVLA 的主评测宏平均 Task Score 为 31.73、完整任务成功率为 23.47%；原始 π0.5 分别为 29.44 和 22.52%，固定 t+50 TCP 为 29.99 和 22.01%。每种配置约评测 1,350 次闭环 rollout，使用 60,000 步检查点。结果显示事件目标在多数任务类别获益；但证据限于仿真基准，且不同训练随机种子的方差尚未验证。密集 DINO 对照也加入了额外查询 token，不能把全部差距单独归因于表示方式。

#### 实用指南
复现时需准备带关节状态、夹爪开合和有效片段边界的演示，以正运动学得到统一坐标系 TCP，并逐臂提取未来事件。论文使用 AdamW、batch size 256，在 60,000 步检查点评测，控制频率 25 Hz；还需对齐 π0.5 初始化、数据混合和闭环评测协议。文中列出项目页，但所读材料没有明确说明代码是否公开。迁移到移动操作可先验证事件检测和坐标标定；映射到自动驾驶关键状态变化只是研究设想，本文没有相关实验。

#### 总结
核心思想：让连续动作指向下一交互点
1. 从演示定位每只手臂的下一次夹爪事件。
2. 将事件处的末端位置转成三维监督目标。
3. 用轻量训练头塑造共享表征，再移除该头执行原策略。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.29910v1)
- [arXiv](https://arxiv.org/abs/2612.29910v1)

---

