time: 20261231

# Arxiv Computer Vision Papers - 2026-12-31

## Executive Summary

## 计算机视觉与具身智能论文执行摘要（2026年12月31日）

这批论文的共同焦点，是让视觉与世界模型更可靠地支持真实行动：模型不仅要识别或生成场景，还要保留对决策有用的信息，并在环境变化、执行反馈和机器人差异面前保持稳定。

### 主要趋势

- **世界模型从生成走向可检验、可交互。** OmniNWM-fast 将视频、深度、语义、占用和 LiDAR 预测结合，并支持按时间与视点查询场景；JEPA’s Last Exam 则通过成对决策任务检查模型是否保留了行动所需的区分。两者分别推进世界模型的构建与诊断。
- **具身系统更重视执行接口和闭环协作。** One Action Protocol for All Robots 试图用共同动作协议降低跨机器人迁移的接口成本；DriveSys² 研究高层智能体与持续响应环境的驾驶模型如何共享控制权。
- **训练改进开始针对失败机制。** ReCAST-WAM 将外观扰动限制在当前观测条件中，以干净未来轨迹监督动作；SOLVER 从失败轨迹中定位偏离点，并通过动作锚定保护已有技能。
- **几何测量与评测更强调证据和风险。** Vernier3D 把三维测量结果与图像证据、不确定区间结合；REAL 从能力、过程、成本与安全等维度评估物理智能，不再只看任务成败。

### 值得关注的论文

- **OmniNWM-fast** 展示了将因果生成、在线四维场景表示和多传感器预测整合的路线。其连续长序列结果与占用预测值得关注，但吞吐数据来自八张 H100，且长时几何仍可能偏移。
- **SOLVER** 针对机器人持续学习中的两个实际问题——失败轨迹信用分配和旧技能遗忘——提出了完整更新机制。仿真结果有提升，实机验证仍待补充。
- **Vernier3D** 将测量工具、不确定度和可视化锚点核验结合，体现了让视觉智能体输出可审查几何结果的思路；其效果仍受上游实例检测和场景尺度影响。
- **BAAI REAL** 提供跨推理、世界模型、仿真操作与实机任务的评测框架。值得留意的是，仿真与实机平均成功率存在差距，因此不同基准的分数不宜直接视为同一尺度。

### 新兴方向

1. **把条件变化与监督目标分开。** ReCAST-WAM 让当前画面适应外观变化，同时保留干净的未来和动作标签，为世界—动作模型的鲁棒训练提供了清晰范式。
2. **让智能体调用和组合模型内部能力。** Neural Network Programming Across Architectures and Modalities 尝试把冻结网络中的计算封装成可调用函数。其组合潜力值得跟进，但目前不少结果规模有限，机器人实验主要在模拟器中。
3. **以反事实和成对任务诊断决策能力。** JEPA’s Last Exam 通过改变条件并要求选择随之翻转，区分模型是否响应线索与是否真正做出正确选择。这类诊断可补充总体准确率和预测误差。
4. **让高层规划与低层控制分工。** DriveSys² 与 One Action Protocol 分别从控制权分配和跨本体动作接口切入，反映出具身系统正在从单一端到端策略转向可组合、可复核的运行架构。

### 建议优先阅读全文

若关注**世界模型及其评估**，优先读 OmniNWM-fast、JEPA’s Last Exam 和 REAL；若关注**机器人策略训练与部署**，优先读 SOLVER、ReCAST-WAM、One Action Protocol for All Robots；若关注**几何感知落地**，读 Vernier3D；若关注**生成式交互视频**，读 ActRehearse。对跨领域研究者，Neural Network Programming 提供了不同于继续微调模型的组合思路，值得结合其校准条件和实验范围审读。

---

## Table of Contents

1. [One Action Protocol for All Robots](#2612.45982v1)
2. [BAAI REAL: A Unified Evaluation Framework for Physical AI in Real-World Applications](#2612.46224v1)
3. [ReCAST-WAM: Rethinking Conditioning and Supervision Targets for Robust World-Action Modeling](#2612.46953v1)
4. [ActRehearse: Training-Free Robot Manipulation Video Generation via Simulated Action Replay](#2612.45857v1)
5. [OmniNWM-fast: Real-Time Interactive 4D World Modeling for Autonomous Driving](#2612.46525v1)
6. [DriveSys$^2$: How General-Purpose Agents Share Control with Driving Models](#2612.46665v1)
7. [Neural Network Programming Across Architectures and Modalities](#2612.46933v1)
8. [Keep What You Know, Fix As You Go: Evolving Vision-Language-Action Models Beyond Demonstrations](#2612.46774v1)
9. [JEPA's Last Exam: Benchmarking Decision-Relevant Distinctions in World Models](#2612.45727v1)
10. [Vernier3D: Beyond Human-Centric 3D Segmentation Toward Agent-Centric 3D Metrology](#2612.45964v1)

---

## Papers

<a id='2612.45982v1'></a>
## [One Action Protocol for All Robots](https://arxiv.org/abs/2612.45982v1)

**Authors:** Fengxiaoxiao Li, Chao Liang, Xu Huang, Yufeng Sun, Ke Chen, Jianhuan Lai, Tianyi Ding, Jiawen Chen, Zhipeng Zhang

**Published:** 2026-12-29

**Categories:** cs.RO

**Abstract:**

Scaling embodied intelligence requires not only stronger foundation-model agents (System2) and policies (System1), but also a shared physical execution layer (System0) that generalizes across robots and evolves independently. Today, demonstrations and policies remain coupled to robot-specific action spaces and controllers, forcing costly per-robot adaptation and preventing control advances from benefiting existing upstream models. We present Unified-System0 (US0), a runtime framework that decouples upstream action intent from hardware actuation via an extensible 111D Action Interface. This protocol unifies base motion, body and foot increments, 22-DoF canonical hand shapes, and gripper openings under shared physical conventions, while each robot's System0 maps targets to native commands via bounded whole-body optimization, geometric hand retargeting, and substep feedback. Across arms, multifingered hands, mobile manipulators, quadrupeds, and humanoids in simulation and on hardware, one protocol executes multi-robot teleoperation, egocentric human-to-hardware transfer, cross-hand manipulation, and agile maneuvers from triple jumps to inversions. Holding upstream models fixed, US0 transfers frozen System1 policies zero-shot to three heterogeneous target embodiments on each of two benchmarks, achieving 57.92% mean success on 50 RoboTwin tasks after transfer from ALOHA-AgileX and 36.67% mean skill completion on 10 more demanding whole-body mobile manipulation tasks in BEHAVIOR-1K after transfer from R1 Pro, and supports closed-loop System2 agents across four mobile manipulators. Conversely, upgrading System0 under fixed 111D commands lifts mobile manipulation success on 100 tasks from 38% to 44% by combining steering feedback with collision avoidance and doubles dynamic quadruped pass rates from 50% to 100% without skill regression. Code and benchmarks will be publicly released.

### 论文解读
#### 摘要翻译
具身智能的策略和智能体不断增强，但部署仍被机器人各异的动作通道与控制器割裂。作者提出 Unified-System0（US0），以可扩展的 111 维动作接口统一底盘、身体、足端、灵巧手和夹爪目标，再由每台机器人自己的执行层转换为原生命令。论文在多种仿真与实机演示中展示动作重放、零样本策略迁移和控制器升级。

#### 方法动机分析
跨机器人数据训练并未自动解决运行时接口问题：上游模型学到的动作仍可能绑定某款机器人的关节、夹爪或控制器。只传末端轨迹会遗漏底盘、足端和多指手；按新机器人重新训练又增加成本。作者的核心假设是，只要把任务空间意图及其时间语义定义成稳定的共同契约，就能把策略复用与本体控制拆开，并让底层控制器独立进化。

#### 方法设计详解
输入端可接收遥操作、第一人称演示、System1 策略或 System2 智能体。适配器将动作转换为同一 111D 向量：身体位姿增量 28 维、基座运动 9 维、两手规范角度 44 维、夹爪开度 2 维、四足端增量 28 维。身体和足端使用相对目标增量，手形与夹爪是绝对目标；能力掩码指出本体没有的部件，观测掩码指出输入中未观测的通道。
每个机器人上的 System0 根据本体配置维护目标状态，再执行受关节角范围和速度限制的全身优化，以加权位姿误差匹配身体目标。多指手先把规范手型映射成指间、指掌几何，再在目标手的关节耦合约束下求可行角度并平滑。为抵消移动底盘的漂移，系统把末端目标保持在世界坐标，并在每个物理子步按实测底盘姿态重新投影。迁移冻结策略时还需对齐相机、基座和初始末端姿态；升级控制器时则用相同初态、时间戳和动作流回放，减少策略行为变化对结果的干扰。

#### 方法对比分析
既有跨本体工作多在训练数据层共享，运行接口常限于夹爪、关键点或单类全身动作。US0 的区别是把底盘、四肢、多指手及来源掩码放进同一运行时协议，并把本体差异留给 System0。它适合需要复用演示或冻结策略、同时希望独立比较低层执行器的多形态系统；代价是仍需本体标定、运动学配置和可靠约束。

#### 实验分析（精简版）
在 50 项 RoboTwin 任务上，冻结策略迁移至三种目标臂时，全部几何和相机对齐后的平均成功率为 57.92%，全部关闭时为 17.83%；源机器人为 75.87%，说明迁移有明显收益但仍有差距。在 BEHAVIOR-1K 上，System0 逐步加入转向反馈与避碰后，PETAL 的 100 项任务成功数从 38 增至 44。Go2 的 MuJoCo 配对回放由 12/24 次通过升至 24/24。System2 端到端任务完成仍稀疏，外观对齐对不同目标机器人也并非总有帮助。

#### 实用指南
论文给出的 A2WLA 策略训练基线使用 8 张 A800、全局 batch 256、峰值学习率 7.5×10⁻⁵；两个基准分别训练 60,000 和 80,000 步，输出长度为 50 步的动作块。复现还需要相机与基座标定、本体运动学及关节约束。作者称代码和基准将公开，论文没有证明它们已发布。迁移到机器人平台时，先固定坐标与动作时序，再逐项验证掩码、手型映射和底盘反馈。

#### 总结
核心思想：让任务意图跨机器人执行
1. 将多来源命令编码为共同动作目标。
2. 由本体执行层求解受限的原生控制。
3. 冻结上游并对齐几何，或回放相同命令评估控制器。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.45982v1)
- [arXiv](https://arxiv.org/abs/2612.45982v1)

---

<a id='2612.46224v1'></a>
## [BAAI REAL: A Unified Evaluation Framework for Physical AI in Real-World Applications](https://arxiv.org/abs/2612.46224v1)

**Authors:** Dahui Gao, Kewei Shi, Meishan Guo, Lu Liu, Ruonan Wu, Xiangrui Hou, Jiayi Zhou, Chaozhuo Li, Chenhao Yu, Yaodong Yang, Wei Cui, Bowen Qin, Xi Wang, Jiakang Liu, Wenxuan Song, Boyuan Chen, Yuhao Zhang, Huanran Wang, Huan Yang, Shaqi Luo, Guocai Yao, Pengwei Wang, Zhiwei Yu, Yance Jiao, Zhe Lin, Haoyu Zhu, Guozheng Li, Bingqing Wei, Yuanchen Su, Junyang Shu, Yuanzhi Liu, Shuo Zhang, Yuxuan Zhang, Ruining Chang, Tairan Peng, Jingbin Wang, Yufei Liao, Changwen Dong, Yongtao Wang, Kongming Liang, Zheqi He, Xuejing Li, Ying Liu, Jingshu Zheng, Haiyu Xu, Wenting Zhang, Borong Zhang, Tianlin Huo, Ziyuan He, Yuwan Liu, Zhaoxing Ren, Chenyang Zhao, Boning Zhao, Ruoxuan Feng, Di Hu, Wanyue Zhang, Shuo Ren, Han Dong, Zhi Lu, Yang Yang, Qiwei Ye, Chongxuan Li, Hongyang Li, Huazhe Xu, Bo An, Jun Wang, Yonghua Lin, Zhongyuan Wang, Tiejun Huang

**Published:** 2026-12-29

**Categories:** cs.RO, cs.AI

**Abstract:**

High task success rates alone do not guarantee that Physical AI systems are ready for real-world deployment. Practical applications also demand high-quality task execution, efficiency, cost-effectiveness, safety, stability, and continual learning. We introduce REAL (Real-World Physical AI Evaluation Arena & Leaderboard), a unified framework for diagnosing Physical AI capabilities. REAL organizes 55 capabilities into 14 dimensions across five domains: Foundational Intelligence, Adaptive Learning, Human-Robot Coexistence, Safety and Reliability, and Practical Applicability. It explicitly maps capabilities to tasks and evaluation metrics, revealing strengths and weaknesses that aggregate scores can obscure. REAL supports evaluation of models, robotic systems, and applications in digital, simulated, physically replicated, and real-world environments. We introduce four benchmarks for world models (REAL-WM), embodied reasoning (REAL-ER), manipulation in simulation (REAL-MS), and manipulation on real robots (REAL-MR). We evaluate 59 distinct models, including 18 world models, and find substantial limitations in physical understanding and prediction, temporal reasoning, action execution, and generalization to novel tasks. Most models struggle to consistently satisfy safety constraints under the tested risk conditions. Vision-Language-Action (VLA) models and World Action Models (WAMs) often require substantial computation and prolonged post-training for task adaptation yet remain weak on unseen tasks. Control policies based on multimodal foundation models, exemplified by GPT-6 Astra, demonstrate strong generalization but still fall short of practical deployment requirements in task success rates, cost, efficiency, and safety.

### 论文解读

#### 摘要翻译
本文提出 REAL（Physical AI 真实应用评测体系与排行榜），将物理智能能力拆为五个领域、十四个维度和五十五项能力，并用任务与指标建立对应关系。作者提供具身推理、世界模型、仿真操作和真实机器人四类基准，共评估五十九个模型。结果显示，模型在物理理解与预测、时间推理、执行和新任务泛化上仍有明显不足；在风险条件下持续满足安全约束也很困难。部分 VLA 与世界动作模型适配任务需要大量计算和后训练，却仍难处理未见任务；多模态模型直接控制机器人虽表现出泛化能力，成功率、成本、效率和安全仍未达到实际部署要求。

#### 方法动机分析
单看任务成功率会掩盖执行质量、耗时、资源成本、风险和环境变化下的稳定性，也难区分失败来自理解、规划还是动作。不同模型常被放在不同任务与环境测试，结果不容易解释。核心痛点是成功率不能揭示能力短板和部署风险。REAL 的出发点是先描述真实应用需要什么能力和约束，再把能力逐层落到任务、观测证据及评分规则。

#### 方法设计详解
框架按五个领域、十四个维度、五十五项能力和一百五十八个指标组织。每项指标需对应可检查任务和证据；公式适合明确量值，视频开放输出可由视觉语言模型判断，实体任务可由专家按规则审查。分数从指标逐层向上等权汇总，使大量题目不会自动获得更高权重；缺失项保留为空。

四种基准对应不同问题：REAL-ER 用 13,262 个问答测 32 个 VLM；REAL-WM 用 1,142 个任务测 18 个世界模型，结合逐帧问答、事件时间与语义匹配、轨迹和物理量；REAL-MS 在仿真里用 98 个闭环任务记录成功率和阶段进展；REAL-MR 用 50 个真实机器人任务记录阶段表现、动作质量和资源。ER 中通用模型走各自 API，开源模型本地运行；WM 生成视频并离线评分，模型可用输入和预算不完全相同。MS 对任务集进行多任务训练，不读取特权仿真状态；MR 用本基准的 23 个训练任务数据后训练，再测训练任务及变体，每任务运行十回合。

#### 方法对比分析
相较只用成功率排榜，REAL 加入阶段进展、物理关系、场景变化、危险约束、训练与推理成本，能拆解失败来源。它也区分静态问答、开环视频预测、闭环仿真和实体机器人执行。代价是四类基准使用不同任务、模型接口和评分方式；即使都转成 0–100，也不能直接把各基准分数当成同一尺度。其统一性主要体现在能力组织和诊断思路，而非所有模型接受完全相同的操作测试。

#### 实验分析（精简版）
具身推理中，Gemini 4 Argon 得分 75.5，GPT-6 Astra 为 71.8；分差应结合约 1.05–1.29 分的置信区间半宽理解。世界模型中 HappyWan 得分 56.77；十八个模型的自适应学习均值仅 19.21，而基础智能均值为 46.96。仿真操作的头名 π0.5 为 59.35。真实机器人测试中 InternVLA-A1.5 为 66.56；仿真五任务平均成功率 70.7%，实机为 50.6%，平均低 20.2 个百分点，虽然模型排序相关仍达 0.94。说明仿真排名有参考价值，但分数不能代替实测；未见任务和风险场景表现尤其弱。

#### 实用指南
迁移与部署时，先列出能力和风险，定义任务、成功条件、过程分与可观测证据；再固定机器人、场景、提示、推理预算和回合数。分别报告成功率、成本及覆盖率，先用仿真筛查，再以真实场景验证；安全结果同时报告正常条件完成率和风险条件合规率。

#### 总结
REAL 的主要贡献是把物理智能评测从单一成败扩展成可追踪的能力诊断。报告反复显示，外观保持或仿真高分不足以证明真实操作可靠。
1. 从应用需求建立能力与任务映射。
2. 用分层指标同时观察结果、过程、安全和成本。
3. 逐步从离线测试走向闭环仿真与实机验证，并保留各环境的分数差异。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.46224v1)
- [arXiv](https://arxiv.org/abs/2612.46224v1)

---

<a id='2612.46953v1'></a>
## [ReCAST-WAM: Rethinking Conditioning and Supervision Targets for Robust World-Action Modeling](https://arxiv.org/abs/2612.46953v1)

**Authors:** Shubin Chen, Zhiyuan Liu, Zhihao Zhan, Jianhao Lai, Guangrun Wang

**Published:** 2026-12-29

**Categories:** cs.RO

**Abstract:**

World-action models (WAMs) couple future world prediction with action generation to ground physical control, yet policies fine-tuned on clean demonstrations degrade sharply under visual scene shifts. Clean demonstrations lack distractors, while uniform video losses reconstruct static backgrounds alongside task motion. Online augmentation adds visual diversity without extra sensors or generative editors, but shared causal video tokenization entangles current conditioning with future supervision targets: full-clip donor mixing injects clutter into future targets, while single-pass initial-frame edits leak donor features into future latents via causal temporal convolutions. We introduce ReCAST-WAM, which applies clip-coherent appearance transforms to the anchor clip and mixes an in-batch cross-scene donor frame only into the current observation. Separately encoding the mixed observation with the frozen video tokenizer eliminates temporal leakage (0.00% vs. up to 20.99% shift under single-pass encoding) and keeps future video latents donor-free. Theoretically, expected flow-matching loss over donor and weight draws fits clean anchor velocities while penalizing donor-induced variance. Across all 50 RoboTwin 2.0 tasks, ReCAST-WAM transfers across three WAM backbones without architectural or inference changes, raising Random-scene success from 48.78% to 71.90% on OpenWAM-$α$, 4.20% to 55.28% on Fast-WAM, and 72.50% to 80.88% on InternW0-$Δ$ (reaching 92.14% Clean and 86.51% Average, surpassing comparably sized 4D, RGB-D, and teacher-aligned WAMs). Rollout audits confirm sharper object-centric attention, clutter filtering, and +4.75 dB PSNR on moving robot arms. On physical Dual-Piper and Franka robots, ReCAST-WAM outperforms OpenWAM and matches or exceeds $π_{0.5}$ under severe clutter, with negligible training overhead and zero test-time cost.

### 论文解读

#### 摘要翻译
世界—动作模型（WAM）把未来世界预测和动作生成结合起来，让控制建立在对物体运动的推断上。但用干净示范训练的策略遇到新背景、灯光和桌面杂物时容易失灵：示范里缺少干扰物，均匀视频损失还会迫使模型重建静态背景。本文提出 ReCAST-WAM：对锚点视频做时间一致的外观增强，只把跨场景 donor 混入当前观测，并另行编码这帧，保持未来视频目标和动作标签干净。这样既扩展条件外观，也避免因果视频编码把 donor 特征泄漏到未来潜变量。方法在三种 WAM 骨干和机器人实机任务中提升杂乱场景表现，训练开销很小，推理无需改动。

#### 方法动机分析
普通单步行为克隆可以随意扰动当前图像，因为图像与动作标签分开；WAM 的视频片段却同时提供当前条件和未来监督。整段 donor 混合会让未来目标带上与锚点动作无关的物体；只改第一帧再一次性编码，也会被因果时域卷积传播到后续潜变量。作者的核心假设是：机器人可以在外观各异的当前视野下执行同一动作，但未来轨迹监督必须继续对应锚点示范。让条件变化、目标不变，才会促使模型忽略与任务无关的场景差异。

#### 方法设计详解
输入是三路 RGB 拼接窗口、九个抽样时刻、32步动作块、本体状态和语言指令。第一步，对整段锚点视频同步施加颜色、曝光、噪声、轻微裁剪和旋转等变化，保持连续帧的增强一致。第二步，在当前帧上取同批另一条示范作为 donor，以0到0.4的随机权重做 RGB 凸组合，锚点仍占至少六成。第三步，冻结 VAE 分别编码未混合锚点全片和混合后的当前帧：前者去掉首个潜变量后产生未来视频目标，后者只提供当前条件。于是因果卷积没有机会把 donor 写入未来目标。第四步，原有视频 DiT 与动作 DiT 仍通过联合注意力预测未来视频和动作流，二者监督都来自锚点轨迹。论文给出的全局 batch size 为256；OpenWAM、Fast-WAM仿真微调5轮，InternW0-Delta沿用10轮设定。训练额外增加一次冻结 VAE 的单帧前向。

#### 方法对比分析
ReCAST-WAM直接改造 RGB 训练输入及其编码路径，不增加深度、框标注或教师网络，也不改骨干结构。区别的关键不只是“混图”，而是明确区分当前条件和未来目标：混合只进入条件分支，干净锚点继续承担监督。相比整段混合，它不要求模型重建 donor 杂物；相比单次因果编码，它阻断首帧到后续潜变量的时域泄漏。适合已采用未来视频联合训练、但部署环境存在视觉杂物变化的 WAM。

#### 实验分析（精简版）
在 RoboTwin 2.0 全部50项任务、每项50条干净示范的适配设置下，OpenWAM 的随机场景成功率由48.78%升至71.90%，清洁场景则由88.44%变为86.08%；Fast-WAM由4.20%升至55.28%，InternW0-Delta由72.50%升至80.88%。另在十任务杂物因素评估中，OpenWAM基线48.00%的成功率升到84.50%。实机涵盖Franka单臂和Dual-Piper双臂四项任务，每个策略每个难度十次，ReCAST-WAM在四个困难设置都超过OpenWAM。局限是部分任务清洁表现下降，且实机次数较少；这些结果不能直接说明更广泛部署的成功率。

#### 实用指南
论文未说明发布 ReCAST-WAM 实现代码；文中提到的官方或已发布检查点属于骨干模型。复现需有三视角 RGB、动作与本体状态对齐的轨迹、可用的预训练 WAM 及冻结视频 VAE，并实现“完整锚点片段编码 + donor 混合当前帧单独编码”。注意跳过无效或尾部填充帧，保持 ClipAug 跨时间一致；该额外编码只在训练使用。迁移时应先检查清洁场景精细操作是否退化，并单独验证相机布局与骨干的历史记忆路径。

#### 总结
核心思想：扰动当前，守住未来

1. 同步增强锚点片段，丰富外观。
2. 当前帧混入少量跨场景杂物，单独编码。
3. 用未混合锚点未来和动作训练原 WAM。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.46953v1)
- [arXiv](https://arxiv.org/abs/2612.46953v1)

---

<a id='2612.45857v1'></a>
## [ActRehearse: Training-Free Robot Manipulation Video Generation via Simulated Action Replay](https://arxiv.org/abs/2612.45857v1)

**Authors:** Yilu Sun, Weicheng Fang, Chengbing Ying, Zaiyang Song, Nanfei Ye, Lingyi Du, Yu Liu, Xunzhao Yin, Yu Li

**Published:** 2026-12-29

**Categories:** cs.CV

**Abstract:**

Pretrained video models offer a promising approach to modeling robot-environment interactions in embodied intelligence by synthesizing future scenes from robot actions. However, video models can generate visually plausible sequences with physically inconsistent robot-object interactions, while reconstruction-based simulation remains sensitive to errors in scene geometry and physical properties. We introduce ActRehearse, a framework that explicitly computes robot-object interactions during condition construction for video generation. It reconstructs a manipulation scene from an initial image and metric scene cues without predefined object assets, combining observation-based geometric fitting, functional-orientation constraints, and stable initialization to preserve image alignment and support stability. We then simulate the given robot motion in this scene, applying bounded auxiliary forces and torques to manipulated objects to mitigate interaction errors caused by modeling inaccuracies. We render the robot motion and resulting object responses together into a condition video for a frozen pretrained video generator, separating interaction computation from appearance synthesis. We evaluate ActRehearse across 600 episodes from RoboTwin, RoboDojo, and DROID with two video generators. With MiniMax H3, ActRehearse exceeds the strongest evaluated baseline by 6.23 points in mean WorldArena Overall score.

### 论文解读

#### 摘要翻译
预训练视频模型可以根据机器人动作生成未来画面，但画面好看不代表抓取、搬运等交互符合物理规律；从单张图重建场景再仿真，也会受几何和物理参数误差影响。ActRehearse先重建并稳定操作场景，再回放机器人动作、显式计算物体响应，把两者一起渲染成条件视频，交给冻结的视频生成器合成最终画面。它不需要针对任务训练生成模型，在三个数据集的600段示范上测试。

#### 方法动机分析
只给机械臂轨迹时，视频模型还得猜物体是否被抓住、何时移动，因而可能重现手臂却漏掉任务结果。仿真能补上物体运动，但重建物体略有偏差就可能导致起始位姿不稳、接触关系错误。论文的核心假设是：只要初始场景对齐且稳定，并用受限的辅助力矩弥补残余误差，模拟得到的机器人与物体联合运动就能成为更可靠的生成条件。

#### 方法设计详解
输入包括初始图像、任务指令、带时间戳的关节和夹爪参考，以及相机标定、机器人几何和度量场景线索。首先识别实例并取得掩码、标定深度；从图像重建物体网格，再拟合尺度、位置与朝向，使网格投影和可见深度贴合观察。对图像和网格都能确认的杯口或底面，用功能方向约束朝向。随后在重力和接触下试放物体，剔除会明显滑动或倾倒的位姿，重新拟合到初始图像，并验证整场景稳定。

接着在物理模拟器中按原时间线回放机器人动作。夹爪闭合到重新张开的时间段是辅助控制窗口；接触信息优先，结合两指间区域的距离挑选关联物体。方法记录激活时物体相对夹爪的位姿，计算当前状态与目标状态的差，再施加有上限的辅助力和力矩；控制渐入渐出，并与重力和接触一起积分，不直接改写物体位姿。最后把机器人和物体的模拟状态投影为条件视频，与初始图像、任务文本共同输入MiniMax H3或LTX-2.5-22B。生成器和LTX适配器均保持冻结。

#### 方法对比分析
动作条件模型从数据学习物体响应，可能受训练域限制；重建仿真方法具备显式物理过程，但容易把几何误差传成错误抓取。ActRehearse的区别是把仿真物体响应和机器人动作同时编码进视频条件，并以闭合窗口内的有界辅助控制处理重建误差。适用场景是有动作参考、相机/机器人几何可用的离线操作视频预测；它不是从视频直接学习的控制策略。

#### 实验分析（精简版）
作者在RoboTwin、RoboDojo、DROID各评测200段，并用WorldArena 2.0的15项指标评分。MiniMax H3版本跨数据集平均Overall为63.93，最低分为57.80；最强基线PhysOmni-LTX分别为57.70和52.18，平均与最低分分别提升6.23点和5.62点。移除物体运动后，消融集上的交互质量从68.22降到58.89，指令遵循从64.89降到48.00。结果支持联合建模的价值，但单图遮挡、未观测物理属性及生成器对长序列条件的遵循仍有限；DROID是现实采集数据评测，不是实体部署。

#### 实用指南
正文没有说明ActRehearse代码是否开源。复现依赖实例分割、网格重建、深度标定、相机外参、机器人URDF和物理仿真。关联检查频率为30 Hz，夹爪误差门限30 mm、捕获距离10 mm，辅助控制用0.10秒渐入；视频推理配置为H3在A800 GPU上24 fps、29次去噪更新，LTX在RTX 5090 GPU上30 fps、11步。迁移到新机器人时需先校准相机和夹爪几何，再检查场景稳定与对象关联。

#### 总结
核心思想：先模拟交互，再生成外观
1. 从图像恢复并稳定场景。
2. 回放动作，显式模拟物体响应。
3. 联合渲染运动条件，再生成视频。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.45857v1)
- [arXiv](https://arxiv.org/abs/2612.45857v1)

---

<a id='2612.46525v1'></a>
## [OmniNWM-fast: Real-Time Interactive 4D World Modeling for Autonomous Driving](https://arxiv.org/abs/2612.46525v1)

**Authors:** Bohan Li, Hongsi Liu, Shu Han, Baorui Peng, Hu Zhu, Chao Ma, Xin Jin, Hao Zhao, Xiaokang Yang, Wenjun Zeng

**Published:** 2026-12-29

**Categories:** cs.CV

**Abstract:**

Driving world models typically generate video along a single ego trajectory, coupling scene evolution to the observer's viewpoint. We present OmniNWM-fast, a real-time interactive 4D driving world model that unifies action-controlled causal generation, online 4D scene reconstruction, and lightweight 3D sensor prediction. Building on OmniNWM's joint multimodal latent space and canonical Plucker ray maps, we distill a 50-step bidirectional generator into a few-step causal model with a rolling key-value cache. Staged distillation limits long-horizon drift across modalities. To sharpen RGB images while preserving metric depth and semantic alignment, we introduce geometry-protected Frechet distance calibration with frozen ConvNeXt features and asymmetric gradient projection. Each decoded frame updates a four-layer 4D Gaussian scene without per-scene optimization. Decoupling scene time from viewing pose enables continuous off-trajectory navigation and frozen-time inspection. A single-pass refiner uses past observations to fill disocclusions in real time. A joint sensor head uses a shared encoder and ego-motion-aligned history to predict 3D semantic occupancy and LiDAR returns. On nuScenes, map-free OmniNWM-fast streams RGB at 19.2 FPS with four steps and 31.5 FPS with two steps on eight H100 GPUs. It reduces long-horizon rollout FVD by 70.3% relative to HD-map-conditioned OmniDreams. Compared with OmniDreams paired with monocular depth and semantic predictors, it achieves 1.78 times the front-frustum occupancy IoU and twice the front LiDAR range recall. On a single GPU, OmniNWM-fast renders refined views at 29 Hz and predicts joint sensor outputs at 90.6 Hz. It also transfers zero-shot to unseen nuPlan camera rigs.

### 论文解读

#### 摘要翻译

OmniNWM-fast把动作可控的因果多模态生成、在线4D重建和三维传感器预测整合成驾驶世界模型。它将50步双向生成压至每块2至4步，并以结构特征校准提升图像细节、保护度量深度和语义。生成帧写入分层4D高斯场，允许固定场景时刻切换观察位姿，并同步预测语义占用与LiDAR回波。

#### 方法动机分析

传统驾驶世界模型通常只沿固定自车轨迹生成视频，难以回答侧移后可见内容、冻结时刻邻近视点或被遮挡处的占用与激光回波。双向扩散要等待未来片段并进行多步采样；改成因果生成又会把预测误差带入后续历史。若只优化图像逼真度，深度和语义也可能漂移。作者因此假设：共享对齐的RGB、深度和语义潜变量配合射线动作条件，可把世界演化与相机查询拆开，得到可连续预测、可三维观察的场景。

#### 方法设计详解

输入是前视参考帧、轨迹动作和同步RGB、度量深度、语义。预训练因果VAE编码并拼接三种信号；归一化Plücker射线提供相机与自车运动条件。MMDiT使用块级因果注意力和九位置滚动KV缓存。蒸馏先适配因果结构，再用flow-map/一致性目标初始化少步采样，继而在学生自生成序列上训练以抑制误差累积，最后用冻结ConvNeXt结构特征校准FD。视觉梯度与深度、语义目标冲突时，辅助梯度会被投影并限幅，优先保留图像结构改进方向。

每个新帧由度量深度反投影进四层4D高斯场：长期静态几何提供背景，近期像素对齐层保留细纹理，动态层按时间隔离车辆等物体，天空单独处理。查询可以独立选择场景时刻和六自由度相机位姿。单次因果refiner把此前观测到的静态像素重投影到新视角，并补全空洞；修复只用于显示，不写回度量场。传感器头用共享视觉编码器和自车运动对齐的历史特征，分别形成时序BEV占用预测与极坐标LiDAR命中、距离预测。默认前视分辨率为448×800，每潜变量块4步；2步版本用于更高吞吐。

#### 方法对比分析

相较固定轨迹视频模型，这套系统维护可查询时空场，并联合生成RGB、深度、语义、占用与LiDAR。相比前身OmniNWM，它把50步离线生成变为少步因果流，并增加在线4D地图、空洞修补和传感器预测。适合需要切换视点或同时评估视觉与传感器信号的驾驶仿真。

#### 实验分析（精简版）

nuScenes实验使用700个训练场景和150个验证场景。在连续193帧评测中，四步模型FVD为165.96，HD-map条件OmniDreams为559.50，论文报告误差指标降低70.3%；此比较有条件差异，OmniNWM-fast为map-free。16秒前视占用SC IoU为20.97%，OmniDreams配单目深度/语义基线为11.8%。生成吞吐在8张H100上为19.2 FPS；nuPlan只报告无微调的定性转移展示。未见区域和急转弯仍可能产生平滑补纹理或长时几何偏差。

#### 实用指南

作者称项目页提供演示与代码，但未说明许可和完整复现资源。推理默认前视448×800、每块4步；复现需保留多模态同步与度量尺度，并分别核对长时FVD、几何对齐、占用和LiDAR协议。8卡H100吞吐不能代表单卡生成性能；29 Hz视点查询和90.6 Hz传感器头是独立阶段测量。迁移到新相机架或机器人时，还需重校外参与类别，并实测时序和传感器误差。

#### 总结

核心思想：把驾驶世界变成可查询的4D流

1. 射线动作控制同步RGB、深度和语义生成。
2. 分层高斯场累积几何，按时刻和视点查询并补洞。
3. 对齐历史特征，联合预测占用体素与LiDAR回波。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.46525v1)
- [arXiv](https://arxiv.org/abs/2612.46525v1)

---

<a id='2612.46665v1'></a>
## [DriveSys$^2$: How General-Purpose Agents Share Control with Driving Models](https://arxiv.org/abs/2612.46665v1)

**Authors:** Zhiliu Liu, Qifeng Li, Yuxuan Yang, Xiaosong Jia, Junchi Yan

**Published:** 2026-12-29

**Categories:** cs.RO, cs.CV

**Abstract:**

Recent advances in multimodal reasoning and tool use have spurred efforts to apply general-purpose agents directly to decision-making in the physical world. In autonomous driving, an agent may need to change a vehicle's path while retaining a trained driving model's ability to respond to traffic along it. We introduce DriveSys$^2$, a framework in which a System 2 agent decides which aspects of motion to control and which to leave to a frozen System 1 driving model. The model continues to react to new observations between agent decisions. Across three benchmarks, we evaluate DriveSys$^2$ with four System 2 agents and four frozen System 1 driving models. On Bench2Drive v0.0.3 (220 routes), GPT-6.3 Astra with SimLingo achieves a Driving Score of 96.96, preserving 147 of SimLingo's 150 successful routes and adding 55. On 193 routes, the agent uses full delegation, shared control, and takeover within the same drive. With DrivoR, the same agent raises HUGSIM HD-Score from 32.53 to 67.49. We also examine why the one-shot planning setting of NAVSIM v2 cannot capture how frontier agents use feedback to revise their plans during execution.

### 论文解读

#### 摘要翻译
DriveSys²研究通用智能体怎样与已经训练好的驾驶模型协作。智能体可规划绕行或改变速度，但交通会在两次决策之间变化；驾驶模型则持续读取新观测并调整控制。框架让智能体选择哪些运动交给驾驶模型、哪些自己指定，以及何时重新评估，并在三个驾驶基准上测试多种智能体和冻结驾驶模型。

#### 方法动机分析
驾驶模型擅长及时反应，却可能无法主动完成借道、绕障等长程机动；通用智能体能理解目标与复杂场景，但推理较慢，若全盘替代驾驶模型，就失去后者在新交通状态下形成的制动、跟车等反应。作者的关键假设是：两者可以同时保留能力，控制权按方向与速度等维度拆分，并随执行进展调整。协作的重点因此是判断何时委托、何时干预，以及干预到什么程度。

#### 方法设计详解
输入包括相机图像、车辆状态、导航、驾驶模型最新提案和持续更新的机动上下文。上下文保存目标、策略、待检查项与恢复方案；智能体也可查看多视角区域和历史画面，估算道路几何与距离，预览路径执行和车身扫掠范围。

每次复查，智能体输出控制模式、运动参数、下次复查时间和新上下文。全委托由驾驶模型控制转向与速度；全接管由智能体控制两者；部分共享有两类：智能体限速但保留驾驶模型路径，或智能体覆盖路径而保留驾驶模型的油门与制动。执行器在每个控制步继续读取驾驶模型的新提案，配合固定的当前指令生成实际控制，因此即使智能体暂时接管，驾驶模型仍在更新。

系统把意图、预演与实测运动对齐在车辆坐标系中，并将路径锚定于决策时位姿，避免车辆移动造成目标漂移；预测和实测偏差可触发修订。稳定驾驶约每0.5秒复查，关键交互缩短至0.1或0.2秒；异常制动、运动或进展可提前唤醒智能体。

#### 方法对比分析
与让大模型独立输出整套动作相比，DriveSys²保留专用驾驶模型的快速反应；与一次性挑选整条候选轨迹相比，它能分别配置转向和纵向控制，并在执行中再次分配。核心贡献是把控制分工和复查时机纳入规划，再用预测与真实执行结果支持交接。适用于有可靠低层策略、又需高层处理长尾机动的闭环系统；如果接口无法拆分控制通道，部分共享的收益便难以实现。

#### 实验分析（精简版）
Bench2Drive的220条路线中，GPT-6.3 Astra与SimLingo组合取得Driving Score 96.96、成功率91.82%（202/220），原生SimLingo为85.71和68.18%（150/220）；组合保留147条原有成功路线并新增55条。HUGSIM Official 436中，与DrivoR组合的HD-Score为67.49，对照为32.53。44路线消融中，去掉部分共享后成功率由90.91%降到79.55%。模拟器在智能体推理时暂停，且没有实车验证。NAVSIM单次预测综合EPDMS为52.94，低于DrivoR的54.57；背景交通路径延伸缺陷也影响结果解释。

#### 实用指南
复现时需保留驾驶模型持续更新、控制通道拆分、位姿锚定、执行预测和实测反馈，并按平台校准模型与控制器。Bench2Drive以20 Hz运行，路线仿真上限120秒；关键场景约0.1–0.2秒复查，稳定时约0.5秒，推理期间模拟器暂停。正文未给代码仓库链接。迁移到机器人可让低层保持快速闭环、高层临时接管部分命令，但真实时延和安全性仍需实机验证。

#### 总结
核心思想：按需共享控制权
1. 读取当前场景、车辆状态和驾驶模型提案。
2. 选择委托、部分共享或接管，并预览执行效果。
3. 低层持续响应新观测，高层依据实测结果再分配控制。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.46665v1)
- [arXiv](https://arxiv.org/abs/2612.46665v1)

---

<a id='2612.46933v1'></a>
## [Neural Network Programming Across Architectures and Modalities](https://arxiv.org/abs/2612.46933v1)

**Authors:** Mohan Liu

**Published:** 2026-12-29

**Categories:** cs.LG, cs.AI, cs.RO

**Abstract:**

A trained neural network contains many high-level functions that are difficult for humans to implement through conventional programming. A general mechanism for people to understand, extract, and invoke these functions directly has long been lacking. We propose a method for programming neural networks that uses techniques including unsupervised concept discovery and unpaired semantic alignment to help people understand a network's internal computations, construct new programs, and extend what the network can do.   In robotics, a model trained only on individual skills used this method to perform two composite tasks unseen during training with a 94% success rate and no parameter updates. We discovered and invoked high-level functions within a world model, including one that determines whether a gripper is holding an object. When scenes changed, we used auxiliary visual observations to modify internal propositions, raising task success on LIBERO-Plus from 45.69% to 77.32%. In physical dynamics, simply combining a high-level function with binary search gave the model a new ability to compute the minimum force required to tip an object over. We also obtained promising results in audio, financial time series, and other domains.   Building on these findings, we implemented NFunc, a neural network programming system that provides a common programming interface and runtime for describing, encapsulating, invoking, and composing neural functions. People can independently extract, invoke, and combine high-level functions within neural networks to give them capabilities beyond their training objectives. This opens a line of research into how AI capabilities can grow beyond increases in model scale.

### 论文解读
#### 摘要翻译
训练好的神经网络可能学会人类难以手写的高层计算，但通常只能经预设输入输出使用。本文提出“神经网络编程”：从冻结模型的中间状态发现可复用计算，将其封装成函数，再由外部程序调用和组合。作者展示了机器人技能组合、场景适应、临界力搜索，以及语音、金融序列和语言模型中的实例，并实现统一接口与运行时 NFunc。

#### 方法动机分析
很多组合任务要求模型重新训练或额外添加专用模块，已学会的判断和中间计算却被埋在网络内部。作者的核心假设是：这些计算会在多个输入中留下可聚类的表示和依赖关系；通过干预并观察后续预测，能够验证其作用。这样，网络提供可复用的计算能力，外部程序提供分支、循环和搜索逻辑。假设的难点在于内部状态可能多义，语义对应也会随环境和上下文变化。

#### 方法设计详解
目标网络训练后保持冻结。系统先从未标注观测中收集各轮中间 proposition，按轮归一化、聚类，并结合共现、时间关系、输入变化及内部干预建立依赖图。再把 proposition 关系结构与候选词语关系结构进行无配对匹配；候选语义不确定时，写入候选状态并比较后续预测反馈，逐步排除不符项。对目标计算追踪必要上游分支、剪枝并验证输出，得到可登记的函数或子图。

调用时，编译器将程序指令转为 READ、WRITE、CALL、内部地址和写入值。动态寻址处理随情境变化的位置；反馈可校正写入。函数既可在原网络运行过程中读写，也可作为独立子图运行，结果进入程序内存，再供条件、循环或二分搜索使用。机器人视觉模型的训练集和校准集只含单项技能历史，组合轨迹留作测试；组合程序再安排技能调用。动力学实验把 tipping 判断交给二分搜索，求训练目标中没有的临界力。

#### 方法对比分析
与只标注或解释某个神经元、一次性编辑激活相比，本文把内部计算组织成带输入输出约定、可重复调用的函数库，并连接到常规程序。与传统技能库调度相比，它还试图发现和操纵网络内部的判断及预测子图。主要贡献是从无监督候选发现、因果式干预验证到可组合执行的完整接口链。实际价值取决于地址稳定性、语义反馈是否有区分力，以及基础网络是否已有可靠技能。

#### 实验分析（精简版）
在 313 个 LIBERO-Plus 官方扰动上，定向修改内部定位状态后成功率为 77.32%，原模型为 45.69%；错址写入仍为 45.69%。配对结果救回 104 次失败，但也破坏 5 次原成功。在 384 个物体上，独立 tipping 函数配合 12 轮二分搜索的临界力中位相对误差为 0.58%，完整轨迹预测器为 0.49%。多项实验支持可组合性，但多数设置规模有限，机器人结果来自模拟器，且不同领域的语义校准条件并不相同。

#### 实用指南
论文列出实验代码、记录、训练权重与复现工具的 GitHub 仓库，以及 NFunc 协议、编译器、运行时和 SDK 仓库。复现时需记录模型冻结条件、用于校准的观测、地址选择、写入反馈和任务判据，并设置错址或随机干预对照。迁移到机器人可考虑把接触、抓取或局部化判断封装为函数，由控制器决定重试与调用顺序；这属于迁移推断，仍需在真实硬件、不同场景和安全约束下验证。

#### 总结
核心思想：把内部计算变成可组合函数
1. 收集中间状态，聚类并建立依赖。
2. 对齐候选语义，用干预和预测反馈验证。
3. 登记函数，由外部程序调用、写入和组合。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.46933v1)
- [arXiv](https://arxiv.org/abs/2612.46933v1)

---

<a id='2612.46774v1'></a>
## [Keep What You Know, Fix As You Go: Evolving Vision-Language-Action Models Beyond Demonstrations](https://arxiv.org/abs/2612.46774v1)

**Authors:** Mingxi Jiang, Zikang Chen, Xinran Yu, Yasutaka Narazaki, Ziying Song

**Published:** 2026-12-29

**Categories:** cs.RO, cs.AI, cs.LG

**Abstract:**

Self-training from verifiable outcome rewards has substantially improved the reasoning capabilities of large language models, yet directly applying this paradigm to recursive self-improvement (RSI) of generalist Vision-Language-Action (VLA) policies often induces performance degradation and skill forgetting. We trace this collapse to two coupled mechanisms: binary outcomes confound valid prefixes with post-divergence errors, driving prefix erosion under clipped outcome-broadcast RL; meanwhile, self-collected wins skew toward easy tasks and bend shared velocity fields inside a single Action Expert. We propose SOLVER, a scale-free framework updating a single Action-Expert LoRA from binary outcomes without test-time overhead by uniting divergence splitting with a proprioceptive gripper guard, competence-gated velocity anchoring under a Flow-ODE Grönwall bound, and multi-anchor polar-cone dual-QP consolidation. Across diverse VLA scales, manipulation suites, and zero-shot counterfactual transfer, SOLVER sustains monotonic recursive gains while curbing forgetting and compact-model collapse.

### 论文解读

#### 摘要翻译
本文提出 SOLVER，让视觉-语言-动作机器人策略从自己采集的成功与失败轨迹中迭代改进。作者指出，直接把二值成败奖励用于整段轨迹，会惩罚失败轨迹中原本正确的接近和抓取动作；连续多任务训练也可能让新任务更新覆盖旧技能。SOLVER 将失败信用定位到偏离之后，并约束更新对已掌握动作的影响。作者报告，该方法在不同规模策略、操作任务和零样本反事实测试中改善成功率并减少遗忘。

#### 方法动机分析
机器人反馈通常只告诉系统“做成了”或“没做成”，却不指出错误从哪一步开始。若失败整段都被负向更新，正确的动作前缀也会被削弱；新一轮再以已退化策略为参照，损伤可能累积。另一方面，自采成功样本更偏向容易任务，稀疏的新任务又容易扰动共享动作模型。SOLVER 的核心假设是：本体感觉变化可帮助定位失败分岔，而已掌握任务的动作流可作为稳定锚点。

#### 方法设计详解
输入是每个任务的自然语言指令、视觉与关节/夹爪观测、当前策略采集的短轨迹，以及二值成败。首先按成功率和样本支持将任务分为 Core 与 Frontier；成功轨迹存入归档。失败轨迹与成功轨迹的标准化本体感觉对比，找到连续状态偏离的起点，再分成共享前缀、偏离后的错误窗口和过长尾段：前缀继续作为学习锚，错误窗口仅在探索门控打开时受到排斥，尾段剪除。对成功轨迹，夹爪闭合或抓放循环会保护已完成的抓取子目标，避免把正常停顿误删。随后，Phase I 通过流匹配目标更新单个 Action-Expert LoRA，并用速度场信赖域限制当前动作流相对上一代的漂移；作者用 Flow-ODE 界说明速度偏移会影响积分得到的动作块。Phase II 计算多个 Core 锚点的速度梯度，求解小型非负对偶二次规划，将新任务梯度投影到不伤害各锚点的极锥，再加入恢复项稳定锚点损失。视觉语言主干保持冻结，最终仍由单个 LoRA 执行动作。

#### 方法对比分析
常规成功样本重放能巩固已有行为，却没有指出失败轨迹中哪段应被惩罚；裁剪式 outcome RL 将结果广播到整条轨迹，可能侵蚀共同前缀。PCGrad 等梯度手术主要处理参数梯度冲突，L2-SP 关注参数距离。SOLVER 结合分岔后的局部失败信用、动作速度场约束和多锚点投影，目标是同时推进前沿任务并保护既有动作。适合能取得二值结果、本体感觉连续可用且共享 Action Expert 的多任务操作场景。

#### 实验分析（精简版）
在三种子、十任务 π0.5 LIBERO 评测中，SOLVER 第二代成功率为 46.21%±2.05%，高于预训练基线 25.91%（提升 20.30 个百分点，660 个成对测试回合）。在 GR00T-3B 四代 Target-4 测试中，成功率从 61.25% 单调升至 73.33%±3.82%。测试采用成对随机种子；不同规模与跨任务结果总体支持有效性，但部分消融只有单种子。所有实验都在 MUJOCO 或 SAPIEN 仿真中。450M 策略虽较少崩溃，二代结果仍低于原始基线；镜像左右任务也有干扰。

#### 实用指南
每代以 1-shot 预算采集轨迹，评估使用与采集分离的成对随机种子；训练更新 Action-Expert LoRA，部署维持 1.0× 原策略推理延迟。论文给出双 RTX 3090 训练设定和确定性超参数，并称代码、种子哈希与评测工具将公开发布，文中未提供已上线的代码地址。迁移到机器人需有可靠夹爪及关节状态、可验证结果和安全边界；论文没有实机实验，不能据此认定自主探索已满足安全要求。

#### 总结
核心思想：定位失败分岔并保护旧技能
1. 用成败轨迹和本体感觉找出失败偏离点。
2. 保留共享前缀，只对错误后缀按需施加排斥。
3. 锚定已掌握动作流，投影更新后继续迭代。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.46774v1)
- [arXiv](https://arxiv.org/abs/2612.46774v1)

---

<a id='2612.45727v1'></a>
## [JEPA's Last Exam: Benchmarking Decision-Relevant Distinctions in World Models](https://arxiv.org/abs/2612.45727v1)

**Authors:** Zhewen He, Junyi Hu, Jiazhao Liang, Haomian Huang, Yi Fang

**Published:** 2026-12-29

**Categories:** cs.CV, cs.LG

**Abstract:**

A world model that predicts in representation space is free to discard detail, but a decision fails when the discarded detail is what separates two outcomes. We introduce JEPA's Last Exam (JLE), a benchmark of which distinctions survive prediction and which of them a decision can use. It poses six questions about state, history, action, reuse, goals and risk in six domains, over 1,300 temporal records and controlled simulator branches, and evaluates 36 checkpoints. Questions come in pairs that share their candidates and require opposite answers, so a fixed preference cannot pass for understanding. Three findings emerge. First, model rankings depend on the question: with native scores, V-JEPA 2.1 g trails V-JEPA 2 g at matching temporal cadence and leads it by 48.7 points at locating change, in every domain, and action models swap order between object and pusher goals. Second, most predictors respond to the evidence in the right direction far more often than they make both correct choices, on cadence and on simulated object outcomes. Their errors are mostly a repeated choice, not a reversal. Third, subtracting a history-free reference score repairs part of this gap without touching the forecast. It helps five of ten predictors on held-out records, harms two, and closes most of the cadence gap between the two V-JEPA models. Simple image-change controls beat every predictor on average cadence, yet nine of ten predictors carry evidence on pairs that these controls miss. JLE turns a single accuracy into a diagnosis of whether the evidence is missing, unused or miscalibrated.

### 论文解读

#### 摘要翻译
世界模型在潜在表示中预测未来，可以舍弃画面细节；但如果被舍弃的细节决定行动结果，决策就会出错。论文提出 JEPA's Last Exam（JLE），检验哪些区分能穿过预测并被决策利用。它以状态、历史、动作、复用、目标和风险六类问题，覆盖六个领域、1,300余条时间记录及模拟器分支，评估36个模型检查点。结果显示模型名次随问题改变；不少模型能响应线索，却不能两次都选对；历史自由参考分数可修复部分偏好，也会伤害另一些模型。

#### 方法动机分析
潜在预测能忽略像素细节，但预测损失未必保留行动所需的差异。单一准确率混合了表示合并状态、预测遗漏变化、打分器重复偏好等失败。JLE 假设同一候选对在两个条件下各正确一次，就能分开观察分数响应与最终选择；模型必须随条件翻转而改变答案。

#### 方法设计详解
基准覆盖六种诊断：状态比较不同视角或物理量；历史比较节奏与未来变化位置；动作检查控制对物体结果的影响；复用检查中间预测反馈的影响；目标看目标变化是否改变选择；风险从部分控制估计未来事件概率。

成对任务中模型分别给候选打分。设两个条件下候选0的分差为 p、q。响应量 R 检查 p−q 是否朝正确方向，配对成功 U 要求 p 为正且 q 为负，即两次都选对。R 高而 U 低提示固定偏好覆盖证据；两者都低则可能是证据未进入分数。作者再把预测终点换成真实编码终点、把历史换成重复末帧，或从真实中间状态重启预测来定位损失。

若参考输入给候选带来共同分差 b，减去它后两次均正确需满足 q+ε < b < p−ε。论文以不含历史的输入计算候选参考分数，在独立开发记录上选参考，再冻结用于后续记录。完整集合有1,300条记录、六个领域，另含 PushT 与 TwoRoom 的可控分支；共测试36个 checkpoint。模型使用发布权重、不再训练。节奏任务给模型8帧历史和4帧候选续段，比较 s 与2s 两种步幅；置信区间按来源组重采样10,000次。

#### 方法对比分析
核心区别是 JLE 不只报告预测误差或总体准确率，而通过反转条件、比较 R 与 U、逐项替换输入，定位失败来自表示、预测还是打分。它横跨六领域和六种诊断，但模型接口不同，只在同一测试支持的模型间比较，不构造统一排行榜。其创新贡献是可复用的诊断结构，适用于分析世界模型的决策相关区分，不能直接评价机器人安全。

#### 实验分析（精简版）
在237条主面板记录上，V-JEPA 2 g 与2.1 g的节奏配对成功率为27.8%与8.7%；位置任务则为9.1%与57.8%，差距分别为−19.1和+48.7个百分点。RGB变化控制的节奏成功率为45.1%，高于所有预测器均值。历史自由参考在1,063条后续记录上使五个预测器变好、两个变差，DINO-Foresight增加20.6个百分点。原生评分与数据来源影响结果；部分记录只是观察代理，且没有闭环或安全验证。

#### 实用指南
代码、输入索引和部分逐例分数公开；数据集含3,718/6,079项模型输入，部分来源仅给校验信息，可重算577/1,439项测量。节奏分数可不经 GPU 复算；其他任务需取得源数据并按协议运行发布权重。迁移到机器人或驾驶，可构造目标相反的候选配对，再检查真实端点、预测端点与无历史参考；它用于诊断，不能代替部署验证。

#### 总结
核心思想：把世界模型错因拆开

1. 构造共用候选、正确选择相反的配对条件。
2. 分别看模型是否响应线索、是否两次都选对。
3. 替换预测或历史并测试参考分数，定位表示、预测与偏好问题。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.45727v1)
- [arXiv](https://arxiv.org/abs/2612.45727v1)

---

<a id='2612.45964v1'></a>
## [Vernier3D: Beyond Human-Centric 3D Segmentation Toward Agent-Centric 3D Metrology](https://arxiv.org/abs/2612.45964v1)

**Authors:** Wentao Sun, Yiping Chen, Zhengsen Xu, John S. Zelek, Jonathan Li

**Published:** 2026-12-29

**Categories:** cs.CV

**Abstract:**

Vision-language models (VLMs) excel at reasoning yet struggle with centimeter-accurate 3D measurement from 2D views. Investigating this gap, we uncover an overlooked root cause: classical 3D segmentation tools optimize human-facing overlap (mIoU) rather than agent consumption, inducing three systematic failures---the \emph{Box-and-Blob Tax}, the \emph{1\%-Outlier Crash} (with real-world \emph{mIoU--metrology decoupling}), and \emph{Blind-Trust Execution}. Inspired by how humans achieve metric precision using verifiable \emph{instruments}, we propose an agent-centric 3D metrology paradigm and realize it in Vernier3D, a training-free layer combining floater-trimmed surface datums with calibrated intervals (ASDD), five analytical instruments (PVMI), and Parallax-Optimal Visual-Witness Verification for frozen 2D VLMs. Across RGB-D, SplatSeg-360 3DGS/2DGS, and LiDAR, this paradigm mitigates all three failures: lifting 5/5 real 3DGS segmentors by +12.0\,pp over \texttt{SOR+Q-OBB} ($15.9\times$ faster), cutting ScanNet chair-seat MAE to 1.52\,cm (91.7\% all-5-PVMI VLM), raising frozen VLMs on VSI-Bench to 90.1\% (+12.5--56.1\,pp over prior 3D agents), and lifting real-photo audit BalAcc to 85.0\%--86.7\%. Despite remaining limits in scale, recall, and compact-VLM auditing, this work motivates metrology-first 3D agent interfaces.

### 论文解读
#### 摘要翻译
视觉语言模型擅长推理，却难以从二维视图完成厘米级三维测量。论文指出，传统三维分割优化的是面向人的重叠度，无法保证智能体拿到的表面、间隙和尺寸可靠，因此提出无需重新训练的 Vernier3D：清理并分解三维表面，提供带不确定度的测量工具，再让冻结的二维模型用图像核验测量锚点。方法在 RGB-D、二维或三维高斯场景和激光雷达上评估，报告几何测量、智能体问答及照片审查的改善，同时承认尺度、检测召回与小模型审图仍有限。

#### 方法动机分析
现有分割器重视 mIoU，却可能把半透明高斯雾和边界噪声保留下来；整物体包围盒还会填满空隙、抹掉椅面等局部结构。结果是模型看起来分得准，实际却可能把走廊判为可通行、把物体净空量错。工具若只给一个数字，实例锚点错位也无从发现。作者的核心假设是：把三维测量拆成几何工具，再提供可见的测量证据，冻结的二维模型就能检查对齐并请求修正。

#### 方法设计详解
输入是带法线、外观和尺度的有向三维表面，以及校准相机；既能独立处理场景，也能接在已有分割器后。ASDD 先用体素邻域数量和法线一致性剔除离散浮点，再按外观、法线和平面性生长局部表面；随后保留主要连通区域，并根据轴向长尾程度选择温和分位裁剪或更紧的 MAD 裁剪，生成表面 datum 与相邻、支撑等拓扑关系。合并的子部件可局部细分。其上提供五个工具：表面卡尺量间距，范围规量尺寸，净空扫掠器判断通过/碰撞/未知，截面切片器生成平面图并算非凸面积，datum refiner 按需拆分局部结构。测量返回估计值、95% 区间和三维端点；几何误差经留场景 conformal 校准。系统再选一张近侧视和一张宽基线视图，把端点及卡尺线叠加给冻结 VLM 检查；发现错位或区间含糊时，重查或细分后再回答。

#### 方法对比分析
与端到端三维 VLM 微调相比，Vernier3D 不改模型权重，场景几何可缓存并供不同 VLM 查询；与 OBB 或原始 mask 工具相比，它关注子表面、离群点裁剪、校准区间和视觉复核，而非只返回整体盒子。实验中五种真实 3DGS 分割器均有改善，说明方法可作为多种分割器之上的测量层。不过它并未替代上游检测与分割：实例漏检会直接限制量测；在密集整物体点云且无净空需求时，传统 SOR+Q-OBB 已接近其效果。

#### 实验分析（精简版）
在 11 个真实 SplatSeg-360 场景、无合成噪声的五种 3DGS 分割器评估中，Vernier3D 相对 SOR+Q-OBB 平均提高 12.0 个百分点，速度快 15.9 倍。另一项 2% 浮点噪声的 ScanNet 椅面测试覆盖 100 把椅子，配合 datum refiner 后 MAE 为 1.52 厘米，粗盒基线为 37.83 厘米；掩码 RANSAC 为 4.44 厘米。100 道冻结 VLM 问答和 60 张真实照片审查也显示提升，但这些结果受数据集、模型尺寸和评估协议限制，不等同于部署安全保证。

#### 实用指南
论文列出项目主页，但 PDF 未明确说明代码是否开放。复现需先确认场景公制尺度、相机标定和上游实例召回，再校准测量区间并分别测座面、净空与锚点审查。实验以单张 RTX 4090（24 GB）和 16 核 CPU 为平台；推理时先做场景索引，单场景约 1.8 秒，之后可被冻结 VLM 多次查询，主问答最多六轮。迁移到机器人或自动驾驶时，可把它接在既有感知器后作为可审计量测接口，但应单独评估遮挡和安全余量。

#### 总结
核心思想：测量要有可核验证据。
1. 清理离群点并分出真实表面。
2. 用带区间的几何工具量尺寸与净空。
3. 让模型查看双视角锚点，发现错位就细分或重测。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.45964v1)
- [arXiv](https://arxiv.org/abs/2612.45964v1)

---

