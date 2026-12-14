time: 20261214

# Arxiv Computer Vision Papers - 2026-12-14

## Executive Summary

## 2026年12月14日 ArXiv 论文执行摘要

本期汇总 10 篇论文，主题集中在机器人学习与自动驾驶：一类工作提升策略在部署后的修复、扰动恢复和交互适应能力；另一类围绕驾驶规划、仿真和多传感器输入改进闭环性能与评测；此外，视觉 token 稳定性、开放词汇稠密建图和跨形态人形控制也呈现出值得关注的方法进展。

### 主要趋势

- **把运行时反馈纳入策略改进。** Weight-Space Programming 从部署日志定位并编辑策略权重；ReCaP 仅在故障时调用 LLM 恢复代理；TD-SRFT 则利用策略自身闭环失败中的专家接管数据进行后训练。三者分别在参数编辑、程序执行恢复和策略训练层处理部署问题，体现了从离线训练转向可诊断、可恢复的运行闭环。
- **让交互或规划中的选择更显式。** GiL 允许执行中的 VLA 根据连续手势重定向目标；MCL-VLA 同时生成多条驾驶候选轨迹，再由评分器选择。前者强调意图变化后的响应，后者使场景歧义下的规划备选可检查，也把最终表现与候选覆盖及选择质量联系起来。
- **仿真质量与传感器信息仍是核心变量。** RigSplat 联合校正多传感器 rig 位姿与场景，NAVSIM v2+ 分析合成 LiDAR 对端到端驾驶的影响，并展示收益随架构而异。MCL-VLA 的跨模拟器结果和 TD-SRFT 的伪仿真训练也说明，评测与改进效果受仿真构造方式限制。
- **表示设计服务于下游控制与泛化。** 稳定视觉 token 的工作将 tokenizer 的时间一致性与预测控制关联起来；SAGE-Map 交换语义和几何信息以改善尺度修正及回环；Kin-Π 先归一化机器人模型中的物理坐标差异，再学习跨形态控制。

### 值得重点关注的工作

- **MCL-VLA** 对驾驶规划提供了清晰的多候选范式：Bench2Drive 上驾驶分数和成功率分别提升约 1.9 和 4.1 个百分点，单步推理时间约增加 4%；在 CARLA 训练后，还报告了 AlpaSim 重建场景中的零样本闭环结果。其关键边界是尚无实车验证，且选择器只能从已有候选中选出安全方案。
- **RigSplat** 针对自动驾驶重建中传感器共享车体位姿误差，联合优化场景、异步时刻的公共 rig 修正和传感器外参。在三个数据集的 30 个基准场景中，held-out 相机 PSNR 均有提升；适合关注多传感器仿真和数据集位姿质量的读者。雷达评测及真实道路精度证据仍有限。
- **Gesture-in-the-Loop** 将交互适应作为 VLA 的独立评测能力，而非仅看静态任务成功率。其 2,608 个真实机器人评测单元显示，中途重定向表现可与静态抓取结果明显不同；对人机协作、在线意图更新和评测设计尤其有参考价值。
- **Learning from Expert Takeovers** 在 Bench2Drive 和 Longest6 v2 上报告了多项闭环驾驶指标提升，并通过消融与多轮数据收集分析 CODA 的筛选和自适应采样。它为利用失败数据改进策略提供了具体流程，但两秒伪仿真会重放其他交通参与者的记录轨迹，无法模拟其对自车新动作的反应。
- **Sim-to-Real Policy Repair using Weight-Space Programming** 展示了直接编辑已有策略权重、避免梯度微调和额外交互的部署后修复思路；四类仿真偏移设置及 Spot 末端跟踪实验结果突出。实机范围仅覆盖一台机器人和两项任务，自动安全保证与闭环候选验证仍待补足。

### 新兴方向与全文阅读建议

本期值得继续追踪的方向包括：用日志、接管和失败片段形成策略的部署后改进闭环；通过显式候选与可恢复程序提高策略在意图变化或扰动下的适应性；把多传感器位姿质量、合成传感器和跨模拟器一致性纳入驾驶仿真研究；以及以稳定、具物理含义的表示促进预测控制和跨形态迁移。

若时间有限，可按研究兴趣优先阅读全文：

- **自动驾驶规划与闭环后训练：** MCL-VLA、Learning from Expert Takeovers；关注候选生成/选择与失败数据利用，并仔细看仿真验证的边界。
- **多传感器仿真与感知：** RigSplat、NAVSIMv2+；前者聚焦共享 rig 校正，后者聚焦 LiDAR 收益的架构依赖及合成评测。
- **机器人策略部署与交互：** Sim-to-Real Policy Repair、ReCaP、Gesture-in-the-Loop；分别对应权重修复、故障恢复和执行中意图更新。
- **表示学习与泛化：** Learning Stable Visual Tokens、SAGE-Map、Kin-Π；分别适合关注预测控制表示、开放词汇建图和跨形态控制的读者。

整体而言，本期的共同问题是：如何让策略在部署时暴露其假设、识别自身失效，并借助可验证的反馈改善行为。多篇工作已在仿真或有限实机任务上给出积极结果；面向真实道路和更广泛机器人部署的泛化证据，仍是后续研究的关键。

---

## Table of Contents

1. [Sim-to-Real Policy Repair using Weight-Space Programming](#2612.17806v1)
2. [ReCaP: Resumable Code as Policy with On-Demand LLM Recovery](#2612.17848v1)
3. [Gesture-in-the-Loop: Continuous and Compositional Human-Robot Interaction with Vision-Language-Action Policies](#2612.17870v1)
4. [RigSplat: Joint Scene and Rig Refinement for Multi-Sensor Driving Simulation](#2612.17894v1)
5. [MCL-VLA: Multiple Choice Driving with Vision-Language-Action Models](#2612.17896v1)
6. [Training-Free Open-Vocabulary Dense Mapping with Exchanged Semantic-Geometric Proposal-Verification](#2612.17922v1)
7. [Learning Stable Visual Tokens for Predictive Robot Control](#2612.18040v1)
8. [NAVSIMv2+: When Does LiDAR Help End-to-End Driving?](#2612.18155v1)
9. [Kin-$Π$: Physics-Normalized Policies for Zero-Shot Humanoid Control](#2612.18220v1)
10. [Learning from Expert Takeovers: Adaptive Single-Stage Post-Training for Closed-Loop Autonomous Driving](#2612.17955v1)

---

## Papers

<a id='2612.17806v1'></a>
## [Sim-to-Real Policy Repair using Weight-Space Programming](https://arxiv.org/abs/2612.17806v1)

**Authors:** Minahil Raza, Yunsen Xing, Muhammed Gohar Javed, Joni Pajarinen

**Published:** 2026-12-11

**Categories:** cs.RO

**Abstract:**

Sim-to-real transfer remains a critical challenge in reinforcement learning for robotics. When policies that perform reliably in simulation fail in the real world, practitioners typically must retrain with modified simulator physics or finetune directly on the robot. Both paths demand heavy engineering effort, and real-world finetuning is often impractical or unsafe. Our hypothesis is that these deployment failures are not random: the sim-to-real gap systematically alters policy observations and action effects, causing the network to fail in structured, localized ways. Given only a small set of logged training and deployment rollouts, we prompt Large Language Models (LLMs) to infer what changed and repair the policy by directly editing its weights without gradient updates, a paradigm known as Weight-Space Programming (WSP). Beyond restoring task success, the resulting edits localize which policy weights and input-output pathways broke under the dynamics shift, offering an interpretable tool for debugging deployed policies. LLM-edited policies outperform finetuned policies under the same rollout budget across all 16 simulated manipulation shift settings and increase real-world task success on a Boston Dynamics Spot by up to 79%.

### 论文解读

#### 摘要翻译

机器人强化学习策略常在仿真中有效、部署到现实后失灵。传统解决办法是重调仿真物理或在机器人上微调，工程成本高且可能不安全。本文提出：sim-to-real失败往往由观测或动作效果的系统变化造成，因此可用少量训练与部署日志，让大语言模型（LLM）推断变化并直接编辑策略权重，而无需梯度更新。作者在16种仿真操控偏移设置中发现，LLM权重编辑在相同rollout预算下优于微调；Spot实机任务的成功率最高提升79%。编辑位置还可帮助定位失效的网络通路。

#### 方法动机分析

系统辨识、域随机化和实机微调都需要额外数据、反复训练或高风险试错。作者的核心假设是，部署差距会以局部、可诊断的方式影响策略网络：例如执行延迟使高增益反馈发生振荡，夹爪变慢则改变策略对“手指已接触”的速度线索。若策略权重可被看作可读写的程序，LLM便可能结合任务物理和轨迹，找到受影响的输入输出路径。

#### 方法设计详解

输入包括任务与MDP描述、PPO策略权重、100条训练轨迹和20条部署轨迹及其成功标签。模型不知道具体偏移。每轮必须先陈述假设，再提交一个Python操作，用于查看权重/轨迹或实施一次编辑；Harness验证规则，操作在无网络、无GPU的受限沙箱中执行。禁止梯度下降、优化器、拟合权重或额外环境rollout，编辑只改变已有张量数值。

仿真采用每层256单元的两层MLP，覆盖Lift、Door、PickPlace、TwoArmLift及执行器、感知、物体、抓取四类偏移；每次最终在500个部署回合上测试。Spot实验使用512/256/128三层MLP，Isaac Lab训练后以50 Hz部署到真机。关键思路是从输入输出响应建立因果假设，再改相关权重：例如降低关节速度输入增益以抑制实机振荡，或将机身速度输出减半并同步修正前一动作输入，使网络内部仍与实际执行命令一致。

#### 方法对比分析

与重新训练、域随机化相比，WSP是部署后的定点诊断和编辑流程，试图把数据需求限制在少量日志；与普通微调相比，它不通过梯度拟合轨迹，而要求编辑由可解释的网络路径和物理理由支撑。优势是无需继续采集rollout，并能指出权重修改影响了哪个关节或输入输出通路；代价是LLM可能误诊或选错修改幅度，所得权重并无自动安全保证。它更适合结构较简单、权重可访问且部署日志能对齐的策略。

#### 实验分析（精简版）

四个Robosuite任务与四类偏移共16种设置，WSP在16/16胜过20回合PPO微调、15/16胜过200回合微调、12/16达到或超过1000回合微调；相对未编辑策略的成功率中位提升15%。在Spot末端跟踪任务中，Opus修复在20个目标上20/20成功，未编辑策略约4/20，平均位置误差从1.53 cm降至0.73 cm。实机证据仅来自单台Spot的两项任务，日志和测试目标数量有限；论文也显示过大的权重改动会造成退化，因此这些结果还不能证明跨机器人或长期运行的稳定性。

#### 实用指南

复现时需准备可访问的策略权重、任务/观测/动作定义，以及训练与部署日志；两类轨迹应尽可能匹配起始条件。论文仿真策略由PPO训练，实机策略在Isaac Lab训练；真机以50 Hz运行。作者使用标准化Harness、网络隔离沙箱和逐操作审计，避免把梯度微调伪装成权重编辑。开源代码情况应以项目页面为准；文中提供项目主页。迁移到自动驾驶时，可先探索传感偏置、控制时延对某条决策通路的影响，但需在仿真或影子模式审查候选编辑，并增加独立安全约束和闭环验证；本文没有测试高维感知、规划栈或车辆道路场景。

#### 总结

核心思想：用日志定位并修补策略通路

1. 收集同任务训练与部署轨迹，记录成功状态。
2. LLM结合策略权重和任务物理提出失效假设。
3. 在受限沙箱中检查通路，只编辑对应权重。
4. 用未见部署回合或实机目标评估成功率与副作用。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.17806v1)
- [arXiv](https://arxiv.org/abs/2612.17806v1)

---

<a id='2612.17848v1'></a>
## [ReCaP: Resumable Code as Policy with On-Demand LLM Recovery](https://arxiv.org/abs/2612.17848v1)

**Authors:** Sreevatsank Kadaveru, Ushasi Ghosh, Dinesh Bharadia

**Published:** 2026-12-11

**Categories:** cs.RO, cs.AI, cs.LG

**Abstract:**

Current paradigms for robotic manipulation impose a fundamental scaling bottleneck: embedding large language models (LLMs) directly in the control loop provides strong fault resilience, yet ties inference cost linearly to routine steps and task repetitions, whereas compiled Code-as-Policy (CaP) eliminates runtime inference overhead at the cost of fragility under unexpected mid-episode disturbances. We present ReCaP (Resumable Code as Policy), a hybrid control architecture that fundamentally changes the scaling law of agentic robot control, shifting runtime inference from growing linearly with task repetitions to scaling with the fault dynamics of the environment. ReCaP executes compiled CaP under a zero-token coded monitor (CaM) and summons an on-demand LLM recovery agent only when an upset threatens execution. Reliable, code-edit-free recovery is enabled by three complementary mechanisms: (i) the ReCaP Coding Standard (RCS), which externalizes program state and defines phase contracts for mid-episode resumption, (ii) multilevel specialized skill discovery extending ASPIRE across execution, monitoring, and recovery, and (iii) an explicit hand-back instruction that prevents full-episode agent takeover. We evaluate ReCaP on roboSEUBench, a multi-simulator benchmark of 38 physically plausible single-event upsets, and validate real-world recovery on a physical 7-DoF xArm7 testbed. Under single-event upsets, ReCaP Hybrid lifts task success to 62%, substantially outperforming compiled CaP baselines while cutting nominal runtime output token consumption by 11.5x relative to a Direct Agent and keeping cost growth shallow under rising upset rates to rapidly amortize upfront synthesis across repeated deployments.

### 论文解读

#### 摘要翻译
机器人操作中的在线 LLM 控制能应对意外，但每个常规动作也持续耗费推理资源；编译式 Code-as-Policy（CaP）运行便宜，却容易在中途扰动后失效。ReCaP 让编译策略负责日常控制，只在故障威胁任务时召唤 LLM 修复，再交回原策略。论文在涵盖 38 种单次扰动的多模拟器基准上评测，并在 7 自由度 xArm7 上演示恢复。扰动成功率为 62%，名义运行输出 token 比 Direct Agent 少 11.5 倍。

#### 方法动机分析
Direct Agent 的 LLM 持续参与动作决策，适应性较强，但推理成本随运行时长和任务次数增长。CaP 避免逐步推理，却难以处理执行中途失物、传感器异常等情况。ReCaP 假设多数异常可通过修复现场或调整参数解决，并能从物理状态判断任务该从哪里续跑，因此把 LLM 限定为按需修复组件。

#### 方法设计详解
策略由带前置条件和后置条件的原子阶段组成。进入条件不满足、工具报错或动作效果未达成时，系统立即停止，不做隐藏重试。任务意图、易失场景信息和策略参数存放在共享外部状态，扰动后可刷新检测与位姿，恢复代理也可更新受检参数。

运行流程：① CaP 调用机器人工具执行任务，零 token 的 Code-as-Monitor（CaM）观察工具和场景；② 发现可能危及完成的异常后暂停 CaP，召唤恢复代理；③ 代理重新定位目标、修复现场或调整参数，并按 hand-back 指令归还控制；④ 运行时刷新状态，逆序检查阶段后置条件，从“前置条件已满足、目标效果尚未完成”的最高阶段续跑，跳过已完成步骤。在线恢复使用 Qwen3.8-27B，每次召唤最多 10 次工具调用。离线技能发现分别形成任务、只读监视及修复技能；CaP、CaM 和恢复代理按角色使用专门工具。

#### 方法对比分析
相较 Direct Agent，ReCaP 将常规控制交给编译程序，仅为故障处理支付 LLM 推理成本；相较普通 CaP，它增加监控、阶段契约和可续跑交接。与让 LLM 重写策略或接管全任务相比，ReCaP 保留已验证代码并局部修复。它适合常态稳定、偶有扰动的重复任务；若故障持续且需要连续诊断，Direct Agent 可能更合适。

#### 实验分析（精简版）
roboSEUBench 在五个模拟器中评测 38 种单次扰动，并与相同任务及初始化的干净运行配对。ReCaP Hybrid 扰动成功率为 62%，高于 warning-prompted CaP 的 47%，低于 Direct Agent 的 83%；它救回 45% 原 CaP 失败，误召唤伤害为 3%。无扰动时输出 token 比 Direct Agent 少 11.5 倍；扰动率 30% 时每回合约 0.49k，对方为 2.49k。实机演示抓取掉落后的重定位与重抓，并提及另测 12 种扰动，但没有报告重复次数或整体成功率。

#### 实用指南
论文未说明代码或数据已公开。复现需实现策略与监视接口、阶段契约、共享状态和故障注入。部署时应先定义可靠的阶段效果检查，再限制恢复代理的工具和参数范围，并同时评估漏报、误报、救援率与召唤成本。迁移到 ROS2 可用任务状态机或行为树承载阶段与恢复入口，但需重新验证传感器、时序和安全约束。

#### 总结
核心思想：常规控制编译执行，异常时按需恢复。

1. 离线发现任务、监控和修复技能。
2. 代码执行，监视器发现故障时召唤 LLM。
3. 局部修复后交接，并按阶段条件续跑。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.17848v1)
- [arXiv](https://arxiv.org/abs/2612.17848v1)

---

<a id='2612.17870v1'></a>
## [Gesture-in-the-Loop: Continuous and Compositional Human-Robot Interaction with Vision-Language-Action Policies](https://arxiv.org/abs/2612.17870v1)

**Authors:** Deng Liang, Jiayin Deng, Gongxin Yao, Ji Ge, Yongsheng Zhao, Ziyi Yang, Han Gao, Lei Zhao, Baoping Cheng

**Published:** 2026-12-11

**Categories:** cs.RO

**Abstract:**

Executing a predefined task for a human is fundamentally different from interacting continuously with one. Despite advances in vision-language-action (VLA) models, how learned behaviors can be composed and adapted as human intentions and physical conditions evolve during execution remains underexplored. We introduce Gesture-in-the-Loop (GiL), a paradigm in which natural human gestures provide ongoing visual guidance to VLA policies, enabling online interaction switching under semantic dynamics and dynamic interaction matching under physical dynamics. Through atomic-to-compositional learning, unified VLA policies fine-tuned solely on independent atomic demonstrations generalize to interaction sequences and mid-execution switches unseen during fine-tuning, without explicit gesture classifiers or symbolic skill routing. Asynchronous inference and constrained feedforward-PD action-chunk stitching support responsive and continuous execution. We establish GiL-Bench, comprising 2,608 real-robot evaluation units across four VLA backbones and three interaction suites, supported by 3,074 recorded demonstrations. Experiments reveal a competence-adaptability gap: two backbones with identical static grasp success (82.3%) differ by 28.3 percentage points in mid-reach redirection. Across backbones, mean mid-execution gesture-switching success ranges from 81.3% to 95.3%, while reset-free four-gesture composition achieves 70.8%-87.5% success across all 24 tested permutations. Further results demonstrate adaptation to moving hands, direction-dependent contact switching, and improved task completion with asynchronous execution. Together, these findings highlight continuous interactive adaptation as a distinct dimension of VLA competence beyond fixed-goal task success.

### 论文解读

#### 摘要翻译

论文提出Gesture-in-the-Loop（GiL）：人在机器人执行过程中持续做出的自然手势，为视觉-语言-动作（VLA）策略提供视觉引导，使机器人能在线切换交互，并随人的手部位置变化调整动作。作者只用彼此独立的原子操作示范微调统一策略，发现其可泛化到训练时未出现的交互序列和中途切换，无需显式手势分类器或符号技能路由。异步推理与受约束的前馈-PD动作块拼接用于保持响应和动作连续性。GiL-Bench覆盖四个骨干、三类交互和两种机器人平台，共2,608个评测单元。结果显示固定目标能力不能代表交互适应性：静态抓取相同的模型，中途重定向可相差28.3个百分点。

#### 方法动机分析

现有VLA常按“给定目标并完成”来评测，但人机协作中的目标、手的位置与接触意图会在机器人运动时变化。若动作块一次执行很久，策略即使理解新画面，也可能来不及修改当前轨迹。GiL的核心假设是：连续视觉让VLA读取“做什么”和“在哪里做”，行为次序与切换时机由人提供。

#### 方法设计详解

输入是相机图像、机器人本体状态和持续不变的任务级语言指令；VLA输出长度为H的动作块，实验设H=50，示范以30Hz记录。训练把操作拆成原子示范：E1分别学抓取待命、手势触发递送；E2分别学四种手势；E3分别学左右侧握手与高五。训练排除中途切换和完整多步轨迹，部署时由用户手势决定行为顺序、空间目标及切换时刻。系统没有另接手势分类器或符号路由器。

执行层让推理与控制并行：控制线程继续执行缓冲命令，推理线程获取新观察并预测下一动作块；预测返回后，按观测时间与融合时间的差丢弃过期动作前缀，只保留仍有效的未来部分。拼接从当前命令位置和速度出发，以位置误差和速度阻尼作PD反馈，以参考轨迹速度、加速度作前馈，裁剪命令加速度与速度后积分生成替换轨迹。作者以Smooth Velocity对比适应时长的最小jerk拼接，考察连续跟踪与局部平滑的权衡。

#### 方法对比分析

GiL与静态手势识别的区别在于，它不把手势只当一次性类别标签，而让连续视觉观测改变正在执行的动作；任务级语言保持不变，由手势指定即时交互。其贡献是把原子技能的在线组织、执行中断、物理目标跟踪以及动作块调度放进同一闭环框架。适合目标会由人实时修订的递送、协作操作和社交接触任务。相比只测策略输出的工作，GiL还将控制指令变化与最终任务完成分别测量。

#### 实验分析（精简版）

实验覆盖AgiBot G1与Ti5 T170c、π0.5及三个GR00T版本；总计3,074段演示、1,153,261帧和2,608个评测单元。GR00T N1.5与N1.6静态抓取均为158/192（82.3%），但目标重定向分别34/60与51/60，说明固定目标得分掩盖适应差异。四步无复位手势组合成功率为70.8%–87.5%；异步执行下π0.5和N1.7分别完成19/24与21/24，同步下为10/24与11/24。边界是手势及切换对有限、部分条件试次少；各套件单独微调，且同步/异步对比同时改变调度与轨迹拼接。

#### 实用指南

论文给出真实机器人、数据规模、动作块长度、频率和Smooth Velocity默认增益，可作为复现控制链路的起点。迁移时应分别记录观察更新时间、动作转向延迟、轨迹跟踪误差和任务完成率，并把策略与执行器配置一起报告。作者提供Open-RAIL实现链接；权重、数据和跨平台复现条件需进一步核实。自动驾驶可借鉴持续意图更新评测；不确定性与安全约束需另行研究。

#### 总结

核心思想：让手势持续改写机器人动作。

1. 用独立原子示范学习基本交互。
2. 从连续图像读取用户更新的意图和位置。
3. 异步预测、剔除过期动作并受约束地拼接新轨迹。
4. 同时评估是否转向新目标及是否真正完成交互。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.17870v1)
- [arXiv](https://arxiv.org/abs/2612.17870v1)

---

<a id='2612.17894v1'></a>
## [RigSplat: Joint Scene and Rig Refinement for Multi-Sensor Driving Simulation](https://arxiv.org/abs/2612.17894v1)

**Authors:** Tung Phan-Minh, Yunhao Ba, Hongyu Xu, Eric M. Wolff, Benjamin Snyder

**Published:** 2026-12-11

**Categories:** cs.CV, cs.RO

**Abstract:**

High-fidelity sensor simulation for autonomous driving relies on accurate vehicle poses to align asynchronous camera, lidar, and radar observations. Errors in the poses recorded in public driving datasets degrade reconstruction quality. We find that prior pose refinement methods recover only part of the lost quality. Motivated by this finding, we propose RigSplat, a dynamic Gaussian simulator that addresses pose errors at the rig level. RigSplat jointly refines the scene, the rig motion shared by all sensors, and the camera and lidar mountings. Across PandaSet, Argoverse 2, and nuScenes, RigSplat achieves state-of-the-art held-out camera reconstruction with competitive lidar fidelity. Our rig refinement also generalizes beyond RigSplat, improving held-out PSNR on all three datasets when integrated into SplatAD. For downstream perception, pretrained detectors that use lidar score 2.2-9.3 points higher in nuScenes detection score on RigSplat renders than on SplatAD renders, without fine-tuning. To unify camera, lidar, and radar simulation in a single reconstructed scene, we learn a radar model with the camera-lidar reconstruction and rig held fixed. The resulting radar detections achieve F1 comparable to NeuRadar on a challenging subset of nuScenes. To our knowledge, RigSplat is the first Gaussian splatting driving simulator to render camera, lidar, and radar, covering the main sensor modalities. We will release our nuScenes poses and evaluation protocol.

### 论文解读
#### 摘要翻译
高保真自动驾驶传感器仿真依赖准确的车辆位姿，以对齐异步采集的相机、激光雷达和雷达数据。公开数据集中的位姿误差会损害重建质量，逐帧修正只能弥补部分损失。RigSplat提出动态高斯仿真器，在场景重建中联合优化传感器共享的车体运动，以及相机和激光雷达的安装参数。它在PandaSet、Argoverse 2和nuScenes上改善留出相机重建，同时保持有竞争力的激光雷达保真度；同一rig优化也可迁移到SplatAD。作者进一步冻结场景和位姿训练雷达模型，实现相机、激光雷达和雷达检测的统一仿真。
#### 方法动机分析
多传感器共享车体运动但异步采样，位姿偏差会使观测共同错位。逐图像修正只解释单帧，无法约束其它传感器的同步误差；剩余偏差还可能被场景几何吸收，造成训练视图拟合、留出视图模糊。RigSplat的驱动力是恢复传感器间共享运动约束，核心假设是公共rig修正加固定外参比逐帧自由补偿更符合误差来源。
#### 方法设计详解
1. **场景与初始化：**静态环境和动态演员分别用3D高斯表示。以主激光雷达运行KISS-ICP初始化，nuScenes另作bundle adjustment；初始化按数据集选择，避免不可靠里程计分量。
2. **公共rig运动：**参考雷达每个训练时刻学习旋转Q(t)与平移d(t)，时刻间线性插值、观测区间外固定端点。所有传感器按自身时间戳应用公共修正。
3. **联合优化：**相机、激光雷达学习常值安装修正（参考雷达外参固定），图像/点云损失联合位姿、速度与演员平滑正则优化。训练点云还延长演员轨迹，避免车辆在标注终点消失。
4. **雷达分阶段学习：**稀疏雷达回波难以稳定监督密集几何，因此先完成相机-激光雷达场景和rig优化，再冻结它们，仅拟合Transformer雷达解码器。模型为表面候选预测检测概率等属性，并纳入第一和第二可见表面；根据候选概率选出每个扫描的检测。
5. **查询编辑：**任意时刻插值位姿并渲染传感器，也可移动、删除或插入演员。
每场景训练30k步、单张H100；通常隔帧留出，nuScenes验证集留出2Hz关键帧。
#### 方法对比分析
逐图像方法独立修正帧，RigSplat用共享车体运动并同步修正相机、激光雷达外参；相较静态标定，它还联合动态场景。雷达独立后训练，NuRec同期方法则不修正激光雷达外参。适合位姿质量不佳的多传感器日志重建。
#### 实验分析（精简版）
在30个SplatAD基准场景上，RigSplat对比带逐图像修正的SplatAD+，PandaSet、Argoverse 2和nuScenes留出相机PSNR分别提高0.17、0.59和2.22 dB，三组各自10/10场景获胜。单独对比同等条件下的rig修正与逐图像修正，rig方法在全部30场景平均高0.32 dB。未微调的激光雷达检测器在nuScenes渲染上提升4.8–9.3 NDS点。困难nuScenes子集上雷达F1为0.575，与NeuRadar的0.554相近。限制是实际道路缺少精确位姿真值，位姿质量主要由重建和传感器一致性间接支持；雷达只评估已知视点的帧间留出扫描，静态训练回波地图贡献0.033 F1，尚未证明新视角泛化。
#### 实用指南
作者计划发布nuScenes修正位姿和评估协议。复现需按传感器时间戳应用修正，确保留出数据不参与位姿学习。迁移到Autoware日志可将rig优化接入现有高斯/NeRF重建器，并用IMU或扫描配准核验；高频振动需扩展刚性rig模型。
#### 总结
**核心思想：共享车体位姿与场景联合校正**

1. 从训练日志估计初始车体轨迹和动态演员。
2. 联合优化动态高斯场景、异步rig运动及相机/激光雷达安装。
3. 冻结几何与位姿，单独学习雷达检测渲染器。
4. 按任意查询时间渲染多传感器数据并编辑演员。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.17894v1)
- [arXiv](https://arxiv.org/abs/2612.17894v1)

---

<a id='2612.17896v1'></a>
## [MCL-VLA: Multiple Choice Driving with Vision-Language-Action Models](https://arxiv.org/abs/2612.17896v1)

**Authors:** Amaia Cardiel, Monika Wysoczańska, Sara Meziane, Ellington Kirby, Éloi Zablocki, Elias Ramzi, Eric Gaussier

**Published:** 2026-12-11

**Categories:** cs.CV

**Abstract:**

A driving policy must commit to one trajectory at every step, often in ambiguous scenes where several behaviors are valid (e.g., braking now or a bit later). Most driving vision-language-action models (VLAs) predict this trajectory directly, imitating one expert per frame. The alternatives then stay implicit: the model does not compare them before acting, and its choice cannot be inspected. Prior work makes them explicit only in part. Chain-of-thought models can reason about alternatives but still regress a single action. Anchor-based planners score a large vocabulary of trajectories, fixed offline and identical in every scene. Diffusion and flow-matching heads sample a learned density with no guarantee of diverse samples or of identifiable modes. We introduce MCL-VLA, a driving VLA trained with Multiple Choice Learning: a short suffix of learnable queries predicts several trajectories in the same forward pass, while a winner-takes-all loss turns them into anchors that adapt to the scene. Scoring queries, read in the same pass, choose the trajectory to execute, for only 4% more time per step than a single-trajectory model. Without supervision on their roles, the hypotheses specialize by speed (fast, medium and slow), so the model's alternatives can be named and inspected. On the closed-loop Bench2Drive benchmark, MCL-VLA reaches the highest driving score and success rate among image-only VLAs. It also generalizes best among image-only methods in Fail2Drive, and transfers zero-shot to real-world scenes reconstructed in AlpaSim, where fine-tuning on real drives improves it further. Code and checkpoints will be released.

### 论文解读
#### 摘要翻译
驾驶模型每一步都必须执行一条轨迹，但复杂场景可能有多个合理选择。常见视觉语言动作模型只回归一条专家轨迹，无法显式比较其他方案。MCL-VLA用多选学习生成少量场景相关的候选轨迹，再由同一次前向传播中的评分器选择执行项。候选在没有行为标签的情况下形成快、中、慢风格。作者在Bench2Drive、Fail2Drive及AlpaSim重建场景上报告较强闭环结果。

#### 方法动机分析
单一专家示范会把不同但合理的未来压成平均动作；固定锚点则需覆盖所有场景，扩散采样也未必产生可辨认的多样模式。核心假设是单个场景只需少数候选，且让候选在当前场景中自适应定位，比场景无关的大词表有效。驾驶还必须从候选中选一条，因此选择器是方法的组成部分。

#### 方法设计详解
输入包括前视图像、车速、导航目标和驾驶指令。FastViTHD编码图像，Qwen2-0.5B处理视觉与文本token；默认追加3组查询，每组30个（20个几何路径查询、10个速度轨迹查询），分别经MLP解码为路径和时间化轨迹。WTA损失只让最接近专家计划的一组获得轨迹梯度，其他组逐渐覆盖不同驾驶未来。候选后追加15个评分查询，读取全部候选并输出3个logit，最高分轨迹被执行；候选生成和选择均在一个前向过程中完成。模型先在CARLA专家数据上训练，再用自身闭环行驶数据微调评分器：特权专家重点标注碰撞前和无障碍停车状态，普通状态则保持原有选择倾向。后训练只更新评分查询及评分头（约70万参数）。训练使用8张H100、混合精度、14轮、全局batch 96；闭环评测采用V100。

#### 方法对比分析
固定锚点方法在所有场景使用同一轨迹词表，MCL-VLA的候选由输入场景决定。不同于扩散采样，它用WTA直接训练可追踪身份的候选；不同于文本思维链，显式轨迹本身就是被比较和执行的动作。可检查候选与选择结果，但模型没有解释选择理由。

#### 实验分析（精简版）
Bench2Drive含220条CARLA闭环路线，后训练模型得分DS 92.59、成功率SR 80.76%，高于图像VLA基线；相对单轨迹模型，多假设提高约1.9 DS和4.1 SR，推理耗时约增加4%。Fail2Drive泛化路线DS/SR为78.5/67.0。AlpaSim零样本得分在nuPlan/PAI为83.0/57.3，使用各自真实行驶训练集微调后为90.6/65.2。结果支持闭环与重建场景中的性能，但实车行为未测，且Fail2Drive行为类仍有较大退化。

#### 实用指南
论文称代码与检查点将发布，当前文中未给出可直接复现的仓库链接。复现依赖FastVLM-0.5B、CARLA闭环环境、两种专家数据以及失败状态标注；候选数量、查询分组和评分后训练都需联合调参。迁移到机器人时，可将候选解释为速度、路径或动作模式，再训练安全与进度选择器；这是方法启发，尚无机器人实验支持。

#### 总结
核心思想：让候选专门化，再闭环择优。
1. 图像和驾驶指令进入多模态模型。
2. 多组查询并行生成场景自适应轨迹。
3. WTA让每条候选覆盖不同专家未来。
4. 评分查询选择一条执行，并在失败数据上调整选择器。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.17896v1)
- [arXiv](https://arxiv.org/abs/2612.17896v1)

---

<a id='2612.17922v1'></a>
## [Training-Free Open-Vocabulary Dense Mapping with Exchanged Semantic-Geometric Proposal-Verification](https://arxiv.org/abs/2612.17922v1)

**Authors:** Siqi Tan, Jan Quenzel, Benjamin Aaron Snowdon, Yuhao Zhang, Dongjiao He, Daniele De Martini, Maurice Fallon

**Published:** 2026-12-11

**Categories:** cs.RO, cs.CV

**Abstract:**

Large-scale dense metric 3D semantic mapping requires accurate geometry and generalizable semantics, which are difficult to achieve simultaneously with a single model or objective. Existing approaches either tightly couple semantics and geometry, compromising geometric accuracy and long-sequence scalability, or keep them separate, limiting information exchange. In this work, we propose SAGE-Map, a training-free, decoupled system for open-vocabulary mapping with controlled Semantic And Geometric Exchanges. In our system, SLAM provides metric poses and multi-view depth recovers dense geometry, with vision-language features fused into a semantic voxel map. To exchange information between decoupled stages, we introduce a proposal-verification mechanism: pose and depth priors generate correspondences filtered by semantic similarity for depth-scale correction, while semantic similarity ranking proposes revisits for geometric verification in loop closure. These exchanges recover depth accuracy under pose drift on TartanAir and halve the trajectory error on EuRoC-MH. For evaluation, we factor completion-aware IoU into labeling, coverage, and placement. On indoor and outdoor benchmarks, our system matches or surpasses recent methods in 3D semantic map quality. We further share our parkland dataset with accurate trajectories, semantic labels, and point clouds, and deploy it on an embedded device. Homepage: https://ori-drs.github.io/SAGE-Map

### 论文解读

#### 摘要翻译

大规模稠密三维语义建图需要同时拥有准确几何和可泛化语义。紧耦合方法可能让语义特征误差影响位姿估计，完全解耦又使几何无法利用语义。SAGE-Map 是无需任务专门训练的开放词汇建图系统：SLAM 提供度量位姿，多视图深度恢复结构，视觉语言特征形成可查询体素地图；系统用几何先验提议对应点、语义筛选以修正深度尺度，并用语义相似度提出回环候选、再由几何验证。论文还提出同时衡量标签、覆盖和放置误差的完整性指标，并展示多数据集评测和嵌入式运行。

#### 方法动机分析

作者面对的瓶颈是语义与几何各自可靠的条件不同：学习特征有助于识别对象，却可能因特征错误损害位姿；传统几何匹配可靠时无需语义，但遇到雪景或重复植被等弱纹理环境会失效。设计假设是保留各模块独立优化的优点，只在明确接口交换候选与验证证据。语义不直接改写几何，而是筛选几何先验提出的对应点；语义检索也不直接添加回环，仍由几何一致性裁定。

#### 方法设计详解

系统流程由度量 VIO、深度尺度优化、开放词汇特征融合和回环验证组成。OpenVINS 从图像与 IMU 估计关键帧位姿，Depth Anything 3 预测深度，因子图调整每帧尺度，使跨帧反投影点在三维中一致。

当局部特征匹配稀疏时，系统用位姿和深度将均匀网格投影到相邻帧，提出候选对应，再通过遮挡、语义相似与局部唯一性检查。RADSeg 特征结合区域池化和像素级特征融合到体素；文本查询以多提示均值编码，并通过特征相似度门控的邻接体素扩散平滑响应。回环模块用互为高排名的语义帧提出候选，再用 SuperPoint、纠正深度和双向 PnP-RANSAC 验证，只有通过循环一致性检查的边才进入位姿图。推理时系统使用预训练模型，不需针对目标数据重新训练；嵌入式端到端统计为每帧约289 ms。

#### 方法对比分析

与紧耦合语义 SLAM 相比，SAGE-Map 保持几何与语义模块可独立替换，减少语义特征误差直接污染位姿后端的路径。与只把语义附着到已有几何的解耦方法相比，它让语义特征回流到深度尺度修正和回环提议。与纯局部匹配或外部地点识别器相比，方法可在弱纹理时补充候选并复用已有特征，但每个候选仍需几何验证。其贡献是受控的信息交换，而非以语义相似度替代度量约束。

#### 实验分析（精简版）

真值几何语义比较中，RADIO 配置在 Replica 达到69.2 ComplIoU、ScanNet200 达到36.1 mIoU、UniParks 达到50.9 ComplIoU。估计几何比较中，几何精度为92.3%、ComplIoU 为18.7，但参考表面覆盖仍低于真值几何。在合成位姿漂移的171条 TartanAir 序列中，语义对应约在80%序列改善深度误差；困难序列和系统性尺度偏差会削弱收益。EuRoC MH05 ATE 从0.496 m降至0.206 m。Jetson AGX Thor 上约850 m序列耗时为序列时长71%，峰值内存35 GB。系统采用已训练的基础模型做推理，没有为上述测试数据重新训练。

#### 实用指南

迁移时应先界定几何前端位姿和深度先验的可信范围，再规定语义候选的筛选门限和失败处理。回环或尺度因子进入优化前要保留独立的几何一致性检查。地图评估应同时报告标签、覆盖和放置，避免只统计已重建区域。部署到目标设备前，复测推理延迟、峰值显存或内存与功耗；该论文的嵌入式结果来自高内存平台，不能直接外推到资源受限设备。

#### 总结

核心思想：候选交换，独立验证

1. 位姿和深度生成对应候选，语义特征筛选。
2. 语义相似度提出回环，再用几何一致性确认。
3. 地图评价同时考察标签、覆盖和空间放置。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.17922v1)
- [arXiv](https://arxiv.org/abs/2612.17922v1)

---

<a id='2612.18040v1'></a>
## [Learning Stable Visual Tokens for Predictive Robot Control](https://arxiv.org/abs/2612.18040v1)

**Authors:** Heeseok Jung, Soo-Kyoung Sohn, Minjae Won, Kun Hoon Kim, Eun-Sol Kim

**Published:** 2026-12-11

**Categories:** cs.CV

**Abstract:**

Reliable robot control requires anticipating how a visual scene will evolve following an action. Prior work models this through video prediction in a compact visual token space. However, despite remarkable progress in video prediction, semantically consistent future prediction remains a major challenge. We argue that an important factor underlying this limitation is the instability of visual tokenization. Since existing visual tokenizers are primarily optimized for frame reconstruction, they often produce spurious changes in token assignments across time, introducing unnecessary uncertainty into temporal prediction and leading to inconsistent visual plans. To investigate this phenomenon, we analyze the geometry of the tokenizer's latent space and show that insufficient separation between latent modes is associated with unstable token assignments and degraded prediction quality. Motivated by this observation, we propose a contrastive tokenizer training objective that explicitly encourages mode separation while preserving reconstruction fidelity. We integrate the resulting tokenizer, which yields temporally stable visual tokens, into a standard autoregressive video prediction framework and evaluate it on three complementary benchmarks spanning language-conditioned video prediction, visual planning, and robot manipulation. Our method achieves state-of-the-art performance across all benchmarks and, importantly, improves downstream model-predictive control performance on robotic manipulation tasks.

### 论文解读

#### 摘要翻译
机器人要依据当前视觉预测动作之后的场景变化。已有方法常把每帧压缩成离散视觉 token，再用时序模型预测未来；但 tokenizer 多以单帧重建为目标，相邻而语义近似的画面可能被编码成不同 token，导致预测中出现物体身份漂移、属性跳变和外观闪烁。本文从潜空间几何出发，提出用对比目标分离潜在模式、稳定 token 分配，并将其接入自回归视频预测框架 Disco-Vid。在语言视频生成、视觉规划及机器人操作视频三类基准上，作者报告了更好的生成指标和控制成绩。

#### 方法动机分析
许多工作把预测不连贯归因于时序模型容量或结构不足，本文提出另一种诊断：即便场景只发生轻微变化，编码器也可能因潜在类别边界含混而让 token 来回切换，给预测器增加并不存在的动态。作者假设这种不稳定与潜在模式重叠有关。为分析它们，论文统计相邻帧同位置 token 一致率及 token 分布的 Jensen–Shannon 漂移，并用 GMM 后验熵刻画模式分配含混度。需要注意，真实运动也会改变空间位置上的 token，因此这些量是局部诊断代理，不等同于完整语义稳定性。

#### 方法设计详解
训练分为两阶段。第一阶段以 ViT 编码器、向量量化码本和 ViT 解码器构成离散自编码器，目标同时保留重建质量与 token 区分度。具体地，重建损失、VQ 损失和感知损失之外，InfoNCE 项拉开已分配码与竞争码的距离，使后验分配更尖锐；码本多样性正则则防止所有样本挤进少数代码。第二阶段冻结 tokenizer，把每帧映射为离散 token 网格；语言或动作条件经编码后，与历史图像 token 通过 cross-attention 融合，再由自回归 Transformer 预测未来 latent frame，最后由解码器还原图像。模型每一步预测一整帧 token，并可并行解码各个未来帧。作者采用重建、量化、感知、对比和码本正则的加权和作为 tokenizer 总损失；报告的配置中 CATER-GEN-v2 使用 128×128 图像、16×16 latent 网格、ViT-B 和 70 个 tokenizer 训练 epoch。

#### 方法对比分析
与只优化像素重建的 VQ-VAE 相比，Disco-Vid 将“相邻观测是否能稳定落到相近代码”纳入 tokenizer 设计，同时保留自回归预测器的常见结构。它的创新重点是表示学习目标，不是提出全新的视频预测范式。相较冻结 DINO 特征的 RAE 或表征对齐的 VA-VAE，作者主张显式拉开离散码本模式可兼顾生成质量与时间稳定性；这一方案适用于预测器在压缩视觉状态上建模、且语义连续性影响规划的任务。

#### 实验分析（精简版）
实验包含合成语言视频、RoboDesk 视觉控制和 Bridge 真实录制操作视频。CATER-GEN-v2 的 128×128 设置中，Disco-Vid 的 gPSNR 为 34.41、gSSIM 为 0.96、gLPIPS 为 0.04；同表 MAGE 分别为 32.54、0.95、0.22。VP2 控制评估的聚合成功分数为 0.71，超过相同预测器家族下标准 VQ tokenizer 的 MAGE（0.50）。消融发现仅用对比项会使码本使用率降至 35.9%，加入多样性正则后回升到 94.5%，显示防塌缩项不可缺少。局限是窄接触操作仍较难；Bridge 验证的是录制视频预测，不是实体机器人闭环部署。

#### 实用指南
作者公开代码：https://github.com/heeseokjung/disco-vid。复现时需关注数据和分辨率配置：CATER-GEN-v2 使用 24k 训练视频、6k 测试视频；RoboDesk 输入为 64×64，Bridge 为 256×256。补充材料给出不同任务的 epoch、batch size 和学习率，并说明训练使用四张 40GB A100。迁移到机器人或自动驾驶时，可先对连续帧统计 token 稳定性，再做码本消融和闭环评估；是否能改善真实传感器下的规划仍需独立验证。

#### 总结
核心思想：先让视觉代码稳定，再预测未来。
1. 从相邻图像量化 token 变化和潜在模式重叠。
2. 用对比损失分离代码，并以正则防止码本塌缩。
3. 将稳定 token 交给自回归模型预测，再检验生成质量与控制效果。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.18040v1)
- [arXiv](https://arxiv.org/abs/2612.18040v1)

---

<a id='2612.18155v1'></a>
## [NAVSIMv2+: When Does LiDAR Help End-to-End Driving?](https://arxiv.org/abs/2612.18155v1)

**Authors:** Youngwan Jin, Junyong Lee, Daehan Kim, Seokhyeon Yoon, Yagiz Nalcakan

**Published:** 2026-12-11

**Categories:** cs.CV

**Abstract:**

NAVSIM and NAVSIM v2 have made end-to-end (E2E) planning research comparable and reproducible at scale, and they continue to accelerate it. E2E planners on these benchmarks are mostly camera-only, yet many works exploit the advantages of LiDAR to improve performance. Two conditions are still outside the scope of these benchmarks: navhard, the hardest protocol of NAVSIM v2, renders only cameras, and navtest contains only daytime driving, so the value of LiDAR has never been measured where it should matter. Building on them, we introduce NAVSIM v2+, which provides validated synthetic LiDAR for navhard and synthetic-night versions of navtest and navhard, a condition that is hard for cameras. With paired camera-only and camera+LiDAR planners, we show that adding LiDAR improves performance when the architecture uses it. The gain comes from more precise far-range road boundaries, which reduce drivable-area failures. Under synthetic night on navtest, the camera-only planner of each pair degrades more than its camera+LiDAR counterpart. Based on these findings, we present FuseDrive, a state-of-the-art fusion-based planner. FuseDrive achieves the best navtest scores averaged over day and synthetic night and is comparable to the best methods by day. Project page: https://thatnn-jin.github.io/navsimv2plus/

### 论文解读
#### 摘要翻译
NAVSIM 系列推动了端到端驾驶规划的可复现比较，但最难的 navhard 第二阶段缺少 LiDAR，navtest 和 navhard 也只有白天场景，因此 LiDAR 在复杂道路与低照度下的作用尚未被公平测量。本文发布 NAVSIM v2+：为 navhard 第二阶段提供经验证的合成 LiDAR，并为 navtest、navhard 添加合成夜景。成对规划器实验显示，架构能有效利用 LiDAR 时，规划表现会提升；主要原因是远处道路边界更准确，越出可行驶区域的情况更少。作者据此构建融合式规划器 FuseDrive，在 navtest 日夜平均表现领先。

#### 方法动机分析
以不同模型直接比较相机与相机加 LiDAR，会把传感器差异与网络、训练和候选轨迹设计混在一起。作者补出缺少的测试条件，并让成对模型仅在 LiDAR 输入上不同，核心假设是：当困难道路或低照度令图像深度与边界不可靠时，LiDAR 的度量距离能改善 BEV 道路表征，进而减少规划越界。

#### 方法设计详解
NAVSIM v2+保留原数据的场景、标注、指标和两阶段流程。LiDAR 部分以相机和点云重建 navhard 日志，再按第二阶段 ego 位姿渲染传感器 sweep；演员框随合成场景更新，其余静态环境沿用日志。研究者在留出的真实 sweep 上比较渲染误差，并将合成点云输入预训练 planner，检查规划和 BEV 感知是否稳定。夜景部分用冻结的 Cosmos-Transfer2.5 与 Canny 边缘控制转换相机图像，通过深度投影保持前向相机重叠区域一致，并保护交通灯颜色；自动质量门控和人工复核后才纳入测试集。

FuseDrive 接收三路前视相机、当前及过去三帧 LiDAR、车辆速度/加速度和驾驶指令。相机与 LiDAR 特征融合为 BEV，场景解码器结合自车和周围交通参与者信息；提案解码器输出 64 条候选轨迹，每条包含 8 个位姿。Critic 为每条轨迹预测碰撞、道路合规、时距、舒适性和进度等 PDM 子分数，选出总分最高者。训练结合三维占据/检测监督、最接近人工轨迹的 winner-take-all L1 损失，以及模拟器提供的 PDM 子分数二元交叉熵。训练先以 3D 感知预训练 10 epochs，再联合训练 30 epochs；联合训练 batch size 为 96（8 张 GPU）。

#### 方法对比分析
相较于已有基准，NAVSIM v2+扩展传感器与照明覆盖，不更改规划指标；相较于跨模型比较，成对评测更能隔离 LiDAR 的输入贡献。FuseDrive 本身组合 DAOcc、DiffusionDrive 等已有模块，新增重点是用规划指标训练候选轨迹 critic，并依据“远处道路边界—越界失败”的分析安排融合规划。适用场景是需要比较模态收益、特别是困难道路和夜间鲁棒性的 E2E 规划研究。

#### 实验分析（精简版）
DiffusionDrive 加入 LiDAR 后，navtest 白天 EPDMS 提升 1.3，合成夜间 PDMS 提升 4.7；在最窄道路组 EPDMS 提升 3.1。其 28–32 m 道路边界误差降低 0.37 m，DAC 失败场景由 617 降至 461，减少 25%。FuseDrive 的 navtest 日夜平均 PDMS/EPDMS 为 92.1/90.5，优于论文所比方法。局限是夜间为生成图像，navhard 第二阶段合成 LiDAR 缺少同位姿真实点云对照，且质量门控剔除了部分场景；结果不能直接代表真实夜间道路表现。

#### 实用指南
论文给出了数据构建、质量验证、FuseDrive 架构及训练设置，足以复现主要评测流程；复现时应锁定 NAVSIM 版本、模型 checkpoint、场景筛选规则和 stage-specific 评分权重。迁移到其他自动驾驶栈时，可复用“配对输入＋按道路边缘距离分层＋感知边界误差与 DAC 联合诊断”的实验设计；需要重新验证传感器标定、时间同步及真实夜间迁移。项目页提供数据和实现入口：https://thatnn-jin.github.io/navsimv2plus/。

#### 总结
核心思想：在困难条件下配对测量传感器价值

1. 找出基准缺少的困难场景与模态。
2. 构建并验证合成 LiDAR、合成夜景。
3. 仅切换 LiDAR 输入，对照规划器表现。
4. 用道路边界误差解释越界变化，并训练融合规划器。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.18155v1)
- [arXiv](https://arxiv.org/abs/2612.18155v1)

---

<a id='2612.18220v1'></a>
## [Kin-$Π$: Physics-Normalized Policies for Zero-Shot Humanoid Control](https://arxiv.org/abs/2612.18220v1)

**Authors:** Mohamed Adjel

**Published:** 2026-12-11

**Categories:** cs.RO

**Abstract:**

Zero-shot motion tracking across unseen humanoids typically relies on randomly generating thousands of synthetic robots on multi-GPU clusters. Much of this gap comes from ar- bitrary robot-file choices: physical units, floating-base placement, and joint-axis signs. Removing these choices by construction lets one 3.25M-parameter Transformer trained on 40 parametric humans and 6 robots (under 6 hours on one RTX 4070) transfer zero-shot to new humanoids without finetuning. Our policy, Kin- $Π$, combines four physics normalizations: automatic pelvis re- rooting, dimensionless Buckingham-$Π$ scaling, exact joint-axis sign symmetry, and kinematic-tree attention with random joint locking. We validate zero-shot transfer in MuJoCo on 28 bodies (12--52 active joints): 6 training robots, 9 held-out humans, 4 unseen same-family variants, and 9 unseen-manufacturer robots (16.1--171.7 kg). On the eight standard unseen-manufacturer robots (Unseen-8), Kin-$Π$ achieves 89.6% no-fall completion and 73.4% strict pose tracking on our 24-clip suite, while completing 100% of clips on Unitree G1. Scaling training to 1,168 clean clips lifts 100-clip performance on those eight unseen robots to 93.4% no-fall and 80.9% strict tracking, completing all 30 s walking trials. Two hours of noise-and-delay fine-tuning further raises unseen-robot completion under 33.3 ms command delay with noise and pushes by +32.5 percentage points, at a modest clean- tracking cost. Controlled ablations show each normalization prevents a distinct failure mode.

### 论文解读

#### 摘要翻译
跨形态人形运动跟踪通常靠生成大量合成机器人和多 GPU 训练。Kin-Π 认为许多差异来自模型文件的尺度、浮动基座位置和关节轴符号等任意约定，因此用物理归一化构造一个共享策略。3.25M 参数策略以 40 个参数化人体和 6 台机器人训练，在 MuJoCo 中零样本控制 28 种身体；作者报告新品牌机器人上的高完成率，并通过消融验证各归一化的作用。

#### 方法动机分析
不同机器人在质量、关节数、根节点位置和坐标符号上差异很大。将这些差异全部交给神经网络拟合，会浪费数据来重新发现物理等价关系。Kin-Π 的核心假设是，若先消除这些描述自由度，剩下的运动控制规律就能由较小的共享策略学习；骨架关系偏置和随机锁关节则使策略适应不同拓扑与自由度数。

#### 方法设计详解
输入是机器人模型属性、当前根与关节状态及未来 10 帧参考动作；策略以 30 Hz 输出关节偏移和刚度/阻尼目标，交给 960 Hz PD 伺服。第一，自动定位左右脚链的最近公共祖先作为骨盆根，重建运动树并重算连杆质量和惯量。第二，以总质量 M、骨盆高度 L、重力 g 为基准，将位置、速度、惯量、增益和力矩转为无量纲量；自然时间与速度尺度分别为 √(L/g) 和 √(gL)，腿部步态时序依机器人身高缩放。第三，对每个关节轴建立精确符号对称：关节角与轴相乘后编码，网络输出三维向量再投影至关节轴，因此翻转文件中的轴方向不会改变实际物理动作。第四，四层、256 维、4 头 Transformer 加入根、祖先、后代、同支等树关系偏置；训练时随机锁定上身关节，将锁定部分合并到活动父节点，使策略覆盖 10–52 个活动关节。策略另预测变阻抗系数，经 50 ms 滤波后下发。标准训练约 5.5–6.2 小时，单张 GPU（RTX 4070），约 230 段/机器人。

#### 方法对比分析
与随机生成大量形态再靠数据学习不同，Kin-Π 把可解析的物理对称性直接写进输入输出变换。相较简单的逐关节注意力，它利用骨架树关系并随机减少自由度；相较关节轴翻转增强，它通过结构保证精确等变。方法适用于模型参数和拓扑可读取、任务为全身参考动作跟踪的人形控制。

#### 实验分析（精简版）
所有评测在 MuJoCo 中进行。24 段测试的 8 台未见品牌机器人上，Kin-Π 达到 89.6% 无跌倒率和 73.4% 严格姿态通过率，平均误差 11.50 cm；开环 PD 在全部 28 个身体上通过率为 0%。去掉关节轴符号对称后，两项未见机器人指标均下降 22.4 个百分点。扩展训练到 1,168 段后，100 段套件的未见机器人严格通过率从 75.5% 升至 80.9%。延迟微调能提高组合扰动下完成率，但会损害干净跟踪。没有实机验证，消融也仅用单随机种子。

#### 实用指南
论文未说明代码或数据已公开。复现需准备多种人形 MJCF/URDF、统一重定向的参考动作、MuJoCo 控制环境及每种拓扑的训练模型；重点检查根重建、单位尺度、关节限位翻转和锁定关节后的惯量合并。迁移到 ROS2 控制器前，应验证真实传感器可观测性、执行器差异及命令时延；当前策略使用未来参考帧和仿真骨盆状态，不能直接视为纯机载部署方案。

#### 总结
核心思想：先归一物理差异，再共享控制

1. 统一骨盆根与机器人尺度。
2. 用轴符号对称和骨架树编码形态。
3. 共享 Transformer 预测动作与阻抗，伺服执行。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.18220v1)
- [arXiv](https://arxiv.org/abs/2612.18220v1)

---

<a id='2612.17955v1'></a>
## [Learning from Expert Takeovers: Adaptive Single-Stage Post-Training for Closed-Loop Autonomous Driving](https://arxiv.org/abs/2612.17955v1)

**Authors:** Deqing Liu, Yinfeng Gao, Xueyi Liu, Yiqing Zhang, Xun Yang, Wenxin Wen, Zichong Gu, Dong Pan, Ningyu Che, Jie Ling, Qiankun Yu, Qichao Zhang, Dongbin Zhao

**Published:** 2026-12-11

**Categories:** cs.RO

**Abstract:**

End-to-end driving policies trained on fixed demonstrations suffer from closed-loop distribution shift, where small errors can lead to unseen safety-critical states. Expert takeover data offer targeted corrections for these failures without unsafe trial and error. However, effectively exploiting these data remains challenging: methods based on preference learning lack active exploration, and pipelines that sequentially apply supervised fine-tuning (SFT) and reinforcement learning (RL) are costly and sensitive to SFT initialization. We therefore propose \textbf{Takeover-Driven Supervised-Reinforcement Fine-Tuning (TD-SRFT)}, an efficient single-stage post-training framework that leverages expert takeover data. A takeover-triggered collector captures diverse policy-conditioned failures, while expert-anchored SFT stabilizes learning and pseudo-simulation-based RL explores alternative actions. TD-SRFT further introduces \textbf{Competence-Aware Optimization and Data Adaptation (CODA)} to suppress uninformative RL updates and prioritize underperforming semantic scenarios during single-stage post-training. By coupling a sample-level RL gate with scenario-level adaptive sampling, CODA dynamically balances imitation and exploration as policy competence evolves. Repeated collection and post-training form an iterative curriculum over the policy's remaining failures. On Bench2Drive, TD-SRFT consistently improves both the VLA policy SimLingo and the vision-action (VA) policy TFv5, with the post-trained SimLingo achieving state-of-the-art performance among VLA driving methods. Additional evaluation on Longest6 v2 shows clear gains, while ablations and multi-round experiments validate the framework's efficiency and the benefits of iterative learning.

### 论文解读
#### 摘要翻译
固定演示难覆盖策略闭环中的自身失败。作者提出 TD-SRFT：收集专家接管数据，在单阶段联合专家模仿与伪模拟强化学习；CODA 过滤无效 RL 更新，并增加弱势场景采样，多轮收集构成失败驱动的训练课程。

#### 方法动机分析
偏好学习和监督纠正缺少主动探索；先 SFT 再 RL 成本高且依赖初始化。作者假设专家动作可作稳定先验，而候选动作的相对回报仅在比较有效时才值得用于 RL；不同场景的学习速度也需动态适配。关键不是给每种损失固定权重，而是分别判断状态内的探索信号和场景间的数据需求。这样既保留所有困难样本的专家监督，也避免无信息的 RL 优势放大随机回报噪声。

#### 方法设计详解
策略在 CARLA 闭环运行，特权诊断器监测碰撞、危险跟车、并线、停滞和障碍绕行。触发后 PDM-Lite 专家接管 5 秒，保存观测、恢复轨迹与触发信息；VLA 另生成语言监督。整体输入是策略诱发的失败观测及专家恢复标签，输出是更新后的驾驶策略；流程由接管采集、联合优化、再部署构成。每个样本始终计算专家 SFT。RL 分支采样 K 个候选，在自行车模型伪模拟器中评估碰撞、专家轨迹偏差和语言相似度，以组内相对回报更新。CODA 样本门控在奖励对比不足、轨迹缺乏多样性或候选无法接近专家时关闭 RL，但保留 SFT。场景采样器用固定 probe 测语义组能力，每 500 步提高低于均值组的抽样率、降低已掌握组抽样率。复合回报以组内均值和标准差归一化，KL 项约束策略偏离本轮起点。场景 probe 在每轮固定，保证不同训练步的能力分数可比较；采样倍率随能力差距平滑变化。每轮训练后重新部署并收集剩余失败，数据课程由策略当前薄弱点决定，而非预设场景顺序。

#### 方法对比分析
与偏好学习、单独纠正或顺序 SFT→RL 不同，TD-SRFT 同阶段联合模仿与探索；门控回答“何时做 RL”，场景采样回答“训练哪些失败”。前提是接管标签和候选评价器有用。相比顺序训练，它省去独立阶段切换与挑选 SFT 检查点；相比纯偏好目标，专家轨迹监督始终存在，可在早期候选普遍较差时维持学习信号。

#### 实验分析（精简版）
Bench2Drive 上 SimLingo 的 Driving Score 从 86.06 提至 91.41、成功率从 68.52% 提至 77.78%；TFv5 分数从 79.04 提至 85.01。Longest6 v2 上 SimLingo 分数 29→36，路线完成率 65%→76%。这是 CARLA 闭环证据；伪模拟回放周围车辆日志，不模拟其对新 ego 动作的反应，可能偏置候选回报。消融显示 gate 和场景采样各自均有增益，合用最好；多轮 DS 持续上升，但 SR 第四轮略降，说明指标不完全同步。

#### 实用指南
SimLingo 每轮训练 1 epoch，8 张 H20、每卡 batch 4、峰值学习率 3×10⁻⁶，RL 组大小 K=8；probe 每 500 步更新。迁移需先验证接管触发、专家恢复和候选评价质量。建议先离线回放校准碰撞检测和轨迹误差，再评估候选排序是否与闭环结果一致；同时保持训练路线与测试路线分离。论文未说明代码发布情况。

#### 总结
核心思想：让训练追着策略的失败走。
1. 闭环运行并收集专家接管恢复片段。
2. 持续模仿专家，只对可比较的候选执行 RL。
3. 增加薄弱场景采样，重新部署并循环采集。

**Links:**

- [PDF](https://arxiv.org/pdf/2612.17955v1)
- [arXiv](https://arxiv.org/abs/2612.17955v1)

---

