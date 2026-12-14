# 场景生成与局部干预文献核查

检索截至 2026-12-11。会议信息以官方论文集或出版商为准，全文的章节号和数字取自对应公开版本。论文实验的闭环、开环、静态生成与语言控制口径各异，数字用于说明原论文验证了什么。代码核查记录指向所见源文件或入口，外部实现未在本机复跑。

## A. 场景生成基础

### A1. Scenario Dreamer · CVPR 2025

- **问题与输入输出**　从真实日志学习可拼接的道路与初始交通布局。输入可为空（联合生成 64 m × 64 m 场景）、给定车道图（生成对象）或给定场景局部（补全）。先生成车道有向图和车辆初始框，再由独立的 CtRL-Sim 逐步生成行为。
- **方法**　每车道、每对象各对应一个稀疏向量潜变量。图 AE 以车道几何、连接与车辆状态为输入，使用异质注意力交换信息，重参数化为 $z=\mu+\sigma\epsilon$。DiT 对两类潜变量联合扩散，以噪声回归 $\mathbb E\lVert\epsilon_t-\epsilon_\theta(H_t,t)\rVert^2$ 训练。§3.2.3 的无条件生成从经验联合分布取节点数，地图条件生成固定地图潜变量，局部补全则固定原分区。论文利用反复补全加长路线。
- **证据与差异**　表 2 的 Waymo L 版初始框碰撞率 4.8%，B 版 5.4%。论文中获真值栅格的 DriveSceneGen 为 0.2%，同时车长、车宽和速度分布误差更大。这个对照说明单独追求碰撞率会误导。官方已经支持地图条件与局部补全。研究差异需落在怎样约束解码后的场景和检验选择性，尤其是可动 token 与可动实际车辆并不天然等价。
- **核对**　§§3–4、表 1–2、附录 AE 与 LDM。本地 `nn_modules/autoencoder.py` 的解码器先处理车道，再使用 lane→agent 与 agent→agent 邻接。 `nn_modules/ldm.py` 定义不同生成模式。 [CVF 正文](https://openaccess.thecvf.com/content/CVPR2025/papers/Rowe_Scenario_Dreamer_Vectorized_Latent_Diffusion_for_Generating_Driving_Simulation_Environments_CVPR_2025_paper.pdf) · [官方 AE 源码](https://github.com/princeton-computational-imaging/scenario-dreamer/blob/main/nn_modules/autoencoder.py) · [官方 LDM 源码](https://github.com/princeton-computational-imaging/scenario-dreamer/blob/main/nn_modules/ldm.py)

### A2. ScenarioControl · ECCV 2026

- **问题与输入输出**　以文本或单张驾驶图像控制向量场景，输出带三维几何的车道与 actor 框，经独立行为模型及 wireframe 条件视频模块生成持续场景与视图。
- **方法**　基于向量 AE 与 DiT。§3.2 的 cross-global 控制并联逐条件 token 的完整注意力 $Y_1$ 和以少量可学 token 压缩全局上下文的 $Y_2$，输出 $Y_1+\tanh(g)Y_2$，$g=0$ 初始化。另有输入条件下的节点数预测与碰撞辅助损失。可控性的 CCS/SPG/CSC 用相关输入相对打乱输入的对齐、间隔和敏感度度量。
- **证据与差异**　NuPlan 表 1 的图像条件 agent CCS 由其 Scenario Dreamer 对照的 0.1868 到 0.3853，语言条件 agent CCS 为 0.1909 到 0.2992。这些是概念对齐量。表 3 图像条件下 full cross-attention 与 cross-global 的碰撞率为 16.07 与 19.94，且后者的 actor AP 较高。目标不同会产生权衡。语言条件和零初始化门控有直接先例，单个指定车辆相对同图背景的物理位移误差与受保护约束仍可单独检验。
- **核对**　§§3、5、表 1–3。官方 `utils/dit_layers.py` 确认用零初始化标量加粗粒度 Perceiver 分支。 [ECCV 官方记录](https://link.springer.com/chapter/10.1007/978-3-032-37152-2_13) · [公开全文](https://arxiv.org/html/2604.17147) · [官方层实现](https://github.com/princeton-computational-imaging/ScenarioControl/blob/main/utils/dit_layers.py)

### A3. Nexus · ICCV 2025

- **问题与输入输出**　统一指定目标点和随时接收仿真反馈两种需求。给定已知车辆历史、向量地图和可选目标 token，输出未来多车辆轨迹。地图以 Perceiver IO 编码，地图交叉注意力与时空注意力在 DiT 内联合推理。
- **方法**　Eq. 4 对每个 agent×时刻赋独立噪声水平 $k_{a,t}$，以 $\mathbb E\lVert \epsilon-\epsilon_\theta(g(x,k),c,k)\rVert^2$ 训练。低噪 token 是软条件，高噪 token 待生成。推理以金字塔或梯形改变 token 的更新顺序，生成与外部反馈交错。
- **证据与差异**　NuPlan 表 1 的有目标设置，SceneDiffuser 对照 ADE 5.99、碰撞率 11.78%，Nexus-Full 为 1.12、1.56%。论文的道路偏离指标基于到中心线的阈值，不能解释为标注道路边界越界。目标轨迹和局部 token 更新现成可做。本文若主张静态局部编辑，需要证明相同位移预算下背景串扰有可测改善，并检验道路关系是否提供独立信息。
- **核对**　§§2、3.1–3.2、4.1、表 1–3。官方仓库包含公开模型、离线测试入口和 Waymo/nuPlan 权重记录。 [CVF 正文](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhou_Decoupled_Diffusion_Sparks_Adaptive_Scene_Generation_ICCV_2025_paper.pdf) · [官方推理评估入口](https://github.com/OpenDriveLab/Nexus/blob/main/scripts/testing/offline_sim_agents.py) · [官方权重与评估说明](https://github.com/OpenDriveLab/Nexus/blob/main/docs/train_eval.md)

### A4. SceneDiffuser · NeurIPS 2024

- **问题与输入输出**　把交通初始化、行为 rollout 与约束控制统一为车辆×时间×属性张量的 inpainting，输入包括道路语境、部分已知车辆轨迹、历史与结构化条件。
- **方法**　以 `v`-prediction 学习 $v=\alpha_t\epsilon-\sigma_t x$，恢复 $\hat x=\alpha_t z_t-\sigma_t\hat v$。表 4 的 amortized 模式把预测窗内不同物理时刻分配不同噪声，并跨 rollout 复用中间噪声状态。§3.4 与附录 A.9 在去噪过程中检查和处理广义硬约束，覆盖道路几何和碰撞等。场景掩码可把部分车辆的全轨迹设为已知上下文。
- **证据与差异**　表 4 的 L/1 模型 one-shot 与 10 Hz amortized 的 WOSAC composite 分别 0.736、0.703，评估所列调用次数 16 和 96，逐步重采样政策 1280。表 2 的 M/1 车辆生成 realism composite 用 GHC 由 0.516 到 0.558。固定背景和可行域引导均有先例。区别需要放在关系条件的统计支持、相同编辑预算，或冻结生成器的解码响应机制。原文 offroad 依靠真实 road edge，不能用本地中心线距离替代。
- **核对**　§§3.1–3.4、表 2、4、附录 A.5 与 A.9。Waymo 官方页面与论文集给出原文，未核验作者发布的训练/推理源码。公开同名三维操作规划项目是另一篇工作。 [NeurIPS 论文集](https://proceedings.neurips.cc/paper_files/paper/2024/hash/64ff8d0bf0b0fe2b872a42a0de9668f8-Abstract-Conference.html) · [正文与附录](https://arxiv.org/html/2412.12129v1) · [Waymo 官方页](https://waymo.com/research/scenediffuser-efficient-and-controllable-driving-simulation-initialization/)

### A5. SceneDiffuser++ · CVPR 2025

- **问题与输入输出**　已知城市地图的 trip rollout 中联合生成进入、离开、可见性、动态行为和信号灯状态，支持分离的 ego 规划器。WOMD-XLMap 扩展版地图支持较长路线。
- **方法**　继承 SceneDiffuser 的统一上下文 Transformer 与掩码训练。对车辆、行人、灯态归一到同维度后拼接，对有效性用专门输出字段。在 Eq. 2 中有效步监督全部特征，无效步仅监督有效性，训练对无效输入补零。推理以有效概率软裁剪去噪状态以限制错误累积。交通灯状态也是生成目标。
- **证据与差异**　表 1 以 60 s rollout 的滑窗 JSD 比较，同用 IDM planner，SceneDiffuser 与 ++ 的 composite 为 0.4797、0.2878，碰撞率 **分布 JSD** 为 0.3778、0.4361；整体结果受进入退出等改进影响。已展示真实地图、交通灯与联合生成，待检验的主张可限于来源明确的逐对象规则权限和同场景反事实，而不能泛称首次控制信号灯。
- **核对**　§§3–4、表 1–3。Waymo 官方页面与 CVF 发布论文，未核验作者发布的完整实现。 [CVF 正文](https://openaccess.thecvf.com/content/CVPR2025/papers/Tan_SceneDiffuser_City-Scale_Traffic_Simulation_via_a_Generative_World_Model_CVPR_2025_paper.pdf) · [公开全文](https://arxiv.org/html/2506.21976v1) · [Waymo 官方页](https://waymo.com/research/scenediffuser-city-scale-traffic-simulation-via-a-generative-world-model/)

### A6. SLEDGE · ECCV 2024

- **问题与输入输出**　从真实驾驶日志学习可生成车道图和初始交通框的模型，用规则行为仿真生成较长路线。已知地图时也可以只采样交通参与者。
- **方法**　raster-to-vector VAE 由栅格场景提取 $8\times8\times64$ 的空间潜图。通道分组掩码学习地图和参与者各 $8\times8\times32$ 的潜子空间，分别用向量集合解码。条件生成时地图组供 DiT 条件，扩散参与者组。AE 包含集合二分匹配重建及 KL 正则。
- **证据与差异**　表 2 的 DiT-L 从 RSI 换为 RLM，RVEnc 特征下的生成车道 precision 由 19.20% 到 63.99%，recall 由 5.94% 到 61.60%。论文也报告密集生成交通下困难路线 PDM 失败超过 40%。本文固定地图是已有设计，对冻住目标以外输出的代价和局部可行性做系统验证才有独立意义。
- **核对**　§§3.2–3.4、4.2、表 2。官方 `rvae_latent_dataset.py` 读取缓存潜图供扩散训练，仓库公开 v0.1，完整论文指标代码的发布状态与论文实验应分别记录。 [ECCV 正文](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/00490.pdf) · [可检索全文](https://arxiv.org/html/2403.17933) · [官方缓存加载实现](https://github.com/autonomousvision/sledge/blob/main/sledge/diffusion/dataset/rvae_latent_dataset.py)

### A7. VBD · IEEE T-ITS 2026

- **问题与输入输出**　以各车历史、带局部向量特征的地图与灯状态为条件，联合生成多车控制序列和动力学可积的未来轨迹。输入含真实灯的停车点和状态，适合对照可利用标签的上限。
- **方法**　query-centric scene encoder 以 agent、地图、灯 token 和相对位姿边属性建模语境。denoiser 从带噪 $A\times T\times2$ 控制量估计干净控制量，积分后对轨迹用 Smooth L1。独立多模态预测头给出每个 agent 的边际先验，多步 test-time guidance 组合目标、道路或交互代价。
- **证据与差异**　公开全文表 1 的 2024 WOSAC VBD realism meta 0.720，SceneDiffuser 行 0.703，最高表内 SMART 0.751。已验证场景语境加可组合控制目标。本文静态阶段应先核验初态分布和局部串扰，VBD 的动作可达性和动力学一致性不能由静态初始框推断。
- **核对**　§§4.1–4.3、5.1、表 1。实际 `forward_denoiser` 对动作反归一化、调用 denoiser、还原 $x_0$ 后以动力学 rollout，`forward_predictor` 返回边际候选。 [IEEE 正式文献](https://ieeexplore.ieee.org/document/11417343/) · [公开全文](https://arxiv.org/html/2404.02524v2) · [官方模型实现](https://github.com/SafeRoboticsLab/VBD/blob/main/vbd/model/VBD.py)

## A 补充 · 道路拓扑与车辆交互

| 论文与出版 | 已验证方法和实验 | 对本项目的创新边界 |
| --- | --- | --- |
| SceneGen，CVPR 2021，§3 及附录 procedural baseline | 给定 HD map 和 ego，按次生成车辆位置、朝向、框大小与速度，建模 $p(a_1,\ldots,a_n\mid m,a_0)=\prod_i p(a_i\mid a_{<i},m,a_0)$。其 procedural baseline 已从训练数据拟合同车道相继车辆的时间间隔，按图和限速布局。ATG4D 的表 1 比较分布 MMD，表 4 比较仿真到真实感知差。 [原文](https://openaccess.thecvf.com/content/CVPR2021/papers/Tan_SceneGen_Learning_To_Generate_Realistic_Traffic_Scenes_CVPR_2021_paper.pdf) | 同车道间距先验、地图条件的车辆生成已有。估计多个关系的联合几何支持需证明超出位置、朝向、速度和距离本身的增量。 |
| PriorAug，Sensors 2026，§§3–5，表 2 | 将结构边 $E^s$ 与交互边 $E^i$ 加入 TrafficGen，用独立可靠度控制地图扰动、交互噪声与缺失，解决传感器结构及交互先验质量下降。共同 $(0.5,0.5)$ 下，随机可靠度 PriorAug 与原 TrafficGen 的位置 MMD 为 0.0753 与 0.3786，使用固定比较子集。 [期刊全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13469362/) | 已明确看待结构/交互置信度并检验长尾密度。我们的区分点是冻住生成器后的统计支持和编辑预算，关系不确定时必须允许弃权并保留样本。 |
| RKGRScen，Vehicles 2026，§§3–5，表 5–6 | 将真实 OpenDRIVE 地图构造成有属性道路图，Leiden 社区检索再作拓扑约束匹配与连续参数求解。2649 个逻辑场景的可执行率和路网匹配率分别 93.88%、93.43%，其中 644 个为确定性延展的细粒度合成样例。 [期刊全文](https://www.mdpi.com/2624-8921/8/10/228) | 已联合道路拓扑及约束求解做逻辑场景实例化。我们的假设需基于真实留出数据辨认各关系的条件分布，并在冻结生成器上验证样本分布与背景保持。 |
| ScenaGen，CP 2026，§§3–6 | 用 QXG 边刻画定性时空关系，以整数位置和定性距离、运动学约束在 MiniZinc 里实例化，枚举同一逻辑模板的不同物理配置。 [会议全文](https://drops.dagstuhl.de/storage/00lipics/lipics-vol379-cp2026/html/LIPIcs.CP.2026.4/LIPIcs.CP.2026.4.html) | 联合硬约束与逐角色关系亦有先例。创新不足以靠把若干关系或规则加进求解器，须量化概率质量取舍及内外部验证。 |

**最窄的可证伪问题**　以相同距离、朝向、道路局部几何和选车口径作为基线，真实车道关系标签是否还能提高留出真实场景的二维联合支持估计质量？若能，固定同一生成器、同一原场景、同一地图、同一可动对象与扰动预算，关系条件支持是否在独立评估下改善自然性和事件成功率？数据中的 90% 支持集是经验分布概念。道路法律约束、几何可达性和参考数据中罕见程度各自需要标签、动力学或统计证据。关系经常可由距离/方位直接近似，比较至少应含几何匹配的无标签方法和保留混杂结构的关系置乱。

## B. 安全关键仿真、反事实生成与局部编辑

以下结果来自原论文各自的数据和仿真协议。各文的碰撞率分母、参与者角色和评估时域不同，数值不可直接跨论文排名。代码记录指公开源码静态检查，文献中的指标未在本仓库重跑。

### CCDiff · CVPR 2025 主会

- **研究问题与模型**。由日志地图与历史状态生成后续多车控制，解决用户可控性与闭环真实性冲突。约束 factored MDP 将状态、动作和奖励按车因子分解。时间与空间 Transformer 从经验交互构建 Decision Causal Graph（DCG）。训练在完整 DCG 与仅本车历史之间随机切换，最小化 DDPM 干净动作回归误差。推理时对图上排名靠前的参与者组合本车条件分数、父节点条件分数与显式目标梯度，核心形式为 `(1−w)∇log π(aᵢ|sᵢ)+w∇log π(aᵢ|PAᵢ)`。遮蔽发生于去噪引导和条件注意力。 [CVPR 正文 §3–4](https://openaccess.thecvf.com/content/CVPR2025/papers/Lin_Causal_Composition_Diffusion_Model_for_Closed-loop_Traffic_Generation_CVPR_2025_paper.pdf)
- **证据、实现与边界**。nuScenes 的 100 个验证布局以 3 s 历史启动，按闭环生成未来 10 s。§5.4 将因果排名换成距离或人工排名，使碰撞控制表现下降约 5–10%，越界增加超过 0.5%，FDE 恶化约 1 m。论文指出因果推理超参敏感且机制难直接验证。仓库分别公开 `ccdiff/models`、`ccdiff/utils`、`ccdiff/policies` 和 tbsim 运行层。定向选车与局部掩码已经是先例。对初始场景中的逐车解码变化，还需要用配对世界坐标直接测量，且 ADE/FDE 无法替代远处车辆保持误差。 [CVPR 正文 §5](https://openaccess.thecvf.com/content/CVPR2025/papers/Lin_Causal_Composition_Diffusion_Model_for_Closed-loop_Traffic_Generation_CVPR_2025_paper.pdf#page=8) · [公开代码](https://github.com/cruise-automation/CCDiff/tree/main/ccdiff)

### CounterScene · arXiv 2026，作者仓库确认 ECCV 2026 workshop 口头报告

- **研究问题与模型**。给定安全日志场景，离线识别潜在冲突对和一辆关键车，用最小角色范围构造闭环反事实。场景历史、地图及 CIG 条件化 SceneTransformer，对全部参与者的未来轨迹做 DDPM 噪声预测。CIG 特征包括相对位置、速度、TTC、到交互区时间和冲突位置的距离或速度。§4.4 式 (9) 用 `m(p)(L_sp+L_tm)+L_jerk` 调度空间、时间与 jerk 项。梯度限于指定参与者，其他车辆仍由生成器响应，区分直接干预与动态传播。 [论文 §4 与附录](https://arxiv.org/html/2603.21104v1)
- **证据、实现与边界**。nuScenes 表 2 的 8–10 s 结果相对 CCDiff 为目标碰撞率 22.7% 对 12.3%，ADE 1.877 对 2.092 m，越界率 1.9% 对 2.3%。表 3 的选车对照在固定网络和引导下比较随机、TTC、距离和作者方法。公开说明确认 90 对场景内车辆 ID 已发布，原始选车实现未开放。仓库的 V3 说明区分 workshop 配置和更长时域设置，而且默认分离 ego 梯度。最小单车反事实与自然传播已有先例。可检验差异是同一已生成初始状态的有限步编辑、逐输出漂移预算和真实解码验证。 [论文 §5](https://arxiv.org/html/2603.21104v1#S5) · [版本与发布范围](https://github.com/TuojingAI/CounterScene#news) · [代码复现说明](https://github.com/TuojingAI/CounterScene/blob/main/docs/REPRODUCIBILITY.md)

### ScenePilot · ICML 2026 主会

- **研究问题与模型**。测量物理上可解、目标控制器却失败的临界带。SafeBench/CARLA 中 actor 读取带路线或地图线索的模拟状态并输出场景车辆动作。优化 `max J_φ` subject to `J_σ ≥ ε`，其中 `σ` 是 RSS 衍生的物理可行性、`φ` 是在线风险预测。双头 critic 分别拟合折扣回报，逐步 shielding 处理平均约束掩盖的局部超限。通过改变可行性阈值探索临界带。 [PMLR 论文](https://proceedings.mlr.press/v306/ruan26c.html) · [方法式 (1) 和 (7–12)](https://arxiv.org/html/2605.21168#S3)
- **证据、实现与边界**。八类 SafeBench 行为、多路线和异构控制器，作者报告碰撞率增加 6.2 个百分点并检查物理可行性与下游微调。场景类别中包括闯红灯，但采用模拟器预定义任务，缺少将 WOMD 权威标签映射到请求权限的证据。公开仓库含 CARLA 策略与包装代码，检查到 `scenario_policy` 中的强化学习策略入口。对本研究的直接要求是分别判定事件性、地图规则与物理可行性，静态初值本身无法证明某个规划器失败或场景可解。 [论文 §4](https://arxiv.org/html/2605.21168#S4) · [公开策略目录](https://github.com/QiyuRuan/ScenePilot/tree/main/safebench/scenario/scenario_policy)

### SAFE-SIM · ECCV 2024 主会

- **研究问题与模型**。给定栅格地图、历史状态和规划器，闭环产生有反应的背景交通与可调角色。模型对动力学积分所用控制序列做 diffusion，以 clean trajectory 的目标引导去噪。方法将目标交互 `J_adv` 与正则 `J_reg` 组合，并支持从候选轨迹进行部分扩散以控制交互类型、强度或初值依赖。源码 `RasterizedDiffusionModel` 使用地图、历史编码、Temporal U-Net 与独立引导组件，与论文描述相符。 [ECCV 正文 §4–5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03157.pdf) · [模型实现](https://github.com/jxmmy7777/safe-sim/blob/main/tbsim/models/RasterizedDiffusionModel.py)
- **证据与边界**。表 2 的 nuScenes 与规则规划器中，目标碰撞 43.2%（STRIVE 36.4%），其他车越界 1.8%（2.2%），目标车越界 11.4%（11.4%）。移除正则时碰撞与不自然越界同时增加。论文 §6.8 记录目标车提前碰到本不应受影响的车辆，以及部分碰撞不归责于受测规划器。分角色引导、多样性度量和副作用报告已有先例。对应的静态增量是为编辑结果规定可观测的背景偏差及统一预算。 [ECCV 正文 §6](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03157.pdf#page=10) · [附录失败样例](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03157-supp.pdf)

### AdvScene · arXiv:2609.20103v2，暂按预印本引用

- **研究问题与模型**。这是与 Scenario Dreamer 静态初值任务最接近的先例。由道路拓扑、普通交通、ego 位移条件生成初始状态及目标，刻意把难例成因放在初值。第一阶段用单向注意力设计学习 lane→背景交通→指定车辆的条件分解，第二阶段冻结地图和背景生成模块，只后训练指定车辆 cross-attention。GRPO 在同一地图和交通上下文多次采样作组内比较，使用自适应 KL 约束冻结基础模型、分层闭环奖励评估初值质量。 [v2 正文 §III](https://arxiv.org/html/2609.20103v2#S3)
- **证据、实现与边界**。12 组冻结策略组合汇总，TTC<3 s 为 5.64%（Scenario Dreamer 1.98%，条件 base 3.62%），ego-fault 碰撞 0.97%（条件 base 0.38%）。静态初始重叠 8.69%（AdvScene-Base 8.88%），ego-far 条件伴随速度和起终点距离的 JSD 上升，不能据单项称保持分布。本文查阅版本中未定位公开实现或正式发表记录。背景保持和道路固定的初值控制已经出现。其方法插入特定角色并需要重新训练。当前可比较的问题是已有 checkpoint 和既定车辆数上能否重用同一生成状态、原车身份和地图，评估局部编辑的可达曲线并报告不可达情形。 [v2 正文 §V](https://arxiv.org/html/2609.20103v2#S5)

### Adv-BMT · NeurIPS 2025 主会

- **研究问题与模型**。在现有日志交通中补入多样的冲突互动。以事故终态（时间、位置、速度、航向）为条件，双向运动 Transformer 对离散位移 token 进行两个方向的自回归建模。可将学习目标概括为 `−Σ log p(cᵈ_t|map,sceneᵈ_t,historyᵈ)`，正向和逆向使用独立运动 token。逆向从终态恢复改动车辆的来路，使用规则拒绝采样排除不合理候选。公开 `run_backward` 明确区分全体逆向 rollout 与 `autoregressive_rollout_backward_prediction_with_replay`，后者向模型传入不使用 teacher forcing 的车辆 ID。 [NeurIPS 正式记录](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4faa13a048b13a42ee093c26cf062993-Abstract-Conference.html) · [原文 §3](https://arxiv.org/abs/2506.09485) · [逆向实现](https://github.com/Yuxin45/Adv-BMT/blob/main/bmt/safety_critical_scenario_generation.py#L65-L104)
- **证据与边界**。论文表 2 为匹配对照选最近既有邻车，比较 JSD（速度、加速度、TTC）、位移多样性和非目标碰撞。论文报告与先前增强方法相比，从生成数据训练能相对减少约 20% 的 episode 碰撞。预设终态并拒绝候选适合数据增强，已有车辆局部修改和背景 replay 则是直接机制对照。若目标是估计固定预算下的生成可达率，拒绝样本仍须留在分母。 [论文 §4](https://arxiv.org/html/2506.09485#S4)

### STRIVE · CVPR 2022 主会，交通潜变量优化的直接先例

- **研究问题与模型**。图条件 VAE 从真实道路与多车历史解码未来，联合改变非 ego 潜变量和一个规划器潜变量。学习先验 `p(zᵢ|X,M)` 与 `∥zᵢ−zᵢ,init∥²` 共用逐车系数 `γᵢ`，使接近冲突的角色可承担更大偏移。随后另行优化判定 ego 存在无碰撞解，无法求解的样本被排除出后续使用。论文 §4 比较了单车自行车模型的几何基线与学习交通先验，支持先验对 plausibility 的作用。其筛选与闭环求解范围不同于冻结初始场景 AE 的同源编辑。 [CVPR 正文 §3–4](https://openaccess.thecvf.com/content/CVPR2022/papers/Rempe_Generating_Useful_Accident-Prone_Driving_Scenarios_via_a_Learned_Traffic_Prior_CVPR_2022_paper.pdf) · [作者项目](https://research.nvidia.com/labs/toronto-ai/STRIVE/)

### LOCO Edit 和区域 Jacobian 编辑 · NeurIPS 2024、BMVC 2024、IJCV 2026

- **研究问题与模型**。LOCO Edit 利用去噪后验均值预测器的局部近线性，通过前景和背景掩码分别抽取 Jacobian 的右奇异子空间，将前景方向 `v` 投影为 `(I−V_B V_Bᵀ)v` 以降低背景变化。源码 `modules/edit.py` 确实对 `mask` 与 `~mask` 分别拉回基底。论文的局部性比较使用掩码内外误差、SSIM、LPIPS 等，没有给交通状态或非线性有限步保持的保证。 [论文 §3.3 与 §5](https://arxiv.org/html/2409.02374v2) · [NeurIPS 论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/3018804d037cc101b73624f381bed0cb-Paper-Conference.pdf) · [投影实现](https://github.com/ChicyChen/LOCO-Edit/blob/main/src/modules/edit.py#L883-L910)
- **独立先例和差异**。Plitsis 等按区域 Jacobian 做 joint/individual 分解，分离共享语义和区域专属方向，在人脸和教堂等数据上比较编辑局部性及保真度，IJCV 扩展版进一步从参考图推断方向。直接移植零空间、奇异谱或“可控性/保持性 Pareto”只构成方法基线；若继续主张贡献，应证实一个交通问题，例如地图关系与背景泄漏之间的可迁移规律、有限潜变量预算下的局部不可达判据，或者允许必要交互响应的最小编辑集合。 [BMVC 正式论文](https://bmvc2024.org/proceedings/213/) · [IJCV 扩展版 §4–5](https://link.springer.com/article/10.1007/s11263-025-02694-y)

### Role-Typed Signal Temporal Logic · arXiv:2611.29800，暂按预印本引用

- **研究问题与模型**。Zeng 等将种子交通和自然语言场景要求编译成角色类型化 STL。每条约束具有写入角色、读取角色、时间范围与用途。先固定背景与未反应 ego 编译目标车的干预，再固定该车并释放 ego 的反应；独立监视器负责判断保留片段和最终有效性。约束优化使用鲁棒度边际平方铰链 `max(0,h−ρ̃)²`，角色内更新权重并采用分阶段求解。输入是种子轨迹、角色绑定与规则规范，输出是修改后轨迹与有效性判断。 [论文 §III–IV](https://arxiv.org/html/2611.29800v1#S3)
- **证据、实现与边界**。nuScenes/CommonRoad 400 次配对尝试的总体有效率，对最佳加权目标提高 +0.14，95% 区间 [0.09, 0.18]，在公开数据可表达的 16 类碰撞前情境中覆盖 11 类。道路约束在大量无效样本中仍发生冲突，尤其是跨路口车辆被限定在 ego 走廊的情况。查阅版本未定位可核验的官方实现。逐车权限、时窗和分阶段替代损失加权已经有先例。WOMD 可继续研究的是标签来源可验证的地域许可、缺失标签时的弃权与静态到动态的可识别边界。 [论文 §V 和表 IV、VII](https://arxiv.org/html/2611.29800v1#S5)

## 规则控制、约束采样与潜变量分布

### CTG 与 CTG++，ICRA 2023 与 CoRL 2023

**CTG。** 输入地图、近邻历史、初始状态与用户给定规则。条件去噪模型预测动作序列，显式车辆动力学将动作序列映射为状态，信号时序逻辑（STL）将停牌、离路、车速和多车避碰写为可微鲁棒性。去噪转移使用 `N(μ + Σ∇J, Σ)`，内层带裁剪的 Adam 在每步平衡引导强度和保真度，采样后还按规则得分选优。nuScenes 100 场景的 20 s 闭环中，表 III 的停牌+不离路误差为 0.528/0.338，BITS+opt 为 1.299/0.471。统计基于论文定义的惩罚，不能直接换算成违法百分率。使用指定规则、时窗及参与车辆已有直接先例。 [IEEE 正式记录](https://ieeexplore.ieee.org/document/10161463/) · [正文 §III–IV](https://arxiv.org/html/2210.17366)

**CTG++。** 模型从独立车辆级扩散改为场景级联合扩散。地图和历史条件决定多车动作序列，GPT-4 可将文本转换为作用于轨迹的可微函数 `J(τ)`，随后在反向采样时进行梯度引导。§3 已演示点名两车的相互作用请求。表 1 报告，相对当时对照，在八种任务中的七种取得最低失败率及场景级真实性偏差。官方 CTG/CTG++ 共用实现的 `GuidanceConfig(name, weight, params, agents, func)` 已能指定 scene-local agent IDs，并包含场景级损失选样。对本项目而言，`(agent, region, time)` 权限索引与目标车辆选择都只能作为工程接口。仍可检验加入局部规则例外后，能否定量控制解码外溢并降低非目标违规，前提是具备可验证标签。 [CoRL 正式记录](https://proceedings.mlr.press/v229/zhong23a.html) · [正文 §3 与表 1](https://proceedings.mlr.press/v229/zhong23a/zhong23a.pdf) · [实际引导代码](https://github.com/NVlabs/CTG/blob/main/tbsim/utils/guidance_loss.py#L93)

### Any2Critical，AAAI 2026

输入照片或视频帧，VLM 提议道路语义，Grounding DINO 与 SAM 提供车辆及路面几何，LLM 对齐为 MetaDrive 配置。事故叙述提取为 `(lane structure, collision type, maximum speed, relative position, behavior)`。检索按道路、速度、方位的归一相似度加权求和，再依据模式频率及匹配分数选候选。验证器以 `v_w(G)=Σ_r α_r·1[r(G)]` 触发进一步修订，并用仿真反馈更新场景。§4 表 2 的三套驾驶算法碰撞率为 1.00、0.77、0.92，摘要给出整体约 89.69%。该结果来自迭代压力测试，不能与自然生成基线碰撞率直接比较。原理与实现均涉及规则和上下文条件，代码中的 `scenario_generation.py` 从场景几何、位置文件和 CSV 数据库读入并走提示生成链路。它提供上下文和规则合理性先例。本文要区别的是冻结生成器上原始与编辑场景的可配对变化，以及按车辆、时段测量背景规则影响。 [AAAI 正文](https://ojs.aaai.org/index.php/AAAI/article/download/40861/44822#page=1) · [实际场景生成代码](https://github.com/Steven-iai/Any2Critical/blob/main/scenario_generation.py)

### PDM，NeurIPS 2024，及 PCD，ICLR 2026

**Projected Diffusion Models (PDM)。** 在扩散逆过程每一步，将 Langevin 更新 `x + γsθ(x,t) + √(2γ)ε` 投影到约束集 `C`，其中 `P_C(x)=argmin_{y∈C} ||y−x||²`。模型输入是预训练得分网络及目标约束，输出为约束可行样本。论文 §6.1 的孔隙率实验中取得精确约束满足，生成质量近于条件模型。末端修正对照损害 FID。凸集合上的理论与非凸实例的经验结果应分开，交通解码器叠加碰撞与车道分配会引入非凸和离散切换。重复投影、可行性和保真度权衡已有先例。 [NeurIPS 正式记录](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a28af221f2f70be183afc16797a56b91-Abstract-Conference.html) · [正文 §4–6](https://arxiv.org/html/2402.03559)

**Projected Coupled Diffusion (PCD)。** 用多个预训练边缘得分网络和显式互作用代价 `c(x,y)` 联合采样。对每组变量的 Langevin 更新加 `−λ∇c`，再分别向硬约束 `K_X,K_Y` 投影。4 机器人 Highway 任务中，PCD-SHD 成功率 100%、速度约束满足率 100%、无碰撞比例 0.996，去掉投影的 CD-SHD 三项分别为 100%、34.6% 和 1.00；样本数与“至少一条可行”成功指标的口径见表 1。路线变量联合约束本身已有这一先例。本文可区分的研究单元是预训练交通场景解码器的局部可达性及背景漂移，测试固定单个生成源的配对编辑。 [ICLR 正式记录](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d3831fa12e608fc9f7690e05b599e69e-Abstract-Conference.html) · [正文 §4–5 与附录 B](https://arxiv.org/html/2508.10531) · [官方代码](https://github.com/EdmundLuan/pcd)

### FDDA、SAD 与 DPA，2026 年预印本

- **Efficient Fréchet Distributional Decoder Alignment（FDDA）。** 缓存原生成器完全生成的潜变量并冻结生成器，解码批次后对多图像特征空间的均值/协方差施加 Fréchet 目标。附录 A.2 说明了训练特征提取、真实参考统计和生成潜变量池。表 1 的 LlamaGen-B gFID 由 5.17 降至 2.74，11 个模型的综合 gFDr 指标都下降。方法只对总体目标施加约束，未测同一输入编辑前后的受保护实体变化。冻结生成器、存原生成潜变量并重新对齐解码器已有先例。 [正文及附录](https://arxiv.org/html/2610.17466) · [官方代码](https://github.com/sunset-clouds/Frechet-Distributional-Decoder-Alignment)
- **Sample-Aligned Decoders（SAD）。** 用冻结生成器的生成潜变量进行无配对对齐，同时用编码器潜变量上的原解码器输出作为保留重建能力的锚点，目标由分布对齐及重建锚点两项组成。REPA-E 的 FID-50K 由 1.15 降至 0.98，论文报告保持原潜变量重建性能。旧横偏回归头的 teacher 锚定及分布适配与其有原则重叠。SAD 的图像结果没有提供单场景选择性控制证据。 [正文 §3–5](https://arxiv.org/html/2611.22458)
- **Anchoring VAE Fine-Tuning to Its Latent Diffusion Prior（DPA）。** 用冻结 DiT 的分数蒸馏梯度和混合加噪日程训练 VAE，将 `L_VAE + βL_anchor` 作为适配目标。表 1 中纯微调和 DPA 的平均跨域表面法线误差分别为 15.61° 与 14.98°，重建误差分别为 1.54° 与 2.89°。这是先验约束与下游质量的实际权衡，也说明只验证训练重建性能容易误判。小幅潜变量扰动单凭范数无法证明分布保持，研究应使用真实参考分布和配对外溢量。 [正文 §3–4](https://arxiv.org/html/2611.31651)

### LowRankGAN，NeurIPS 2021

区域局部可控性的直接数学先例。给定预训练 GAN、潜代码和感兴趣区域，在受保护像素上构造 Jacobian 及其低秩子空间。设受保护输出的敏感正交基为 `B_1`，目标方向为 `v`，编辑方向为 `(I−B_1B_1ᵀ)v`。§3.3 进一步加入小非零奇异值方向，检验硬保护时因耦合而无法编辑、放宽保护后恢复可达性的情形。表 1(b) 中 FID 7.30，SeFa 为 7.57，另有受保护区域 MSE 和图像随机抽样评估。可复用的是对照结构。当前交通问题须独立验证拓扑选支、目标达成和连续非目标漂移，雅可比零空间或谱松弛本身已有先例。 [NeurIPS 正式记录](https://proceedings.neurips.cc/paper_files/paper/2021/hash/8b4066554730ddfaa0266346bdc1b202-Abstract.html) · [正文 §3.3、表 1、附录](https://arxiv.org/html/2106.04488) · [官方代码](https://github.com/zhujiapeng/LowRankGAN)

### CCFM，ECCV 2026

以道路拓扑可达性、几何和路线通行条件筛选交互，给定历史和当前状态，使用动作空间 flow matching 生成闭环模拟轨迹，并在采样过程中用 Gauss–Newton 投影处理结构化事件约束。表 1 的 80 帧设置下，nuScenes 目标模式匹配率 84.3%，背景反应车辆离路率 5.4%，SAFE-SIM 的对应离路率为 5.0%。nuPlan 的类型匹配率 85.6% 且反应车辆离路率 1.7%，SAFE-SIM 为 3.6%。两个数据源的合理性表现各异。CCFM 已把道路拓扑可达性、目标交互及硬约束联合用于交通，因此本项目须把研究问题缩窄到静态完整解码的局部响应及近邻支持预测，并直接测量副作用。 [ECCV 正式记录](https://eccv.ecva.net/virtual/2026/poster/5969) · [Springer 论文集](https://link.springer.com/book/10.1007/978-3-032-37490-5?page=1) · [正文 §3–5](https://arxiv.org/html/2607.04451) · [官方实现](https://github.com/KELISBU/CCFM)

### Role-Typed STL，2026 年预印本

Zeng 等把道路/运动目标表示为 `Φ={(φ_k, own_k, reads_k, kind_k)}`，一条规则只可改其 owner，可读取其他列出的角色。条款包括待优化约束与只检查项，反应阶段以前缀和反应延迟为界。给定文本、初始场景和扩散轨迹，类型检查后按角色优先级进行最小改变优化，用同一规范验收，再用独立检查器评估。表 4 的 nuScenes/CommonRoad 合并有效率 0.71，手写加权目标 0.57，差 +0.14 [0.09, 0.18]，去掉 ownership 时有效率 0.01；LLM 草拟规范相比直接生成损失代码的预注册汇总差 +0.04 [−0.08, 0.14]。这已覆盖按角色分开介入、有限时间权限和规范驱动的最小改动，故 E5 作为单独原创方向应停止。当前论文是 OJ-ITS 审稿中的预印本，搜索未找到作者发布的完整实现。 [预印本状态](https://arxiv.org/abs/2611.29800) · [正文 §III–V、表 4 和 7](https://arxiv.org/html/2611.29800)

### 数据可行性与实验边界

- 原始 WOMD 定义 `LaneCenter.left_boundaries/right_boundaries`、线型和边界 ID、邻接区间、限速及进入/退出车道。分别有 `RoadLine` 和区分道路外缘与中央分隔的 `RoadEdge`。停牌含点位和控制车道。信号灯按时刻保存车道 ID、灯态和停止点。地图协议未提供独立的完整停止线折线字段。停止点衍生的横截面应标记为构造几何。 [原始地图协议](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/map.proto) · [原始场景协议](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/scenario.proto)
- 本仓库早期原始地图读取可获得 `road_edges` 和 `stop_signs` 几何，但 AE 运行链只保存中心线和六类连接（none/pred/succ/left/right/self）。实际读取一个已有训练 pickle，`road_points` 为 `(22,20,2)`，`agent_states` 为 `(17,7)`，`road_connection_types` 为 `(484,6)`，字段中无边界、停牌或信号时序。Waymo 生成导出的 `road_edge` 来自路线两侧固定 4.83 m 合成走廊。 [原始转译代码](../../data_processing/waymo/generate_waymo_dataset.py#L162) · [AE 缓存代码](../../datasets/waymo/dataset_autoencoder_waymo.py#L834) · [生成缓存代码](../../utils/data_helpers.py#L569) · [合成走廊代码](../../data_processing/waymo/convert_pickles_to_jsons.py#L20)
- E5 和需要真实规则标签的完整 E6 为 HOLD。后续须在原始场景 ID 下连结真实地图、时间戳、轨迹与相同坐标系的区域几何。保留 `unknown` 标签和可判定样本分母。同一对象进入时窗或区域的资格须对各干预臂一致。现有静态数据可报告中心线距离与拓扑关系代理，动态合规及真正越界率为 N/A。

可对照本项目已有实现、四个候选和去留依据。 [创新矩阵](NOVELTY_ANALYSIS_zh.md) · [历史证据](PRIOR_EVIDENCE_zh.md)
