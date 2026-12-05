# Task 3 · 车道交叉表示的文献对照与新颖性评估

**结论。** 给车道图增加交叉边，有 Lanelet2 与道路知识图谱等先例。值得验证的研究贡献是让 **矢量初态生成模型在自编码瓶颈中保留可定位的车道交叉**，并用严格对照检验它是否改善生成道路的交互结构，以及能否用于保持真实性的闭环压力测试。以下以附件指向的四份论文为主。第四份文件的真实标题是 Any2Critical，另将 AdvScene 单独补入对照。[Scenario Dreamer](https://arxiv.org/abs/2503.22496) · [Lanelet2 路由文档](https://fzi-forschungszentrum-informatik.github.io/Lanelet2/lanelet2_routing/)

## 1. RKGRScen

### 场景表示

OpenDRIVE 转成带车道、路口和连接语义的道路知识图谱。图按道路社区组织，语义检索使用 384 维 MiniLM 摘要向量。拓扑关系本身由图中的边和属性保留，向量维数指的是社区检索层。[论文 §3](https://www.mdpi.com/2624-8921/8/10/228)

### 冲突建模

论文把汇入拓扑与路口冲突区分开，使用汇入位置或路口冲突区中心作为空间参考。规则记录交通语义和时序，场景实例包含冲突参考位置，回放另有规则检测。相关定义与本项目的二维中心线内部横穿有一定重合，冲突区、拓扑汇入和中心线交点仍应分别计量。[论文 §3–4](https://www.mdpi.com/2624-8921/8/10/228)

### 生成方法

推理阶段先检索相关道路社区，再做局部图查询与约束求解，输入包括道路结构和规则语义。道路边未经过生成式 AE 的压缩再由神经解码器恢复。[论文 §3](https://www.mdpi.com/2624-8921/8/10/228)

### 与 Scenario Dreamer 比较

它解决在指定路网上查找并实例化合法图结构的问题。Scenario Dreamer 生成路网和初态车辆，本项目关心几何关系在重建和潜扩散采样后是否还成立。知识图谱的规则可解释，生成模型的潜在收益需要靠重建与采样指标给出。[RKGRScen](https://www.mdpi.com/2624-8921/8/10/228) · [Scenario Dreamer](https://arxiv.org/abs/2503.22496)

### 可参考技术

分开评估道路拓扑、冲突参考点定位和回放事件，避免用单一覆盖率混合三种正确性。[论文 §3–4](https://www.mdpi.com/2624-8921/8/10/228)

## 2. GraphSCENE

### 场景表示

将真实道路视频转成时序异质场景图，节点包括自车、动态交通参与者、静态结构及危险等级。边带空间、邻近、拓扑等语义和时间标签，交通本体约束可成立的节点–关系–节点组合。文中 GAT 的 64 等维度是网络层宽；本体表定义的是关系词表。[原文 §III–IV](https://arxiv.org/abs/2410.13514) · [作者项目页](https://efimiap.github.io/graphscene/)

### 冲突建模

危险等级取时序图中最严重的邻近关系，按 Near Collision、Near、Visible 等离散类别分级；自车转向等动作另有标签。该等级衡量邻近程度，论文用于训练的关系表未列两条中心线交点或碰撞归因字段。[原文 §III、Table I](https://arxiv.org/abs/2410.13514)

### 生成方法

训练阶段从真实图移除待预测关系形成种子图，学习时序链接预测。推理接受自车动作、场景危险等级及实体条件，经本体限制筛选有效边，再在 CARLA 中实例化。[原文 §III–IV](https://arxiv.org/abs/2410.13514)

### 与 Scenario Dreamer 比较

GraphSCENE 的主要输出是随时间变化且符合本体的实体链接。当前方案的监督对象是静态车道对，可以检验同一个场景中哪些联系由固定路网决定。两者都显式建模关系，但关系节点、时间含义和输出任务各异。[GraphSCENE](https://arxiv.org/abs/2410.13514) · [Scenario Dreamer](https://arxiv.org/abs/2503.22496)

### 可参考技术

对每类边单独报告精确率和召回率，用独立的几何有效性规则检查预测链接。[原文 §IV](https://arxiv.org/abs/2410.13514)

## 3. CCDiff

### 场景表示

决策因果图每一时刻用约定方向的 `N×N` 图表示参与者决策之间的依赖。模型同时考虑时间和空间交互，图节点是车辆等交通参与者，地图是行为生成的环境上下文。[CVPR 原文 §3](https://openaccess.thecvf.com/content/CVPR2025/papers/Lin_Causal_Composition_Diffusion_Model_for_Closed-loop_Traffic_Generation_CVPR_2025_paper.pdf)

### 冲突建模

因果结构对应决策依赖。场景级碰撞率统计仿真中至少发生一次参与者碰撞的场景占比，另有出界、轨迹终点误差和舒适性指标。主方法未把左转、追尾、汇入编码为固定的车道交点类别。[CVPR 原文 §3–4](https://openaccess.thecvf.com/content/CVPR2025/papers/Lin_Causal_Composition_Diffusion_Model_for_Closed-loop_Traffic_Generation_CVPR_2025_paper.pdf)

### 生成方法

训练学习图条件行为扩散，推理继续利用交互结构和目标引导；模型在闭环中反复生成交通参与者行为。其主要设计是结构化行为扩散及因果组合，超过仅对同一生成器做结果筛选的范围。[CVPR 原文 §3](https://openaccess.thecvf.com/content/CVPR2025/papers/Lin_Causal_Composition_Diffusion_Model_for_Closed-loop_Traffic_Generation_CVPR_2025_paper.pdf)

### 与 Scenario Dreamer 比较

CCDiff 改变动态行为生成时的依赖结构。本项目改变固定地图关系的初态表示。交叉几何可描述可能的互动位置。可把 CCDiff 作为行为层方法参照，比较效果时需要统一初态、策略与事件定义。[CCDiff](https://arxiv.org/abs/2412.17920) · [Scenario Dreamer](https://arxiv.org/abs/2503.22496)

### 可参考技术

同时记录事件与真实性，对配对样本报告场景级碰撞率、出界率和行为分布差异。[CVPR 原文 §4](https://openaccess.thecvf.com/content/CVPR2025/papers/Lin_Causal_Composition_Diffusion_Model_for_Closed-loop_Traffic_Generation_CVPR_2025_paper.pdf)

## 4. Any2Critical

### 场景表示

一侧是来自真实驾驶上下文的 MetaDrive 道路和车辆配置，另一侧是 NHTSA-5K 事故条目。条目包含道路结构、碰撞类型、速度、相对位置和行为描述。离散类别与连续量并用，编码单位为场景和事故实例。[AAAI 原文](https://doi.org/10.1609/aaai.v40i42.40861) · [作者仓库](https://github.com/Steven-iai/Any2Critical)

### 冲突建模

类型表有追尾、转向、横穿协商等；条目记录事故相对位置和行为原因，仿真回放检验是否发生碰撞。沿真实上下文匹配道路几何，论文给出的事故模式字段未显示本项目的有向车道边弧长对。[AAAI 原文](https://doi.org/10.1609/aaai.v40i42.40861)

### 生成方法

真实场景映射至 MetaDrive，再检索与道路和语义匹配的事故模式，语言模型组合场景信息，规则检查物理和交通可行性。控制主要发生在检索和生成管线。[AAAI 原文](https://doi.org/10.1609/aaai.v40i42.40861)

### 与 Scenario Dreamer 比较

Any2Critical 的贡献是已有真实场景与事故知识融合，保留现实上下文。Scenario Dreamer 的问题是采样生成地图与初态车辆时，交叉关系能否经过潜变量并在几何上重现。[Any2Critical](https://doi.org/10.1609/aaai.v40i42.40861) · [Scenario Dreamer](https://arxiv.org/abs/2503.22496)

### 可参考技术

按道路形态和事件类型分层汇报实验，避免总体均值把某类场景的真实性退化掩盖掉。[AAAI 原文](https://doi.org/10.1609/aaai.v40i42.40861)

## 补充 · AdvScene

AdvScene 把关键交互测试定位为**初态分布学习**。以自然驾驶数据预训练条件潜扩散，再用闭环回放反馈对初态车辆生成支路后训练。论文记录自车责任碰撞及低 TTC 事件，并跨多组驾驶策略评估。它是最接近的任务层参照。本项目的干预点在初态道路图关系，AdvScene 的干预点在给定道路条件下的初态车辆分布。两者的性能相对关系需通过统一地图、参与者与评测协议验证。[AdvScene 原文](https://arxiv.org/abs/2609.20103)

## 新颖性、有效性与论文证据

- **新颖性。** Lanelet2 已显式提供 `conflicting` 关系；RKGRScen 使用空间冲突参考点；LaneGCN 已把向量车道几何与离散拓扑一起输入网络。当前调研支持把贡献聚焦在 **沿两条有向车道的归一化弧长对 (t1, t2)，以及这一关系经过 AE 与扩散采样后的几何一致性**。弧长对可重定位同一交点，也便于反向边的一致性检查。本文献范围未建立该参数化的首创性。[Lanelet2](https://fzi-forschungszentrum-informatik.github.io/Lanelet2/lanelet2_routing/) · [RKGRScen](https://www.mdpi.com/2624-8921/8/10/228) · [LaneGCN](https://arxiv.org/abs/2007.13732)
- **有效性与技术深度。** 显式标签可能提高少见交叉关系的恢复率，重建折线后重算已能提供很强的几何对照。如果同容量模型的重算基线持平，可支持的结论会限于显式表示或查询能力。闭环事件还受策略和场景条件影响，是否优于行为层方法需要独立验证。真实地图上的规则查询具有直接可检查的几何保证；生成模型需证明潜变量保留信息、采样结构保持一致及原有路网质量稳定。[架构与消融建议](ARCHITECTURE.md) · [CCDiff](https://arxiv.org/abs/2412.17920) · [AdvScene](https://arxiv.org/abs/2609.20103)
- **论文故事与基线。** 主问题是矢量生成时能否保住可定位的道路交互几何。优先比较原六类 Scenario Dreamer、原模型重建折线后重算、冻结潜变量探针、七分类 A、二元独立头 B 和带弧长监督 B。按场景报告配对置信区间，几何主指标用交叉边 PR-AUC、F1、交点误差与原有拓扑质量。闭环用同一评测场景、策略、时长和事件口径，分别报告场景级碰撞、出界及原有 JSD 指标，并预先设定真实性指标可接受的退化幅度。[架构评估](ARCHITECTURE.md) · [Scenario Dreamer](https://arxiv.org/abs/2503.22496)
- **当前证据与对照。** 同分片的几何覆盖率为 44/50（88%），跨分片为 37/50（74%），跨分片新增边为 999/13,811（7.23%）。仓库的六类基线已有 50,000 个缓存生成场景的初始车辆重叠率 4.0473%（分母为车辆，使用圆近似检测），README 对应值为 4.01%。75 个官方预生成 200 米场景的 IDM 闭环碰撞为 26/75（34.67%），偏离路线为 0/75。Phase 1 当前无改造模型的同口径数值，证据足以支持做表示消融，尚不足以支撑碰撞率或真实性的论文主结论。[几何覆盖](COVERAGE.md) · [初态基线](../../runs/baseline_20261201/scene_metrics.json) · [初态指标定义](../../utils/metrics_helpers.py#L74) · [闭环基线](../../runs/baseline_20261201/idm_seed0_metrics.json)
