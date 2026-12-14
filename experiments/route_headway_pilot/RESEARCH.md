# 文献核对与方法取舍

研究问题是给定道路和交通初态，生成可复现、可解释的车辆交互，用于闭环仿真测试。该研究可在已经复现的 Scenario Dreamer 和 CtRL-Sim 上展开。原先改 L2O 的实验保留为初始场景生成的探索性结果。

| 文献线索 | 已有工作 | 对本项目的影响 |
|---|---|---|
| [CtRL-Sim](https://arxiv.org/abs/2403.19918) | 条件化回报用于控制反应式交通参与者 | 复用行为模型的输出概率和运动词表，原采样构成基线 |
| [SaFeR](https://arxiv.org/abs/2603.04071) | 在高概率 token 的可信域内重采样，并加入可行性约束 | 高概率候选筛选和闭环重排已有直接先例 |
| [Proposal-Conditioned Latent Diffusion](https://arxiv.org/abs/2606.27123) | 用多模态 proposal 和动作潜空间支持快速闭环引导，设置碰撞感知选择对照 | 通用候选引导和加速也有相邻工作，比较时应固定候选预算 |
| [CCDiff](https://arxiv.org/abs/2412.17920) | 用决策因果图排序交互车辆，并选择部分车辆施加引导 | 仅筛选关键车辆不足以作为贡献. 按具体共同汇入节点检查谁能形成目标交互，是可做消融的机制 |
| [SAFE-SIM](https://safe-sim.github.io/)、[CTG](https://arxiv.org/abs/2210.17366)、[STRELGen](https://arxiv.org/abs/2605.19038) | 使用推理引导控制目标行为或逻辑事件，STRELGen 含快车接近慢车的示例 | 首轮跟车事件只用于验证动作层可控性，持续事件评分需要独立对照 |
| [RKGRScen](https://www.mdpi.com/2624-8921/8/10/228) | 检索满足道路条件的场景地点，基于冲突点和时窗求解初态参数 | 冲突区、道路匹配和到达时间差均有先例. 可比较的差别是看到实际车辆响应后重新估计目标交互可达性 |
| [AdvScene](https://arxiv.org/abs/2609.20103)、[Adv-BMT](https://chatgpt.com/library?file_id=libfile_f8cb8ac413f081919d8da7e0b6e27e57&account_id=personal) | 前者把闭环反馈用于训练初始场景生成器，后者从设定的关键终态反向生成运动 | 分开控制初态和运行中的行为，固定初态能单独测行为引导的效果 |
| [SAGE](https://chatgpt.com/library?file_id=libfile_aa542fb6cb7c819185ea90b335f55f14&account_id=personal)、[Style2Risk](https://www.mdpi.com/2079-8954/14/9/1144) | 前者研究偏好对齐与可行性，后者区分闭环原始触发与通过协议的有效事件 | 同一初态生成多个偏好版本及有效性过滤都应承认为已有思路，应进一步检验规则的作用域 |
| [ROMAN](https://arxiv.org/abs/2602.05629)、[SLaFE](https://arxiv.org/abs/2610.02222) | 分别用法规风险权重引导场景和从法规构建测试约束 | “把法规加进来”本身缺乏区分度. 可考虑配对切换同一车辆、路段和时间窗内的单条规则，并分别统计目标与非目标违规 |
| [MapDiffuser](https://chatgpt.com/library?file_id=libfile_341f4e6abd98819192e6046969ab00f4&account_id=personal)、[ScenarioControl](https://chatgpt.com/library?file_id=libfile_1dedf420c8a0819183712f480865f341&account_id=personal) | 分别使用道路特征辅助感知处理、使用视觉语言条件控制场景 | 上一轮门控试验揭示的是这种特定迁移没有提高生成表现. 本轮改变干预环节并复用已有生成和行为权重 |

## 当前验证

道路近距组与平面距离近距组采用同一候选预算、相同可行性检查和共用的目标动作随机数。第一处差别是给候选计分时，使用车沿路线的前后净间距，或使用两车平面距离近似。第二处比较固定路线评分，将目标时距从近距调整为宽裕。有效事件需要同一前车持续位于目标区间，并通过该原型的仿真质量检查。结果见 RESULTS.md。

## 值得继续验证的假设

对同路跟车，沿路距离和平面距离通常很接近。拓扑贡献更可能出现在汇入、分流、交叉等多路情形。现有地图扫描能确认车道图与自车路线。把平面上最近的车与沿另一支路可到达同一汇入区的车做对照。先匹配目标车对和路网节点，再在该节点的上下游评价事件顺序和持续性。比较单步外推与有限步预测时，保持候选来源和预算一致，额外记录预计可达与实际完成的差异。

本地 200 米环境提供车道中心线、连接图和预定自车路线。实虚线或让行权限需要另外映射到可核验的道路属性。可以从 [Waymo 原始地图的车道邻接及边界字段](https://github.com/waymo-research/waymo-open-dataset/blob/master/docs/lane_neighbors_and_boundaries.md) 扩展到实线区段，先保持技术试验与法规判断的口径一致。
