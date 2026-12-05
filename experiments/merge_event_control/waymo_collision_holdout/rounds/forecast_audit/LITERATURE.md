# 汇入研究的近邻工作与证据缺口

按三个主题查阅论文和官方数据说明。检索分别覆盖道路几何运动预测、反应式闭环仿真、实测轨迹与地图基准。下表记录直接改变实验设计的原始来源。

| 工作 | 与本研究直接相关的结果或方法 | 对实验的影响 |
|---|---|---|
| Waymo Open Motion Dataset，Ettinger 等 | 用平面匀速建立预测基线，研究道路图和车辆交互对预测的作用 | 保留平面匀速作为最低成本基线。使用同一车对的相对位置误差，避免把两车分别算出的单车误差误当成交互误差。[ICCV 论文](https://openaccess.thecvf.com/content/ICCV2021/papers/Ettinger_Large_Scale_Interactive_Motion_Forecasting_for_Autonomous_Driving_The_Waymo_ICCV_2021_paper.pdf) |
| Stay on Track，Hallgarten 等 | 用车道中心线定义 Frenet 坐标以减少模型预测离开道路 | 道路坐标和偏移保留作为已知方法的轻量对照。贡献需由汇入几何条件、真实轨迹和闭环行为的证据建立。[论文](https://arxiv.org/abs/2306.00605) |
| 轨迹预测鲁棒性基准 | 比较平面匀速、LSTM 和地图预测器在地图缺失、迟到和噪声下的表现 | 后续可在同一预测预算下登记纯运动历史基线，测量地图适用范围及对误匹配的敏感性。[论文](https://arxiv.org/abs/2304.01895) |
| Scenario Dreamer 与 CtRL-Sim，Rowe 等 | 用向量地图与闭环车辆模型构造仿真，CtRL-Sim 已提供可控行为和交通模型 | 固定交通模型，复用原始回放，单独核验道路几何和自车策略的作用。[Scenario Dreamer](https://arxiv.org/abs/2503.22496) · [CtRL-Sim](https://arxiv.org/abs/2403.19918) |
| When Planners Meet Reality | 在 nuPlan 量化背景交通反应策略变化对规划器比较的影响 | 汇入结论须检验策略敏感性。当前设计固定背景而替换自车策略，用于估计这一轴上的结果变化。[论文](https://arxiv.org/abs/2510.14677) |
| The Waymo Open Sim Agents Challenge，Montali 等 | 用真实数据分布分别评测运动、交互和道路特征 | 原始 Waymo 回放生成的内部指标只支持仿真诊断。真实 AV2 配对用于检验预测误差，后续同来源闭环现实性仍需配对真实未来。[论文](https://arxiv.org/abs/2305.12032) |
| Argoverse 2，Wilson 等 | 六座城市的 10 Hz 车辆轨迹与局部向量地图 | 提供可审计的外部预测验证。保留全部扫描分母、各城市样本和早停原因。[论文](https://arxiv.org/abs/2301.00493) |
| Ego2Flow | 用 Argoverse 2 道路构建 CARLA 地图，并比较真实与模拟观测 | 已有研究使用配对道路来源减少域差。当前 AV2 和 Waymo 比较的地图及车对来自不同日志，跨域效应差值仍会受到场景构成影响。[论文](https://arxiv.org/abs/2611.17720) |

现阶段的可检验问题是，仿真中观察到的道路几何收益能否在实测汇入轨迹复现，哪些当前可观察的条件能预测这一收益。更强的投稿主张还需要同一验证分布上的历史运动强基线、明确的地理外推边界、观测不足的覆盖代价，以及精度变化对闭环安全指标的独立验证。

Waymo 官方 Motion 数据下载链接进入 Google 登录，2026-12-02 对官方 v1.2.0 和 v1.3.1 对象目录的匿名查询均返回 HTTP 401。当前外部检验使用无需账户的 Argoverse 2 公共数据。Waymo 同源真实未来用于配对闭环真实性时，需要已有许可的验证文件或数据入口。[Waymo 下载说明](https://waymo.com/intl/en-ca/open/download/) · [Argoverse 下载说明](https://argoverse.github.io/user-guide/getting_started.html)
