# 创新边界矩阵

| 对照 | 已完成的方法 | 本轮可检验的差异 | 创新判断 |
|---|---|---|---|
| PriorAug | 全局双标量采样控制逐边结构可用性和交互增量。 | 用道路和车辆局部观测残差预测位置相关的错误概率。 | B3 是信息量上的强对照。两分支和合成增强本身重叠。 [§3.2–3.5](https://www.mdpi.com/1424-8220/26/15/4869) |
| InterInit | 通过严格通道遮蔽、速度诊断及 SpeedFix 识别属性交互。 | 同通道内不同单元能否估计可信度，且按属性分别保护合法异常。 | “地图、交互作用不同”已有实证。 [表 1、§5](https://www.mdpi.com/2076-3417/16/15/7622) |
| ECoSim | Context Match + BehaviorVAE 在兼容场景迁移并调制每车行为。 | 查明几何边或车辆状态是否受扰动，比较定位校准和实际修复。 | 局部上下文适配及冻结 FiLM 调制重叠。 [§3.2–3.5、表 4](https://arxiv.org/html/2607.00545) |
| AdvScene | 初态条件生成、冻结部分分支和闭环奖励调节。 | 静态输入的局部误差证据与稳健性。 | 条件生成、选择性分支和风险引导重叠。 [§III–V](https://arxiv.org/html/2609.20103) |
| Scenario Dreamer / ScenarioControl | 异构图注意力与矢量潜变量条件融合，后者有 Cross-Global 条件。 | 把实测误差概率作为条件支持诊断，先离线判断校准和代价。 | 直接增加注意力门控不足以主张创新。 [Dreamer §3.2](https://arxiv.org/html/2503.22496) · [Control §3.2](https://arxiv.org/html/2604.17147) |
| SceneControl / SAFE-SIM | 可微几何引导、间距、路线、部分去噪。 | 测量误差概率需和驾驶罕见程度、约束违背区分。 | 把几何残差当引导分数高度重叠。 [SceneControl §III](https://research-assets.waabi.ai/SceneControl/paper.pdf) · [SAFE-SIM §5](https://arxiv.org/html/2401.00391) |
| CCDiff / CtRL-Sim | 对关键车排序，或按长期回报导引反应式行为。 | 比较误差定位、效用排序与不确定性三种目标。 | 排序与行为选择本身重叠。 [CCDiff §4](https://arxiv.org/html/2412.17920) · [CtRL-Sim §3](https://proceedings.mlr.press/v270/rowe25a.html) |

可保留的正向观察局限于合成拓扑缺边的候选排序。现有结果不支持把静态地图—车辆两分支融合做成 ICCV 主方法。真正的局部证据研究需要与合法稀有轨迹分开标注的误差、真实时序、跨日志分组和位置相同的扰动对照。
