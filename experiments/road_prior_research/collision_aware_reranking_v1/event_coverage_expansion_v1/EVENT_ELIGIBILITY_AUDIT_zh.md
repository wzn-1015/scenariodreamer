# 多事件覆盖审计

逐池核对 768 个旧候选的源文件哈希及 M0–M5 的选样。E1 对全部旧数据逐候选复现旧目标身份与资格。E2、E3 采用带类型和明确拓扑见证的保守口径，缺见证或阈值失败按候选分别留档。 [旧 768 份审计](event_eligibility.json) · [K=16 逐池资料](logs/k16_eligibility.json)

| 范围 | 事件 | 候选 | 池 | WOMD 窗口 | M2/M5 同角色异选池 |
|---|---|---:|---:|---:|---:|
| historical_all | E1 | 71 | 49 | 27 | 6 |
| historical_all | E2 | 0 | 0 | 0 | 0 |
| historical_all | E3 | 0 | 0 | 0 | 0 |
| historical_development | E1 | 49 | 33 | 18 | 5 |
| historical_development | E2 | 0 | 0 | 0 | 0 |
| historical_development | E3 | 0 | 0 | 0 | 0 |
| historical_tuning | E1 | 22 | 16 | 9 | 1 |
| historical_tuning | E2 | 0 | 0 | 0 | 0 |
| historical_tuning | E3 | 0 | 0 | 0 | 0 |
| pilot_K4 | E1 | 12 | 9 | 5 | 0 |
| pilot_K4 | E2 | 0 | 0 | 0 | 0 |
| pilot_K4 | E3 | 0 | 0 | 0 | 0 |
| pilot_K16 | E1 | 45 | 14 | 5 | 1 |
| pilot_K16 | E2 | 0 | 0 | 0 | 0 |
| pilot_K16 | E3 | 1 | 1 | 1 | 0 |

同窗口的三个种子共享地图和来源。表中窗口数是 Scenario 窗口，父日志关系仍未核实。目标的角色资格、可观察性和真实达到事件分别存档。E2 的 0 候选表示当前批次没有同时满足明确邻接跨度和唯一汇入出口证据的合格对象，覆盖结论限于本轮的汇入式定义。

唯一新增 E3 资格来自记录 37、种子 261213、候选 7。原始中心线在内部相交，切向角差 145.24°，交点两车道插值高差 0.041 m。该候选未被六种策略选中，故没有其 PET 观测。 [E3 几何复核](logs/e3_geometry_diagnostic.json)
