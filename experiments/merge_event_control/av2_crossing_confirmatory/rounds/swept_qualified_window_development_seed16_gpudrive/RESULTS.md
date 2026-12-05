# 交点窗口对齐的 GPUDrive 闭环消融

65 条历史开发录像，种子 16，GPUDrive 自车。保留 1.6 秒预测和 32 个候选，将预测接触采用的两车进路范围从实际交点前 10 米至后 15 米改为前后各 8 米。保持接触资格、平面排序和第三方筛选。[冻结计划](plan.json)

| 方法 | 合格碰撞 | 指定车对原帧接触 | 第三方碰撞 | 目标车全程进路偏离 |
|---|---:|---:|---:|---:|
| 原版 CtRL-Sim | 7/65 | 19/65 | 11/65 | 16/65 |
| 平面风险引导 | 18/65 | 33/65 | 7/65 | 19/65 |
| 同预算平面路线筛选 | 20/65 | 33/65 | 8/65 | 4/65 |
| 1.6 秒接触机会 | 20/65 | 36/65 | 7/65 | 9/65 |
| 1.6 秒窄窗口 | 22/65 | 38/65 | 7/65 | 10/65 |

相对原 1.6 秒版，窄窗口保留全部 20 次合格事件并新增 2 次。相对同预算强基线，新增 5 次、丢失 3 次，净增 3.08 个百分点，双侧配对 p=0.727。第三方接触 8/65 至 7/65，两组共同接触前时间窗内目标车进路偏离从 2/65 增至 4/65。[配对结果](crossing_paired_evidence.json) · [原帧接触](collision_summary.json) · [共同窗进路](crossing_corridor_audit.json)

相对强基线，合格事件并集的 25 条录像中，24 条首秒可比较。目标车首秒速度、角速度、角加速度误差的配对中位差分别为 +0.105 m/s、+0.038 rad/s、+0.134 rad/s²。相对原 1.6 秒版，21 条共同首秒窗里的三项中位差均为零。2.4 秒只有 1 条事件录像可比较。[固定窗对强基线](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_qualified_window_opportunity_guard_position_angular.json) · [固定窗对原 1.6 秒版](motion_censoring_crossing_swept_short_opportunity_guard_vs_crossing_swept_qualified_window_opportunity_guard_position_angular.json)

在有接触前动作分歧且能和实测对齐的 36 条录像中，窄窗口版相对强基线的角速度误差在首个不同动作增加 0.088 rad/s，动作后的半秒增加 0.100 rad/s。这里的中位数基于各阶段的共同实测窗。结果为验证干预后的转向恢复提供依据。[按首次动作对齐的角速度误差](intervention_turn_trace_vs_risk_distance_corridor_lookahead.json)

在 52 个与强基线共同可比的 AV2 地图时间窗内，目标车和自车均各有 1/52 次车身超过 5% 面积离开地图可行驶区域，实测均为零。这个地图指标与车道进路偏离的判定不同。以首秒事件组比较自车，速度、角速度及角加速度误差的配对中位差均为零，24/25 条可比。现场候选预算核验覆盖了全部 65 条录像，两组的实测上限均为 32。[目标车地图面积](road_footprint_coverage_80steps.json) · [自车地图面积](road_footprint_coverage_ego_80steps.json) · [自车固定窗](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_qualified_window_opportunity_guard_position_ego_angular.json) · [候选预算](crossing_budget_audit.json)
