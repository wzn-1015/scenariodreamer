# 窄窗口之后的转向恢复

同一批 65 条开发录像，GPUDrive 自车，种子 16 和 32 候选。窄窗口仍决定真实执行的接触机会动作。在接下来的五个决策步中，仅对预测接触状态相同、速度差不超过 0.311 m/s 且通过进路与第三方筛选的普通动作使用航向历史排序。65 条录像共检查 215 步、实际改选 15 步，涉及 13 条录像。[冻结计划](plan.json) · [日志](rollout.log)

| 方法 | 合格碰撞 | 原帧指定车对接触 | 第三方碰撞 | 全程目标车进路偏离 |
|---|---:|---:|---:|---:|
| 原版 CtRL-Sim | 7/65 | 19/65 | 11/65 | 16/65 |
| 同预算平面路线筛选 | 20/65 | 33/65 | 8/65 | 4/65 |
| 1.6 秒窄窗口 | 22/65 | 38/65 | 7/65 | 10/65 |
| 窄窗口加转向恢复 | 22/65 | 39/65 | 7/65 | 11/65 |

相对窄窗口，恢复版新增 1 次、丢失 1 次合格碰撞。相对强基线，新增 6 次、丢失 4 次，保守配对检验双侧 p=0.754。恢复版与强基线的共同接触前时间窗，目标车进路偏离从 2/65 增至 5/65。[配对结果](crossing_paired_evidence.json) · [原帧碰撞](collision_summary.json) · [共同窗进路](crossing_corridor_audit.json)

恢复版相对窄窗口，共有 13 条录像在接触前实际出现动作差异。首次不同动作，10 条的角速度误差改善、3 条恶化，配对中位差 −0.292 rad/s。之后半秒内仍有完整观察的 9 条录像中，6 条改善、2 条恶化、1 条持平，中位差 −0.027 rad/s。相对窄窗口，事件组首秒的速度、角速度、角加速度误差配对中位差均为 0（22/23 条可比）。相对强基线，事件组首秒速度和角速度误差中位差分别为 +0.120 m/s 和 +0.032 rad/s（25/26 条可比）。局部改选缓解了部分转向扰动，整体真实性仍存在差距。[改选时刻诊断](intervention_turn_trace_vs_crossing_swept_qualified_window_opportunity_guard.json) · [相对窄窗口](motion_censoring_crossing_swept_qualified_window_opportunity_guard_vs_crossing_swept_turn_recovery_opportunity_guard_position_angular.json) · [相对强基线](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_turn_recovery_opportunity_guard_position_angular.json)
