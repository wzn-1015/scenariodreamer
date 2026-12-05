# 启动航向软排序复验

在 76 条已阅 IDM 录像上，前五步仅对已经通过原筛选的接触机会动作按航向差扣分，保留全部可行候选。完整性审计覆盖 456 条轨迹。56 步应用了排序，实际只在第 1 步改变了一条录像的动作。[冻结计划](plan.json) · [完整性审计](round_integrity.json)

| 方法 | 合格碰撞 | 第三方碰撞 |
|---|---:|---:|
| 原版 CtRL-Sim | 9/76 | 9/76 |
| 同预算平面路线筛选 | 13/76 | 6/76 |
| 原 1.6 秒接触机会 | 28/76 | 5/76 |
| 前五步航向硬限制 | 27/76 | 7/76 |
| 前五步航向软排序 | 28/76 | 5/76 |

软排序和原 1.6 秒版的 28 个合格事件逐条相同。相对强基线新增 18 次、丢失 3 次，双侧配对 p=0.00149。相对强基线的共同接触前进路偏离为 5/76 至 7/76。30/31 条事件录像可比较首秒，角速度误差中位差仍为 +0.121 rad/s。按相同车道位置比较时，28/31 条可比，航向误差中位差仍为 +2.82°。软排序几乎复现父方法的轨迹和结果，真实性差距仍在。[配对结果](crossing_paired_evidence.json) · [共同窗进路](crossing_corridor_audit.json) · [首秒运动](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_short_startup_turn_rank_position_angular.json) · [同位置运动](progress_motion_vs_risk_distance_corridor_lookahead.json)
