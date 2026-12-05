# GPUDrive 启动阶段候选池消融

在 65 条历史开发录像上固定 GPUDrive 自车、种子 16 和每步 32 个候选的预算。前五步保留 24 个模型高概率动作，并按航向一致性、模型概率和速度选出另外 8 个。平面风险筛选和窄窗口接触预测分别使用该候选池。650 条配对轨迹已核验。合格事件要求指定车对在至少 0.5 秒后、两条路线的交点前后 8 米内接触，并通过接触前约束。[冻结计划](plan.json) · [完整性](round_integrity.json)

| 方法 | 合格碰撞 | 第三方碰撞 | 配对接触前目标车进路偏离 |
|---|---:|---:|---:|
| 原版 CtRL-Sim | 7/65 | 11/65 | 8/65 |
| 同预算平面路线筛选 | 20/65 | 8/65 | 2/65 |
| 平面筛选加启动候选 | 20/65 | 8/65 | 2/65 |
| 窄窗口 | 22/65 | 7/65 | 4/65 |
| 窄窗口加全程航向候选 | 23/65 | 7/65 | 2/65 |
| 窄窗口加启动候选 | 23/65 | 7/65 | 5/65 |

进路偏离列的参考计数使用该组与窄窗口加启动候选的共同可见窗口。相对强基线，启动候选加窄窗口新增 6 次、丢失 3 次，净增 4.62 个百分点，配对双侧 p=0.508。相对原窄窗口，新增 1 次、没有丢失。相对全程航向候选，新增 2 次、丢失 2 次。[配对结果](crossing_paired_evidence.json) · [进路核验](crossing_corridor_audit.json)

相对强基线，在任一组发生合格事件的 26 条录像中，有 25 条可在首秒比较。目标车速度、角速度、角加速度误差中位数分别增加 0.118 m/s、0.040 rad/s 和 0.170 rad/s²。相对原窄窗口，首秒 22 条可比事件的三项中位差均为零，角速度误差有 1 条改善、2 条变差、19 条相同。本开发消融没有支持启动候选池同时改善碰撞和真实性。[强基线运动对照](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_qualified_window_startup_proposals_angular.json) · [窄窗口运动对照](motion_censoring_crossing_swept_qualified_window_opportunity_guard_vs_crossing_swept_qualified_window_startup_proposals_angular.json)
