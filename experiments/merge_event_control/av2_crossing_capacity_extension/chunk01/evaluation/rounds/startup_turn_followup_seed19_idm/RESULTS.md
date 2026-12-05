# 前五步航向约束的 IDM 复验

复用已分析的 76 条录像，固定种子 19、IDM 自车和 32 个候选。前五步仅接受与同状态普通动作航向差不超过 0.030 rad 的接触机会动作。后续仍按原 1.6 秒方法运行。这批录像用来验证改动和机制，最终独立确认使用另外 213 条。[冻结计划](plan.json)

完整性检查核验了 103 项输入和 380 条轨迹，原始汇总与逐录像碰撞数据一致。启动约束在 14 步筛掉了全部可替换动作。13 条录像和父方法存在物理差异，首次差异均在第 1 至第 5 步。[完整性检查](round_integrity.json)

| 方法 | 合格目标碰撞 | 第三方碰撞 | 目标车全程进路偏离 |
|---|---:|---:|---:|
| 原版 CtRL-Sim | 9/76 | 9/76 | 30/76 |
| 平面风险引导 | 11/76 | 5/76 | 23/76 |
| 同预算平面路线筛选 | 13/76 | 6/76 | 13/76 |
| 原 1.6 秒接触机会 | 28/76 | 5/76 | 10/76 |
| 前五步航向限制 | 27/76 | 7/76 | 11/76 |

启动限制相对强基线新增 16 次、丢失 2 次，净增 **18.42 个百分点**，配对双侧 p=0.00131。同城 100 米分组的重采样 95% 区间为 +8.54 至 +28.38 个百分点。相对原版新增 19 次、丢失 1 次。相对原 1.6 秒版则新增 1 次、丢失 2 次。[配对结果](crossing_paired_evidence.json) · [空间分组](crossing_spatial_dependence.json)

相对原 1.6 秒版，13 条实际改选的录像中有 12 条在首次改变动作时降低目标车角速度误差，中位差 −0.314 rad/s。随后半秒的中位差只有 −0.009 rad/s。事件组固定首秒，候选相对原 1.6 秒版的速度、角速度误差中位差均为 0。相对同预算强基线，28/29 条事件录像可比较首秒，目标车速度和角速度误差中位差仍为 +0.068 m/s 和 +0.121 rad/s。强基线与候选共同接触前的进路偏离从 5/76 增至 8/76。[改选时点误差](intervention_turn_trace_vs_crossing_swept_short_opportunity_guard.json) · [首秒相对强基线](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_short_startup_turn_guard_position_angular.json) · [首秒相对原方法](motion_censoring_crossing_swept_short_opportunity_guard_vs_crossing_swept_short_startup_turn_guard_position_angular.json) · [共同窗进路](crossing_corridor_audit.json)

相对原 1.6 秒版增加的两起第三方接触恰好是丢失原合格事件的两条录像。一起是自车在 4.4 秒时接触第三方，当时目标车已经过干预区域。另一起是目标车在 8.0 秒时接触第三方。第一条有一次前五步候选被全部筛空，第二条仍有筛选后候选。下一轮以相同候选池和航向尺度降低额外转向动作的排序分，保留所有已通过原筛选的机会，用来检验硬筛和软排序的差异。[第三方接触复核](third_party_changes_vs_crossing_swept_short_opportunity_guard.json) · [软排序复验计划](../startup_turn_rank_followup_seed19_idm/plan.json)

按车道相同位置对齐时，与强基线有 27/29 条合格事件录像可比较，目标车航向和带符号曲率误差的配对中位差仍为 +2.22° 和 +0.78°/m。与原 1.6 秒版直接相比，26/29 条可比，两项中位差均为零。强基线的 59 个共同地图时间窗中，目标车车身超过 5% 面积离开原始可行驶区域的计数从 1/59 增至 2/59，自车两组均为零。由此可见首次动作的改善尚未延续为整体真实性改善。[与强基线同位置](progress_motion_vs_risk_distance_corridor_lookahead.json) · [与原方法同位置](progress_motion_vs_crossing_swept_short_opportunity_guard.json) · [目标车地图覆盖](road_footprint_coverage_80steps.json) · [自车地图覆盖](road_footprint_coverage_ego_80steps.json)
