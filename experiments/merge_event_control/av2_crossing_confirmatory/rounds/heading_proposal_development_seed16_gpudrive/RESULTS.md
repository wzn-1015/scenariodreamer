# 固定 32 候选的航向动作消融

在 65 条历史开发录像上固定 GPUDrive 自车、种子 16 和碰撞资格。航向候选池保留原先概率最高的 24 个动作，将另 8 个名额用于兼顾模型概率、速度和半秒航向历史的动作。选定候选后，执行排序使用原始模型分数。同一候选池分别用在平面筛选和窄窗口接触预测。[冻结计划](plan.json)

| 方法 | 合格碰撞 | 原帧指定车对接触 | 第三方碰撞 | 目标车全程进路偏离 |
|---|---:|---:|---:|---:|
| 原版 CtRL-Sim | 7/65 | 19/65 | 11/65 | 16/65 |
| 同预算平面路线筛选 | 20/65 | 33/65 | 8/65 | 4/65 |
| 窄窗口 | 22/65 | 38/65 | 7/65 | 10/65 |
| 航向候选加平面筛选 | 20/65 | 33/65 | 8/65 | 5/65 |
| 航向候选加窄窗口 | 23/65 | 38/65 | 7/65 | 9/65 |

对原版新增 17 次、丢失 1 次。对原强基线和航向候选加平面筛选均为新增 5 次、丢失 2 次，净增 4.62 个百分点，配对双侧 p=0.453。对原窄窗口新增 2 次、丢失 1 次，p=1。更换候选池时，平面筛选的碰撞净变化为零，窄窗口的净变化为 1 次；两因素的交互效应为 +1.54 个百分点，p=1。运行时引入了 3,895 个原先不在前 32 名的候选，航向候选加窄窗口只在 6 条录像中的 7 步实际执行过其中一个动作。航向候选加平面筛选只执行过 2 步。[配对结果](crossing_paired_evidence.json) · [因素对照与候选预算](heading_proposal_factorial.json)

与同预算强基线相比，目标车在共同接触前窗口中的进路偏离均为 3/65。事件组首秒有 24/25 条可比，候选的目标车速度误差、角速度误差和角加速度误差配对中位差分别为 +0.105 m/s、+0.038 rad/s 和 +0.049 rad/s²。按各自车道的相同位置对齐后，20/25 条可比，目标车航向误差中位差为 +1.66°。因此本轮保留了额外事件，但相对同预算基线的真实性仍存在差距。[共同窗进路](crossing_corridor_audit.json) · [首秒固定窗](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_qualified_window_heading_proposals_position_angular.json) · [同车道位置](progress_motion_vs_risk_distance_corridor_lookahead.json)

只给原平面路线筛选换候选池时，19/20 条事件录像可比较首秒，速度、角速度、角加速度误差的中位差均为零。只给原窄窗口换候选池时，23/24 条事件录像可比较，上述三项中位差也均为零。本轮独立复核覆盖了全部 520 条轨迹，逐条复算合格事件，并核验了 158 项冻结输入。[平面筛选只换候选池](motion_censoring_risk_distance_corridor_lookahead_vs_risk_distance_corridor_heading_proposals_position_angular.json) · [窄窗口只换候选池](motion_censoring_crossing_swept_qualified_window_opportunity_guard_vs_crossing_swept_qualified_window_heading_proposals_position_angular.json) · [完整性复核](round_integrity.json)

在 0.5 秒最低接触时间下，将交点窗口改为前后各 6、8、10 米时，强基线分别为 17、20、23 次，航向候选加窄窗口分别为 16、23、28 次。较严格的 6 米口径下点估计转为负向，说明本轮碰撞差异对接触位置的判定范围敏感。8 米和 0.5 秒仍为主比较。[完整阈值核验](contact_threshold_sensitivity.json)
