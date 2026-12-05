# 1.6 秒接触机会的跨自车策略复验

同一批历史开发录像、相同地图、种子 16 及相同有效接触定义。IDM 与 GPUDrive 各有 65×4 条闭环轨迹。录制数据的路径与冻结源代码哈希经过逐条核对。1.6 秒版和同预算强基线的每步候选上限均为 32。[GPUDrive 计划](plan.json) · [IDM 计划](../swept_short_policy_transfer_seed16_idm/plan.json) · [逐录像跨策略对照](crossing_policy_transfer.json)

| 方法 | IDM 合格碰撞 | GPUDrive 合格碰撞 | GPUDrive 原帧车对接触 | GPUDrive 第三方碰撞 | GPUDrive 目标车全程进路偏离 |
|---|---:|---:|---:|---:|---:|
| 原版 CtRL-Sim | 5/65 | 7/65 | 19/65 | 11/65 | 16/65 |
| 平面风险引导 | 22/65 | 18/65 | 33/65 | 7/65 | 19/65 |
| 同预算平面路线筛选 | 24/65 | 20/65 | 33/65 | 8/65 | 4/65 |
| 1.6 秒接触机会 | 27/65 | 20/65 | 36/65 | 7/65 | 9/65 |

GPUDrive 下相对原版新增 14 次、丢失 1 次合格碰撞，净增 20.0 个百分点，双侧配对 p=0.00098。相对同预算强基线新增、丢失分别为 3 次，净增为 0，双侧配对 p=1。相对强基线的效应在 GPUDrive 下比 IDM 低 4.62 个百分点，逐录像自助抽样 95% 区间为 −16.92 至 +7.69。历史配对的结果支持相对原版的跨策略增益。同预算强基线下的跨策略增益尚未得到支持。[逐录像配对](crossing_paired_evidence.json) · [跨策略对照](crossing_policy_transfer.json)

相对强基线的 3 条新增合格事件来自强基线中指定车对未接触的场景。丢失的 3 条在 1.6 秒版仍发生接触，其中 2 条自车在接触前偏离指定进路，1 条目标车进路偏离。取两组共同接触前窗口后，目标车进路偏离两组均为 3/65。全程进路偏离的暴露长度可能随碰撞而变。[碰撞变化](contact_attribution_vs_risk_distance_corridor_lookahead.json) · [资格失败原因](crossing_failure_audit.json) · [共同窗进路](crossing_corridor_audit.json)

两组任一组检出合格接触的 23 条录像中，22 条首秒运动可比较。相对同预算强基线，目标车速度、角速度和角加速度误差的配对中位差分别为 +0.045 m/s、+0.033 rad/s 和 +0.207 rad/s²。2.4 秒只剩 1 条可比较。闭环规划器变化既影响合格事件的构成，也影响运动误差，不能把一个策略的现实性结论直接用于另一个策略。[固定窗运动](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_short_opportunity_guard_position_angular.json)
