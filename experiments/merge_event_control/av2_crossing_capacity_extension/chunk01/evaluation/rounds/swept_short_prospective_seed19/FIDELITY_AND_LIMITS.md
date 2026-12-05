# 首批独立闭环的真实性与证据范围

76 条录像上的 1.6 秒版相对同预算强基线净增 15 次合格碰撞。49 条预先选出的地理分离录像上，强基线检出 9 次，1.6 秒版检出 17 次，新增 11 次、丢失 3 次，双侧配对检验 p=0.0574。完整队列的同城 100 米空间分组重采样区间为 +9.21 至 +30.67 个百分点。[主结果](RESULTS.md) · [地理子集](crossing_paired_spatial_subset.json)

第三方碰撞从 6/76 降至 5/76，全程目标车进路偏离从 13/76 降至 10/76。统一到两组均未接触的共同窗口后，目标车进路偏离由 5/76 升至 7/76。在有实测对照的 59 个共同窗内，目标车车身超过 5% 面积离开 AV2 可行驶区域的录像由 0 条增为 1 条，自车两组均为零。[进路核查](crossing_corridor_audit.json) · [目标车地图覆盖](road_footprint_coverage_80steps.json) · [自车地图覆盖](road_footprint_coverage_ego_80steps.json)

两种方法至少一组出现合格碰撞的 31 条录像里，30 条可比较首秒的实测运动。以位置差分计算，目标车速度绝对误差的配对中位差为 +0.018 m/s，角速度绝对误差的配对中位差为 +0.121 rad/s。直接使用速度字段时，速度误差中位差为 +0.235 m/s。将缺失录像的角速度误差差值分别放到所有观测值的两端后，31 条录像的中位差仍在 +0.117 至 +0.125 rad/s 之间，空间分组重采样所得单侧 95% 上界为 +0.151 rad/s。2.4 秒仅有 3 条可比较，长窗的事件组运动真实性仍待核验。[位置差分固定窗](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_short_opportunity_guard_position.json) · [速度字段固定窗](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_short_opportunity_guard.json) · [缺失值界](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_short_opportunity_guard_position_bounds.json)

相对同预算强基线，有 49 条录像实际替换过机会动作。其中 40 条具有共同实测窗，目标车速度误差的配对中位差为 +0.148 m/s，角速度 P95 误差的配对中位差为 +0.129 rad/s。未触发替换且有共同实测窗的 19 条录像逐条相同。冻结的先验约束和横向排序消融将检查能否降低运动误差并保留碰撞增益。当前数据支持首批独立样本的碰撞增益，真实性非劣尚未建立。[替换动作分层](motion_by_intervention.json) · [首秒转向诊断](crossing_turn_fixed_1s_event_pairs.json) · [图表 PDF](../../../../../figures/short_horizon_independent_fidelity.pdf)

补测角加速度时，在首秒的共同接触前窗口内先逐帧求带符号角速度，再求角速度变化的绝对值均值，与实测轨迹作配对。两组任一检出合格碰撞的录像中，1.6 秒版相对原版的角加速度误差中位差为 +0.149 rad/s²（29/30 可比），相对强基线为 −0.042 rad/s²（30/31 可比）。在缺失录像取最不利排序的空间分组重采样中，两项单侧 95% 上界仍为 +0.636 和 +0.167 rad/s²。角速度和角加速度回答不同问题。上述角加速度是首批运行完成后的补测，后续独立确认在揭晓结果前登记该指标。[相对原版](motion_censoring_original_vs_crossing_swept_short_opportunity_guard_position_angular_bounds.json) · [相对同预算强基线](motion_censoring_risk_distance_corridor_lookahead_vs_crossing_swept_short_opportunity_guard_position_angular_bounds.json) · [Waymo 角运动指标定义](https://arxiv.org/html/2305.12032#A6)

相对强基线新增的 18 次合格碰撞中，接触前最后一帧的双车相对速度中位数为 11.25 m/s（四分位区间 4.78–13.93），两车航向夹角中位数为 162°。在能分别匹配到两车 2.5 米内实测位置的 17 条录像中，实测局部航向夹角中位数为 174°，逐事件的夹角误差绝对值中位数为 7.3°。交点中心线的夹角中位数为 141°，实际接触前两车可能尚未到达该点，实测匹配覆盖各车的局部航向，且两车的实测时刻可以不同。如果另外要求接触前航向夹角在 25°–155°，强基线和短时版分别为 8/76 和 11/76。该事后切分描述碰撞类型，保留预先冻结的总体碰撞指标。[接触运动与角度](impact_kinematics_vs_risk_distance_corridor_lookahead.json) · [原版对照](impact_kinematics_vs_original.json) · [SAFE-Sim 相对速度指标](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03157.pdf#page=12)

沿各自车道进路的相同位置再次比较，使用接触和进路偏离前的共同 1 米网格。相对同预算强基线，事件组中 28/31 条录像可对齐，目标车航向误差及带符号曲率误差的配对中位差为 +2.82° 和 +1.09°/m。相对原版，可对齐 26/30 条，对应为 +4.28° 和 +1.76°/m。相对强基线的自车三项误差中位差均为零。目标车的差异在按位置对齐后仍存在。这个比较只覆盖两组和实测均到达的车道部分，路线偏离及观测不到的位置继续单独报告。[目标车对强基线](progress_motion_vs_risk_distance_corridor_lookahead.json) · [目标车对原版](progress_motion_vs_original.json) · [自车对强基线](progress_motion_vs_risk_distance_corridor_lookahead_ego.json) · [车道弧长参数化](https://doi.org/10.1109/ROBOT.2010.5509799)

将 3 条无法匹配位置的录像分别放在误差最小和最大的顺序位置后，相对强基线的全事件组航向误差中位差仍落在 +2.22° 至 +3.06°，曲率误差中位差落在 +0.78 至 +1.38°/m。100 米空间分组重采样的最不利单侧 95% 上界分别为 +6.50° 和 +2.45°/m。[空间分组及缺失值结果](progress_motion_vs_risk_distance_corridor_lookahead.json)

保持其它资格条件后，使用交点前后各 6、8、10 米时，强基线分别检出 12、13、13 次，候选分别为 19、28、29 次。较严格的 6 米条件保留正向点估计，配对证据变弱。最早接触时间在 0.3 至 0.8 秒之间变化时，这一队列的计数相同。接触位置的变化是后续候选评价的一项单独诊断。冻结主结局仍用 8 米和 0.5 秒。[完整阈值核验](contact_threshold_sensitivity.json)
