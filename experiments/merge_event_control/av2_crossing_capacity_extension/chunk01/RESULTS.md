# 首批独立 AV2 扩容

4,096 条冻结录像均完成下载、地图和轨迹 SHA-256 复核及筛查。共 76 条满足横向交叉闭环初态资格，与以前的队列没有录像 ID 重叠。分城市计数为 Miami 24、Pittsburgh 20、Austin 16、Dearborn 7、Washington, D.C. 7、Palo Alto 2。

已知旧交点 100 米范围内有 21 条记录。新场景按同城 100 米距离连边后形成 67 组。剔除与已知旧交点相邻的整组，每组按录像 ID 固定选一条，得到 49 个地理分离代表。历史清单有 38 个录像缺少可比较的交点位置，因此地理分离声明限于已知交点。已登记在这 76 条录像上的完整配对闭环试验，以及 49 条地理分离子集的次要分析。[独立首批冻结计划](evaluation/rounds/swept_short_prospective_seed19/plan.json)

全部 76 个快照的两车初态与对应实测轨迹匹配。2.4 秒内，两条实测路线均通过交点的样本只有 2 条，延长至各车最多 8 秒的连续实测前缀后为 74 条。短时固定窗口主要反映驶近过程。该队列同期报告固定短窗口和更长的接触前共同窗口。

GPUDrive 输入转换已完成。76 个快照转换前后的路线、车道中心线、参与者位姿、速度和尺寸逐项一致。转换器按原路线生成 GPUDrive 用的道路边线，实测道路覆盖指标仍使用 AV2 原地图。此转换阶段未运行 GPUDrive 策略。

[资格和地理审计](capacity_summary.json) · [76 条场景清单](evaluation/cohort_testing.json) · [49 个地理分离代表](spatial_holdout_100m.json) · [实测路线](evaluation/recorded_route_audit.json) · [GPUDrive 输入核对](evaluation/rl_map_conversion/manifest.json)
