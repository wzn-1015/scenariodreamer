# 横向交叉场景的真实轨迹覆盖

从未用于闭环汇入对照的 1,024 条 AV2 日志出发。要求两个移动车道中心线存在内部横向交点，车道航向交角充分，且两车在同一初态按当前速度 1.2 至 6 秒内可达交点。启用一次有向后继延伸后，几何上支持的场景从 2 个变成 38 个。遍历这 38 个场景的所有候选，只有 2 个场景中两辆车实际驶到同一个交点 2.5 米范围内。没有两辆车在同一时刻进入该范围。单靠地图和当前姿态挖掘历史真实交叉会产生大量未被实际路线支持的候选。[AV2 扫描](av2_crossing_capacity_successor.json) · [观察轨迹核查](av2_crossing_observed_routes.json)

在 INTERACTION 美国四个路口的 96 个录像文件中，先标注真实有向车道的弧长交点，再取两车两次通过同一交点、且通过时间相差 0.5 至 5 秒的组合。记录内去重后有 6,674 对。该数目包含同一路口与同一录像内多对相互关联的车辆。[公开数据](https://arxiv.org/abs/1910.03088) · [录像分组明细](interaction_crossing_capacity_full.json)

为闭环验证筛选初态时，再要求两车的初始车道通往实际通过的交叉车道、速度在 3 至 20 m/s、初始未接触且两个真实运动窗口完整。从每个录像最多选择一个初态。初态固定在第一次观察到通过前 1.5 秒时得到 15 个可用候选，覆盖三个路口。这些候选使用观测未来构建测试队列。此时尚未运行横向交叉闭环仿真。[初态清单](interaction_crossing_snapshots.json)

依次允许距第一次观察到通过 1.5、1.0、2.0、2.5 秒的初态，得到 31 个可用候选。GL 的 14 个初态冻结用于开发，另外两个地点的 17 个初态留作外部评估。后续各方法使用同一个初态、地图、登记车对、随机种子和仿真预算。选择测试队列用到的真实未来轨迹只用于资格和评估。[多时刻初态](interaction_crossing_snapshots_multiple_anchors.json) · [冻结地点划分](interaction_crossing_split.json)

首批 15 米下游支持要求仅保留 7 个开发初态和 5 个外部初态。主交叉试验使用两条进路分别覆盖交点后 8 米，以统一的交点前后各 8 米判定恢复了 31 个初态。再允许初始进路到交叉车道之间最多通过两条有向连接，从不同录像补入 8 个开发初态和 4 个外部初态。仿真风险以启动至少 0.5 秒的合格指定车对接触为主结果。[主试验初态](interaction_crossing_zone8/development/cohort_testing.json) · [互斥录像补集](interaction_crossing_split_supplement.json)

第三个速率层保留至少一辆车初速在 1 至不足 3 m/s 的交叉。排除主试验及补集已经使用的录像，构建了 32 个开发初态和 7 个地点外部初态。这保留了一部分真实低速进路，后续应单列其闭环结果。已有较快初态上的结果不直接外推到该速率层。[低速录像划分](interaction_crossing_split_lower_speed.json)

进一步从同一正式发布档案提取以前未使用的五张环岛地图及 81 份车辆录像。保持交角、真实通过、最小下游 8 米、初态净空和最长两条有向连接的原有筛法，每录像最多一个初态，允许最低初速 1 m/s。筛出 40 个冻结初态，全部成功构造仿真快照。其中 39 个来自 FT，同用车道对 30027/30031，1 个来自 EP 的车道对 30040/30050。23 个初态有一辆指定车初速低于 3 m/s。本轮可验证向新几何的迁移，地点分布高度集中，因此结果须按地点分别报告。[环岛原始扫描](interaction_roundabout_crossing_capacity.json) · [冻结录像](interaction_roundabout_crossing_split.json) · [冻结对照计划](interaction_roundabout_crossing/holdout/rounds/planar_guard_seed14/plan.json)

补扫 2,027 个与上一轮互斥、也未用于既有闭环汇入测试的 AV2 日志。沿用固定第 49 帧、至多一个有向后继及初态到达窗口，60 个场景有几何候选，实际没有候选车对的两车都驶入同一交点的 2.5 米范围。作为独立的队列构造试验，在前后两个批次先查找确有双车通过的同层交点，再向前寻找两车可见、初始轨迹齐全且沿实测进路的候选初态。真实未来只供队列构造和评估。AV2 运动预测记录未提供这批车辆的实测车身尺寸，闭环采用项目固定车辆尺寸，对接触边界的影响需与 INTERACTION 分开报告。[新增扫描](av2_crossing_capacity_additional.json) · [实际驶入核查](av2_crossing_observed_additional.json) · [Argoverse 2 数据集论文](https://arxiv.org/abs/2301.00493)

真实通过优先的构造在合计 3,051 个扫描日志中，给出 59 个录像的 69 个候选车对。对指定车应用沿路支持、至少 8 米下游及初态净空后，接受 56 个录像、每录像取一对。迈阿密 19、匹兹堡 12、奥斯汀 11、迪尔伯恩 8、华盛顿 4、帕洛阿尔托 2。初态最早取第 1 帧，最晚第 49 帧，且两车均实测可见。四组臂与种子 15 锁定后才启动闭环。[真实通过候选](av2_crossings_from_observed_passages.json) · [AV2 初态清单](av2_crossing_observed_cohort/cohort_testing.json) · [AV2 闭环计划](av2_crossing_observed_cohort/rounds/planar_guard_seed15/plan.json)

下一轮从本地 AV2 confirmation 缓存的 4,096 个录像排除此前横向交叉扫描或闭环队列中出现的 44 个录像。筛选前锁定其余 4,052 个 ID，并记录排除来源的哈希。其中部分录像可能参与过其他任务的离线汇入分析。新队列仍使用真实通过、下游路段支持和初态净空，每个录像最多一对，筛选不读闭环结果。[冻结扫描清单](av2_crossing_confirmatory/scan_roster.json)

扫描 4,052 条录像完成，66 条支持 93 对候选，最终锁定 65 条录像。一个候选初态因固定车身尺寸下已接触而排除。城市分布为迈阿密 20、匹兹堡 17、奥斯汀 11、华盛顿 8、迪尔伯恩 7、帕洛阿尔托 2。最长 8 秒的实测连续窗口覆盖 63/65 对的两次过点，2.4 秒窗口覆盖 1/65 对，共同短窗和较长窗分别报告。[冻结初态](av2_crossing_confirmatory/cohort_testing.json) · [实测进路核对](av2_crossing_confirmatory/recorded_route_audit.json) · [五组闭环计划](av2_crossing_confirmatory/rounds/seed16/plan.json)

储备批从剩余三个本地缓存扫描 3,172 条录像，锁定 43 个互斥录像初态。按 AV2 同城地图坐标与两个既有 AV2 队列的交点比较，有 9 个储备初态的交点在 50 米内，34 个超过 50 米。储备批内以同城、交点距离至多 50 米连边，得到 39 个空间组，最大组含 3 条录像。25 和 100 米的前序近邻数分别为 9 和 10。最终报告在全部 43 个初态上比较，同时报告距前序交点超过 50 米的 34 个初态及按空间组重采样的敏感性。该分组不改变录像的闭环资格。[储备初态](av2_crossing_reserve/cohort_testing.json) · [地图重叠审计](av2_crossing_reserve/geographic_overlap_audit.json) · [AV2 坐标参考](https://argoverse.github.io/user-guide/argoverse_2.html)
