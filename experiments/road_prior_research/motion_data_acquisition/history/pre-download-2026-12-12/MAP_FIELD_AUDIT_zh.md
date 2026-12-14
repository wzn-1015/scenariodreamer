# 道路地图与轨迹字段审计

**实测覆盖暂空。** 没有成功获取原始分片。本轮使用官方 Scenario 定义，在隔离的内存样例中测试了解析、字段存在性、边界引用和读取 CRC。样例未计入真实场景。 [官方 Scenario 定义](https://github.com/waymo-research/waymo-open-dataset/blob/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/src/waymo_open_dataset/protos/scenario.proto) · [官方 Map 定义](https://github.com/waymo-research/waymo-open-dataset/blob/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/src/waymo_open_dataset/protos/map.proto) · [结构自检](logs/parser_smoke.log)

| 欲恢复内容 | 官方字段与本轮代码行为 | 已验收真实样本 |
|---|---|---:|
| 记录与时间 | scenario_id、timestamps_seconds、有值时 current_time_index。验收时记录原始时间窗与时间轴长度。 | 0 |
| 对象与轨迹 | tracks 的 id、object_type 和 states，保留位置、速度分量、heading、长宽和 valid 的在场字段。检查按帧排列及有效车辆框。 | 0 |
| 车道中心线 | map_features 中的 LaneCenter 折线。保留三维在场值，统计有效折线覆盖。 | 0 |
| 左右道界、语义 | left_boundaries/right_boundaries 保留 lane 点索引跨度、feature ID、在场类型。检查跨度合法、引用存在且指向道路折线或边缘。 | 0 |
| 道路边缘、道路标线 | 分别保留 road_edge 与 road_line 的几何和类型。 | 0 |
| 人行道交叉设施等 | crosswalk、stop_sign、speed_bump 等原始 oneof 类别按在场字段保留。 | 0 |
| 连接与灯信号 | lane 的 entry/exit、邻接与 dynamic_map_states 的在场字段保留。 | 0 |

完整地图和车辆轨迹的验收定义为至少一条可读中心线、有效单调时间轴、车辆轨迹帧长一致且 ID 唯一、至少一辆车有两个有效时刻、所有标记有效的车辆状态具备有限必需字段与正尺寸。无效状态仍保留。边界试点另要求至少一条车道同时有两侧可解析引用。该门槛允许进入逐图检查，实际可用车道和支撑长度还需核验。尚无可信可行驶面多边形的实测指标。

原始文件保留为 TFRecord，合格记录导出为按官方 proto 字段名保存的压缩 Scenario JSON，车辆和地图共用原始场景坐标。派生文件写入 Git 工作区之外的 D:/datasets/waymo_motion_v1_1_0/derived/。项目内只写来源清单及审计。 [去重规则](DEDUP_REPORT_zh.md)
