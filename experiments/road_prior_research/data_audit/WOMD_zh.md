# WOMD 地图字段可用性

字段定义核对官方 Scenario proto 和 MapFeature proto。当前项目配置根目录下的原始 TFRecord 目录和场景级中间 pickle 目录均不存在。项目内以 TFRecord 命名的下游 pickle/NPZ 分别是缓存和实验标签。可核实的现场样本是全部 500 个真实开发参考 AE 缓存、抽查的 12/75 个仿真 JSON、一个仿真中间 pickle，以及生成批次。下表缺失比例指 500 份真实参考 AE 文件的**字段级**缺失，已保留字段的局部覆盖、原始 lane-span 缺失率目前未知。 [官方 Scenario proto](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/scenario.proto) · [官方 Map proto](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/map.proto) · [本地核验输出](audit_results.json)

| 地图信息 | 原始 schema | 当前转换链 | 官方 AE / DiT 使用 | AE 缓存缺失 |
|---|---|---|---|---|
| Lane Centerline | LaneCenter.polyline，XYZ | 解析，投影 XY，裁剪重采样 | 20×2 车道状态 | 0/500 |
| Left / Right Boundary | BoundarySegment，车道点索引区间及 feature ID | 通用 lane 读取暂存，写中间 lane_graph 时省略 | 无 | 各 500/500 |
| Boundary Type | road_line_type，另有 RoadEdge 独立类型 | lane 嵌套结构暂存；中间图省略；RoadEdge 类型也省略 | 无 | 500/500 |
| Road Edge | 折线及 boundary / median / unknown | 中间图保留 ID、XY；AE 缓存丢失。仿真 JSON 的同名字段由路线平移生成 | 无真实边界 | 500/500 |
| Road Line | 实线、虚线及颜色等枚举，折线 | 解析白名单未纳入 | 无 | 500/500 |
| Crosswalk | 多边形 | 中间图保留 XY；AE 省略 | 无 | 500/500 |
| Speed Limit | speed_limit_mph | lane 暂存，写中间图省略 | 无 | 500/500 |
| Lane Type | Freeway / SurfaceStreet / BikeLane / Undefined | 中间图过滤 BikeLane、Undefined；其余枚举省略 | 配置 num_lane_types=0 | 500/500 |
| Entry / Exit | 车道 ID 图 | 中间 pre/suc，紧凑分段图，模型连接类型 | 有衍生类别 | 0/500 有连接张量；原始 ID 500/500 |
| Left / Right Neighbor | 自车道与相邻车道各自索引区间、共享边界 | 中间图保留相邻 ID；AE 保留左右图关系 | 有衍生类别 | 0/500 有连接张量；原始区间 500/500 |
| Traffic Signal | DynamicMapState.lane_states，lane、state、stop_point，随时间 | 当前 WOMD lane graph 未读；仿真 JSON 的 tl_states 初始化空对象 | 无 | 500/500 |
| Stop Sign | 点及适用 lane ID | 中间图只取点；AE 省略 | 无 | 500/500 |
| Speed Bump / Driveway | 多边形，按数据版本核实 | 解析白名单未纳入 | 无 | 500/500 |
| Interpolating / Z / 原始定位 | 原始地图可表明插值车道 / XYZ；Scenario/Track 定位 | XY 紧凑图，ego SE(2) 局部化；AE 包含时间索引，无原始车道 ID、变换 | 仅局部 XY | 原始字段 500/500 |
| 可行驶面 | 相关线、面、邻接是分类型地图要素 | 无经验证的场景级 drivable polygon | 无 | 500/500 |

仿真 JSON 的 12 个实测样本，每个均有两条距离路线 4.83 m 的人造边缘。转换器中的法向公式对路线方向敏感，内部左右变量名称还与数学左/右的常用定义相反。路线重合点会使单位切向量除零。这一分支服务仿真接口，不能提供此次研究的边界真值。 [仿真转换器](../../../data_processing/waymo/convert_pickles_to_jsons.py#L13)

原始地图和车辆世界位置采用米制，动态状态包括航向弧度与速度 m/s，限速字段使用 mph。AE 预处理以当前 ego 位置平移和旋转至局部坐标，保留 2D 的定长车道样本、连接类别和对象位置、速度、航向正余弦及长宽。训练载入阶段还有特征归一化，诊断使用已是米制的真实预处理缓存及反归一化的生成结果。模型 L2L 接收连接嵌入，L2A 在车道及对象嵌入间传消息，O2O/A2A 聚合同场对象。原模型 L2A 域由图连接给出，非独占的逐车车道匹配。车辆头回归状态和类别，并行车道头输出折线和连接。诊断的逐车匹配使用单独的最近折线段投影，交叉、并行反向和末端存在歧义。 [解析器](../../../data_processing/waymo/generate_waymo_dataset.py#L162) · [AE 数据集](../../../datasets/waymo/dataset_autoencoder_waymo.py#L201) · [AE 解码器](../../../nn_modules/autoencoder.py#L221) · [原始邻接语义](https://github.com/waymo-research/waymo-open-dataset/blob/master/docs/lane_neighbors_and_boundaries.md)

## 向后兼容补充

从授权的同版本原始 Scenario 提取版本化 sidecar。键至少为数据版本、分片、记录序号、scenario_id、采样时间及原始车道 ID。保留每个边界 segment 的两个车道索引和引用 ID，分别复制 RoadLine/RoadEdge 枚举及原始折线。保留 lane type、限速、连接索引区间和信号时间。用原预处理窗和同一 ego SE(2) 同步变换，记录合并和裁剪后的原始 span provenance。先验证世界坐标与局部中心线重放的一致性，再发布可选读取分支和缺失掩码。真实地图分支使用原始类型，联合生成地图分支保留类型未知掩码。

按原始 Scenario、有效车道及走行长度发布覆盖率。分别统计无引用、引用无法解析、中心线索引越界、几何不连续、边界类型未知、交叉口歧义和车辆未匹配；重复地图记录按地理重叠或 scenario_id 分组。只有验证了适用路面区域拓扑和孔洞，才计算真实地图标注口径的可行驶面积指标。
