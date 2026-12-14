# Waymo 原始数据恢复与下载规模

| 数据 | 官方入口与字段 | 能恢复的身份层级 |
|---|---|---|
| Motion v1.1.0，项目同版本 | 下载页版本历史的 v1.1 增加车道连接、边界和邻接。使用 Scenario TFRecord，须区别 tf.Example 和新增相机/激光版本。协议含 `scenario_id`、`timestamps_seconds`、`current_time_index`、track ID/valid、`map_features`。 [WOMD](https://waymo.com/open/data/motion/) · [v1.1 官方桶](https://console.cloud.google.com/storage/browser/waymo_open_dataset_motion_v_1_1_0) · [Scenario proto](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/scenario.proto) | `scenario_id` 用于 Scenario 窗口，9 秒窗口可重叠于同一 20 秒段。公开 Scenario 没有专用父日志字段。可按授予访问权的分片自行建分片–序号–Scenario ID–payload hash 索引。未核验到官方公开的 Scenario 至父日志或 Perception Context 的连接表。 |
| Perception v1.4.3 with maps | Frame 的 `context.name` 标识帧序列，`timestamp_micros` 标记帧时间，`map_features` 为独立字段。应对实际分片查特征是否填充、道路类型和全局坐标，按 context 键保留相邻帧。官方模块化 v2.0.1 下载入口注明 without maps。 [Perception](https://waymo.com/open/data/perception/) · [官方 Frame/Context proto](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/dataset.proto) · [v1.4.3 官方桶](https://console.cloud.google.com/storage/browser/waymo_open_dataset_v_1_4_3) | 在 **Perception 内部**可以把同 context 的帧分组。没有可核验 crosswalk 时，它不能证明既有 WOMD 记录的父日志独立性，也不能为 WOMD 缓存补同图边界。 |

需要在官方入口登录和确认 Waymo 非商业数据许可。组织名下应由获授权的人完成注册/确认。公开浏览环境未能打开两个 GCS 桶的对象清单，因此精确字节数和分片大小没有核实。下载前应以经认证的官方对象元数据列出批准的 split/prefix、文件数量、字节和对象版本，合计后再决定预算。检索第三方容量资料仅用于量级交叉核对，从未使用数据镜像。 [官方下载说明](https://waymo.com/open/download/) · [数据条款](https://waymo.com/open/terms/)

| 规模项 | 容量口径 |
|---|---|
| Motion v1.1.0 | 当前缓存名能核实原项目对应 1000 个 training 分片编号、各 150 个 validation/testing 分片编号。它是本地索引形态，官方具体可下载对象及字节待经授权查询。小规模开发集的下载成本取决于所选记录分布在多少个分片，不能将 64 条记录的 payload 体积等同 64 个 shard 的传输量。 |
| Perception v1.4.3 | 公开容量目录给出的规划量级约 **1 TB 全集、约 1 GB 单段**。64–128 个独立段约 **64–128 GB** 原传输占用，预留 20% 中间/输出空间约 **77–154 GB**。实际大小会因 split 和对象字节数变化。 [容量说明，估计](https://embodied-datasets.github.io/datasets/wod-perception/) |
| 本地 D 盘 | 实测空闲 108,954,669,056 字节，约 109 GB / 101.5 GiB。按估算只能容纳较小 Perception 子集及处理空间。全集明显超过当前空间。 |

当前拟议的最低成本恢复路径是授权后先查询 **Motion Scenario v1.1.0** 所需少量分片的对象元数据及源窗口跨表。若指定目标为传感观测置信度，则将可按 context 分组的 Perception 作为独立研究数据验证，避免强行对齐两套记录编号。**本轮未下载任何数据，待用户确认下载范围及官方授权。**
