# 开发来源与隔离

本轮选择之前已使用过的动态开发来源。路径限定为头距历史协议所列 Scenario Dreamer 场景，WOMD 的 waymo_test、waymo_prospective 和 waymo_validation_motion 已有快照清单，以及 INTERACTION crossing 的 development 清单。每个目标由既有清单指定，筛选只读取冻结的初态几何与速度。没有广扫 Waymo 原始目录或独立保留目录。

`pilot_lineage.json` 逐样本保存数据集、来源键、缓存 pickle SHA、排序后的初态/车道语义 SHA、已知初始时间、参与车辆缓存槽位、可用原始轨迹 ID 和历史清单指针。按数据集+记录/分片场景序号及语义 SHA 去重，每个来源最多一个任务。历史 500、64、48 及其中拓扑配对，81 个 AV2 窗口和三场 Jacobian ID 也在同一索引中。生成场景裸 ID 与 WOMD/AV2 UUID 不等同。WOMD 原始 TFRecord protobuf 字节、官方 scenario_id 及完整 track_id 在这些仿真缓存中没有可靠一一对应，缺失保留 null。当前已完成的是已用候选快照内部去重，无法证明所有历史项目跨仓库独立，无新独立动态开发集已验证。本轮只使用探索性开发集，无训练、验证、最终测试切分。受保护的 1,500 最终确认源访问计数 0。
