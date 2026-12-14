# WOMD 来源及重复窗口检查

实际接收 **0** 个分片，解析 **0** 条原始 Scenario，重复窗口检查通过 **0** 条。未建立父日志独立性或同图边界试点数据集。 [来源清单](RECORD_MANIFEST.json) · [完成记录](completion.json)

## 记录级工具已准备

- 每条记录写入数据版本、split、shard、零基 record index、scenario_id、原始序列化 payload 的 SHA-256、时间窗与车辆数。parent_log_id 为 null，直至有可信跨表。
- 地图几何摘要按要素类别和原始折线/多边形/位置坐标生成，去除 feature ID 和要素排列对哈希的影响。哈希相同的地图归为地图组。一个静态地图上的两个独立时间窗口仍可能共享地图。
- 轨迹摘要从原始 Track proto 的字段值及状态次序生成，对 Track 消息在记录内的排列不敏感。按 Scenario ID、原始字节或完整轨迹摘要判定精确重复。
- 疑似重叠窗口的判据是至少两辆不同移动对象的连续五帧位置和航向指纹一致，并共享同一个帧索引偏移。指纹把有限坐标和航向量化到两位小数，过滤短窗位移不足 1.5 m 的片段。重定位、裁剪、微小噪声或没有足够共同移动车辆都会降低检出率。窗口去重结果只支持在本批记录中通过已定义的窗口重复检查。

在下载前以封存名单元数据排除整片 v1.1.0 validation shard，解析前跳过旧开发及重建审计已有的分片–序号代理。历史关联通过已知代理做保守排除，尚无跨分片或跨版本的父日志证据。v1.3.1 未通过封存参考的跨版本核验。 [封存与历史排除元数据来源](../same_map_boundary_v1/DATA_LINEAGE_REPORT_zh.md)

公开 Motion 描述中，一个 20 秒记录可产生多个互相重叠的约 9 秒窗口。公开 proto 提供单个 Scenario 的 ID 和该窗口内时间戳，没有专用父日志字段。时间戳和相同地图哈希可以协助核查重叠和分组，但不足以建立父日志独立性。 [WOMD Motion 官方说明](https://waymo.com/open/data/motion/) · [Scenario proto](https://github.com/waymo-research/waymo-open-dataset/blob/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/src/waymo_open_dataset/protos/scenario.proto)
