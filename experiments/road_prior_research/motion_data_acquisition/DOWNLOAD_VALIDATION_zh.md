# WOMD validation 分片 00003 验收 · 2026-12-13

已确认 `validation.tfrecord-00003-of-00150` 不在 76 个排除的 validation 分片编号内。核对只使用封存登记文件名及其清单哈希。

| 项目 | 实测 |
|---|---|
| 下载原件 | `D:/浏览器下载/uncompressed_scenario_validation_validation.tfrecord-00003-of-00150` |
| 归档副本 | `D:/datasets/waymo_motion_v1_1_0/validation/validation.tfrecord-00003-of-00150` |
| 文件大小 | **259,884,053 字节**（约 259.88 MB） |
| SHA-256 | `5b13080c9070ad2bcb1f7a03297fc5fba390766b2635e3233ea9c1e9dcacebf5` |
| 整分片完整性 | **275/275** 条记录的长度和载荷 CRC32C 均通过，顺序扫描到文件末尾，比对帧字节数与磁盘大小一致。 |
| 副本验收 | 复制后独立计算 SHA-256，与下载原件相同。已保留原件。 |

官方对象身份是用户报告的浏览器下载来源和所对应的 v1.1.0 Scenario validation 对象。本轮校验的是本地 TFRecord 完整性及副本一致性，云端 MD5/版本元数据未获取。CRC 扫描只读取 TFRecord 封装和二进制载荷，275 条是封装计数。

[整分片 CRC 日志](logs/00003_integrity_2026-12-13.json) · [归档哈希日志](logs/00003_archive_2026-12-13.json) · [前轮下载审计](DOWNLOAD_AUDIT_zh.md)
