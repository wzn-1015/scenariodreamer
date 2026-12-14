# WOMD 原始数据获取审计

**需要用户完成官方登录与许可绑定。** v1.1.0 与 v1.3.1 的匿名 Cloud Storage 清单接口均返回 **HTTP 401**，服务端指出匿名调用者缺少 `storage.objects.list`。普通沙箱请求首先遇到 DNS 解析失败。首次权限自动审查超时，随后仅查询官方清单的重试通过审查，取得实际服务端错误。本机未发现 `gcloud` 或 `gsutil`。没有认证会话可以用来核验正式清单、对象大小或下载，不能据 401 判断已授权账户是否能取得 v1.1.0。 [服务端响应](logs/cloud_access.log) · [Waymo 许可与登录](https://waymo.com/open/terms/) · [官方版本下载页](https://waymo.com/open/download/)

本地项目配置使用 v1.1.0。validation 名称预期为 `validation.tfrecord-#####-of-00150`，来自项目真实缓存索引。官方目标目录为 Scenario 格式的 `uncompressed/scenario/validation/`，对应对象数量及字节须认证后复核。从封存参考名单元数据识别出 **76** 个 validation 分片应整片排除，另有 **74** 个分片编号可进入查询。暂定浏览器候选 `validation.tfrecord-00003-of-00150` 是未出现于封存名单的最小编号，大小未核实。认证后有完整清单时，脚本会选实际字节最小的合格文件。 [官方 v1.1.0 存储目录](https://console.cloud.google.com/storage/browser/waymo_open_dataset_motion_v_1_1_0/uncompressed/scenario/validation) · [本轮分片清单](SHARD_MANIFEST.json)

目标 `D:/datasets/waymo_motion_v1_1_0/validation/` 用于原始 shard，`D:/datasets/waymo_motion_v1_1_0/derived/<run-id>/` 用于派生 JSON。D 盘盘点时空闲约 109 GB。本轮未创建目标目录。直接由 Codex 写入该工作区外路径时，需要对应的文件系统授权。

## 用户完成登录后

1. 用 Google 账号在 [Waymo 官方入口](https://waymo.com/open/terms/) 登录并接受数据许可。确认已能在 [v1.1.0 官方 Scenario validation 目录](https://console.cloud.google.com/storage/browser/waymo_open_dataset_motion_v_1_1_0/uncompressed/scenario/validation) 看到对象。
2. 浏览器方式可只下载一个经确认存在的预选文件 `validation.tfrecord-00003-of-00150`，放入指定 validation 目录，再告知我已就绪。浏览器方式的 ingest 接受一个明确的官方对象 URI，记录本地大小和缺失的云端校验状态。
3. 如需按实际尺寸选取最小 shard，安装官方 Google Cloud CLI，在自己的终端运行 `gcloud auth login`，使用接受了许可的同一个账号。通过授权 CLI 获得完整列表后，再复制选中的一个对象。无需向 Codex 提供凭据、Cookie 或令牌。 [Google Cloud CLI 安装](https://docs.cloud.google.com/sdk/docs/install) · [登录命令](https://docs.cloud.google.com/sdk/gcloud/reference/auth/login)

在项目根目录，认证 CLI 路径使用以下命令。未经认证时保留 401/403 错误的原文。不要用通配符复制整套数据。

```powershell
$p = 'experiments/road_prior_research/motion_data_acquisition'
$py = 'D:/download_software/3anaconda/envs/scenario-dreamer/python.exe'
$target = 'D:/datasets/waymo_motion_v1_1_0/validation'
$glob = 'gs://waymo_open_dataset_motion_v_1_1_0/uncompressed/scenario/validation/validation.tfrecord-*-of-00150'
gcloud storage ls --json $glob | Set-Content -Encoding utf8 "$p/authorized_listing.json"
if ($LASTEXITCODE -ne 0) { throw 'Authorized listing failed' }
& $py "$p/womd_acquire.py" plan --listing "$p/authorized_listing.json" --output "$p/first_shard_plan.json"
if ($LASTEXITCODE -ne 0) { throw 'Shard selection failed' }
$plan = Get-Content -Raw "$p/first_shard_plan.json" | ConvertFrom-Json
New-Item -ItemType Directory -Force -Path $target | Out-Null
gcloud storage cp --no-clobber $plan.next_one.uri $target
if ($LASTEXITCODE -ne 0) { throw 'Download failed' }
& $py "$p/womd_acquire.py" ingest --plan "$p/first_shard_plan.json" --shards (Join-Path $target $plan.next_one.shard) --run-id pilot-01 --limit 128
```

浏览器方式将 ingest 的 `--plan ...` 换成 `--browser-source gs://waymo_open_dataset_motion_v_1_1_0/uncompressed/scenario/validation/validation.tfrecord-00003-of-00150`，用对应的本地文件路径。代码校验封存分片名单、TFRecord 记录 CRC 和 protobuf 类型，逐场保存哈希、覆盖和失败信息。如果首片可用样本不足 64，先报告实际覆盖再决定是否增加。

## v1.3.1 备选核查

官方发布说明新增 SDC paths，项目提取器依赖 `Scenario` 的 map、tracks 和动态字段。已编译的官方公开 Scenario 定义包含这些基础字段，没有公开的 `sdc_paths` 字段供此解析器读取。项目 `lane_conditioned` 输入是预处理并编码后的道路折线、车道潜变量与图等字段，原始 TFRecord 需先转换到这个接口。没有已授权的 v1.3.1 样本，所以版本实测、模型条件转换及与封存名单跨版本映射均未验证。本轮不切换。 [官方版本说明](https://waymo.com/open/download/) · [Waymax SDC paths 示例](https://github.com/waymo-research/waymax/blob/main/docs/notebooks/sdc_paths_demo.ipynb) · [Scenario Dreamer](https://github.com/princeton-computational-imaging/scenario-dreamer)
