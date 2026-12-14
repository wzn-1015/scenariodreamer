# WOMD 与官方地图条件接口

WOMD v1.1.0 是项目默认输入版本。原始 Scenario protobuf 需要独立适配器转换为官方的 Waymo AE 图，再由冻结 AE 生成官方 `lane_conditioned` 入口所需的缓存字段。已用实际分片通过这条路径。正式模型入口接收裁剪后的中心线和车道关系的低维表示。道路边界、标线语义、人行横道、停止线和动态信号没有对应的边界或语义条件通道。 [版本配置](../../../cfgs/config.yaml) · [官方原始格式处理](../../../data_processing/waymo/generate_waymo_dataset.py) · [适配实现](smoke.py)

| 步骤 | 本轮验证的接口 |
|---|---|
| 中心线 | 原始 XY，车行道类别过滤，调用官方图压缩、ego 变换、64 m 视野裁剪。按距离最多取 100 条，每条重采样为 20 个二维点。 |
| 车道关系 | 入口和出口转换为前驱、后继，邻接转换为左、右关系。保留合法引用，复用官方紧凑图方法。AE 连接特征按目标、来源索引，与官方优先级一致。场景实际有 6 条折线，36 条有向边槽中包含左 4、右 4、自连 6、无连接 22。该裁剪没有前驱或后继正例。 |
| 车辆状态 | 当前帧 `valid=true`、有限状态、正长宽。应用官方距离排序、视野、最多 30 个对象和车道过滤。变化为 x、y、速度模、cos 航向、sin 航向、长、宽。XY、速度和尺寸用训练配置的 min/max。以当前帧的尺寸代替离线脚本从最终有效时刻读取的尺寸。 |
| 时间 | 原始 91 帧供来源核验。当前帧索引 10、1.00002 秒用于合成静态初态。生成接口无时间维度，本轮未生成运动序列。官方离线脚本能挑选不同时间片，本轮锁定当前帧。 |
| AE / DiT | AE 编码得到 `agent_mu` 和 `lane_mu` 等官方缓存字段。DiT 仅使用 `agent_mu.shape` 确定对象 token 数，真实当前状态值在官方加载器中用于确定 shape 和顺序，未挂入 DiT 的对象 latent 或类型槽。固定 21 个 token，随机初始化对象 latent。Nocturne 元数据标志为 0。原生 100 步扩散固定车道 latent。 |
| 解码 | 官方反归一化产生对象 XY、速度、朝向分量和尺寸，以及重建中心线。外部适配器对对象应用本场记录的 SE(2) 逆变换。 |

数值探针将当前对象输入前五列置零，`lane_mu` 最大差 (8.35\times10^{-7})。原生扩散前后车道 latent 逐元素相等。适配器只向模型提供静态图和当前帧切片，未来真车状态未传给 AE 或 DiT。真实完整轨迹仍可用于独立审计。 [AE 缓存](../../../models/scenario_dreamer_autoencoder.py) · [Waymo AE 数据集](../../../datasets/waymo/dataset_autoencoder_waymo.py) · [原生生成入口](../../../models/scenario_dreamer_ldm.py) · [扩散实现](../../../nn_modules/ldm.py) · [测量值](smoke_metrics.json)

使用项目既有节省内存的加载器严格还原发布大模型全部 `state_dict`，装载发布 EMA 与内嵌 AE，冻结梯度。运行前本地 AE 和 LDM 文件的 SHA-256 与历史发布文件登记匹配。单独的 AE 文件用于校验身份，推理走大模型内嵌 AE。 [加载器](../../rule_conflict_placement/baseline_loading.py) · [运行证据](smoke.log) · [权重校验](completion.json)
