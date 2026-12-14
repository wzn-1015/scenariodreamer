# Scenario Dreamer 实际模型与干预位置

![Scenario Dreamer 初始场景和 pilot 的张量路径](figures/architecture.png)

[可编辑 Mermaid 结构](#模型数据流) · [矢量 PDF](figures/architecture.pdf)

## 模型数据流

```mermaid
flowchart LR
    A["WOMD: 车道, 连接和轨迹"] --> B["64 m × 64 m 初始场景 PyG"]
    B --> C["AE 编码: 车道/车辆分别嵌入, L2L → L2A → A2A, L2Q"]
    C --> D["车辆、车道 posterior: μ, log σ²"]
    D --> E["缓存 μ 与 log σ², 训练扩散时采样并标准化"]
    E --> T["DiT: A2L → L2L → L2A → A2A"]
    N["场景类型、两类节点数、位置索引、高斯噪声"] --> T
    T --> S["100 步扩散采样, 反标准化 AE 潜变量"]
    S --> Z["固定 zL, 基于 zA 计算解码雅可比"]
    Z --> X["原始/目标/三车/保护/随机的车辆潜变量"]
    X --> F["官方 AE 解码: L2L → L2A → A2A, 2 个 block"]
    F --> G["车道点和连接, 车辆连续状态和类型"]
    G --> H["物理单位、静态评估和失败档案"]
```

## 张量、语义和梯度

- [WOMD 解析](../../data_processing/waymo/generate_waymo_dataset.py#L289)先解析车道几何和连接。[AE 预处理](../../datasets/waymo/dataset_autoencoder_waymo.py#L717)为片段两两编码 `none/pred/succ/left/right/self`；`pred` 表示边源为目的的前驱，官方路网重建用该方向。当车道经裁剪或分段，左右邻接可缺失。Waymo AE 的 lane type 数为 0，具体规则字段见[资料审计](PRIOR_EVIDENCE_zh.md)。
- [AE 编码器](../../nn_modules/autoencoder.py#L134)有车道与车辆各自的输入投影。Waymo 车道每段 20 个 XY，车辆输入含 7 状态和 3 类 one-hot，车道边输入含 6 类 one-hot。分别经过 L2L、L2A、A2A 和车道至 scene query，query 产生分区车道数量分布。AE 训练以 `μ + exp(logvar/2) ε` 采样；[缓存路径](../../models/scenario_dreamer_autoencoder.py#L118)保存编码统计/潜变量，扩散训练数据具体读取以 [WOMD LDM 数据加载](../../datasets/waymo/dataset_ldm_waymo.py)为准。
- 车辆 AE 潜变量为 `[Σ N_agent, 8]`，车道为 `[Σ N_lane, 24]`。dense 场景图内各模态完全连接，车道与车辆双部边单独存储。配置上限每场 30 agents 和 100 lanes；PyG 批次按节点拼接，场景不会互相传递消息。DiT 输入分别加长度一的轴，形状 `[Σ N, 1, d]`。
- [DiT](../../nn_modules/dit.py#L109)加入场景内节点索引、场景/地图标签、节点计数和扩散步条件。[DiT block](../../utils/dit_layers.py#L248)中的 A2L 使用反向 L2A 边更新车道，之后是 L2L、L2A、A2A。两个 factorized blocks 输出车辆和车道噪声。[扩散链](../../nn_modules/ldm.py#L127)用 100 步逐步更新、温度初始化车道并裁剪；官方 lane-conditioned/inpainting 路径可每步锁住相应条件张量。pilot 直接复用已反标准化的官方初始场景缓存。
- [AE 解码](../../nn_modules/autoencoder.py#L221)有两层 L2L → L2A → A2A，按车道特征更新 edge embedding。AE 没有车辆到车道逆向消息，固定车道 latent 和图时，车道点和连接在计算图上独立于车辆 latent；其次，A2A 会把单个车辆 latent 的修改传到其它车辆状态和类型 logits。解码输出是 `[Σ N_agent,7]`、`[Σ N_agent,3]`、`[Σ N_lane,20,2]` 以及 `[Σ E_lane,6]` 连通 logits。分类 argmax 和图重建在梯度之外。
- 本阶段模型权重全部冻结，`eval()` 关闭随机层。局部选中车辆的 `Δz` 是唯一求导变量。原有 [unnormalize_scene](../../utils/data_helpers.py#L379) 原地写入列并裁剪。新 [physical](../topology_relational_intervention/locality_pilot.py#L24) 用纯函数、同单位缩放保持 autograd，饱和分量的梯度可为零。图索引 offset 对 clone 操作，索引不可导。实际验收以重新解码的完整车辆状态、分类和地图张量为准，静态 JSD 固定 E0 车辆身份。地图类别/连接相等，连续原始输出按 float32 容差验证。保护区反传的方向导数与中心有限差分已逐场核验。
- [静态评估](../../utils/metrics_helpers.py#L774)用紧凑路网、路线长度、端点距离、拓扑 Fréchet 代理，以及车型过滤后的车辆 JSD、五圆碰撞和中心线距离。CtRL-Sim 是另一个行为模型，当前数据只有初始快照，无法用这条推理链评估动态后果。
