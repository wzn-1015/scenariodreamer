# 固定种子数值可重复性审计

指定场景 `5faaff19560ec92a` 第 10 帧，种子 `261213`，完成 6 次带完整元数据的原生推理追踪。原始设置与独立确定性设置各运行 3 次，各包含两次同进程和一次新进程。6 次均通过预设 (10^{-4}) m 容差及车辆 ID、车道分配、交叠车对、场景交叠、逐车跨线判定的一致性检查。相对于旧冒烟归档，最大 XY 差 **2.203×10⁻⁵ m**。新追踪之间最大 XY 差 **2.365×10⁻⁵ m**。两类比较中最大的总交叠面积绝对差分别为 **3.211×10⁻⁵** 和 **4.406×10⁻⁵ m²**，均未改变判定。 [完整误差、首次差异与判定](logs/trace_comparison.json)

| 阶段 | 检查结果 |
|---|---|
| 原始记录、地图与对象输入 | 重算原始 TFRecord Scenario payload SHA-256，与逐场清单一致。各次地图几何、关系、对象条件、归一化 AE 输入和边索引完全一致。 |
| AE 首个差异 | 原生同进程最大差首先见于 `agent_mu`，最大绝对差 7.15×10⁻⁷，平均绝对差 1.71×10⁻⁷，相对 L2 差 3.47×10⁻⁷。供 DiT 使用的 `lane_mu` 最大差 1.13×10⁻⁶。 |
| 进一步定位 | 单独加载原 checkpoint 内嵌 AE 并在注意力模块加观测钩子。块 0 的车道对车道注意力首先在 message 或 aggregate 输出出现差异，分别达 4.77×10⁻⁷ 和 9.54×10⁻⁷。关闭 TF32 后仍能观察到聚合差异，开启 PyTorch deterministic algorithms 的隔离探针中消失。证据定位到 GPU 图注意力的分组归约路径，未定位到独一 CUDA 内核。 |
| 随机源与 DiT | Python、NumPy、Torch CPU 与 CUDA 的固定种子状态在采样前匹配。用指纹验证并展开 Python 和 NumPy 的完整状态，逐次 NPZ 直接保存 Torch CPU/CUDA 状态。检查原生代码仅使用全局 Torch RNG，未传独立 Generator。初始噪声及 100 步中记录的逐步噪声一致。条件/无条件 DiT 张量及后验样本逐步存档。 |
| 解码、物理单位及车身 | 最终 latent、decoder 归一化张量、反归一化输出、世界坐标和 OBB 角点均记录。3 次确定性完整追踪的所有保存张量逐值相同。 |

独立诊断在 Python 启动前设 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，启用 deterministic algorithms，关闭 TF32 与 cuDNN benchmark。生产候选执行仍用原生设置。环境细节和 SDPA 标志在逐次记录中，项目注意力使用 PyG MessagePassing。首次完整追踪的张量保存成功后，环境元数据探针遇到当前 Torch 没有 cuDNN-SDPA 旗标 API。保留该次 NPZ 和报错，再使用兼容探针完成 6 次可直接对照的追踪。 [逐算子定位](logs/ae_operator_localization.json) · [原生环境与逐步键](logs/native_a1.json) · [确定性环境](logs/det_a1.json) · [完整 RNG 状态](logs/verified_global_rng.json) · [首个探针日志](logs/native_a.log)
