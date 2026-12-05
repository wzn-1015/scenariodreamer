# Task 2 · Scenario Dreamer 车道关系数据流与改动成本

## 从 Waymo 到模型输出

设 L 为场景的车道数，E = L² 为含自环的有向全连接边数，E_m 为编码掩码保留的边数。首个真实缓存样例有 22 条车道、484 条有向边。Waymo 实际类别顺序为 `none=0, pred=1, succ=2, left=3, right=4, self=5`。类别映射在 dataset 方构造，缓存命中时直接读回已有标签。配置宽度来自数据 YAML，模型 YAML 引用它，`cfgs/config.py` 保存另一个枚举定义。[Waymo dataset 原始路径](../../datasets/waymo/dataset_autoencoder_waymo.py#L709) · [缓存路径](../../datasets/waymo/dataset_autoencoder_waymo.py#L619) · [one-hot helper](../../utils/data_helpers.py#L76) · [配置枚举](../../cfgs/config.py#L19) · [数据配置](../../cfgs/dataset/waymo_base.yaml#L11) · [模型配置](../../cfgs/model/waymo_autoencoder.yaml#L4)

```text
Waymo 地图中心线、前驱/后继、左邻/右邻
  → 裁剪、取样与定向关系矩阵
  → road_points [L,20,2]、edge_index [2,E]、one-hot [E,6]
  → 缓存 → PyG lane→lane.type.float() [E,6]
  → 同一 encoder_mask 得到 [2,E_m] 和 [E_m,6]
  → 编码关系 ResidualMLP [E_m,6] → [E_m,64]
  → 分解注意力，更新车道节点 [L,512] 和边 [E_m,64]
  → 车道 μ/logvar [L,24]、车辆 μ/logvar [N,8] → 潜变量
     ├─ LDM 归一化后在节点潜变量上学习与去噪
     └─ AE 重建或 LDM 去噪并反归一化后解码
  → 车道节点 [L,512] → 端点各 [E,64] → 拼接 [E,128]
  → Linear [E,64] → 解码注意力 [E,64]
  → pred_lane_conn logits [E,6] → argmax → one-hot [E,6]
  → 训练时 logits 和目标 one-hot [E,6] 做交叉熵，按场景取均值
```

车道注意力把边嵌入投影后加到源节点的 key/value，再用更新后的端点和旧边更新边向量。编码器读观测边标签，解码器从端点潜变量重建边。DiT 读边索引及节点潜变量，条件由时间步、地图与分区对应的场景类型、车辆和车道计数相加；补全路径由旧 AE 编码已知场景并归一化，生成输出将预测 one-hot 写回 PyG。AE 变化后应重新检查潜缓存、归一化和旧 DiT 的适配。[PyG 取值与掩码](../../utils/data_container.py#L53) · [编码/解码](../../nn_modules/autoencoder.py#L137) · [边注意力](../../utils/layers.py#L141) · [边更新](../../utils/layers.py#L254) · [损失](../../utils/losses.py#L31) · [DiT 条件](../../nn_modules/dit.py#L111) · [LDM 解码](../../models/scenario_dreamer_ldm.py#L129) · [LDM 补全](../../models/scenario_dreamer_ldm.py#L191)

## 方案 A 文件修改清单

追加 `crossing=6`，保持原索引。仅重标两个方向原本都为 `none` 的车道对。下表为实现估计。

| 文件与位置 | 类型 | 改动 | 行数 |
|---|---|---|---:|
| [cfgs/config.py:19](../../cfgs/config.py#L19)、[cfgs/dataset/waymo_base.yaml:11](../../cfgs/dataset/waymo_base.yaml#L11) | 修改 | 追加枚举、配置宽度与六维基线覆盖项 | 3–6 |
| [cfgs/model/waymo_autoencoder.yaml:4](../../cfgs/model/waymo_autoencoder.yaml#L4)、[cfgs/model/autoencoder.yaml:16](../../cfgs/model/autoencoder.yaml#L16) | 核对 | 插值带入新宽度；保留边隐藏维数 64 | 0 |
| [utils/data_helpers.py:76](../../utils/data_helpers.py#L76) | 修改 | 统一 Waymo 枚举并按模式构造标签 | 4–8 |
| [scripts/analyze_conflict_points.py:51](../../scripts/analyze_conflict_points.py#L51)、[Waymo dataset:619/717/842/926](../../datasets/waymo/dataset_autoencoder_waymo.py#L619) | 新增、修改 | 抽出几何函数；原始与旧缓存两路统一派生第七列，并处理缓存版本及四类评估切片 | 30–55 |
| [utils/data_container.py:53/80](../../utils/data_container.py#L53)、[nn_modules/autoencoder.py:47/214/294/373](../../nn_modules/autoencoder.py#L47)、[utils/losses.py:31](../../utils/losses.py#L31) | 核对、修改 | 维度随配置；更新固定形状说明与输入校验，保留掩码和交叉熵 | 4–9 |
| [nn_modules/dit.py:111](../../nn_modules/dit.py#L111)、[models/scenario_dreamer_ldm.py:36/129/204](../../models/scenario_dreamer_ldm.py#L36) | 新增、核对 | 增加独立 AE 权重迁移入口；DiT 架构可沿用 | 18–30 |
| [utils/viz.py:222](../../utils/viz.py#L222)、[utils/inpainting_helpers.py:149](../../utils/inpainting_helpers.py#L149)、[utils/sim_env_helpers.py:408/968](../../utils/sim_env_helpers.py#L408) | 修改 | 显式区分数据集与宽度，补全、回放和拼接保留正确标签 | 16–32 |
| **实现合计** | | **约 75–140 行**。另估 30–60 行回归检查 | |

## 方案比较

| 项目 | A · 七分类 | B · 六分类加独立几何属性 |
|---|---|---|
| 输入与合流 | `[E_m,7] → [E_m,64]` | 在相同边上附加 `[cross,t1,t2]` 及有效掩码，支路投影为 64 维，在第一个车道注意力块前与六类嵌入相加。预测交点的坐标为各车道上的归一化弧长 |
| 解码与损失 | `[E,7]`，仍用原分类交叉熵 | 原分类头照用。从解码边向量分出二元头，另做 BCE；弧长头可选，使用有效交点上的掩码回归。推理只读解码向量 |
| 旧模型 | 同尺寸权重复用，变宽的参数显式迁移。旧六维模式单独保留 | 冻结探针版只新增解码头，沿用旧 AE/LDM。完整版本启用编码融合后需重验潜变量，新增头加载与初始化单独处理 |
| 几何表达 | 类别直观；重叠关系和多交点无法直接表达 | 区分拓扑和几何，共存关系可标注；位置和多交点增加监督及张量约定 |
| 难度、预计时间 | 中等，约 1–2 工程日 | 冻结探针约 60–110 行实现和 25–50 行检查，中低难度，约 1 工程日。完整实现约 100–190 行和 40–80 行检查，中等偏高，约 2–3 工程日 |

时间为 Waymo 代码与集成验证估计，缓存重建和训练需另计。两种方案共用 64 维边注意力。推荐先做 **B 的冻结探针**，与原 AE 重建折线后计算交叉做同场景对照。再按相同划分比七分类 A 和完整 B，区分容量、显式几何输入及弧长监督的贡献。主测新增边 PR-AUC、F1、弧长误差和原六类重建；A 的原六类比较应先把第七类映射回 `none`。按源分片隔离训练和评估。[Phase 1 覆盖率](COVERAGE.md)

## 集成陷阱与核验

- `strict=False` 仍拒绝尺寸冲突。编码器主支路和残差支路都扩输入，解码末层扩权重与 bias。复制旧参数并将新增输入列置零可保留旧分数；迁移比较时应屏蔽第七 logit，避免改变旧 argmax。
- 按边索引对齐标签和掩码。训练排列重映射端点，边列顺序保留；反向边需交换 `t1/t2`。分区边界裁剪、同对多交点和二维立交投影应明确标注策略。正样本不足时保证位置损失有安全的空掩码行为。
- B 的冻结探针要拦截回传到原 AE 的梯度；端到端版本避免把真实交点喂给解码端。复验六维旧缓存、Waymo 分区和未分区样本、nuPlan 四类、保存重载、下游补全和导出。路由继续只用既有拓扑关系。
- 仓库的 `ResidualMLP` 与几何交叉熵已用合成边标签通过 CPU 6/7 维前向与反向检查。已复现四个参数的尺寸冲突，并验证显式迁移后的前六个 logits 与旧模块一致。真实 checkpoint、完整 AE/LDM 和端到端指标仍需验证。
