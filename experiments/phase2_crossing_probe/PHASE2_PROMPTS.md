# Phase 2 执行文档：冻结探针实验（给 GPT）

## 背景速览（GPT 执行前必读）

Phase 1 已完成三项分析（见 `experiments/phase1_conflict_embedding/`）：
- 覆盖率：88% 场景有新交叉边（跨分片 74%），新增交叉占车道对 6.3-7.2%
- 架构：lane_conn 为 [E,6] one-hot 全连接有向边表，解码器边向量 [E,64] 重建边类型
- 文献：novelty 定位在 "(t1,t2) 弧长参数化交叉关系穿过潜瓶颈的几何一致性"

Phase 2 核心问题（一个实验回答）：

> **官方 AE 的潜变量里到底含不含车道交叉信息？**
> 若含，显式嵌入的价值是"可控/可查询"；若不含，显式嵌入是必要的。

三条对照路径，同一评估集上比较：
1. **冻结探针**：冻结官方 AE，在解码器边向量上加二元交叉头 + 弧长回归头，只训新头
2. **重算基线**：不解码边类型，直接从解码器重建的车道折线上用几何算法重算交叉
3. **上界参考**：从原始（真值）车道折线重算交叉（应为接近完美，验证评估管线正确性）

任何一条失败都要先修管线再谈结论。

---

## Task 2.1：交叉标签提取管线

### 给 GPT 的 Prompt

```
为 Scenario Dreamer 的 Waymo 缓存场景生成车道交叉标签。

仓库根目录: D:/scenario-dreamer
Python 环境: 仓库自带 scenario-dreamer 环境（之前实验均用它）

## 输入数据
缓存目录: D:/scenario-dreamer/scenario_dreamer_ae_preprocess_waymo/train/
每个 pkl 是一个场景，关键键：
- road_points: [L, 20, 2] 车道折线（num_points_per_lane=20）
- edge_index_lane_to_lane: [2, E] 有向边表, E = L*L（全连接含自环）
- road_connection_types: [E, 6] one-hot，类别顺序 none=0, pred=1, succ=2, left=3, right=4, self=5
- num_lanes: L

## 交叉检测算法
D:/scenario-dreamer/scripts/analyze_conflict_points.py 已实现全部几何函数
（crossings、polyline、transverse、incident_rays、analyze_scene）。
这些函数已经过合成折线核验，直接复用，不要重写。

## 要做的事
写 scripts/build_crossing_labels.py：
1. 逐场景加载 pkl，用 analyze_scene 的逻辑得到交叉列表
   （每个交叉: lane_a, lane_b, x, y, t1, t2，t 为归一化弧长 [0,1]）
2. 把交叉对齐到边表：edge (i,j) 的标签
   - cross[i,j] = 1 若车道 i 与 j 存在内部横穿交叉（双向任一向），否则 0
   - t1[i,j], t2[i,j] = 沿 i、j 各自的归一化弧长（注意有向边约定：
     (i,j) 记录 i 视角的 t_i 与 j 视角的 t_j；(j,i) 边要交换 t1/t2）
   - 同一对车道多交点时：取按 (t1+t2) 最接近 (1,1) 的那个交叉，
     并记 multipoint[i,j] = 交点数（供后续分析）
3. 输出到 D:/scenario-dreamer/experiments/phase2_crossing_probe/labels/
   每场景一个 npz：cross[E], t1[E], t2[E], multipoint[E], 以及场景元信息
   （文件名、num_lanes、edge_index 副本、lg_type）
4. 只处理 lg_type == 0（未分区）场景，跳过分区场景并记录跳过数

## 场景选择（训练/评估分片隔离）
- 评估集：固定 seed 47，从 50 个不同训练分片各取 1 个未分区场景
  （排除 Phase 1 主样本用过的 50 个场景，即 lexicographic_prefix 那批；
   场景清单见 experiments/phase1_conflict_embedding/coverage.json 的
   one_per_source_shard cohort，直接读它的文件清单）
- 训练集：与评估集源分片完全不相交的分片中，取足够多的未分区场景
  （先做 500 个，脚本要支持 --limit 参数以后扩到 2048）
- 划分信息写入 labels/split.json（train/eval 文件清单 + 分片号）

## 自检（必须通过才算完成）
- 评估集 50 场景的正边率应约 6-8%（正边 = cross 为 1 的边 / 全部边）
- 随机抽 5 个场景：cross 为 1 的边，其 t1/t2 与 analyze_scene 输出一致
- 反向边 (j,i) 的 t1/t2 是 (i,j) 的交换
- E 恰好等于 num_lanes 的平方

## 输出
1. scripts/build_crossing_labels.py（可带 --limit、--split 参数）
2. labels/ 下 550 个左右的 npz + split.json
3. labels/summary.json：正边率、多交点对数、每场景交叉数分布
```

---

## Task 2.2：冻结探针实现与训练

### 给 GPT 的 Prompt

```
在冻结的 Scenario Dreamer 官方自编码器上加"交叉探针"头并训练。

仓库: D:/scenario-dreamer

## 模型
官方 AE checkpoint 在 D:/scenario-dreamer/checkpoints/ 下
（找 scenario_dreamer_autoencoder 相关的 .ckpt，用官方 EMA/最优权重）。
模型代码: nn_modules/autoencoder.py。

关键数据流（已核实）：
- 编码器: agent/lane 输入 → 分解注意力 → 车道 μ/logvar [L,24]
- 解码器: 潜变量 → decoder_transformer_blocks → 车道节点 [L,512]
- 边重建: 端点各投影 [E,64]，拼接 [E,128] → Linear → 边向量 [E,64]
  （nn_modules/autoencoder.py 约 L177-178 和 L266-268）
- 现有输出头 pred_lane_conn: ResidualMLP(64 → lane_conn_attr)

## 探针设计（严格冻结原模型）
1. 加载官方 checkpoint，requires_grad_(False) 全部参数，设 .eval() 模式
2. 在解码器边向量 [E,64] 上加两个新头（新参数，可训练）：
   - probe_binary = ResidualMLP(64, 64, n_hidden=1, output_dim=1)  → 交叉 logit
   - probe_arc = ResidualMLP(64, 64, n_hidden=1, output_dim=2)     → (t1,t2)
     （弧长头只在 cross=1 的边上回归；cross=0 的边上该输出被掩码）
3. 前向：真值车道/车辆输入编码器 → 采样潜变量（训练时用重参数化，
   评估时用 μ）→ 解码 → 取解码器边向量 → 两个探针头
4. 损失：BCE(binary logit, cross) 全边 + 0.5 * L1(arc 预测, 真值 t) 仅正边
   （权重 0.5 是初始值，训练脚本里做成超参）
5. 只训练探针头参数。优化器 AdamW lr 1e-3，cosine 衰减，
   batch 按 PyG DataLoader（复用仓库 AE 训练的 dataloader 逻辑）

## 训练数据
Task 2.1 生成的标签 + 原缓存场景（探针输入用官方 AE 的正常编码流程，
需要 agent/lane 原始输入——标签 npz 里的场景路径直接指向原 pkl）。
先训练集 500 场景，最多 50 epoch，每 epoch 在评估集上算指标，存最优。

## 评估指标（每 epoch + 最终报告）
在同一评估集（50 场景，分片隔离）上：
1. 探针路径：
   - PR-AUC（二元交叉，按边）
   - F1（扫阈值取最优，同时报告 0.5 固定阈值的值）
   - 弧长 MAE：正边上 |t_pred - t_true| 的均值，t1/t2 分别报告
2. 重算基线（同一评估集）：
   - 用解码器重建的车道折线（不是真值折线）跑 crossings 检测
   - 与真值标签比，同样报 PR-AUC / F1
   - 位置误差：重建折线上交点 vs 真值折线上交点的欧氏距离中位数
3. 上界参考（真值折线重算 vs 标签，应 ~100%，否则修管线）

## 输出
1. experiments/phase2_crossing_probe/probe_model.py（模型+训练）
2. experiments/phase2_crossing_probe/run_probe.ps1（一键运行）
3. experiments/phase2_crossing_probe/RESULTS.md：
   - 三条路径的指标表（探针 / 重算基线 / 上界）
   - 每场景的探针预测分布（正边率 vs 真值正边率）
   - 失败案例：探针 FP 最多的 5 个场景，列出具体边
4. 训练日志 + 最优 checkpoint 存 probe_checkpoints/

## 集成陷阱（Phase 1 架构分析已指出，务必处理）
- 梯度必须拦截在原 AE 之外（验证：训练一个 step 后官方权重哈希不变）
- 边向量提取处要与标签的边顺序逐一对齐（用 edge_index 对齐，不靠位置）
- 评估用 μ 不用采样，避免评估噪声
- lane_conn 重建头照常输出但不用（冻结模型，仅确认解码过程无损）
```

---

## Task 2.3：结果解读与决策（探针跑完后）

### 给 GPT 的 Prompt（等 Task 2.2 的 RESULTS.md 出来后再执行）

```
读 experiments/phase2_crossing_probe/RESULTS.md，按以下决策树写
experiments/phase2_crossing_probe/DECISION.md：

## 判据
设 探针F1 = P, 重算F1 = R（同一评估集）

情形 1：P ≥ 0.8 且 R ≥ 0.8
  潜变量已充分携带交叉信息，且重建折线也能算出来。
  → 显式嵌入的价值只剩"可控/可查询/可作 LDM 条件"。
  → Phase 3 主线：不训 AE，直接把交叉检测接到生成输出上，
    做交叉条件化的 LDM 采样（inpainting/CFG），碰撞率实验提前。

情形 2：P ≥ 0.8 且 R < 0.8
  潜变量含信息但折线重建丢了几何 → 弧长头是从潜变量直接读出的
  "捷径"，这本身就是发现：AE 重建指标好 ≠ 交互几何保真。
  → 论文可直接用这个对照做核心证据，Phase 3 做条件化生成。

情形 3：P < 0.8 且 R < 0.8
  瓶颈丢掉了交叉信息 → 显式嵌入是必要的。
  → Phase 2b：按 Phase 1 架构文档的方案 B 完整版
    （编码端 [cross,t1,t2] 融合 + 弧长监督）微调 AE，
    先 2048 场景 micro-tune，车道质量指标不得退化超 2%。

情形 4：P < 0.8 且 R ≥ 0.8
  折线能算但潜边向量读不出 → 检查探针容量/训练量
  （加大隐藏层、训练到 2048 场景再判），大概率是探针欠拟合，
  不是结论。重跑后仍如此才按情形 3 处理。

## DECISION.md 必须包含
1. 落在哪个情形，证据（指标表引用）
2. 该情形意味着的论文故事一句话
3. Phase 3 的具体实验清单（含场景量、种子、对照）
4. 需要用户/导师确认的决策点
```

---

## 执行顺序与验收

| 顺序 | 任务 | 验收标准 |
|---|---|---|
| 1 | Task 2.1 标签管线 | 评估集正边率 6-8%，自检 4 项全过 |
| 2 | Task 2.2 探针训练 | 官方权重哈希不变；三路径指标表齐全 |
| 3 | Task 2.3 决策文档 | 情形判定 + Phase 3 清单 |

全部完成后把三个输出（summary.json、RESULTS.md、DECISION.md）给我评审，再定 Phase 3。

## 重要约束（每轮都适用）
- 只用既有 Python 环境，从 D:\scenario-dreamer 打开项目
- 训练/评估分片严格隔离（split.json 固定后不得改动）
- 每次只引入一个新因素，改动前的代码与配置留 SHA-256 备份
- 所有指标报告均值 + 场景级重采样的 95% 区间（沿用 merge_event_control 的口径）
