# 平面评分加走廊筛选的两种子低速外部对照

七个独立录像初态，各使用种子 12 和 13。方法按原初态、随机种子和目标车配对，推断按独立录像聚类。每帧平面评分及时间差对照均保持 32 个动作预算。加筛选版沿用相同平面评分，只剔除 0.4 秒后预测超出路线走廊的动作，如果没有动作可保留则回退。

| 方法 | 合格交叉碰撞 | 第三方碰撞 | 指定车曾离开走廊 |
|---|---:|---:|---:|
| 原版 | 0/14 | 4/14 | 3/14 |
| 平面距离 | 4/14 | 3/14 | 4/14 |
| 到达时间差 | 1/14 | 3/14 | 4/14 |
| 平面距离加走廊筛选 | 4/14 | 3/14 | 1/14 |

两个平面法都在 EP0_006 与 MA_004 各两个种子中发生合格接触，合格标签逐回放完全一致。相对原版的差为 +28.6 个百分点，录像重采样 95% 区间 0 至 +57.5。区间受录像数限制，14 是回放对数，独立录像数为 7。到达时间组的唯一合格事件是 MA_004 的种子 13。全程走廊偏离下降三次，接触前匹配长度的走廊偏离由 3/14 降至 1/14（−14.3 个百分点，区间 −42.9 至 0.0）。

在相对平面的 12 对接触前实测运动窗口中，急动度误差配对中位差为零（95% 区间 0 至 +0.83 m/s³）。另用 Lanelet2 车辆可行路面多边形的并集覆盖实测、平面和加筛选组的目标车车身。12 个共同窗口中，任一帧车身有超过 5% 面积未被地图车道覆盖的次数为实测 0、平面 2、加筛选 1。相对真实轨迹的平均未覆盖面积误差下降 2.12 个百分点（−6.36 至 0.0）。地图面积与指定路线走廊是不同观测，前者允许相邻车道，且无法判断行驶规则。

结果支持降低低速偏离并保住这批录像上的平面基线检出。两个平面版本在合格检出上持平，样本规模也不足以证明运动真实性非劣。

筛选在 6/14 条回放实际排除了候选，合计 52 个决策时刻。仅 1 个时刻没有可保留的候选并触发回退。9/14 条回放与平面组逐帧相同，涵盖全部 8 条从未剔除候选的回放。以上核查使用自车、背景车和可见性数组。

从仓库根目录按种子各执行冻结计划，随后对组合目录调用 `collision_evaluation.py`、`crossing_round_report.py`、`crossing_corridor_audit.py` 和 `av2_matched_motion_evaluation.py`。探索性的地图车身覆盖入口如下。

```powershell
python experiments/merge_event_control/crossing_road_coverage.py `
  --cohort experiments/merge_event_control/interaction_crossing_lower_speed/holdout `
  --round experiments/merge_event_control/interaction_crossing_lower_speed/holdout/rounds/planar_guard_seeds12_13 `
  --source datasets/interaction
```

[登记计划](plan.json) · [种子 12](../planar_guard_seed12/RESULTS.md) · [种子 13](../planar_guard_seed13/crossing_comparisons.json) · [碰撞](crossing_comparisons.json) · [接触前走廊](crossing_corridor_audit.json) · [真实运动](matched_real_motion.json) · [道路车身覆盖](road_footprint_coverage.json)
