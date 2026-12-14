# 实测运动的速度来源与采样敏感性

用 56 段六城 AV2 录像的首个 2.4 秒实测窗，比较数据集速度字段与相邻位置差分得到的速率。角速度独立比较 100 ms 与 200 ms 航向差分。目标车的记录内绝对差如下，三列均按录像取分位数。

| 指标 | 中位数 | 第 90 百分位 | 第 95 百分位 |
|---|---:|---:|---:|
| 平均速度（m/s） | 0.104 | 0.338 | 0.399 |
| 绝对加速度 P95（m/s²） | 0.314 | 1.893 | 3.040 |
| 绝对急动度 P95（m/s³） | 0.911 | 5.160 | 8.569 |
| 绝对角速度 P95（rad/s） | 0.00125 | 0.00675 | 0.01160 |

差异同时包含原始速度估计与差分时间位置变化，不能用作独立传感器误差估计。两种运动分析仍能回答候选与参考之间的相对误差是否依赖提取方法。Waymo Sim Agents 分别评估线性与角速度、加速度，也单独计算交互及道路特征。[真实轨迹计算](recorded_kinematic_convention.json) · [Waymo 特征说明](https://colab.research.google.com/github/waymo-research/waymo-open-dataset/blob/master/tutorial/tutorial_sim_agents.ipynb)

## 同一时间窗的闭环对照

对每条录像使用相同的接触前起止帧。正值代表候选的实测运动误差更大。表中统计切换速度来源前后，误差方向从改善变为恶化或反向的录像数，忽略绝对值在数值容差内的差异。角速度在两种闭环计算中都取同一航向字段。

| 候选与参考 | 共同窗 | 平均速度翻转 | 加速度 P95 翻转 | 急动度 P95 翻转 |
|---|---:|---:|---:|---:|
| 连续车身与平面筛选，六城 AV2 | 49 | 2 | 6 | 8 |
| 平面筛选与平面距离，另 65 条 AV2，IDM | 52 | 1 | 4 | 4 |
| 平面筛选与平面距离，同 65 条 AV2，GPUDrive | 50 | 0 | 5 | 5 |

所有这些配对的四项误差差值中位数在两种速度计算下都为零。中位数不展示少数录像的变化方向，尤其是急动度。公式敏感性和接触导致的窗口缺失同时影响真实性结论。[六城位置差分](rounds/continuous_footprint_seed15/common_prefix_motion_factors_position.json) · [IDM 位置差分](../av2_crossing_confirmatory/rounds/seed16/common_prefix_motion_factors_position.json) · [GPUDrive 位置差分](../av2_crossing_confirmatory/rounds/seed16_gpudrive/common_prefix_motion_factors_position.json)
