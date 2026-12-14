# L2O道路空间先验替换（第二轮）

按用户要求，仅替换**解码器**FAB的车道→对象交互：

`原L2L → 道路空间先验引导的 A + S*A → 原对象间注意力 → 原边更新`

## 模块与训练

- L2L、对象间注意力、边更新、编码器、最终输出头：保留原结构与官方权重并冻结。
- L2L输出的512维车道特征压缩为8维；专用粗车道头预测20个二维中心线点。
- 在64×64栅格双线性投影8维特征、覆盖度、方向x/y，得到11通道道路栅格。
- 小型深浅卷积分支提取地图特征；通道均值池化、3×3卷积、Sigmoid生成空间先验。
- 专用粗车辆位置头预测当前对象的二维查询位置，双线性采样先验。
- 按 `A_new=A+S*A` 更新对象表示；保留L2O槽位原有FFN，再进入原对象间注意力。
- 不使用真实坐标或真实地图作为该替换模块的前向输入。粗坐标头通过训练集坐标辅助损失学习；主重建损失不经采样位置回传。
- 对照组只微调原L2O；替换组训练地图分支、粗位置头和L2O槽位FFN。其余权重冻结。

这是地图先验公式的迁移实现，未实现MapDiffuser完整的教师/学生、扩散蒸馏或MASR。
已有数据提供车道几何及拓扑特征，不将不存在的实虚线或优先权信息声称为输入。

## 第一轮诊断与本轮隔离

第一轮直接把原模型最终输出头用于中间特征，实测粗车辆查询位置大量超出FOV。
第一轮代码、模型和结果保留在相邻的 `road_prior_l2o` 目录。

本轮用专用粗位置头修正该问题，同时增加训练预算。它不再与第一轮直接比较指标：
本轮测试集按固定SHA256排序取官方测试场景第257—512个，与第一轮测试集无重叠。
训练1024场景、验证128场景；测试256场景。按原始场景分组，每场景只取一个非分区帧。

两组均使用seed=0/1/2、1000步、batch=4、AdamW lr=1e-4。训练批次顺序相同，
只根据验证集agent归一化L1+类型交叉熵选择检查点，包含第0步原始权重候选。
训练及评估使用冻结编码器的后验均值；这是重建诊断，不是扩散生成质量或闭环安全评测。

## 运行

```powershell
& D:\download_software\3anaconda\envs\scenario-dreamer\python.exe -u experiments\road_prior_l2o_v2\study.py
& D:\download_software\3anaconda\envs\scenario-dreamer\python.exe -u experiments\road_prior_l2o_v2\audit.py
& D:\download_software\3anaconda\envs\scenario-dreamer\python.exe experiments\road_prior_l2o\finalize_report.py experiments\road_prior_l2o_v2
```

结果：`RESULTS.md`、`comparison.csv`、`results.json`；逐场景数据、检查点与训练历史位于各seed目录。
`verification.json`检查权重冻结、无目标坐标泄漏、批量场景独立性、场景划分、原权重哈希与原源码。

位置/朝向/速度和中心线距离只统计真实类别为车辆的对象，按场景等权汇总。
超过1.5m中心线距离比例只是诊断代理，不能等同真实道路越界率或法规违反率。
