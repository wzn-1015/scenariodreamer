# 固定 CtRL-Sim · 研究记录

历史动作边、后验几何和新批次回退复测的最新结果见 [动作读出研究记录](ACTION_READOUT_2026-12-11_zh.md)。

最新一轮机制诊断、校准负结果、角色与层定位见 [历史注意力边迭代](HISTORICAL_PATHS_2026-12-11_zh.md)。

## 2026-12-11 · 构想和试验协议

- 查验 VectorWorld、CCDiff、FJMP、CRiTIC、Beyond Accuracy、CaFe 和 CounterScene。逐车遮蔽、关系图和稀疏选车已有先例。本轮检验历史影响迁移和固定选车后的注意力偏置。
- 本机 Waymo CtRL-Sim 预处理目录缺少可直接读的完整连续记录。本轮选择 AV2 forecast_validation 开发缓存。按稳定哈希选择 24 个合格记录，前 2 个冒烟，其余 22 个开发评估。冻结发布的 Waymo CtRL-Sim，车辆用共同的 4.5 × 1.8 m 代理尺寸。数据源、筛选与哈希随产物保存。
- 第 45 帧冻结选车，第 50 至 59 帧逐步预测并使用记录后继作计分。所有组固定焦点车、AV 和地图，稀疏组保留 2 辆候选车。全车为模型容量和视野内全部候选。每步输入记录状态和历史动作，RTG 固定为名义无碰撞档。
- 图依据同车道/后继、相邻车道、相对速度投影的短时交汇构造。先测图选车，再在相同选车上对焦点查询和邻车 token 的注意力加对数边权。真实和乱序边都用相同预算。以零偏置查验原生 logits，同时检查两锚点的短前缀与完整窗口相等。
- 保留图主分支的条件为相对原始反事实与等预算乱序对照均有一致的 ADE/NLL 改善，中心线超阈率、加速度超阈率和轨迹分布代价维持在原方案水平。单项探索性改善用于继续诊断。
- 根据 AI-Scientist 技能的构想、初验和消融阶段工作。该项目使用已安装的技能说明和本地解释器。并行文献检查已完成，GPU 实验共享同一检查点及队列。

## 运行与核验

原版尝试在冒烟中发现官方 k-disks 词表反序列化为 Python list，固定转为 NumPy 后通过两个冒烟场景。此后其余 22 个场景无重叠执行，逐场景检查词表、模型和输入摘要，模型无训练步骤。短前缀和完整输入在第 45、50 帧的 logits 在记录容差内一致。注意力零偏置与基准一致。成功版本保留独立日志。GPU 为 RTX 4060 Laptop，启动前约 1.19 GiB 已使用，无其他 Python 作业。正式一期约 21.1 秒，PyTorch 峰值分配 99.7 MiB。二期约 15.5 秒，峰值 86.8 MiB。

24 个记录窗口来自开发缓存的 58 个候选，28 个因上下文不足、6 个因缺少有效焦点车或 AV 记录而跳过。正式 22 个中，21 个焦点车在整个读数窗口处于固定模型视野，一例只可见 2/10 步。主表保留完整队列，另复核完全可见组。离线运动指标用 10 个独立预测的 k-disks 局部动作积分出 1 秒轨迹，期间模型始终读记录状态。NLL 使用同一词表把记录后继离散化。地图可行性统计车心是否离开 AV2 可行驶多边形，中心线和 6 m/s² 阈值也同时报告。道路边界、尺寸和动力学结论以这些测量口径为限。

## 首轮结果与选择

| 方案 | 1 s ADE m ↓ | FDE m ↓ | 动作 NLL ↓ | 加速度 W1 m/s² ↓ | >6 m/s² % ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全候选 | 0.3252 | 0.6358 | 1.7074 | 1.3173 | 2.60 |
| 最近两车 | 0.3608 | 0.7203 | 1.8087 | 1.2051 | 2.60 |
| 历史位移最大两车 | 0.3041 | 0.6569 | 1.9128 | 1.5554 | 3.25 |
| 单车遮蔽反事实排名 | 0.3609 | 0.7175 | 1.7312 | 1.2381 | 2.60 |
| 关系加权排名 | 0.3609 | 0.7175 | 1.7346 | 1.2381 | 2.60 |
| 距离分组乱序关系排名 | 0.3609 | 0.7175 | 1.7352 | 1.2381 | 2.60 |
| 冻结解码器真实注意力边 | 0.3635 | 0.7168 | 1.7872 | 1.2160 | 2.60 |
| 冻结解码器乱序注意力边 | 0.3592 | 0.7103 | 1.7917 | 1.2109 | 2.60 |

反事实排名相对最近邻改善 NLL 0.0775，按场景配对 2,000 次重采样的点态 95% 区间为 [−0.1650, −0.0140]。ADE 差区间 [−0.0044, +0.0041] m。反事实排名相对最大位移的 NLL 差区间为 [−0.4463, −0.0068]。全样本中最大位移组 ADE 最低，但完全可见子集上排序逆转，反事实、全车和最大位移组分别为 0.1987、0.1956、0.2051 m。完全可见组的反事实及最近邻 NLL 分别为 1.7296、1.7711。全体方法与真值的可行驶多边形外中心步比例均为 0；这批短轨迹的边界指标没有区分度。

第 45 → 50 帧，反事实排名的平均 Spearman 为 0.470，前两名平均重合率 54.5%，平均每场 10.77 辆候选。237 条候选中，离散规则识别 18 条跟驰、15 条相邻车道，无满足规则的交汇，204 条落入其他。相邻边平均 JSD 0.000424，跟驰 0.000207，其他 0.000234。最高历史敏感度的例子为场景 084821a4-ed8e-400f-b25e-18a3d96fd4c9 内相邻车 19204，JSD 0.002415。场景 11e7cf9e-40e7-4781-97ac-2f40a2c68693 的车 20161 从早锚点 0.001262 增至晚锚点 0.003588，表明影响随上下文变化。这些是固定模型对输入遮蔽的响应。

关系排名仅改变一个场景的无序选车集合，另有一次只改变顺序。真实注意力边相对同选车原生注意力 NLL 上升 0.0526，95% 区间 [+0.00045, +0.1502]，与乱序注意力相比区间跨零。保留全车为参考，最近邻和最大位移为简单基线、反事实排序为优先似然基线。当前离散关系加权和注意力边偏置保留作负消融。

## 二期 · 两车联合选边

首轮真实图使用不足，追加不同的关系机制：从历史单车敏感度前五名枚举两车组合，最小化同一早帧相对全车动作分布的 JSD。图分支在相同候选组合上加入两辆源车的冗余代价。方向相近、空间距离较小且速度接近的源车，其冗余代价更大。最后在同一晚窗口比较真实代价、去代价和置乱代价，复用首轮对照。

联合 JSD 相对单车排序的单步 MAE 差为 −0.00131 m，探索性配对 95% 区间 [−0.00237, −0.00022]，加速度 W1 改善约 0.0494 m/s²，ADE 与 NLL 区间跨零。加入关系代价只改变一场的选车，ADE 与无边代价完全相同（0.3590 m），且未胜过乱序点估计 0.3574 m。联合 JSD 可保留为替代搜索基线，本轮停止推动冗余图代价。

## 文献边界与下一道检验

- VectorWorld 已用相对边特征做注意力加性偏置和 value 门控，[FJMP](https://arxiv.org/abs/2211.16197) 已学习有向影响者图，[CRiTIC](https://arxiv.org/html/2410.07191) 已按稀疏图约束注意力，[CounterScene](https://arxiv.org/html/2603.21104) 已引入冲突关系和重要车辆排序。 [VectorWorld](https://arxiv.org/html/2603.17652v1) · [CCDiff](https://arxiv.org/html/2412.17920)
- 遮蔽归因已有先例，固定行动与改变其他上下文的配对检验也见于 CaFe。当前较清晰的论文问题是**边是否能在跨时间、跨可观测干预下稳定保留有效交互信息**。下一阶段在单独开发域预先登记交汇、跟驰和并线覆盖，时间锚点和背景动作都有固定对照。将早期关系边在“整车遮蔽”与“保留车辆身份、只屏蔽一条历史消息边”两类扰动间交叉验证。与距离匹配乱序及纯模型敏感度等预算比较。当前 22 个开发窗中没有触发交汇边，暂缓提出通用图方法或 ICCV 性能主张。 [Beyond Accuracy](https://beyond-accuracy.github.io/) · [CaFe](https://arxiv.org/html/2611.22855)

## 命令与产物

```powershell
$p = 'projects/ctrl_edge_budget/experiment'
$py = 'D:/download_software/3anaconda/envs/scenario-dreamer/python.exe'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = '1'
& 'D:/download_software/3anaconda/python.exe' -u "$p/code/pack_av2.py" --scenes 24 --output "$p/experiment_results/av2_development"
& $py -u "$p/code/audit.py" --input "$p/experiment_results/av2_development" --output "$p/experiment_results/smoke_r2" --limit 2
& $py -u "$p/code/audit.py" --input "$p/experiment_results/av2_development" --output "$p/experiment_results/development" --skip 2
& $py -u "$p/code/pair_graph.py" --input "$p/experiment_results/av2_development" --baseline "$p/experiment_results/development" --output "$p/experiment_results/pair_graph"
& $py -u "$p/code/visibility_report.py" --baseline "$p/experiment_results/development" --pair "$p/experiment_results/pair_graph"
```

[主表](experiment/experiment_results/development/three_line_table.html) · [主表精确值和区间](experiment/experiment_results/development/completion.json) · [联合两车表](experiment/experiment_results/pair_graph/three_line_table.html) · [地图可行性与完全可见子集](experiment/experiment_results/pair_graph/visibility_three_line_table.html) · [22 个场景 GPU 日志](experiment/development.log) · [二期日志](experiment/pair_graph.log)

## 跨步动作后验

两个独立开发队列共 81 个有效场景。逐步几何校准加因果运动先验满足预定的离线点估计门槛。等预算乱序与 token 持续性控制否定了将更大耦合收益归因于物理转移代价的解释。 [实验研究记录](SEQUENCE_POSTERIOR_2026-12-11_zh.md)

后续运动事件分层显示，物理耦合在动态宏平均 NLL 优于距离匹配对照，未超过纯持续性。加速组单独信号未通过校正。停止将当前耦合作为方法贡献，保留纯持续性作强基线。 [运动事件报告](experiment/experiment_results/sequence_event_stratification_v2/event_stratified_report_zh.md)
