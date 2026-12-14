# 从道路拓扑生成有指定通过顺序的闭环汇入场景

当前续跑优先检查[指定车对碰撞研究](COLLISION_RESEARCH.md)，该文件记录碰撞与轨迹质量的评测、正在进行的配对复验及投稿证据。读取该文件后检查同一批次是否已有进程和已完成轨迹，再续跑缺失部分。以下顺序实验保留既有口径。

Scenario Dreamer 提供原始生成环境。另一组从本地已有的 Waymo Open Motion Dataset 官方预处理缓存读取原始道路与车辆初始快照。两组均由原始 IDM 控制自车，CtRL-Sim 按原始权重控制背景交通。引导组仅重选一辆背景车的动作。四个官方开发案例用于比较失败模式，Waymo 测试分片用于小规模跨来源验证。两组的指标各自汇总。

## 研究问题

同一车对、同一地图和同一初始状态能否支持两种可行汇入顺序。实验把汇入区放在两条有向支路的第一个共享路段， 用共享车道入口后 5 米处的计时门记录通过顺序与间隔。测试设置以 1.6 秒为间隔目标，有效时间窗口为 0.8 到 2.8 秒。自车保持运行其原始规划器，目标车只执行当前重新选择的一个动作，再根据新观测选下一步。近距跟车的旧试验见同级目录 `route_headway_pilot`。

| 对照组 | 目标与模型 |
|---|---|
| 原始 CtRL-Sim | 官方模型抽样，分别计两种顺序自然发生率 |
| 单步时距 | 根据单个候选动作产生的速度，估计能否按期到达计时门 |
| 多步时距 | 使用有限长度的沿路加速度序列，比较进度与期望到达时间 |
| 多车联合前瞻 | 继续使用同一模型与候选预算，预测两车分别沿各自支路前进，同时对周围车外推以惩罚预计空间重叠 |
| 车道分支补充候选 | 预筛前 128 个模型候选，保留原模型前 16 个，再从其余候选中按先验与支路匹配补 16 个，最后仍评估 32 个多车前瞻。记录原前 32 个动作全部不满足约束时，补充候选是否恢复了可行性 |
| 按汇入阶段选择性干预 | 加入共同汇入区的占用时间冲突，保留可行且无明显改进空间的模型原动作，进入共享段后优先保留原动作 |
| 平面最近车 | 保留多车前瞻打分，优先考虑初始平面距离最近的移动背景车。若它与两条候选支路都不匹配，则保留原始模型的采样。评测仍以预先指定的拓扑车对为目标 |

Waymo 队列使用带 `testing.tfrecord-` 前缀且属于非分区的样本，每个原始分片内的场景编号只取一次。只使用初始状态筛选两个独立上游支路。预期两车以当前速度在 1.2 到 6 秒内抵达共享车道，且两个预计到达时间相差至多 2.5 秒。转成仿真格式时，保留观测到的车辆状态，由有向道路图构造自车路线。因此这里测量的是在真实初态上的仿真，不涉及真实未来轨迹复现。初次扫描发现缓存目录混有 `validation.tfrecord-` 样本，实际测试清单按文件名前缀过滤。

## 相关工作和投稿证据

- SaFeR 已在可行动作内使用高概率 token 重采样，RKGRScen 已把道路关系和冲突点到达时间用于场景实例化。动作重排或 ETA 本身不足以构成贡献。[SaFeR](https://arxiv.org/abs/2603.04071) · [RKGRScen](https://www.mdpi.com/2624-8921/8/10/228)
- RiskFlow 和 One Diffusion Model, Two Roles 都用推理引导改变选定车辆的闭环行为。可比较的研究问题是，同一初态和指定车对下，要求相反通过顺序时，两种场景是否都能在不增加碰撞的前提下完成。应区分目标顺序带来的新成功、失去的成功，以及实际碰撞与偏离。[RiskFlow](https://arxiv.org/abs/2606.06423) · [One Diffusion Model, Two Roles](https://arxiv.org/abs/2609.04921)
- 如果实测能够稳定控制两种顺序，进一步验证候选的时空可达性是否能预报控制失败。正式实验需要预留独立地图与种子，加入同预算强基线与事件类型外推，按场景配对统计不确定性。当前缓存只有初态，无法计算 Waymo Sim Agents 基于真实轨迹的完整现实性总指标。[Waymo Open Sim Agents Challenge](https://waymo.com/research/the-waymo-open-sim-agents-challenge/)

## 运行和核验

从仓库根目录使用 Scenario Dreamer 环境执行。`rollout.py` 按场景、种子和方法保存独立轨迹。重跑时会跳过已经成功写入的轨迹。`evaluate.py` 从保存的真实仿真轨迹判定事件，不读取引导评分来代替事件结果。`report.py` 只比较请求方法均已完成的同场景同种子配对。

```powershell
python experiments/merge_event_control/rollout.py --scenes 10_4.pkl 15_7.pkl 2_2.pkl 5_10.pkl --arms original one_step multi_step multi_ahead envelope envelope_ahead
python experiments/merge_event_control/evaluate.py
python experiments/merge_event_control/report.py --arms original one_step multi_step multi_ahead envelope envelope_ahead

python experiments/merge_event_control/prepare_waymo.py
python experiments/merge_event_control/rollout.py --waymo --arms original one_step multi_step envelope envelope_ahead
python experiments/merge_event_control/evaluate.py --waymo
python experiments/merge_event_control/report.py --waymo --arms original one_step multi_step envelope envelope_ahead
```

`--fast-idm` 仅把 IDM 查询最近车道点的 Python 循环换成 NumPy 数组计算。对 `3_7.pkl` 和 `10_4.pkl` 以原始模型和相同种子重放，检查自车与背景车的逐帧状态、存在性及终止指标均完全一致。`--verify-idm` 可复查已经记录的原始轨迹。

选择消融对 10 个 Waymo 测试初态各运行一次。复验对联合前瞻和阶段选择性干预的两个顺序追加种子 1，种子 0 和 1 一起按场景配对统计。候选补充版与联合前瞻版使用相同场景、种子和最终预测预算，但候选集合变化也会改变随机扰动分配到具体 token 的对应关系。延用这一变体前应把随机扰动固定在词表 token 上，避免单次候选切换受到配对噪声影响。

```powershell
python experiments/merge_event_control/rollout.py --fast-idm --waymo --arms branch_proposals branch_proposals_ahead nearest phase phase_ahead
python experiments/merge_event_control/rollout.py --fast-idm --waymo --seeds 1 --arms original envelope envelope_ahead phase phase_ahead
python experiments/merge_event_control/evaluate.py --waymo
python experiments/merge_event_control/report.py --waymo --tag selection --arms original one_step multi_step envelope envelope_ahead branch_proposals branch_proposals_ahead nearest phase phase_ahead
python experiments/merge_event_control/report.py --waymo --tag replication --arms original envelope envelope_ahead phase phase_ahead
python experiments/merge_event_control/feasibility.py
```

## 首轮研究结论和续跑顺序

本轮完成了官方生成环境的 51 次回放和 Waymo 测试初态的 150 次回放。阶段选择、扩大候选与最近车消融均未建立有效汇入率上的优势。两种相反顺序都有效的复验结果为 0/20。后行的多车联合前瞻保住了基线的 6/20 个成功案例，自车碰撞从 2/20 降到 0/20，同时新增 2/20 个目标车与其他背景车碰撞。

先扩充有足够下游长度、且与该 10 个原始场景来源不重叠的验证队列。按只使用初态和车道图的规则登记每个场景，保留短图、单顺序可支持、两顺序均有支持的数量。`waymo_test/feasibility.json` 是回顾性诊断。它把原始组自车实际进门时刻当作已知，按 2.5 m/s² 加速度和 20 m/s 速度上限乐观估算另一辆车最快进门时间。16 个自车通过配对里，1 个满足最小领先时间。该估计忽略其他车辆，也不能用于出题前筛选，因为它使用了跑完才可获得的自车时刻。

下一阶段应先用初始地图和运动范围预测两个通过顺序是否有候选支持，再在独立验证集按固定种子进行配对。所有已选案例都应进入统计，另报任务可执行覆盖率和实际成功率。用原 CtRL-Sim 和现有最强联合前瞻作为对照，先核验路线截断、目标车与其他车碰撞，再判断是否值得训练路线条件化的动作分支。沿用候选重排时，把随机扰动固定到具体 token 后再做消融。

## 独立初态与显式时窗实验

`prepare_prospective.py` 准备新的 Waymo 原始测试快照。排除前一轮所有源分片，每个独立源场景只用一次。使用与上一轮相同的车道几何匹配规则，要求共享段下游可用长度至少 40 米。允许在同一快照中选另一个已有移动车辆作自车，记录原始索引，不修改观测车辆的坐标或速度。自车路线仍由地图拼接。筛选及所有预测均仅使用初态和地图，覆盖率按完整队列计。

`merge_timing.py` 对每个请求的角色顺序计算有限的可达性近似。匀速基线只估算当前速度对应的间隔。运动学基线枚举有界加减速的可通过时刻。道路时窗版再检查两条已知车道走廊内的短时空间冲突及近邻车辆。此结果是预测标签。独立评价使用同一初态的原始组、旧联合前瞻、显式时窗两种指定顺序回放，记录是否有任一指定方法成功生成。未观察到成功的场景仍可能存在未被这些方法发现的可执行动作。

生成方案的显式时窗版在同一每步 32 个候选预算内，用预测过门时刻直接优化时间间隔，并保留空间冲突代价。路线引导动作候选版保留前 16 个先验动作，再从全词表按跟踪支路的几何误差补 16 个候选，放宽后半部分的先验分数下限。昂贵的联合前瞻仍至多评估 32 个动作。对这两种版本，随机扰动固定到词表 token，先行和后行的同一个动作共享随机扰动。

- ECoSim 已在预训练交通模型上用行为条件迁移生成反事实回放。它的行为控制结果用于定位近邻工作，当前原型检验的是以指定汇入车对和通过顺序为条件的请求覆盖与实测完成率。[ECoSim](https://arxiv.org/abs/2607.00545)
- CTG 使用可微时序逻辑控制生成轨迹，已有车辆到达时刻和速度的可达性分析适用于有界纵向加速度。将到达时窗用于汇入控制有明确先例，目前可被检验的是初态推断与固定闭环生成器之间的预测落差，以及几何候选能否缩小落差。[CTG](https://arxiv.org/abs/2210.17366) · [到达可达性分析](https://chiuau.github.io/paper/Ty19Constant.pdf)
- CounterScene 已使用交互图和分阶段干预生成反事实闭环情景。本文档中的道路时窗只挖掘固定自车策略下指定车对的两种先后顺序，并报告初始可支持性。近似自车响应对每条目标车纵向轨迹分别求一次自车站距，评估该轨迹对自车过门时刻的潜在作用。[CounterScene](https://arxiv.org/abs/2603.21104)

加入自车响应的预测及动作版本分别称为 `ego_response` 和 `reactive`。预测用与原始 IDM 相同的基本距离与速度反馈形式，沿车道积分，周边车按短时匀速外推。旧队列上比较实际过门时刻与预测时刻，对照覆盖同一批实际过门且两方法都有预测的原始回合。动作版与显式时窗共用动作预算和 token 随机扰动，仅将自车预测改为随目标车候选变化。其回放仍用原始模拟器。独立队列的前三个预测保存在 `forecasts_pre_rollout.json`，第四个在仿真运行期间加入，输入仍只有初态与地图。

独立队列全量几何复核发现一个案例的下游延伸重复进入了自车上游已走的车道。已修改新样本筛选规则，禁止下游延伸重用任一上游支路。`repair_prospective.py` 在同一快照上重新选取无重复路线，核验仍为相同车对和共享车道，并保留原始随机种子键。该案例所有方法均重跑，旧清单、预测与轨迹均保留作审计。最终完整配对使用修正后的 `cohort_testing.json`。

```powershell
python experiments/merge_event_control/prepare_prospective.py
python experiments/merge_event_control/support_eval.py --prospective
python experiments/merge_event_control/rollout.py --prospective --fast-idm --arms original envelope envelope_ahead schedule schedule_ahead
python experiments/merge_event_control/evaluate.py --prospective
python experiments/merge_event_control/report.py --prospective --arms original envelope envelope_ahead schedule schedule_ahead
python experiments/merge_event_control/support_eval.py --prospective --score
```

本轮新增 195 次回放，其中旧队列 60 次，独立队列 135 次。独立队列最终汇总包含 14 个初态各 9 个方法，另 9 条带重复车道的旧回放仅保留作审计。筛过的独立原始组有 1/14 个疑似短路线截断。显式时窗与考虑自车响应的时窗后行均为 3/14，原始组为 1/14。两种时窗的后行组均有 1/14 自车碰撞和 1/14 目标车与无关车辆碰撞，原始组分别为 2/14 和 0/14。显式时窗先行组为 2/14，原始组与自车响应先行组均为 1/14。任何单一方法的双顺序成功均为 0/14。

在原始组实际过门且两个预测都给出时刻的样本上，近似自车响应在旧队列的时刻误差为 0.37 秒，匀速预测为 0.77 秒。独立队列误差分别为 0.54 秒和 0.69 秒。加入自车响应的先行支持预测覆盖 6/14，其中覆盖了固定比较中全部 3 个有先行成功的案例。匀速预测覆盖 4/14，覆盖其中 2 个案例。上述预测结果用于定位瓶颈，对最终控制性能的提升尚未建立。相关数据见 `waymo_prospective/RESULTS_simple_routes.md` 和 `waymo_prospective/support_metrics_track.json`。

## 周边车辆预测时域消融（2026-12-02）

固定修正后的14个独立场景和种子0，新增 `envelope_long_obstacles` 与 `envelope_long_obstacles_ahead`。唯一改动是旧联合前瞻的周边车匀速外推时域由1.2秒延长到3.2秒；候选集、32个候选预算和随机扰动保持原设置。复用42条原始及联合前瞻对照，新增28条轨迹。旧方法默认打分41组检查完全一致，运行前后地图、队列和对照轨迹的SHA-256相同。

后行目标成功由2/14变为2/14；自车碰撞由1/14变为1/14；目标车与背景车碰撞由1/14变为1/14。
先行目标成功由1/14变为2/14；自车碰撞由4/14变为3/14；目标车与背景车碰撞由0/14变为0/14。

双顺序成功：旧联合前瞻0/14，新版本1/14。完整配对指标见 `waymo_prospective/RESULTS_long_obstacles_simple_routes.md`，预登记、代码备份、校验及相对旧联合前瞻的变化见 `waymo_prospective/rounds/long_obstacles_seed0/`。该轮已完成，续跑应跳过已有新方法轨迹，每次仅登记一个新消融因素。

```powershell
python experiments/merge_event_control/rollout.py --prospective --fast-idm --seeds 0 --arms original envelope envelope_ahead envelope_long_obstacles envelope_long_obstacles_ahead
python experiments/merge_event_control/evaluate.py --prospective
python experiments/merge_event_control/report.py --prospective --simple-routes --tag long_obstacles --arms original envelope envelope_ahead envelope_long_obstacles envelope_long_obstacles_ahead
```
