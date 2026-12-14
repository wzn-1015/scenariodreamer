# k-disks 跨步动作后验｜2026-12-11

## 去留

- 保留 **k-disks 几何校准 + 因果运动先验**作为开发候选。两个独立开发集上，相对原生 CtRL-Sim 的 ADE、动作 NLL 和速度、加速度、转向速率 W1 点估计均下降。合并 ADE 下降 2.28 mm。相对仅做几何校准，合并 NLL 继续下降 0.01478 nat/token，ADE 差值的区间跨零。
- 停用**全窗 Viterbi**作为主解码器。首批 ADE 上升，复测速度和加速度 W1 上升。保留它和仅解码约束作为消融。完整轨迹似然仍可作为离线诊断。
- **保持边际的因果耦合**取得更大的离线增益。81 场景合并后，等预算乱序与纯 token 持续性对照在 ADE、NLL 和三项自然性 W1 的点估计均更优。将纯 token 持续性纳入后续强基线，放弃把这个耦合结果作为速度、加速度与航向先验的贡献。

## 数据、实现与核验

- 固定公开 CtRL-Sim checkpoint 和 384 个 10 Hz k-disks token。单步几何校准复用已冻结的 8 近邻角点核和 10% 混合。以 20 个已缓存且完整可见的旧开发窗口选择能量系数，首批选择 0.015，复测从首批协议读取该值。两个新的 AV2 开发队列各打包 45 个场景。首批 3 个独占窗口只用于冒烟，42 个进入正式检查，排除 2 个前驱步或计分期焦点车可见性不完整的窗口。第二批排除首批全部 45 个场景，45 个新窗口排除 4 个可见性不足窗口，得到 41 个。取样前已排除旧清单中的场景，逐场景核对打包哈希，评估全程保持离线。
- 逐步几何后验作为一元项。相邻 token 的速度差、对齐至同一车体坐标后的速度向量差及环绕航向增量差构成有界能量。向量差代表 0.1 s 离散加速度的一致性。全局版对全部 384 个 token 做前向/后向和精确 Viterbi，3 个时刻 × 3 个状态的穷举验证分区函数、边际和最优路径，零能量退化到逐步后验。仅解码对照与全局版使用完全相同的 Viterbi 路径，概率仍用几何后验。
- 因果版在每一帧读入上一段已观测位姿之差所确定的上一动作，随后逐行归一化并取动作众数。采集时在第一个场景核对截短前缀对同一帧 logits 的一致性。更改后续一元项时，首帧后验保持一致。ADE 以记录的首帧为起点积分预测动作，不将预测回喂模型。全局版的整窗一元项来自逐帧记录历史，因此联合 NLL 和平滑边际 NLL 属于固定发射的整窗离线分数。主表中的 `token_nll` 对全局后验行展示同一能量的因果伴随评分，`sequence_nll_per_token`、`offline_marginal_nll` 单独报告整窗分数。
- 耦合版对相邻几何边际使用 Sinkhorn 缩放，验证行和、列和以及后验条件行归一化。在首批乱序对照出现收敛误差后，保留失败日志，加上截除超额质量与秩一修正，单对重分配超过 2% 时拒绝输出。旧池 10 组扫描中没有达到所有门槛，按预设后备规则冻结 NLL 最优的强度 2.0、混合系数 0.4。计分首帧使用几何后验，之后用上一实测 token 条件化。打乱控制使用同一随机置换重排代价矩阵的行列。纯持续性控制使用同动态范围的对角偏好。两个控制沿用相同强度、混合和归一化。

## 三线表与指标

[81 场景主表](experiment/experiment_results/sequence_pooled/three_line_table.html) · [主表精确值与配对区间](experiment/experiment_results/sequence_pooled/completion.json) · [首批 40 场景](experiment/experiment_results/sequence_chain/three_line_table.html) · [独立复测 41 场景](experiment/experiment_results/sequence_chain_replication/three_line_table.html)

| 开发集 | 原生 ADE / NLL | 逐步校准 ADE / NLL | 全窗路径 ADE / 仅解码 NLL | 因果运动后验 ADE / NLL |
| --- | ---: | ---: | ---: | ---: |
| 40 | 0.205658 / 2.14520 | 0.205589 / 2.08883 | 0.206790 / 2.08883 | 0.204139 / 2.07360 |
| 41 | 0.192173 / 1.79382 | 0.189695 / 1.78506 | 0.189223 / 1.78506 | 0.189141 / 1.77071 |
| 81 | 0.198832 / 1.96734 | 0.197544 / 1.93507 | 0.197898 / 1.93507 | 0.196548 / 1.92029 |

合并的因果运动后验相对原生，速度 / 加速度 / 转向速率 W1 从 0.255778 / 1.046453 / 0.066906 降到 0.252451 / 1.038929 / 0.065359。场景配对 bootstrap 2,000 次，95% 区间为 ADE [−0.005125, −0.000078] m、NLL [−0.08119, −0.01725] nat/token。三个 W1 差值的区间分别是 [−0.00839, 0.00115] m/s、[−0.02924, 0.01540] m/s²、[−0.00291, −0.00038] rad/s。自然性门槛基于点估计，速度及加速度区间仍允许小幅回退。全局后验合并离线联合 NLL 为 1.917432 nat/token。相对逐步校准的增量 ADE 区间 [−0.00298, 0.00053] m。

[耦合合并三线表](experiment/experiment_results/sequence_coupling_pooled/three_line_table.html) · [耦合汇总及区间](experiment/experiment_results/sequence_coupling_pooled/completion.json) · [独立复测与两种因果控制](experiment/experiment_results/sequence_coupling_replication/three_line_table.html)

物理因果耦合、乱序因果耦合、纯 token 持续性的合并 ADE / NLL 分别为 0.130851 / 1.453831、0.125748 / 1.377343、0.126516 / 1.374444。物理代价相对纯持续性的 NLL 差为 +0.07939 nat/token，配对 95% 区间 [+0.03232, +0.12498]。两种控制相对物理代价的 ADE 差值区间均跨零。

## 命令、日志与恢复

PowerShell 从仓库根目录执行。首批与复测已完成。各目录的 `protocol.json` 保留场景、排除项、参数和内容哈希，`completion.json` 标记结束，每场落盘供中断恢复。

```powershell
$p = 'projects/ctrl_edge_budget/experiment'
$b = "$p/experiment_results"
$py = 'D:/download_software/3anaconda/envs/scenario-dreamer/python.exe'
$pack = 'D:/download_software/3anaconda/python.exe'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = '1'
$fit = @('--fit-input', "$b/typed_av2_r2", '--fit-cache', "$b/path_validation",
         '--frozen-calibration', "$b/action_posteriors/protocol.json")
$dev1 = @('--eval-input', "$b/sequence_av2_fresh", '--eval-cache', "$b/sequence_emissions")
$dev2 = @('--eval-input', "$b/sequence_av2_replication", '--eval-cache', "$b/sequence_replication_emissions")
& $pack -u "$p/code/pack_fresh.py" --exclude "$b/sequence_prior_exclusion.json" --output "$b/sequence_av2_fresh" --scenes 45
& $pack -u "$p/code/pack_fresh.py" --exclude "$b/sequence_replication_exclusion.json" --output "$b/sequence_av2_replication" --scenes 45
& $py -u "$p/code/sequence_collect.py" --input "$b/sequence_av2_fresh" --output "$b/sequence_smoke_emissions" --limit 3
& $py -u "$p/code/sequence_collect.py" --input "$b/sequence_av2_fresh" --output "$b/sequence_emissions" --skip 3
& $py -u "$p/code/sequence_collect.py" --input "$b/sequence_av2_replication" --output "$b/sequence_replication_emissions"
& $py -u "$p/code/sequence_chain.py" @fit @dev1 --output "$b/sequence_chain"
& $py -u "$p/code/sequence_chain.py" @fit @dev2 --frozen-sequence "$b/sequence_chain/protocol.json" --output "$b/sequence_chain_replication"
& $py -u "$p/code/sequence_coupling.py" @fit @dev1 --output "$b/sequence_coupling_rounded"
& $py -u "$p/code/sequence_coupling.py" @fit @dev1 --frozen-coupling "$b/sequence_coupling_rounded/protocol.json" --reuse-pilot --output "$b/sequence_coupling_controls"
& $py -u "$p/code/sequence_coupling.py" @fit @dev2 --frozen-coupling "$b/sequence_coupling_rounded/protocol.json" --output "$b/sequence_coupling_replication"
& $py -u "$p/code/sequence_pool.py" --initial "$b/sequence_chain" --replication "$b/sequence_chain_replication" --output "$b/sequence_pooled"
& $py -u "$p/code/sequence_pool.py" --coupling --initial "$b/sequence_coupling_controls" --replication "$b/sequence_coupling_replication" --output "$b/sequence_coupling_pooled"
```

RTX 4060 Laptop 实验前可用显存约 6.6 GiB，无 Python GPU 任务。首批正式 logits 采集 11.31 秒，复测 12.24 秒。模型采集 PyTorch 峰值分配 86.82 MiB。全局后验分别运行 4.87 和 2.44 秒，约 12.2 MiB。首批可行耦合及复测分别运行 7.13 和 6.18 秒，约 32 MiB。

[首批打包](experiment/pack_sequence.log) · [复测打包](experiment/pack_sequence_replication.log) · [冒烟采集](experiment/sequence_smoke_emissions.log) · [首批采集](experiment/sequence_emissions.log) · [复测采集](experiment/sequence_replication_emissions.log) · [全局首批](experiment/sequence_chain.log) · [全局复测](experiment/sequence_chain_replication.log) · [耦合数值失败](experiment/sequence_coupling.log) · [修复后首批](experiment/sequence_coupling_rounded.log) · [耦合复测](experiment/sequence_coupling_replication.log) · [首批补对照](experiment/sequence_coupling_controls.log)

## 文献定位与下一步

离散动作建模已有 Trajeglish 和 MotionLM，序列归一化已有线性链 CRF 工作，保持边际的配对缩放已有最优传输工作。本轮证据支持将持续性作为强控制。下一道开发检验是按事先登记的加速、制动、转向事件分层，在相同历史信息下让物理先验与纯持续性正面对比，并加入距离匹配的上一动作控制，防止直行或低速占比把持续性收益误读为关系或物理增益。 [Trajeglish](https://arxiv.org/abs/2312.04535) · [MotionLM](https://arxiv.org/abs/2309.16534) · [CRF 综述](https://www.research.ed.ac.uk/files/10482724/crftut_fnt.pdf) · [Sinkhorn](https://papers.neurips.cc/paper_files/paper/2013/hash/af21d0c97db2e27e13572cbf59eb343d-Abstract.html) · [边际修正](https://arxiv.org/abs/1705.09634)
