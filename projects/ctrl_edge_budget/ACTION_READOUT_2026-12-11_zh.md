# 历史动作边与动作后验解码 · 2026-12-11

## 样本和模型

继续固定 Waymo CtRL-Sim 权重，使用本地 RTX 4060。动作边数据来自新的 AV2 开发缓存，排除前轮所有正式、冒烟和已打包的旧窗。按历史关系选出交汇、并线、跟驰各 8 个，每类 1 个单独冒烟，其余各 7 个进入正式评估。正式 21 场都在 10 个评估帧内完全可见。第 45 帧确定排名，用第 50–59 帧的记录状态逐时预测，后续积分不反馈给模型。两批后续复测额外使用 24 个普通开发窗和 18 个按三类关系平衡的开发窗，双方及校准输入场景 ID 无交集。分层代理用于构成数据，未将几何推断事件当作人工标注。闭环与预登记确认集均未开启。

## 轮次一 · 只干预历史动作消息

固定全部车辆身份、位置、地图、历史状态和 RTG token。仅在后两层，改变焦点查询到背景车严格过去的动作 token 的注意力。留边组预算为两辆，原生全车、最近邻、按距离匹配的不同车辆集合构成对照。空掩码 logits 一致，改动位置逐 token 校验；早帧的短前缀与完整输入计算结果一致。

| 方法 | 1 秒 ADE（m） | 动作 NLL | 晚窗相对全车 JSD |
| --- | ---: | ---: | ---: |
| 全车原生 | 0.21269 | 2.01246 | 0 |
| 最近两条动作边 | 0.21392 | 2.02554 | 0.0008485 |
| 反事实影响最高两条 | 0.21367 | 2.02919 | 0.0006228 |
| 等预算距离匹配打乱 | 0.21393 | 2.02720 | 0.0011016 |
| 各车只保留最近 0.5 秒 | 0.21280 | 2.02318 | 0.0003624 |
| 切断全部背景动作边 | 0.21573 | 2.02932 | 0.0014156 |

反事实选边相对全车的 ADE 差区间 [0, +0.00254] m，NLL 差区间 [−0.00161, +0.04180]。与最近邻和距离匹配乱序均未出现 ADE/NLL 共同收益。保留动作边作为机制消融，停止将它用于改进预测。正式运行 17.4 秒，PyTorch 峰值 140.9 MiB。详见 [动作边三线表](experiment/experiment_results/action_edge_validation/three_line_table.html) 和 [配对结果](experiment/experiment_results/action_edge_validation/completion.json)。

## 轮次二 · 改测 k-disks 后验的局部几何

基于变换后的车辆四角均值距离，为每个动作模板构造 8 近邻概率核，将 10% 的质量（旧批次校准选定）转给几何相近的动作。对照同档温度、保持权重分布的打乱核、近期运动先验和错位运动先验。另用原生后验的代表 token 检查决策单独带来的差异。使用上一轮 21 个缓存窗仅用 NLL 选参数，同期动作边实验的 21 个新窗单独评估。该比较直接用已缓存 GPU logits，无重复主模型推理。

几何校准将 NLL 从 2.01246 降到 1.95990，差区间 [−0.15101, +0.01770]，相对打乱核的差区间 [−0.23649, −0.07264]。相同 argmax 下 ADE 为 0.21428 m，并未改善。近期运动先验相对错位先验的 NLL 差区间 [−0.02433, −0.00518]，相对原生的区间仍跨零。原生分布改为 token 代表动作把 ADE 点估计降到 0.19902 m，NLL 按构造一致。分别保留几何核和代表决策作组合候选，温度与打乱为对照。 [后验校准三线表](experiment/experiment_results/action_posteriors/three_line_table.html)

## 轮次三 · 概率与轨迹决策组合复测

保留原先的核与混合强度，增加两批无重叠开发窗。用固定种子从各步条件分布抽 128 条动作序列，积分为候选路径，在相同概率下分别比较 argmax、单 token 代表动作和轨迹级代表动作。逐帧动作分布条件于真实记录历史，采样积分是离线决策评估，非自反馈的联合闭环轨迹。两批合并的配对区间保留两批样本数。

| 42 场景合并 | 原生 argmax | 几何＋轨迹级代表 |
| --- | ---: | ---: |
| ADE（m） | 0.15834 | 0.14316 |
| FDE（m） | 0.24491 | 0.21767 |
| 动作 NLL | 1.76928 | 1.74311 |
| 加速度 W1（m/s²） | 0.77104 | 0.99721 |
| 航向角速度 W1（rad/s） | 0.04456 | 0.05585 |

两批 ADE/NLL 点估计均降低。合并 ADE 差区间 [−0.03363, +0.00263] m，NLL 差区间 [−0.07867, +0.01597]。加速度 W1 增量区间 [+0.11300, +0.34494]，航向角速度 W1 增量区间 [+0.00221, +0.02174]。现有轨迹级决策的质量代价超过晋级条件，保留为无约束参照。 [两批合并三线表](experiment/experiment_results/action_replication/three_line_table.html)

## 轮次四 · 运动惩罚与解码回退

为后验候选决策加加速度/角速度超历史区间的代价。先在旧 21 场景校准上筛选自然性 W1 双约束，再按 ADE 定惩罚系数，选中 0.025。在动作边新 21 场景上，几何后验加运动惩罚的 ADE 为 0.17992 m，NLL 为 1.95990，加速度 W1 为 1.04056，航向角速度 W1 为 0.07152。无惩罚几何轨迹代表的同口径 ADE 为 0.18593 m，加速度 W1 为 1.30988。惩罚减轻了漂移，距离原生加速度 W1 0.93883 仍有差距。几何后验保持固定，动作选择变化不会改变 NLL。 [运动惩罚三线表](experiment/experiment_results/action_kinematic_risk/three_line_table.html)

复用 42 场已有候选轨迹另测两个回退规则。如果候选轨迹的加速度和航向角速度 p95 都未超过原生轨迹，则采用几何轨迹代表，否则恢复原生代表轨迹，校准后验保持一致。严格规则应用 9/42，ADE 0.15618 m，NLL 1.74311，加速度 W1 0.76075、航向 W1 0.04412。允许历史运动阈值介入的规则应用 12/42，ADE 0.15758 m，加速度 W1 0.75954、航向 W1 0.04271。两种规则的 NLL 变化区间相同并跨零。严格规则在新批次读取预测前冻结，作为后续单分支的重复条件。 [42 场运动回退三线表](experiment/experiment_results/action_motion_guard/three_line_table.html)

## 轮次五 · 冻结回退后再测 32 个新场景

继续排除此前全部数据 ID，以同一个选定核和两个固定回退规则评估另一批 32 个完全可见开发窗。严格规则应用 7/32，历史规则应用 9/32。严格规则使加速度 W1 从 0.78567 降到 0.77181，航向 W1 从 0.05528 降到 0.05497，但 ADE 从 0.17723 m 到 0.17754 m，NLL 从 1.69428 到 1.70311。ADE 差区间 [−0.00352, +0.00444] m，NLL 差区间 [−0.02330, +0.03624]。无回退几何轨迹代表的 ADE 为 0.16672 m，加速度 W1 为 0.94281。严格回退在新数据上保持运动分布，却没有复制 ADE/NLL 同时降低的现象。停止此组合的晋级。它和原生、打乱核可供后续统一的序列密度估计实验使用。 [32 场新批次三线表](experiment/experiment_results/action_motion_guard_fresh/three_line_table.html)

## 文献与当前研究判断

- MotionLM 和 Trajeglish 已用离散动作历史与多车因果解码。CaFe 检验固定公开行为时隐藏意图信息的泄露。当前动作边负结果只约束固定 CtRL-Sim 的历史动作通路及此干预口径，未否定更广泛的交互信息。 [MotionLM](https://arxiv.org/abs/2309.16534) · [Trajeglish](https://arxiv.org/abs/2312.04535) · [CaFe](https://arxiv.org/html/2611.22855)
- CAT-K 已用接近真值的高概率动作改善训练期状态暴露，TraDiE 已将预测密度与指标相关的解码分开。本项目的具体检验是冻结发布模型、无额外密度训练的 k-disks 几何运输与风险决策。原生、打乱核和温度对照必须共同保留。 [CAT-K](https://arxiv.org/abs/2412.05334) · [TraDiE](https://arxiv.org/abs/2607.01133) · [温度校准](https://arxiv.org/abs/1706.04599)
- 保留几何核作为概率校准候选，保留来源明确的配对证据。后续更有区分度的方向是**将跨步运动一致性纳入动作序列后验本身**，而非只对最后的代表轨迹惩罚。可从冻结的有限状态平滑和轻量序列校准两个独立分支着手，并保留局部动作 NLL、轨迹能量分数和速度/加速度分布约束。能量分数用于衡量采样分布，代表轨迹只用于点预测指标。 [Proper Scoring Rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

## 复现入口

项目代码在 [experiment/code](experiment/code/)。按以下顺序在本地执行。两份排除清单和三个输入 manifest 均已保存，各下游脚本检查既有完成标记。GPU 日志在 [experiment](experiment/) 下。

```powershell
$p = 'projects/ctrl_edge_budget/experiment'
$b = "$p/experiment_results"
$py = 'D:/download_software/3anaconda/envs/scenario-dreamer/python.exe'
$dataPy = 'D:/download_software/3anaconda/python.exe'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = '1'
& $dataPy -u "$p/code/pack_typed.py" --scan-limit 2100 --per-type 8 --previous "$b/action_prior_exclusion.json" --output "$b/action_av2_development"
& $py -u "$p/code/action_edges.py" --input "$b/action_av2_development" --output "$b/action_edge_smoke" --quota 1
& $py -u "$p/code/action_edges.py" --input "$b/action_av2_development" --output "$b/action_edge_validation" --skip 1
& $py -u "$p/code/action_posteriors.py" --fit-input "$b/typed_av2_r2" --fit-cache "$b/path_validation" --eval-input "$b/action_av2_development" --eval-cache "$b/action_edge_validation" --output "$b/action_posteriors"
& $dataPy -u "$p/code/pack_fresh.py" --scenes 24 --exclude "$b/posterior_prior_exclusion.json" --output "$b/posterior_av2_fresh"
& $dataPy -u "$p/code/pack_typed.py" --scan-limit 2050 --per-type 6 --previous "$b/posterior_prior_exclusion.json" --output "$b/posterior_av2_v2"
& $py -u "$p/code/action_trajectory_risk.py" --input "$b/posterior_av2_fresh" --frozen-calibration "$b/action_posteriors/protocol.json" --output "$b/action_trajectory_risk"
& $py -u "$p/code/action_trajectory_risk.py" --input "$b/posterior_av2_v2" --frozen-calibration "$b/action_posteriors/protocol.json" --output "$b/action_trajectory_risk_balanced"
& $py "$p/code/action_replication_report.py" --general "$b/action_trajectory_risk" --balanced "$b/action_trajectory_risk_balanced" --output "$b/action_replication"
& $py -u "$p/code/action_kinematic_risk.py" --fit-input "$b/typed_av2_r2" --fit-cache "$b/path_validation" --eval-input "$b/action_av2_development" --eval-cache "$b/action_edge_validation" --frozen-calibration "$b/action_posteriors/protocol.json" --output "$b/action_kinematic_risk"
& $py -u "$p/code/action_motion_guard.py" --general-input "$b/posterior_av2_fresh" --general-cache "$b/action_trajectory_risk" --balanced-input "$b/posterior_av2_v2" --balanced-cache "$b/action_trajectory_risk_balanced" --output "$b/action_motion_guard"
& $dataPy -u "$p/code/pack_fresh.py" --scenes 32 --exclude "$b/guard_prior_exclusion.json" --output "$b/guard_av2_fresh"
& $py -u "$p/code/action_trajectory_risk.py" --input "$b/guard_av2_fresh" --frozen-calibration "$b/action_posteriors/protocol.json" --output "$b/action_trajectory_risk_guard_fresh"
& $py -u "$p/code/action_motion_guard.py" --general-input "$b/guard_av2_fresh" --general-cache "$b/action_trajectory_risk_guard_fresh" --output "$b/action_motion_guard_fresh"
```
