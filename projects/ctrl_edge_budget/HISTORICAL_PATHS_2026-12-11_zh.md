# 冻结 CtRL-Sim · 历史消息边迭代

## 开发样本和对照

上一轮 22 个窗口中无交汇边。本轮从同一 AV2 开发缓存中剔除上一轮全部 24 个 ID，以第 45 帧及更早的记录、相对位置/速度、朝向与地图关系分层。首次使用较严格的恒速交汇代理扫描 700 个样本，仅找到 1 个交汇，保留失败日志。第二版在查看任何模型结果前将交汇代理放宽至 4 秒内预计最近点小于 8 m、夹角余弦绝对值小于 0.8、当前距离小于 38 m。它选出的是潜在交汇，分层规定和扫描上限见 manifest。共扫描 783 个，冻结交汇、并线、跟驰各 8 个。每类首个用于冒烟，正式读数各 7 个，共 21 个，20 个全程可见。两批场景零重叠。

全部 GPU 运行保持同一个 CtRL-Sim 检查点。每个评估帧读取记录状态和历史动作，固定 RTG。第 45 帧先定排名，第 50–59 帧读数。整车遮蔽移除该车辆的输入信息。直接边仅屏蔽选中源车历史 token 到焦点车辆 query 的解码自注意力，保留车辆输入、同帧状态和间接路径。等距离控制使用未入选车辆组成的近距离匹配两车；反向控制在同一车辆集合屏蔽相反方向。验证空边掩码等价、未来前缀不改变早期 logits、掩码只命中指定源、目标和严格更早的 token。

## 第一轮 · 保留边和切断边

| 主要对照 | 1 秒 ADE m | 动作 NLL | 晚窗相对全车动作 JSD |
| --- | ---: | ---: | ---: |
| 全车 | 0.1795 | 2.1370 | 0 |
| 最近两车 | 0.1827 | 2.1476 | 0.011150 |
| 整车遮蔽排名留两车 | 0.2016 | 2.1241 | 0.010752 |
| 直接历史边排名留两车 | 0.1963 | 2.1343 | 0.010252 |
| 两种排名的共识留两车 | 0.1970 | 2.1268 | 0.009533 |
| 遮蔽高排名的源车 | 0.1777 | 2.1275 | 0.002101 |
| 切断高排名的直接入边 | 0.1811 | 2.1382 | 0.001289 |
| 切断距离匹配入边 | 0.1852 | 2.1369 | 0.000313 |
| 切断反向边 | 0.1811 | 2.1371 | 0.000011 |
| 切断几何代理标注的边 | 0.1787 | 2.1298 | 0.000635 |

早期直接边排名预测晚期同类边影响的平均 Spearman 为 0.571，早期整车遮蔽为 0.256。两者差 0.314，2,000 次按场景配对重采样的点态 95% 区间 [0.141, 0.494]。同一算子跨窗本来就可能比换算子更一致，因此这是干预目标的匹配证据。整车和直接边的早期排名 Spearman 为 0.421，前两位重合 57.1%。高排名入边切断的晚窗 JSD 为距离匹配对照的 4.1 倍，差区间 [+0.000331, +0.001744]。几何代理边相对距离控制也增大了 JSD，差区间 [+0.000025, +0.000715]，但 NLL 区间跨零。保留直接边归因作机制诊断，整车遮蔽留两车继续作为似然基线。当前没有证据把直接边排序升级为预测方法。

## 第二轮 · 抑制策略与校准对照

使用 GPU 已缓存的原生和单边切断 logits。所有边混合固定 50%，按历史 7 步记录动作选择边，可使用绝对响应、带符号的 NLL 收益、两个历史半窗均改善，或再限制为几何代理边。历史开始与结束都早于评估窗。

- 原生 NLL 2.13702，最大绝对影响边混合为 2.12973，差点态区间 [−0.02174, +0.00367]；ADE 从 0.17951 到 0.18183 m。
- 带符号、双半窗稳定、带几何边的稳定混合 NLL 分别为 2.14001、2.13956、2.13660。稳定子集分别触发 17 场、几何稳定 7 场，触发数减少未兑现为可靠收益。
- 增加普通历史温度与逐帧等熵温度对照。NLL 分别为 2.17977、2.13704。边混合相对等熵温度的区间仍跨零 [−0.02154, +0.00402]。等熵对照只使用边混合的预测熵，无评估真值参与匹配。放弃现有历史边抑制用于改进预测，保留熵对照用于后续诊断。

## 第三轮 · 状态、动作和 RTG 分路

固定同样的两条源车入边，GPU 只计算新增消融。切断全部历史角色的 JSD 为 0.001289。只切历史状态为 0.000394，只切历史动作 0.000362，只切历史 RTG 0.000040。同帧状态边切断为 0.000025。状态减动作的区间跨零，状态减 RTG 的区间为 [+0.000197, +0.000544]。边按历史干预选出，同帧状态比较条件于这批入边。历史编码有状态与动作两条直接通路，不能用 JSD 的和推断各角色的中介比例。固定的名义 RTG 边信号不能推广到变化的私有意图或收益设定。

## 第四轮 · 解码器层定位

固定同一对源车、token 角色和历史限制，用 PyTorch 前置 hook 只在指定层改变掩码，校验所有层挂载时复现原全层消融。切断第 1–2 层（按 1 起算）的 JSD 为 0.000226，第 3–4 层为 0.001352，配对差区间 [+0.000337, +0.002264]。逐层 JSD 依次为 0.000032、0.000220、0.000591、0.000601。后半层切断的 ADE 比前半层高约 0.0050 m，差区间 [+0.00096, +0.00982]。NLL 差区间跨零。后半层切断 JSD 略大于全层切断，作用不能按层相加。最末单层切断 NLL 点估计为 2.12757、ADE 为 0.18127 m，保留为探索性观察。当前结果支持保留后半层作为机制复核位置。

## 第五轮 · 实际采用只保留两条的晚层历史图

固定候选车辆输入、地图、同帧和其他层，只有目标车的晚层历史状态/动作按两条源车边预算过滤。此处预算是焦点车直接历史消息源数量，稠密注意力实现无法据此宣称提速。用最近、早窗边影响和几何关系定义同预算候选，并增加全角色或全层约束对照。

| 方案 | ADE m | 动作 NLL | 晚窗 JSD |
| --- | ---: | ---: | ---: |
| 全车原生 | 0.17951 | 2.13702 | 0 |
| 最近两条边，晚层状态＋动作 | 0.17961 | 2.13328 | 0.002343 |
| 影响最高两条边，晚层状态＋动作 | 0.19154 | 2.14158 | 0.002010 |
| 几何关系两条边，晚层状态＋动作 | 0.19387 | 2.14576 | 0.002997 |
| 影响最高两条边，晚层所有角色 | 0.19046 | 2.13433 | 0.002624 |
| 影响最高两条边，全层状态＋动作 | 0.18418 | 2.13823 | 0.002699 |

影响最高两条边相对最近两条边的 ADE 差区间 [−0.00084, +0.02785] m，NLL 差区间 [−0.00542, +0.02399]。因此停止把历史边敏感度直接用于硬选边。保留最近邻晚层两边作为后续图压缩对照。

## 第六轮 · 反事实和几何一致时才使用图

复用已完成路径预测，以两种排名的重合数决定何时使用晚层图，其他场景使用原生全车。至少一辆重合时，覆盖 15/21，NLL 2.13665、ADE 0.18445 m；两辆全重合时，覆盖 6/21，NLL 2.14069、ADE 0.18445 m。前一门槛相对原生的 NLL 差 95% 区间为 [−0.01303, +0.01147]。这两个既定门槛的探索回放均未改善轨迹误差。现阶段停止此一致性规则；图归因的跨时间机制证据与图压缩或质量优化分别处理。后续可以在新增开发数据上对边估计使用更强的对照，如保持车辆身份的历史动作反事实、分层输入域变化、角色专用小参数残差。首先要求在冻结的最近邻和全车基线上出现稳定收益，再打开既有确认范围。 [Selective Classification](https://arxiv.org/abs/1705.08500)

## 近期文献如何改变研究路线

1. **从输入归因进到路径机制。** You Mostly Walk Alone 与 Beyond Accuracy 已用遮蔽分析模型对邻车的依赖，ACDC 已系统化计算图边的模型内部干预。因此本轮贡献范围是冻结交通政策的跨时间、跨干预算子响应差异。后续实验应在记录反应丰富的独立开发窗上检验，并考虑源车个体、源车 pair 和反向通路之间的重叠。 [You Mostly Walk Alone](https://arxiv.org/abs/2110.05304) · [Beyond Accuracy](https://beyond-accuracy.github.io/) · [ACDC](https://arxiv.org/abs/2304.14997)
2. **从通用边权改向针对角色的图。** CRiTIC 与 VectorWorld 已用关系门控，Scene Transformer 已用掩码表达条件预测。与这些方法区分的可检验点是先测历史状态、历史动作的信息传输，再按角色分配稀疏边预算，验证相同计算量下能否迁移到新场景，而不是继续调一个覆盖所有 token 的权重。 [CRiTIC](https://arxiv.org/html/2410.07191) · [VectorWorld](https://arxiv.org/html/2603.17652v1) · [Scene Transformer](https://arxiv.org/abs/2106.08417)
3. **用结果证伪统计增益。** MotionLM 和 Trajeglish 已支持带历史多车 token 的动作预测；温度校准是通用概率基线。边分支应同时达到固定预算的轨迹指标与适当评分改善、胜出同熵对照，才值得发展成方法。目前只有模型机制信号。 [MotionLM](https://openaccess.thecvf.com/content/ICCV2023/papers/Seff_MotionLM_Multi-Agent_Motion_Forecasting_as_Language_Modeling_ICCV_2023_paper.pdf) · [Trajeglish](https://arxiv.org/abs/2312.04535) · [温度校准](https://arxiv.org/abs/1706.04599)

## 命令与结果

```powershell
$p = 'projects/ctrl_edge_budget/experiment'
$base = "$p/experiment_results"
$py = 'D:/download_software/3anaconda/envs/scenario-dreamer/python.exe'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = '1'
& 'D:/download_software/3anaconda/python.exe' -u "$p/code/pack_typed.py" --scan-limit 1700 --per-type 8 --previous "$base/av2_development/manifest.json" --output "$base/typed_av2_r2"
& $py -u "$p/code/path_audit.py" --input "$base/typed_av2_r2" --output "$base/path_smoke" --quota 1
& $py -u "$p/code/path_audit.py" --input "$base/typed_av2_r2" --output "$base/path_validation" --skip 1
& $py -u "$p/code/path_calibration.py" --input "$base/typed_av2_r2" --cache "$base/path_validation" --output "$base/path_calibration"
& $py -u "$p/code/path_token_roles.py" --input "$base/typed_av2_r2" --cache "$base/path_validation" --output "$base/path_token_roles"
& $py -u "$p/code/path_entropy_control.py" --cache "$base/path_validation" --output "$base/path_entropy_control"
& $py -u "$p/code/path_layers.py" --input "$base/typed_av2_r2" --cache "$base/path_validation" --output "$base/path_layers"
& $py -u "$p/code/path_sparse_roles.py" --input "$base/typed_av2_r2" --cache "$base/path_validation" --output "$base/path_sparse_roles"
& $py -u "$p/code/path_selective.py" --cache "$base/path_validation" --scored "$base/path_sparse_roles" --output "$base/path_selective"
```

本机 RTX 4060。正式历史边干预 26.2 秒，PyTorch 峰值 132.4 MiB；角色消融 13.3 秒，峰值 127.7 MiB；层消融 13.9 秒，峰值 100.8 MiB。概率校准与温度对照使用同一 GPU 输出缓存，无重复推理。各轮保留代码、哈希、配置、按场景预测及日志。闭环和确认集保持暂停。

[直接边三线表](experiment/experiment_results/path_validation/three_line_table.html) · [校准三线表](experiment/experiment_results/path_calibration/three_line_table.html) · [角色三线表](experiment/experiment_results/path_token_roles/three_line_table.html) · [温度对照三线表](experiment/experiment_results/path_entropy_control/three_line_table.html) · [层定位三线表](experiment/experiment_results/path_layers/three_line_table.html) · [晚层图三线表](experiment/experiment_results/path_sparse_roles/three_line_table.html) · [选择与回退三线表](experiment/experiment_results/path_selective/three_line_table.html)
