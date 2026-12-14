# 现有实验核验

## 官方 50,000 场景与闭环归档

公开权重生成/推理复现采用 50,000 个生成场景和 50,000 个真实参考，50,000 个生成样本均有效，15 项静态指标落盘，静态评估耗时 733.344 s。官方五圆口径的碰撞车辆比例为 4.001156483%，间距 JSD 0.046427570。另有五组各 250 场景的已归档闭环结果，以及 IDM/RL 逐场景 CSV。50,000 场景归档作为全量背景参考，因样本不同不能从其点估计推断新方法相对效果。 [静态 JSON](../../runs/autodl_baseline/cloud-results/baseline_static_metrics.json) · [闭环 JSON](../../runs/autodl_baseline/cloud-results/official_closed_loop.json) · [闭环日志目录](../../runs/autodl_baseline/cloud-results)

## 共同 500 个已使用的静态开发生成源

四个实验目录的完成标记和日志尾部均确认训练种子 0、1、2、每组每个 checkpoint 500 个共同源、静态评估完成。来源协议明确鉴别同一扩散噪声与图边，且真实参考有名单。500 个源被反复分析，属于开发集。三种训练种子复用同一源队列，不能解释为 1,500 个独立样本。八项地图指标因车道输出冻结相同。此处碰撞率单位为百分比，JSD 为无量纲的官方输出缩放，横偏与车距计算沿用原评估。中心线距离单位 m，超 1.5 m 为中心线偏离比例。 [共享源码与权重协议](../road_prior_geometry/static_seed0/protocol.json) · [源清单](../road_prior_geometry/static_seed0/scene_manifest.json) · [真实参考清单](../road_prior_geometry/static_seed0/reference_manifest.json) · [指标源码](../../utils/metrics_helpers.py)

| 开发候选 | 中心线距离 m ↓ | 碰撞 % ↓ | 最近距离 JSD ↓ | 速度 JSD ↓ |
| --- | ---: | ---: | ---: | ---: |
| E0 官方 | 0.372351685 | 3.689738756 | 0.056033632 | 0.674010732 |
| E1 均值潜变量匹配微调对照 | 0.428057928 | 3.653828889 | 0.088749638 | 0.907171379 |
| 保留 L2A，几何门控 | 0.440164748 | 3.860310620 | 0.092993206 | 0.859963198 |
| 几何门控加道路损失 | 0.457192478 | 3.950085286 | 0.108282230 | 0.780745115 |
| 车辆残差替换 L2A | 1.963127842 | 14.417067778 | 0.504045619 | 4.361641539 |
| 同协议标量门控 | 0.426937818 | 3.635873956 | 0.090071091 | 0.875292050 |
| E1a 后验采样匹配微调对照 | 0.372301018 | 3.671783823 | 0.056005612 | 0.685018830 |
| 后验采样标量门控 | 0.372371708 | 3.671783823 | 0.056479934 | 0.679077110 |
| 均值微调权重 + 不活跃维遮蔽 | 0.428285332 | 3.626896490 | 0.087079420 | 0.913957107 |
| 均值微调权重 + 方差校准 | 0.423026228 | 3.564054224 | 0.083797482 | 1.006517472 |

- 几何门控与几何损失在道路和间距上双双弱于匹配微调对照。车辆残差替换大幅增加碰撞及中心线距离。当前方向停止。 [几何完成标记](../road_prior_geometry/completion.json) · [训练日志](../road_prior_geometry/training.log) · [评估日志](../road_prior_geometry/evaluation.log) · [几何精确结果](../road_prior_geometry/summary.json) · [几何三线表](../road_prior_geometry/three_line_table.html) · [替换精确结果](../road_prior_vehicle_residual/summary.json)
- 标量门控相对同批均值微调的中心线差 −0.001120109 m，2,000 次场景配对 Bootstrap 点态 95% CI [−0.001924411, −0.000313363]。相对 E0 增加 0.054586134 m，区间 [0.048668383, 0.060942234]。对匹配微调组的七项车辆指标区间全部跨零。源及 checkpoint 哈希已经在对照复用文件中登记。停止从旧门控中寻找主贡献。 [完成标记](../road_prior_scalar_matched/completion.json) · [评估日志](../road_prior_scalar_matched/evaluation.log) · [对照溯源](../road_prior_scalar_matched/control_provenance.json) · [精确结果](../road_prior_scalar_matched/summary.json) · [三线表](../road_prior_scalar_matched/three_line_table.html) · [道路区间](../road_prior_scalar_matched/road_paired_intervals.json) · [车辆区间](../road_prior_scalar_matched/agent_paired_intervals.json)
- 后验采样原结构和标量组恢复到接近官方静态结果。训练代码使用编码器真实 `logvar` 的重参数化，训练日志显示早停，因此保留相同后验分布及更新预算的对照价值。固定 1,000 步均值/后验各 3 种子的 `last.pt`、编号训练日志和结果已完成。其训练对照与未等步的响应漂移不可合并为机制因果证据。 [后验训练代码](../road_prior_posterior/train.py) · [训练日志](../road_prior_posterior/training.log) · [完成标记](../road_prior_posterior/completion.json) · [精确结果](../road_prior_posterior/summary.json) · [三线表](../road_prior_posterior/three_line_table.html) · [等步协议](../road_prior_research/equal_step_training/protocol.json) · [等步日志](../road_prior_research/equal_step_training.log)
- 潜变量预处理诊断明确遮蔽了第 1、6 维（零起算）。方差校准相对均值微调中心线差 −0.005031700 m，点态区间 [−0.009413657, −0.000608945]，速度 JSD 同时恶化约 0.09935；中心线距离仍较官方高 0.050674543 m。方向留作机制诊断。已有区间按三固定训练种子作点态估计。 [诊断配置](../road_prior_latent_calibration/preprocessing_protocol.json) · [评估日志](../road_prior_latent_calibration/evaluation.log) · [完成标记](../road_prior_latent_calibration/completion.json) · [精确结果](../road_prior_latent_calibration/summary.json) · [区间](../road_prior_latent_calibration/road_paired_intervals.json) · [三线表](../road_prior_latent_calibration/three_line_table.html)

## E2 道路几何和历史潜变量强对照

64 个生成校准验证源的既有配对结果包含 479 辆车，官方中心线均值 0.343880813 m。简单限幅投影可降至 0.268690496 m，但横偏 JSD 从 0.061985658 升到 0.164554163。选 `conditional_exact_spacing` 作为优先道路几何对照，中心线约 0.31485 m，差值的点态 95% CI [−0.035403568, −0.023764944]。分箱门控构造上保持最近邻 JSD，但连续 W1 从 0.591083846 增至 0.593658487 m。428 个候选位置接受 402 个，10 个分箱拒绝，16 个连续间距拒绝。旧潜变量位置读出达到约 0.31574 m，采用 5 步 Adam、逐车潜变量半径 0.08，并只将限幅后的目标位置合回原场景。研究全解码的背景保持时，须将其识别为输出合成对照，分别测量整个解码结果与合成结果。以上数字来自同一旧 64 队列。在其他队列比较时须使用同样的输入和参考重新读取对照。 [既有实验报告](../road_prior_research/LATERAL_RESEARCH_2026-12-11_zh.md) · [E2 配置](../road_prior_research/lateral_spacing_validation/protocol.json) · [E2 日志](../road_prior_research/lateral_spacing_validation.log) · [E2 完成及精确结果](../road_prior_research/lateral_spacing_validation/completion.json) · [E2 区间](../road_prior_research/lateral_spacing_validation/paired_intervals.json) · [E2 三线表](../road_prior_research/lateral_spacing_validation/three_line_table.html) · [旧潜变量代码](../road_prior_research/lateral_latent_readout.py)

## L2O v3 重建筛选

协议使用 4096 训练、128 验证、256 重建测试。学习组 seed 0 的验证归一状态 L1+分类损失 0.003192026，验证主对照最优 0.003094661，未满足 1% 改善扩种门槛。测试中心线距离官方 0.341476529 m，匹配控制 0.361051922 m，常数先验 0.362586434 m，学习先验 0.358776099 m。筛选停止在 seed 0，表中种子间标准差 0 反映单种子。任务是官方日志场景重建，无法评价生成分布。 [协议与配置](../road_prior_l2o_v3/README.md) · [划分](../road_prior_l2o_v3/manifest.json) · [筛选标记](../road_prior_l2o_v3/screening.json) · [精确结果](../road_prior_l2o_v3/comparison.csv) · [冻结验证](../road_prior_l2o_v3/verification.json)

## CtRL-Sim 动作干预归档

两个 AV2 开发队列各 40 和 41 个有效 1 s 窗口，冻结 logit 的序列后验 `causal` 的 ADE 0.196547615 m，原生 0.198831899 m，差值点态 95% CI [−0.005125058, −0.000078385]。动作 NLL 1.967340770 → 1.920287811 nat/token。它是已有开发结果和行为阶段对照。分层实验的 81 场景 completion 明确物理耦合 No-Go。动态宏平均物理 E1−纯持续性 E3 为 −0.00416 nat/token，含零区间 [−0.08589, +0.07616]；相对距离匹配乱序 E4 的差 −0.09947，Holm p=0.0344，单个显著对照不足以保留物理耦合。继续保留纯 token 持续性，不把动作 NLL 或 ADE 当作静态生成质量。 [独立开发队列实验](../../projects/ctrl_edge_budget/SEQUENCE_POSTERIOR_2026-12-11_zh.md) · [合并精确结果](../../projects/ctrl_edge_budget/experiment/experiment_results/sequence_pooled/completion.json) · [分层完成标记](../../projects/ctrl_edge_budget/experiment/experiment_results/sequence_event_stratification_v2/completion.json) · [分层三线表](../../projects/ctrl_edge_budget/experiment/experiment_results/sequence_event_stratification_v2/three_line_table.html)

## 校准池与独立确认集

既有校准池 128 个带哈希的批次，共 512 源，按批次保持 448 拟合、64 验证。批内容由原发布权重解码形成，提供 teacher 锚点及同源潜变量。验证部分已经用于道路投影和关系消融，属于开发数据。确认协议的状态为 `registered, not yet generated or evaluated`，三前缀各 500 以及单独的 1,000 个参考名单。核验只读取预登记状态和历史完成标记。新实验保护确认源及其参考。 [校准池协议](../road_prior_research/generated_calibration_pool/protocol.json) · [已有完成标记](../road_prior_research/generated_calibration_pool/completion.json) · [确认协议](../road_prior_research/confirmation_protocol.json)
