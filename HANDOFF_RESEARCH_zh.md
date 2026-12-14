# Scenario Dreamer 道路先验研究交接

**2026-12-13 · K=16 多类型事件 Pilot HOLD。** 24 池复用 96 旧候选并追加 288 个。前置事件池 9→15，M2/M5 原始异选池 17→23，闭环评估 80 个唯一候选。正式 576 次未启动，未访问确认集。 [Pilot](experiments/road_prior_research/collision_aware_reranking_v1/event_coverage_expansion_v1/K16_PILOT_REPORT_zh.md) · [闭环](experiments/road_prior_research/collision_aware_reranking_v1/event_coverage_expansion_v1/CLOSED_LOOP_PILOT_REPORT_zh.md)

**2026-12-13 · 连续执行器验收与 E1 准入 HOLD。** 复用原 ContinuousIDM，记录 89 首步由 1.795 m 降到 1.015 m，未移动 t0，原门槛 1.773 m。96 次烟测完成 96 次连续性验收，原 33 条轨迹完整保留。49 个 E1 候选分布在 33 池、18 窗。M5 对 M2 同时合格且选中不同候选仅 5 池、4 窗，正式 576 次未启动。真实外缘按支持域量测，缺失保持 NA。 [准入报告](experiments/road_prior_research/collision_aware_reranking_v1/closed_loop_repair_v1/EXPERIMENT_GATE_REPORT_zh.md) · [烟测证据](experiments/road_prior_research/collision_aware_reranking_v1/closed_loop_repair_v1/SMOKE_TEST_REPORT_zh.md)

**2026-12-13 · 联合道路评分闭环烟测 HOLD。** 复核 768 个旧候选及六种静态选择，全部沿用原生 VectorizedIDM 与冻结 CtRL-Sim +10。96 个计划烟测中完成 32 个，第 33 个在记录 89、种子 261215、候选 0 的首步触发位置连续性门槛。初态恢复逐值一致，原生 IDM 从离初态 2.802 m 的车道采样点积分，执行位移 1.795 m 超过 1.773 m 容差。保留 33 条轨迹。正式 576 个回放未启动，M5 对 M2 的动态收益待验证。目标预指派仅覆盖 49/576 个正式候选，暂无 E2/E3 所需对象与冲突点。 [闭环报告](experiments/road_prior_research/collision_aware_reranking_v1/closed_loop_validation_v1/CLOSED_LOOP_REPORT_zh.md) · [首步证据](experiments/road_prior_research/collision_aware_reranking_v1/closed_loop_validation_v1/figures/ego_first_step_snap.png)

**2026-12-13 · 原生复现数值验收通过，64 窗共享候选重排完成。** 6 次逐阶段记录确认首个误差来自 AE 图注意力消息或聚合，世界坐标最大差 2.365×10⁻⁵ m，且碰撞和跨线判定一致。64 窗使用 3 种子、每池 4 个候选，共 768 个，16 窗调参和 48 窗开发评价。碰撞重排未达到保留门槛，联合道路评分达到保留门槛。闭环未启动。 [数值审计](experiments/road_prior_research/collision_aware_reranking_v1/DETERMINISM_AUDIT_zh.md) · [重排报告](experiments/road_prior_research/collision_aware_reranking_v1/RERANKING_METHOD_zh.md) · [结果三线表](experiments/road_prior_research/collision_aware_reranking_v1/three_line_table.html)

**2026-12-13 · 生成交叠诊断与 8 场同图 Pilot 完成，64 场扩展 HOLD。** GEOS、独立凸多边形裁剪与官方 SAT 确认历史 5–7、14–16 两对车身交叠。固定种子重跑保留交叠车对，XY 最大差 0.0000208 m，未达到逐值一致。8 窗 24 次冻结生成中 8 次有交叠，20/2,769 无序车对，合计 41.988 m²。真车匹配口径 0/933，全视野 0/2,743。未发现重复对象 latent、重复解码行或非法 token。原生生成条件仍为中心线和连接等既有字段，边界几何与语义服务于评价。保留所有运行及失败样本。 [Pilot 报告](experiments/road_prior_research/same_map_collision_pilot_v1/PILOT_REPORT_zh.md) · [三线表](experiments/road_prior_research/same_map_collision_pilot_v1/three_line_table.html) · [配对区间](experiments/road_prior_research/same_map_collision_pilot_v1/paired_bootstrap.json) · [完成记录](experiments/road_prior_research/same_map_collision_pilot_v1/completion.json)

**2026-12-13 · WOMD 同图单场端到端通过。** 使用 00003 的 `5faaff19560ec92a` 当前帧，固定种子 261213。独立适配器将原始地图转换为原生中心线、车道关系和 6 个车道 latent，冻结发布 EMA 生成了 21 辆有效车辆。真车与生成车辆使用同一原始地图，坐标往返误差 (2.08\times10^{-13}) m，双侧净距分别有 28/34 与 18/21 辆可计算。A/B/C 为 125/127/128，B 中 88 个窗口各有至少两辆当前帧边界支持车，64 窗局部开发无需第二片。父日志独立性仍未知。G0、G1、G2 与 G2-shuffle 的评价接口已通过单场验证，原生生成器使用中心线条件。生成初态有两对车身 XY 交叠，批量生成保持 HOLD。 [报告](experiments/road_prior_research/same_map_pipeline_v1/SMOKE_TEST_REPORT_zh.md) · [数据分组](experiments/road_prior_research/same_map_pipeline_v1/SCENE_SELECTION.json) · [同图俯视图](experiments/road_prior_research/same_map_pipeline_v1/real_vs_generated_scene.png) · [完成记录](experiments/road_prior_research/same_map_pipeline_v1/completion.json)

**2026-12-13 · WOMD v1.1.0 首个原始 validation 分片验收完成。** 00003 不在 76 个封存参考排除分片中。259,884,053 字节，275 条 TFRecord 全部通过 CRC32C，归档副本 SHA-256 与下载原件一致。顺序解析 128 条，零错误，全部有可用地图和完整车辆轨迹字段，且通过本批重复窗口检查。127 条具备局部同段双侧类型边界，125 条至少有一条全长双侧覆盖车道，0 条达到整图所有有效车道全长双侧覆盖。派生候选导出至数据目录。父日志独立性仍未核实，未启动正式同图实验。 [下载验收](experiments/road_prior_research/motion_data_acquisition/DOWNLOAD_VALIDATION_zh.md) · [解析](experiments/road_prior_research/motion_data_acquisition/PARSE_REPORT_zh.md) · [字段](experiments/road_prior_research/motion_data_acquisition/MAP_FIELD_AUDIT_zh.md)

**2026-12-12 · 局部可靠性静态融合 NO-GO，真实边界/时序 HOLD。** 以真实快照 1,024/128/254 拟合和留出评估，事前排除 2 个与封存真实参考共享记录序号的测试快照。B5 车辆 Brier 0.21838，高于 PriorAug 风格双标量 0.18838。后继删边 AUROC 全体 0.9978，候选内 0.625，预登记阈值下召回 0%，Oracle 约 97.94%。B5 在干净输入引入 0.0886 m 平均车辆位置偏移。16 场冻结 AE 检查显示车辆重建漂移也大于不修复对照。停止将当前评分接入生成器，保留拓扑质检探索。已核查官方 Motion 与 Perception 源及预估规模，等待授权后的下载确认。 [结果](experiments/road_prior_research/local_reliability_v1/EXPERIMENT_REPORT_zh.md) · [三线表](experiments/road_prior_research/local_reliability_v1/three_line_table.html) · [文献矩阵](experiments/road_prior_research/local_reliability_v1/NOVELTY_MATRIX_zh.md) · [数据来源](experiments/road_prior_research/local_reliability_v1/OFFICIAL_DATA_SOURCE_zh.md)

**2026-12-12 · 同图边界增量验证停在数据 Gate（HOLD）。** 项目和 D 盘可读范围没有找到原始 WOMD Motion Scenario TFRecord 或可核验的父日志索引。已核验 0 条独立原始记录，0 张同图配对。历史排除表整理出 7,779 个分片–记录序号代理，1,000 个确认参考对应 997 个代理，未读取确认场景内容。预登记三种子、P0/P1/P2、999 次匹配语义置乱和 2,000 次父日志/地图配对 bootstrap。全部生成和统计对照未运行，训练停留在 NO-GO。下一轮需要授权开发分片及父日志/时间窗元数据。 [来源审计](experiments/road_prior_research/same_map_boundary_v1/DATA_LINEAGE_REPORT_zh.md) · [协议](experiments/road_prior_research/same_map_boundary_v1/SAME_MAP_PROTOCOL.json) · [三线表](experiments/road_prior_research/same_map_boundary_v1/three_line_table.html) · [完成状态](experiments/road_prior_research/same_map_boundary_v1/completion.json)

**2026-12-12 · 交叉口闭环执行器跟进。** 相同 6 个历史开发来源、两种子完成 60 条新回放。背景动作约束将 C/D 的背景车超限从各 10/12 降至 0/12。加入连续自车执行后 E/F 均有 2/12 联合合格，G 的额外目标车约束得到 3/12。录制预测资格审计 20 个窗中有 0 个正例。当前没有 TTC 与冲突区闭环排序对照结果，最终确认源未访问。[交叉口报告](research_dynamic/crossing_followup/RESULTS_zh.md) · [数据表](research_dynamic/crossing_followup/results.csv)。

**2026-12-11 · 动态控制策略互补性 pilot NO-GO。** 三场景冒烟通过。固定原生 Simulator、IDM 和 CtRL-Sim，A 为原生回报条件动作采样，B 为既有几何引导的指定车重选。已在 15 个历史开发源两种子运行 60 次回放。 联合代理双成功 0、仅 A 0、仅 B 0、双失败 30，统计按来源分组。 未启动尝试预算、正式见证记录器或路由消融。道路真边界、独立记录未来和法定让行条件未核实。最终确认源未访问，历史基线未重跑。[动态实验报告](research_dynamic/EXPERIMENT_REPORT_zh.md) · [协议](research_dynamic/EXPERIMENT_PROTOCOL.json) · [结果](research_dynamic/summary.json) · [来源](research_dynamic/audit/DATA_PROVENANCE_zh.md)。

**2026-12-12 · 双专家偏好适配 · 745/745 全部完成。** 修复 Windows 上 RL 地图文件名的分隔符后，按旧冻结协议和原专家完成 RL 迁移 240、IDM 稳健性 45、长时域 40 次，复用原 IDM 主评估 420 次。最终分析从轨迹重算关键指标并核对 745 个唯一评估项。对抗专家有效碰撞在 RL 主组为 15/60 对冻结 12/60，配对区间 −1.7 至 +13.3 个百分点。在 IDM 主组为 4/60 对 6/60，配对区间 −8.3 至 0.0 个百分点。稳健性和长时域两组分别均为 1/15 和 1/10。证据支持保留为探索性对照，尚未建立跨自车策略的稳定收益。[最终报告](experiments/sage_behavior_study/results_report_zh.md) · [完整分析](experiments/sage_behavior_study/analysis.json)。


**2026-12-11 · 研究重启审计与预算路由证伪。** 发布权重基线、原始日志、模型 checkpoint 和开发源谱系已重新核对。历史静态 48 个可编辑请求中，单 Token 联合成功 35，三车保护仅补救其 13 次失败中的 1 次，全集 oracle 上界 36/48。相同 6 次补救机会下，学习路由补救 0，最小目标残差排序补救 1。Brier 改善 0.00212，低于预登记 0.02。**本静态路由 NO-GO**。动态配对见证只保留科学问题，需独立动态开发源、可执行见证及有互补性的控制器后另行预登记。反事实交互机制覆盖为备用。AdvScene 已做同骨干危险初态和 best-of-K 效率对照，不能用预算曲线或危险性提升单独声称创新。本轮阶段 2/3 未启动，历史实验未重跑，1500 最终确认源未访问。见 [项目审计](research_reset/PROJECT_AUDIT_zh.md)、[实验报告](research_reset/EXPERIMENT_REPORT_zh.md)、[实验协议](research_reset/EXPERIMENT_PROTOCOL.json)、[文献查新](research_reset/LITERATURE_REVIEW_zh.md) 和 [研究方向](research_reset/FINAL_RESEARCH_DIRECTION_zh.md)。


**选择性反事实响应 · NO-GO，停在三场梯度诊断。** 冻结官方 AE 在三场均有跨车辆 Jacobian。预登记 h=0.005 AE 的最大方向误差为 1.32%、0.48%、14.29%，一场超过 5% 门槛。0.08 AE 的独立探针中，敏感性首选仅命中最大实测变化车辆 1/3，且至少 12 m 外有 6 辆产生超过 1 mm 的模型位移。CaFe、CounterScene、LowRankGAN、LOCO Edit、Role-Typed STL 分别覆盖响应与不变背景、局部雅可比保护及角色权限，广义思路不能作为主创新。48 场 E0–E5、闭环及确认集均未启动。旧单 token 的目标成功为 38/48、联合成功为 35/48，三车保护 17 次目标失败中 14 个潜变量半径饱和。见 [敏感性报告](experiments/selective_counterfactual_response/MODEL_SENSITIVITY_REPORT_zh.md) · [查新](experiments/selective_counterfactual_response/LITERATURE_REVIEW_zh.md) · [三线表](experiments/selective_counterfactual_response/three_line_table.html) · [最终报告](experiments/selective_counterfactual_response/EXPERIMENT_REPORT_zh.md)。

**2026-12-11 · 编辑前拓扑增量验证 NO-GO。** 用 448 个真实训练快照及既有 64 个开发参考，在编辑前冻结真实车道图、对称候选几何和路径。51 个支持的开发记录、980 个车对中，G1 对几何、几何条件置乱、精确间距适配的记录宏平均分别为 +0.02579、+0.03436、+0.00166 nat/选择，三个配对 95% 区间均跨零。真实拓扑低于 99 次置乱结果的第 95 百分位。停止将拓扑条件候选筛选作为核心创新。阶段 2/3 未启动，生成候选及编辑器调用均为零，未使用确认集。旧拓扑报告的 53 为有支持的真实场景，共 1,178 个车对，与 48 个可编辑生成源按历史参考配对连接后交叠 42 条，双方原始场景 ID 无交集。后续无需为此方向补跑生成或 GPU 编辑。 [审计](experiments/topology_relational_intervention/experiment_results/pre_edit_selection_v1/audit_report_zh.md) · [正式报告](experiments/topology_relational_intervention/experiment_results/pre_edit_selection_v1/experiment_report_zh.md) · [三线表](experiments/topology_relational_intervention/experiment_results/pre_edit_selection_v1/three_line_table.html)。

**2026-12-11 · 下一阶段研究 pilot 已完成。** 冻结发布 AE，在既有 64 个开发生成源（48 个可编辑）做全输出局部潜变量编辑。三车保护版 31/48 达联合门槛，单 token 35/48，直接 XY 48/48。三车保护的平均最大背景位移仅 1.80 mm，但联合成功没有超过两个预登记主要对照，判为 HOLD。保留单 token、直接 XY、既有精确间距以及逐场等范数随机作为对照。复用同一发布权重及旧静态参考。

**当前优先方向是道路拓扑条件的交互支持。** 448 个真实训练快照拟合、64 个已用真实开发参考评估，53 个场景有合格车对。拓扑条件较速度/距离条件提高 0.811 nat/pair，较关系置乱提高 0.798 nat/pair，二者经 Holm 校正。标签投影和打分共用几何，当下横距派生的诊断高于拓扑 0.320 nat/pair。下一轮在相同生成候选集上使用编辑前锁定的拓扑标签和几何匹配对照，验证是否改善编辑自然性与弃权校准。当前 GO 仅用于设计该验证。

规则权限的原始 WOMD 与现有 AE 缓存字段已核查。多维权限控制已有公开先例；本缓存无法直接核实法规、实际越界和时间违规。E5、E6 及新增三种子模型训练暂缓，未启动闭环、云资源或 1,500 个确认源。两个主 pilot、两个成功冒烟及失败尝试均有独立目录或日志。见 [实验报告](experiments/new_research/EXPERIMENT_REPORT_zh.md) · [三线表](experiments/new_research/three_line_table.html) · [查新](experiments/new_research/LITERATURE_REVIEW_zh.md) · [精确 JSON](experiments/new_research/summary.json) · [新运行目录](experiments/topology_relational_intervention/)。

**最新更新 · 运动事件分层与距离匹配对照**。已复用两个 AV2 开发队列的 81 个有效窗口完成 E0–E4 五组及原生对照。按旧校准池冻结阈值，动态宏平均 E1−E3 NLL 为 −0.00416 nat/token［−0.08589, +0.07616］，E1−E4 为 −0.09947［−0.16533, −0.03285］，后者 Holm p=0.0344。加速组的有利方向未通过多重校正，转向未显示超过纯持续性的收益。停止当前物理耦合，保留纯 token 持续性为强基线。此轮按对独立判断 Sinkhorn 收敛，从冻结 logits 计算，无重训、重采集或闭环。 [中文实验报告](projects/ctrl_edge_budget/experiment/experiment_results/sequence_event_stratification_v2/event_stratified_report_zh.md) · [完整三线表](projects/ctrl_edge_budget/experiment/experiment_results/sequence_event_stratification_v2/three_line_table.html) · [配对区间与 Holm](projects/ctrl_edge_budget/experiment/experiment_results/sequence_event_stratification_v2/paired_bootstrap.json)。

**最新更新 · k-disks 跨步动作后验**。本机 GPU 已完成两个不重叠的独立开发队列，共 81 个有效窗口。保留逐步几何校准加因果运动先验作为开发候选，原生 ADE 0.19883 → 0.19655 m、动作 NLL 1.96734 → 1.92029 nat/token，三项自然性 W1 点估计均下降。停用全窗 Viterbi 作为主解码器。保持边际的物理耦合被同预算乱序与纯 token 持续性对照超过，纯持续性列为下一轮强基线。运行命令、配置、日志和后续检验见 [跨步后验研究交接](projects/ctrl_edge_budget/SEQUENCE_POSTERIOR_2026-12-11_zh.md) · [81 场景主三线表](projects/ctrl_edge_budget/experiment/experiment_results/sequence_pooled/three_line_table.html) · [耦合与控制三线表](projects/ctrl_edge_budget/experiment/experiment_results/sequence_coupling_pooled/three_line_table.html)。

**最新更新 · 历史动作边与动作后验解码**。在新开发集上，单独干预动作历史边未达联合改进目标，已转换到 k-disks 几何校准、轨迹决策和运动约束，复测了另外两批不重叠开发场景。详见 [研究交接](projects/ctrl_edge_budget/ACTION_READOUT_2026-12-11_zh.md) · [动作边三线表](projects/ctrl_edge_budget/experiment/experiment_results/action_edge_validation/three_line_table.html) · [42 场景复测三线表](projects/ctrl_edge_budget/experiment/experiment_results/action_replication/three_line_table.html)。

**最新更新 · 历史注意力边定位**。已经测试交汇、并线、跟驰各 7 个开发场景。直接历史边比分辨整车遮蔽更能跨时间预测同类路径的影响，但现有边权校准仍无稳定预测收益。结果、淘汰决定和下一轮的否证条件见 [历史边迭代记录](projects/ctrl_edge_budget/HISTORICAL_PATHS_2026-12-11_zh.md)。

**最新更新 · 固定 CtRL-Sim 离线反事实与图消融**。保留单车反事实排名作为两车条件下的似然基准。当前关系选车、注意力边偏置和两车关系代价均未验证出稳定增益。查阅 [研究记录](projects/ctrl_edge_budget/study.md)、[主要三线表](projects/ctrl_edge_budget/experiment/experiment_results/development/three_line_table.html)、[两车联合选择三线表](projects/ctrl_edge_budget/experiment/experiment_results/pair_graph/three_line_table.html) 和 [可行性与可见性](projects/ctrl_edge_budget/experiment/experiment_results/pair_graph/visibility_three_line_table.html)。

**最新更新 · 横向偏移校准与关系消融**。本轮保留最近邻间距约束和受限潜变量修正作为开发候选，筛选口径、负结果、文献差异和复现命令见 [横偏校准研究记录](experiments/road_prior_research/LATERAL_RESEARCH_2026-12-11_zh.md)。[合并三线表](experiments/road_prior_research/lateral_spacing_validation/three_line_table.html)

**2026-12-11 接手更新**。执行结果见 [本轮核验记录](experiments/road_prior_research/TAKEOVER_2026-12-11_zh.md)。下文是原交接，历史待办以本轮记录的完成状态为准。

本文件供新 Codex 工作窗口直接接手。交接时已读取本地文件、任务日志和 GPU 状态。任务仍在进行，不能将本文中的中间结果当作论文完成。

**交接前最后一次核验更新**：潜变量预处理诊断也已全部完成，退出码 0，总 completion.json 为 complete=true、三个种子各 500 源、closed_loop=false，三线表已生成。防休眠助手也已退出。当前原窗口列出的计算任务均已结束，没有仍在运行的训练。下文“正在运行”“等待完成”的现场描述保留作为恢复说明，以本段最终核验为准。新窗口先读取该诊断的 summary.json 和 three_line_table.html，再推进等步数机制分析，不需要重启已完成诊断。

## 1. 用户目标与授权

- 用户希望完整复现 Scenario Dreamer 基线，再持续改进道路先验，最终形成有希望投稿 ICCV 的研究。允许阅读文献、修改代码、运行本地实验、监控和迭代。不能承诺会议录用。
- 当前阶段优先静态全指标。用户明确要求改进实验暂不做闭环。若以后准备完整论文，闭环验证仍是待办，不能称改进闭环已完成。
- 已选择本地 GPU 继续运行。不启动云服务器、不购买或产生新的云费用。
- 保留已有任务，不重复启动同一 GPU 作业，不因打开新窗口重做已经完成的实验。
- 用户要求真实结果与三线表，完整保留负结果。不能通过丢弃失败场景、减少车辆数或缩小车辆尺寸制造改善。
- 旧研究中用户特别澄清，替换 L2A 的残差基底是车辆特征 A。公式为 A + gate(R) * A，而不是 R + gate(R) * A。

## 2. 环境和首先要做的检查

工作目录 `D:\scenario-dreamer`，Windows PowerShell。本地 RTX 4060 Laptop GPU 8 GB，系统内存约 16 GB。

必须使用已验证的解释器。系统默认 python 是 CPU 环境，其他 conda 启动方式曾出现 DLL 问题。

```powershell
Set-Location -LiteralPath D:\scenario-dreamer
$py = 'D:\download_software\3anaconda\envs\scenario-dreamer\python.exe'
nvidia-smi
Get-Content experiments/road_prior_latent_calibration/evaluation.log -Tail 15
Test-Path experiments/road_prior_latent_calibration/completion.json
```

已验证 Python 环境 torch 2.2.0+cu121。常用运行环境变量如下。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = '1'
```

交接现场状态

- 后验采样实验、原标量门控复核、替换分支、几何门控都已完成。
- 独立生成校准池已生成全部 512 场景，存在 completion.json。
- 固定 1000 步的均值输入与后验输入训练，两组各 3 个种子全部完成，results.json 和六个 last.pt 已存在。
- 标量门控的 7 项车辆指标配对 bootstrap 已完成，日志最后为 `All seven metric point estimates verified and paired intervals complete.`。
- 潜变量预处理诊断全部完成。总 completion.json 已存在，退出码 0，三个种子各 500 源，完整静态指标和三线表已生成。
- 原窗口命令会话 56071 为潜变量诊断，55177 为临时防休眠助手，两者均已退出。原窗口没有仍在运行的计算任务。
- 防休眠助手 `experiments/road_prior_research/keep_awake.ps1` 已随 latent_calibration/completion.json 出现而退出，不永久修改系统电源设置。
- 本机睡眠或会话中断曾导致任务消失。接手后核查日志是否增长。不要只依赖旧窗口的“running”标签。

只有确认进程已停止且没有 completion.json，才恢复潜变量诊断。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File experiments/road_prior_latent_calibration/run.ps1
```

该脚本依赖的两个完成标记现在都已存在，会将输出写入 evaluation.log。使用新工具启动长任务时保留返回的会话编号，定期检查。不要同时重复跑两个 evaluate.py。

## 3. 基线完成范围

基线是官方发布权重的生成、推理与评估复现，**没有从头重训完整官方模型**。用户早期说“完整训练复现”，报告必须明确这一范围，不能把已完成工作描述为从头训练完成。

- 官方基线 50000 个生成场景和 50000 个真实参考，15 项静态指标已完成。
- 官方五组每组 250 场景的 RL 评估，以及原定 75 场景 IDM/RL 已归档。不要将其描述为新改进方法的 500 场景双策略闭环已完成。
- 结果 `runs/autodl_baseline/cloud-results/baseline_static_metrics.json`，全量碰撞率约 4.00115648%。
- 闭环 `runs/autodl_baseline/cloud-results/official_closed_loop.json`。
- 归档 `runs/autodl_baseline/scenario-dreamer-waymo-baseline-results.tar.gz`。
- 已核验归档 SHA256 为 `aa6d10dfa8a12df148d35d3322c740abac7f01c496bd282c9ee40dab49c44848`。
- 早期标量门控旧批次结果在 `runs/autodl_baseline/cloud-results/vector_static_metrics.json`，不能与当前共同 500 场景直接比较原始数值。

## 4. 当前统一实验口径

- 固定训练 4096、验证 128、独立重建测试 256 场景。
- 划分 `experiments/road_prior_l2o_v3/manifest.json`，缓存 `encoded_cache.pt`。
- 划分 canonical SHA256 为 `f5e1fd34477af6224288f3cffd295fbc867783918b806b2d20602f7a4036d46a`。
- 常规微调每组 3 个种子，最多 4000 步，batch 4，原骨干学习率 1e-5，新门控 1e-4。只更新 O2O、车辆预测头及新增门控，冻结 L2L 与原 L2A。
- 按验证重建误差选择 best.pt，不能按静态开发集指标选择检查点再声称无偏效果。
- 当前静态比较共用 500 个扩散生成源、相同潜变量、相同 500 个真实参考，见 road_prior_geometry/static_seed*/scene_manifest.json 和 reference_manifest.json。
- 源场景按原模型地图/路线有效性选择，约 708 个候选得到 500 个有效源。所有方法复用同一源，保留方法失败。结论条件于这类有效源，不能推广为未筛选全分布。
- 当前 500 已反复用于方法诊断，属于开发集，不能再冒充最终独立测试集。
- 八项地图指标因地图解码冻结而相同。实际变化集中在七项车辆指标及两项补充道路指标。
- 补充指标为中心线距离及超过 1.5m 的比例，后者不是有道路边界真值的真实越界率。
- HTML 表为三线表，summary.json 保留精确数据。CI 为探索性逐指标区间，没有多重比较校正，不能据一个显著值宣布方法全面有效。

## 5. 已完成实验及核心结论

下列小数为近似摘要，正式展示请读取对应 summary.json，单位和方向以文件为准。

| 目录 | 内容 | 主要观察 |
|---|---|---|
| experiments/road_prior_geometry | 原模型、同条件微调对照、保留 L2A 的几何关联逐通道门控、上述结构加道路损失 | 三种子全部完成。碰撞率约 3.69/3.65/3.86/3.95%，中心线距离约 .3724/.4281/.4402/.4572m，当前设定没有提升 |
| experiments/road_prior_vehicle_residual | 使用车辆残差替换 L2A | 三种子完成，碰撞率约 14.42%，中心线距离约 1.96m，超过 1.5m 约 33.41%。4000 步重建仍下降，不能说已充分收敛 |
| experiments/road_prior_scalar_matched | 原始 L2A 后标量门控，与当前同批对照比较 | 三种子完成。碰撞约 3.64%，整体接近微调对照，优于后来几何门控，但没有可靠的整体超越官方基线证据 |
| experiments/road_prior_posterior | 真正后验采样输入的原结构微调，以及后验采样标量门控 | 三种子完成，主要恢复到接近官方模型的静态水平，不能称新方法显著提升 |

每个目录优先读 `three_line_table.html`、`summary.json`、`road_paired_intervals.json`、`completion.json`。

原标量门控相对均值微调对照，中心线距离变化约 -.001120m，95% CI [-.001924,-.000313]；超过 1.5m 比例变化约 -.05386 个百分点，CI 跨零。相对官方模型道路距离仍较差。

七项车辆指标的更完整配对区间已写入 `experiments/road_prior_scalar_matched/agent_paired_intervals.json`，须读取再作结论。该分析的实现是 `experiments/road_prior_research/static_intervals.py`。

## 6. 发现的训练分布问题及尚未解决的混淆

旧的局部微调缓存仅使用编码器均值。官方 AE 训练使用均值与 logvar 的重参数后验采样。旧设置可能使解码器偏离扩散采样潜变量所需的映射。这是我们实验方案中的遗漏，已经向用户说明。官方发布模型的推理评估不受影响。

后验实验 `experiments/road_prior_posterior/train.py` 重新从冻结编码器计算真实 logvar，核验均值匹配旧缓存，然后用 z=mu+std*noise 训练。不能把它说成任意加高斯噪声。

完整统计 `training/posterior_cache.json` 显示车辆潜变量第 1、6 维（从 0 起）均值方差很小、后验噪声约 1，但不能据此断言只有这两维导致失败。

后验训练的验证最优检查点通常比均值训练早很多。因此当前“恢复基线”的现象混有微调量不同的因素，不能作完整因果证明。

为此已完成固定训练量对照 `experiments/road_prior_research/equal_step_training/`。

- mean_step 与 posterior_step，各 3 个种子，严格 1000 步。
- 数据顺序和 dropout 随机数对齐，后验噪声使用独立内容种子 generator。
- **后续比较使用各组 last.pt，不使用 best.pt**。
- 协议 protocol.json，记录 results.json，训练日志 equal_step_training.log。
- 训练已完成，尚需实现同噪声响应分析及必要的静态验证。

已有小规模响应诊断 `experiments/road_prior_research/response_drift.py` 和 `response_drift_seed0.json`，32 个验证场景、种子 0、4 次扰动。均值微调相对原模型的全后验扰动响应差约 .148m，后验训练约 .018m。这只是早停检查点下的机制线索。

现有 response_drift.py 硬编码旧组 best.pt。接手者需扩展检查点映射，接入上述六个 last.pt，以相同验证场景、相同扰动分别比较，不能直接运行旧脚本就说已验证等步数机制。

## 7. 刚完成的潜变量预处理诊断

目录 `experiments/road_prior_latent_calibration`，入口 evaluate.py，日志 evaluation.log。

固定旧 mean-control 解码器，不更新模型权重，只改变车辆输入潜变量。地图潜变量保持不变。

- inactive_mask 把 Var(mu)/E[posterior variance] < .01 的车辆维度回归训练均值，预计为第 1、6 维。
- variance_calibration 使用逐维 sqrt(Var(mu)/(Var(mu)+E[posterior variance])) 收缩。
- 统计只来自训练缓存，协议 preprocessing_protocol.json。
- 三种子、相同开发 500 源和真实参考，通过 custom checkpoint_paths 复用原 control 权重。
- 此为机制诊断与廉价对照，不作为原创方法。需警惕减少多样性，必须同时查看尺寸、速度、间距、碰撞和车辆数。

总 completion.json 已核验。接手后读取 summary.json、three_line_table.html、road_paired_intervals.json 和各种子的完整指标，再分析结论。不要仅凭 generation=500 宣称所有指标已完成。

## 8. 独立生成校准池与最终确认集

校准池 `experiments/road_prior_research/generated_calibration_pool/` 已完成。

- 512 个独立生成场景，不过滤地图/路线有效性，按批次分 448 训练、64 验证。
- prefix calibration_pool_v1_20261223，seed 20261223。字符串中的数字是随机种子标识，不代表执行日期。
- 每批 .pt 保存 CPU PyG batch、未归一化到扩散空间的 AE 潜变量，以及原解码器 teacher_agent_states/logits/lane_states。
- teacher 是原模型输出锚点，**不是人工真值**。
- build_generated_pool.py、run_pool.ps1，completion.json 含完整校验。不能用反复看过的 500 开发潜变量当训练数据，然后宣称同批测试提升有泛化性。

另已预登记 `experiments/road_prior_research/confirmation_protocol.json`，目前未生成、未评估。

- 三个独立 prefix，各 500，共 1500 个未来确认源。
- 1000 个真实参考名称，与前两批开发参考及重建测试集排除重叠。
- 方法和超参数冻结后才能使用，看到结果后再改方法就不能继续叫最终确认。
- 待解决实现细节，官方 JSD 计算按生成场景数索引真实参考，不能直接传 500 生成配 1000 真实。需在看确认结果前登记每批如何从 1000 池分配 500 参考，或采用等长度聚合方案。
- 全量官方基线曾使用 50000 真实参考，不能宣称这些参考从未参与任何历史统计，只能说与开发子集分离。

## 9. 文献与方法创新边界

已有研究日志 `experiments/road_prior_research/RESEARCH_LOG.md`，其中部分状态早于本交接，优先以本文件和完成标记为准。

- SceneControl，已读方法、道路及五圆碰撞引导。直接移植作为对照，不能算原创。https://research-assets.waabi.ai/SceneControl/paper.pdf
- SceneDiffuser，已读主体方法、约束及 A.9。去噪内约束与后处理有区别，论文真实道路边界约束不同于当前中心线代理。https://arxiv.org/html/2412.12129v1
- ScenarioControl，已读主要方法、训练与消融。包含交叉注意力和零初始化全局条件分支，不能声称新增门控本身就是突破。https://arxiv.org/html/2604.17147
- Improving the Diffusability of Autoencoders，ICML 2025，已查正式记录与主要方法。图像频谱结论不能直接搬到无序交通图，且其适配后重训扩散与我们冻结 LDM 不同。https://proceedings.mlr.press/v267/skorokhodov25a.html
- Sobolev Training，匹配输入导数或响应已有先例。https://arxiv.org/abs/1706.04859
- FDDA，已读核心方法，冻结生成器、生成潜变量缓存和无配对解码器对齐已有工作。https://arxiv.org/html/2610.17466
- Sample-Aligned Decoders，已读核心方法，生成样本对齐加原解码器编码锚点已有工作。https://arxiv.org/html/2611.22458
- Anchoring VAE Fine-Tuning to Its Latent Diffusion Prior，已读主要方法，SDS 先验约束与噪声下限。https://arxiv.org/html/2611.31651
- Nexus / Decoupled Diffusion Sparks Adaptive Scene Generation，ICCV 2025，只初读摘要，仍需核对完整方法。
- MapDiffuser 检索到同名感知工作，尚未确认与本任务相关，不得虚构为已核实的交通生成方法。

后续引用必须打开并核对原文。普通门控、后验采样纠错、生成潜变量校准和教师响应锚点都已有相近思想，不能以拼模块直接宣布达到 ICCV。

## 10. 下一窗口执行顺序

1. 读取刚完成的潜变量预处理诊断，汇总完整三线表和失败样本。总 completion.json 已核验，不需要重跑。
2. 阅读标量门控 7 项指标的 agent_paired_intervals.json，区分小幅点估计变化与可信整体提升。
3. 用等步数六个 last.pt 扩展响应诊断，验证分布问题是否仍存在，必要时加入同批静态比较。不能依赖早停不同的 best.pt 下结论。
4. 结合上述结果决定是否保留简单后置门控。当前没有可靠证据支持继续把几何逐通道门控当主方法。
5. 在独立校准池上开展下一轮有明确假设的研究。可评估冻结 AE/LDM 的几何引导、受限潜变量修正或生成样本对齐，但这些目前只是候选，**代码尚未实现，尚未运行**。
6. 每轮固定训练量、种子、参考和对照，报告全部指标、车辆数、尺寸、速度、多样性、运行耗时。开发改善明确后冻结方法，执行预登记确认集。
7. 获得可靠静态改善后，再与用户讨论恢复闭环。当前改进闭环暂停。
8. 最后归档配置、源码差异、随机种子、检查点、原始样本、指标、区间、负结果、环境与 SHA 校验，形成可复核论文证据。

如果实现几何潜变量修正，注意官方 unnormalize_scene 含原地修改和裁剪，不能未经检查直接用于 autograd。应使用可微的纯函数缩放，保持车辆类别/数量，约束尺寸和速度漂移，固定地图，记录回退和失败。中心线优化不能冒充真实道路边界优化。

如果实现图特征对齐，生成池 batch 不一定含完整 encoder_mask / partition_mask，不能直接丢进编码器。真实初始场景 lane.partition_mask 全 false，encoder_mask 各边全 true，车道连接类型必要时从原解码器重新计算。保持张量梯度，避免 NumPy 转换断图。

## 11. 代码和恢复风险

- 通用训练器 `experiments/road_prior_vector/train.py` 支持 decoder_builder、parameter_selector、loss_function、final_checkpoint_path。last.pt 在恢复 best 前保存。
- 通用静态评估 `experiments/road_prior_geometry/evaluate.py` 支持 directory、arms、decoder_builder、latent_cache、checkpoint_paths、state_modes。
- 通用报告 `experiments/road_prior_geometry/report.py` 支持自定义目录与比较组。
- matched-control 合并与来源校验在 `experiments/road_prior_vehicle_residual/evaluate.py::add_matched_control`，核对同源、参考和权重 SHA。
- 共享扩散缓存 `experiments/road_prior_geometry/latent_cache`，由生成种子索引，保存潜变量及图边，恢复须核对协议。
- 已完成目录的协议含源码哈希。修改源文件后直接恢复旧评估可能被严格校验拒绝。保留旧结果，使用新实验目录，不要为了通过而删除校验。
- git 当前有大量既有未跟踪数据和实验，及已修改的 data_processing/waymo/convert_pickles_to_jsons.py。不要 reset、clean 或覆盖与当前任务无关的工作。
- PowerShell 进程查询在本环境可能权限失败。日志进度、文件时间、nvidia-smi 和可用的命令会话结合判断。
- 8GB 显存有限，避免同时启动多个 LDM 采样任务。指标阶段低 GPU 利用率正常。

## 12. 用户可直接发给新窗口的话

请先阅读 `D:\scenario-dreamer\HANDOFF_RESEARCH_zh.md`。原窗口任务已结束，潜变量诊断刚完成，请先分析其完整结果，再继续等步数机制核验和后续研究。保留已完成基线和所有负结果，使用本地 GPU，不新增云费用，改进实验暂不跑闭环。依据文献持续迭代有明确假设的方法，每轮给出可复核三线表和局限，不承诺 ICCV 录用。不要重复启动已完成任务，也不要只给计划就结束。
