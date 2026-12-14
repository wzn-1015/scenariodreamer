# 扩充独立 AV2 样本

从官方 AV2 Motion Forecasting 验证集公开存储顺 UUID 读取现有四个本地缓存最大 ID 之后的 4,096 个新录像。下载前先锁定整批 ID，下载时分别记录地图 JSON 和实测轨迹 parquet 的 SHA-256。样本构造不读任何闭环输出。数据使用官方 CC BY-NC-SA 4.0 授权。[AV2 数据说明](https://argoverse.github.io/user-guide/tasks/motion_forecasting.html) · [公开存储](https://registry.opendata.aws/argoverse/)

保持既有交叉资格。候选必须包含两车真实驶过同层横向交点、有效进路、交点下游至少 8 米、初态净空和实测运动窗口。每个源录像最多保留一个场景。保留按城市的计数、与既有同城交点在 25、50、100 米内的地理重叠，以及分组大小。不同录像不自动意味着不同路口。[冻结录像 ID](chunk01/av2_validation_ids.json) · [筛查入口](../av2_crossing_extension.py)

按目前开发对照的新增 4/56、丢失 1/56 作为假设参数，采用配对精确双侧 0.05 检验，43 个独立录像的正向检验功效约为 4.5%，达到 80% 约需 259 个。在净增 3.5 个百分点且丢失率不变的假设下约需 486 个。此计算按独立录像估计，地理相关和联合真实性目标可能进一步提高所需规模。新增录像的接触率与方法增益在完成前仍未知。[功效敏感性](paired_power.json)

已登记第二批紧接第一批末尾 ID 的 4,096 个录像。两批各保留独立下载哈希和筛查结果。首批资格产物若已生成，第二批结束时将与其共同核查录像重叠及交点距离。此阶段仅扩大冻结队列。[第二批录像 ID](chunk02/av2_validation_ids.json)

第三批紧接第二批，共登记 12,288 个互斥录像 ID。第一批完成筛查后有 76 条录像和 49 个相对已知旧交点地理分离的代表。以 1.6 秒开发版的 7/65 新增、4/65 丢失估计，记录级双侧配对检验达到 80% 功效约需 656 条独立录像。若新增率相同且丢失率减半，估计约需 197 条。该估计暂未计入地理依赖与真实性门槛。[首批真实运动核对](chunk01/evaluation/recorded_route_audit.json) · [短时域功效估计](short_horizon_power.json) · [第三批录像 ID](chunk03/av2_validation_ids.json)

核对了 Delft 团队发布的 AV2 横向冲突数据。它按 PET、车间距和运动行为预选路口冲突，且报告了速度字段和位置差分在轨迹首尾的差异。公开元数据说明将 `log_id` 定义为处理后索引，没有列出与原 AV2 UUID 的对应字段。当前扩容继续用原始 UUID 保障录像去重，保留速度字段与位置差分的运动敏感性分析。闭环碰撞估计的总体限定为通过几何与初态资格的录像。原始交通风险的估计需要另设自然交通分布和抽样权重。[Delft 原始论文](https://repository.tudelft.nl/record/uuid%3A031c99df-96e2-4872-99e6-c9ccae1a449f) · [公开元数据说明](https://github.com/RomainLITUD/conflict_resolution_dataset#about-metadata-file) · [稀有事故风险估计](https://papers.nips.cc/paper_files/paper/2018/hash/653c579e3f9ba5c03f2f2f8cf4512b39-Abstract.html)

1.6 秒版完成 56 条旧录像复验后，登记首批 76 条新录像为独立闭环验证。冻结种子 19、IDM、32 个候选及合格定义，对照原版、平面风险引导和同预算平面路线筛选。49 条地理分离代表作为冻结的次要比较。最终确认仍需后续新批次或跨自车策略验证。旧录像中 65 条开发与 56 条迁移数据合并仅作为功效假设，估计约需 193 条独立录像，按开发批次单独估计仍为 656 条。[首批冻结计划](chunk01/evaluation/rounds/swept_short_prospective_seed19/plan.json) · [功效敏感性](short_horizon_power.json)

第二批已有 53 条合格录像。第三批之后官方验证列表还剩 2,332 条，已全量登记为第四批。共冻结 14,620 条输入录像。第二至第四批完成后合并保存全部合格快照，并用同城 100 米空间连通分组形成地理子集。首批的录像和已知交点也作为合并批次的去重和地理分离参考。这一步只读取实测输入及准备好的快照。[第二批计数](chunk02/capacity_summary.json) · [最后一批输入](chunk04/av2_validation_ids.json)

第三和第四批分别筛得 65 和 32 条合格录像，第二至第四批共 150 条。另从 AV2 官方训练分区登记了 4,096 条此前未读取的录像，作为单列的外部测试补充批次。Scenario Dreamer 的公开论文给出行为模型训练数据为 Waymo，研究中的筛选参数不使用该 AV2 补充批次的回放结果。先核查录像 UUID、与既有路口的空间交叠和相同的初态资格。保留官方验证分区与补充批次各自的结果。[第三批计数](chunk03/capacity_summary.json) · [第四批计数](chunk04/capacity_summary.json) · [补充批次输入](external_train01/av2_validation_ids.json) · [模型训练说明](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Rowe_Scenario_Dreamer_Vectorized_CVPR_2025_supplemental.pdf#page=14)

第二至第四批已合并冻结全量 150 条快照及同城 100 米分组的 76 个分离代表，全部录像与首批无源 ID 重合，地理分离以已知旧交点为参考。新队列的实测轨迹审计已完成。[合并筛查报告](confirmation_02_04/RESULTS.md)

首批 76 条的 304 次闭环已完成。1.6 秒版检出 28 次合格碰撞，原版与同预算强基线分别为 9 次和 13 次。目标车角速度误差仍有增加。补充训练分区 4,096 条录像中有 63 条合格。合计后续确认队列共有 213 条独立源录像，全部快照哈希核验通过，与首批源 ID 无重合。同城 100 米连通分组为 162 组，103 条代表与已知旧交点分离。实测轨迹的连续 8 秒以内有 196 对车均通过交点。截至这次记录，后续确认队列只完成输入准备和实测轨迹审计。正式回放前先依据开发消融冻结候选方法、比较指标和判定阈值。[首批实测](chunk01/evaluation/rounds/swept_short_prospective_seed19/RESULTS.md) · [真实性核验](chunk01/evaluation/rounds/swept_short_prospective_seed19/FIDELITY_AND_LIMITS.md) · [补充筛查](external_train01/capacity_summary.json) · [合并空间清单](confirmation_combined/spatial_holdout_100m.json) · [实测轨迹审计](confirmation_combined/recorded_route_audit.json)

已登记 213 条确认录像的原版、平面风险及同预算平面路线基线，固定 IDM 和种子 19，核过 236 项输入及源码哈希，其中包括全部地图、CtRL-Sim 权重和动作词表。开发筛选只使用先前的开发、迁移和首批独立试验。确认分析将保留官方验证分区 150 条与补充分区 63 条的结果，以及同城 100 米空间分组。运动评价保留两车固定窗的速度、角速度和接触前可行驶区域覆盖，并加入角加速度。报告实际有效样本数、无法直接观察的窗口以及缺失值界。[冻结基线计划](confirmation_combined/rounds/fixed_baselines_seed19/plan.json)

同一批 213 条快照已按既有转换器构建 GPUDrive 输入。逐项核对了 6,007 个交通对象的原始位置、速度、航向、有效性、车身尺寸及重排后的身份，同时核对路网中心线、路线和自车策略权重。GPUDrive 输入内的辅助路缘由路线偏移生成，道路真实性评价继续使用原始 AV2 地图。转换仅使用原始快照，闭环结果和方法筛选另行登记。[全部 GPUDrive 输入及权重哈希](confirmation_combined/rl_map_conversion/manifest.json)

以窄窗口 GPUDrive 开发轮相对强基线的 5/65 新增、3/65 丢失为假设，在 213 条独立录像中，双侧 0.05 配对检验得到正向结论的功效约为 18.5%，按同样假设约需 1,069 条才能达到 80%。如果复现首批独立 IDM 的 18/76 新增、3/76 丢失，213 条的名义功效超过 99%。该敏感性比较未纳入空间关联或真实性要求，显示两种观察到的效应需要不同样本规模。[强基线配对功效](paired_power_strong_baseline_sensitivity.json)

已生成冻结清单前 12 条录像上的全部 36 条 IDM 基线轨迹，逐一核对了录像、种子和方法对应的文件名。该批次只保存轨迹，关闭了碰撞评价。随后 GPU 继续开发消融，剩余独立基线可复用分批产物。[基线运行目录](confirmation_combined/rounds/fixed_baselines_seed19) · [可续跑入口](../run_collision_round.ps1)

统一评价入口已在首批 76 条独立录像上从保存轨迹完整复算。报告同时校验配对事件、100 米分组、10 ms 插值、共同窗进路及候选预算，并汇总两角色的首秒速度、角速度、角加速度误差、缺失值上界和原始地图覆盖。213 条的运行可按预先登记的数据集名称输出官方验证及补充分区，并要求分区计数逐项相加后与全量配对核对一致。候选冻结后可使用同一个入口。[首批统一证据](chunk01/evaluation/rounds/swept_short_prospective_seed19/COMPARATIVE_EVIDENCE.md) · [统一评价入口](../run_prospective_crossing_analysis.ps1)

冻结清单的第 13 至 36 条录像已完成相同的三组基线轨迹。当前累计 108 条。仍保持只生成轨迹的流程，碰撞结果由最终确认统一计算。[基线计划](confirmation_combined/rounds/fixed_baselines_seed19/plan.json)

第 37 至 60 条录像的基线也已完成，累计 180 条。重新验证了 236 项冻结输入和全部文件对应关系，包含仍需从归档运行的源代码，未生成碰撞评价文件。统一评价入口现会先核验完整轨迹矩阵，并用逐录像记录复算和核对仿真器的原始碰撞汇总。[60 条基线的完整性审计](confirmation_combined/rounds/fixed_baselines_seed19/staging_integrity_60.json) · [独立首批的完整性审计](chunk01/evaluation/rounds/swept_short_prospective_seed19/round_integrity.json)
