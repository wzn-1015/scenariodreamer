# 真实道路初态下的指定车对碰撞生成

当前主线是在闭环仿真中提高指定车对的合格汇入区碰撞率，同时保持轨迹真实性。对照包括原始 CtRL-Sim、指定车回报倾斜和同预算平面风险引导。固定地图、初态、车对和种子，用配对差值和区间报告结果。真实性核查同时报告第三方碰撞、道路贴合和接触前等长窗口的运动指标。由带真实未来的记录检验分布真实性，结合预先登记并有依据的非劣界判定是否达到真实性要求。汇入预测审计作为技术诊断，碰撞生成的结论以本协议的基线对照为准。

目标是在 Waymo 道路和车辆初态的闭环仿真中，提高指定车对在汇入区发生碰撞的比例，同时保留可解释的道路与运动行为。实验固定自车策略、交通模型、候选预算和初态，记录目标碰撞、无关碰撞、道路走廊、速度变化与航向变化。原有无碰撞汇入顺序任务保留为另一种事件条件。

## 第一轮复验

- 14 个已冻结的 Waymo 独立初态用于开发复验。已观察的种子 0 单列，预先固定的种子 1、2 用于检查随机性。每个场景、种子均生成 `original`、`envelope_ahead` 和 `track_ahead` 三条回放，新增最多 84 条轨迹。
- 首个目标车对的有向包围盒重叠定义为碰撞。在该帧之前，两车须持续可见且保持在各自的路线走廊内。自车与目标车从初态到首碰帧均不得和第三方碰撞。初态已接触、没有碰撞前观测或前序可见性缺失的案例仍计入分母。另报原始目标碰撞、符合碰撞前条件的目标碰撞、碰撞位置、无关碰撞、速度变化和角速度。走廊阈值沿用实验原口径，即中心线 2 米且方向余弦至少 0.68。
- 运动量按碰撞前有效帧提取，使用与未碰撞回放相同的最大 3 秒前缀用于分布诊断，并标出早停样本。原始 Waymo 未来标签尚未接入此评测，因此现阶段的道路与运动指标是内部诊断。
- 统计以场景为配对和重采样单位，先在场景内对固定种子取平均。所有回放均保留。复验验证现有观察，不能充当独立地图验证。
- 冻结一组额外的确认场景，排除两组已有 Waymo 实验所用的全部分片。继续使用初态与几何筛选，保留简单路线和至少 40 米共享段下游长度。按固定扫描顺序收集最多 48 个独立原始场景，最多扫描 50,000 份快照。预留场景只在方法与对照锁定后运行用于正式结果的回放。

第一轮已完成。新种子合计每组 28 次回放，路线引导相比旧联合前瞻将指定车对碰撞从 5/28 提到 6/28，满足碰撞前条件的碰撞从 1/28 提到 3/28。相对于强对照的区间跨过 0，运动平顺性代理也没有同步改善。详见[复验结果](waymo_prospective/rounds/collision_replication/RESULTS.md)。

## 投稿前需要的证据

1. 在未用于调参的初态和预先锁定的种子上，指定车对碰撞与满足道路条件的碰撞相对于同预算强对照都有可复验的增益，并报告按场景重采样的配对区间。
2. 报告目标碰撞与轨迹质量的权衡。检查碰撞地点、非目标碰撞、道路贴合、速度、纵向加速度与角速度的分布。获得同来源未来轨迹后，补充与真实运动和道路特征的分布比较。
3. 对照至少包含原始 CtRL-Sim、其原生碰撞回报倾斜、同预算的通用风险引导和路线候选。消融道路条件、车辆交互预测及其组合，记录候选支持、耗时和失败模式。
4. 与已有可控危险场景生成方法核查方法区别。验证固定 IDM 以外的一种自车策略，以及另一类道路交互。公布复现入口、队列哈希、运行日志和负结果。若发现收益只依赖某个种子或特定初态，保留为诊断并重新审查方法假设。

## 文献定位与开发消融

- SAFE-SIM 已检验碰撞引导与真实性正则化，并报告非目标车辆先碰撞的失败案例。SAGE 将硬约束与软偏好分开训练。SaFeR 已有可行性约束下的动作 token 重采样。因此碰撞奖励、真实性权衡和 token 重排均为已知思路。[SAFE-SIM](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/3157_ECCV_2024_paper.php) · [SAGE](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c4ca524e4aee9145b2714c0393db98f8-Abstract-Conference.html) · [SaFeR](https://arxiv.org/abs/2603.04071)
- Any2Critical、CounterScene 与 RiskFlow 已从道路上下文、交互依赖或物理动作空间改进危险场景生成。当前可检验的窄问题是在同一真实初态、固定车对和 32 个动作预算下，道路图约束的短时预测能否提高有道路约束的首碰覆盖，并解释预测有支持但闭环未实现的情况。适用范围与投稿贡献取决于实验。[Any2Critical](https://ojs.aaai.org/index.php/AAAI/article/download/40861/44822) · [CounterScene](https://arxiv.org/abs/2603.21104) · [RiskFlow](https://arxiv.org/abs/2606.06423)
- 在开发队列和种子 0 测试 `risk_distance` 与 `risk_route`。二者共享原始动作分布、前 32 个候选、道路可行性筛选、短时碰撞筛选、运动连续性项及固定词表噪声，唯一消融为碰撞评分用平面匀速还是沿两车各自路线匀速。同一轮加入 `target_rtg`，复用官方 -10 回报倾斜强度，只修改指定车的回报采样。此轮用于开发筛选，冻结确认队列继续保留。

已完成种子 0 的[开发消融](waymo_prospective/rounds/collision_map_forecast_pilot/RESULTS.md)。道路路线组较平面风险组多 1 次满足碰撞前条件的目标碰撞、少 4 次路线偏离、多 1 次无关碰撞。固定代码和参数进行种子 1、2 的配对复验。该比较的后续决策优先看相对平面风险组的受约束碰撞、运动和无关碰撞。

确认时同时报告全程受约束碰撞、以及首次碰撞时两车都位于共享车道起点 −10 至 +15 米的受约束碰撞。区间沿用本轮风险评分在查看结果前设定的空间范围。若路线版仍增加无关碰撞，优先在开发队列上做独立的短时第三方接触筛选消融。固定两车路线预测、候选集与其余打分，核对能否减少指定车在首碰前撞上其他参与者。所有全程汇总保留，不以区域内指标掩盖下游事件。

已完成[新种子复验](waymo_prospective/rounds/collision_map_forecast_replication/RESULTS.md)。道路路线预测把目标碰撞从 7/28 提到 10/28，受约束碰撞从 3/28 提到 5/28，无关碰撞均为 2/28。由于开发种子 0 有一例新增的第三方碰撞，继续检验 `risk_route_guard`。仅在原有可行候选里增加未来 0.6 秒的包围盒接触筛选。当至少一个候选预测无第三方接触时，在这些候选内按原方法选择。当所有可行候选都被标记时，保留原先评分并记录，避免绕过原有可行性检查。使用同 14 个开发场景、种子 0、1、2，复用 `risk_route` 对照。

[短时筛选消融](waymo_prospective/rounds/collision_background_guard/RESULTS.md)完成。两组 42 个配对的目标碰撞、受约束碰撞和无关碰撞计数相同；加入筛选时目标车多偏离一次。采用原道路风险版本进入确认。等长运动窗口比较显示道路风险相对平面风险角速度波动较小，但 0.5 秒差分的纵向加速度波动更大，继续报告各项细分指标。

## 独立分片与跨规划器验证

实际筛选穷尽了 44,768 份符合分片和命名条件的候选快照，获得 37 个独立原始场景、30 个数据分片，与前两组实验的源分片交集为空。确认阶段使用全部 37 个场景，锁定种子 3，比较 `original`、`target_rtg`、`track_ahead`、`risk_distance` 和 `risk_route`。共 185 条回放。首要比较是道路风险与同预算平面风险的受约束汇入区碰撞，同时报告全程目标碰撞、第三方、走廊及共同无接触窗口的加速度、急动度和角速度。首轮确认结果以场景为重采样单位，并用数据分片聚类重采样检验敏感性。如证据不足，继续扩大独立样本与种子，保留本轮真实结果。

另外用项目公开的 GPUDrive `pretrained.pt` 检查对第二种自车策略的迁移。使用同 14 个开发场景、种子 0、`original`、`risk_distance`、`risk_route`。用项目自带格式转换器为同一几何生成规划器输入，路线边界是由转换器构造的辅助线。IDM 与 RL 的轨迹分目录保存。研究使用真实未来轨迹的现实性评测仍需带轨迹的 WOMD 验证数据。

[跨策略试验](waymo_prospective/rounds/collision_rl_policy_pilot/RESULTS.md)完成。道路预测的受约束汇入区碰撞为 0/14，平面风险为 1/14，原始 CtRL-Sim 背景为 2/14。两次原始组的合格碰撞在道路引导下分别变为自车偏离和第三方接触，当前方法的跨策略增益未建立。AdvScene 的作者也指出其强化学习后训练的失效模式对未见规划器迁移有限。Scenario Orchestration 将目标交互是否发生与规划器是否失效分别评测，KG-ASG 则在闭环中做单主碰撞归因并引入规划器反馈。以此为依据，下一项开发诊断是比较可观测的自车速度变化能否解释固定速度预测的误差，尤其是引导丢失原有碰撞的场景。[AdvScene](https://arxiv.org/abs/2609.20103) · [Scenario Orchestration](https://arxiv.org/abs/2611.09888) · [KG-ASG](https://arxiv.org/abs/2605.18895)

自车响应的离线诊断已完成。用最近 0.5 秒的速度变化预测平滑衰减的加速度后，2.4 秒车对中心距离误差在 IDM 上由 4.99 降至 4.69 米，在 RL 上由 4.49 升至 4.73 米。RL 在 1.2 秒也未下降。该诊断只使用已发生的仿真轨迹评估预测，未证明闭环收益，当前不把这项简单修正纳入方法。

下一项开发消融检验预测收益不明确时保留交通模型动作。当原模型当前采样 token 已在 32 个候选内且满足同一可行性筛选时，只有引导选择的总代价改善大于 1.3 才替换。只看接触距离项时，1.3 个代价单位等价于约 2.6 米。用开发原始回放中 1.2 秒预测误差的 75 分位数决定该尺度，IDM 为 2.40 米、RL 为 2.58 米。两种策略固定同一门槛、同一批 14 个开发场景和种子 0。比较原方法与此消融的事件新增及丢失、干预频率和同窗质量，冻结队列不参与参数选择。

当前两个项目目录未发现原始 TFRecord；官方说明 WOMD 测试集不提供真实未来数据。后续现实性评估使用带未来轨迹的验证分片。目标碰撞作为压力测试有效性单列，运动、道路与第三方交互分项报告。官方 Sim Agents 综合现实性包含与真实日志碰撞分布的似然项，正式比较时也应保留它的原定义。[WOMD 数据格式](https://waymo.com/open/data/motion/) · [Sim Agents 指标实现](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/wdl_limited/sim_agents_metrics/metrics.py)

37 个冻结场景的 IDM 确认批次位于 `waymo_collision_holdout/rounds/idm_seed3_confirmation`。续跑入口是 `experiments/merge_event_control/run_collision_round.ps1 -Round experiments/merge_event_control/waymo_collision_holdout/rounds/idm_seed3_confirmation -Cohort experiments/merge_event_control/waymo_collision_holdout`。轨迹完整后执行同目录 `motion_compare.py` 与 `holdout_report.py` 生成等长窗口诊断和按分片重采样的报告。

[独立分片确认](waymo_collision_holdout/rounds/idm_seed3_confirmation/RESULTS.md)的 185 条回放均已完成。道路风险相对于平面风险的目标碰撞为 16/37 对 10/37，合格汇入区碰撞为 11/37 对 5/37，第三方接触为 3/37 对 5/37。合格汇入区碰撞率差值 +16.2 个百分点，分片重采样 95% 区间 [2.8, 29.7]。29 个等长运动窗口中，道路风险的绝对角速度 P95 中位数由 0.407 降至 0.280 rad/s，绝对加速度和急动度 P95 分别由 2.42 增至 3.47 m/s²、由 5.04 增至 7.08 m/s³。当前证据支持预设汇入条件下的 IDM 增益，整体真实性和跨策略能力仍待解决。未来方法继续在开发队列调试，当前确认队列的表现保留在首次冻结版本名下。

不确定性门槛的开发消融已登记为 `waymo_prospective/rounds/collision_uncertainty_idm` 与 `collision_uncertainty_rl`。每轮单独使用项目根目录的同一个运行入口，对齐两种自车策略各自的已有对照。关注此前合格碰撞是否得以保留，以及运动差异是否缩小。

[门槛消融](waymo_prospective/rounds/RESULTS_collision_uncertainty.md)已完成。相对道路路线联合前瞻，IDM 的合格汇入区碰撞从 3/14 降至 2/14，GPUDrive 从 0/14 升至 1/14，仍低于原始 CtRL-Sim 的 2/14。两组的场景配对区间均包含 0，等长接触前窗口的急动度均升高。该门槛保留为开发消融，独立确认继续沿用已锁定的道路风险版本。续跑可先用已保存的轨迹定位 GPUDrive 中原始组成功、道路风险组丢失的案例，检查走廊偏离及首次第三方接触发生在何时，再确定下一项单因素改动。

两种自车策略的新门槛消融均已完成，各新增 14 个闭环回放。IDM 的合格汇入事件从 3/14 到 2/14，第三方接触从 2/14 到 0/14；同窗加速度 P95 中位数从 3.07 降至 2.75 m/s²，急动度 P95 从 6.40 升至 8.23 m/s³。RL 的合格汇入事件从 0/14 到 1/14、指定车对碰撞从 2/14 到 4/14，第三方接触保持 1/14；原始 RL 背景组的合格汇入事件为 2/14。两种策略均未建立全面的质量收益，独立确认仍沿用原道路预测配置。

追加种子 4 的独立场景复验位于 `waymo_collision_holdout/rounds/idm_seed4_replication`。对同 37 个冻结场景只比较平面风险与道路路线风险，沿用原候选和参数。新增 74 个回放，复用种子 3 已有的 74 条，分别及合并报告两个种子的结果。后续如继续调整干预门槛，只在开发队列验证，独立数据用于锁定版本的确认。

[两种子确认](waymo_collision_holdout/rounds/idm_seed4_replication/RESULTS.md)已完成。合格汇入区碰撞分别为 5→11 和 4→6，合计 9/74→17/74，差值 +10.8 个百分点，分片重采样 95% 区间 [−1.2, 22.4]。指定车对碰撞为 19/74→25/74，第三方碰撞为 9/74→8/74。58 个等长观察窗口显示道路风险的航向变化较小，纵向加速度和急动度波动更大。追加种子后，主比较的区间包含 0。按初态下两种 2.4 秒相对位置预测的分歧程度做事后分层，低分歧组为 4/38→5/38，高分歧组为 5/36→12/36。该分层只提出假设，后续需在新来源和新种子上按预登记条件验证。

本轮新增并核对了 581 条回放。当前研究判断为可继续开发，论文结论尚未达到投稿证据。下阶段优先获取带真实未来轨迹和道路边界的 WOMD 验证分片，在新分片上预登记检验两类路段的效果差异；以同预算对照先解决纵向运动波动和跨自车策略失效，再复评目标碰撞。当前可用测试快照已经完成指定筛选，原始验证轨迹尚未接入。

[汇入预测审计](waymo_collision_holdout/rounds/forecast_audit/RESULTS.md)在固定 IDM 队列上得到 2.4 秒相对位置误差 11.26→6.08 米，GPUDrive 为 10.12→7.05 米。Argoverse 2 的 2,048 个外部场景筛出 50 个汇入车对，2.4 秒有 22 个配对，平面匀速与中心线误差分别为 4.03 和 4.60 米。确定性延长道路后，实测差值为 +0.15 米，区间 [−0.81, 1.26]，覆盖为 36 个配对。

[同初态的独立实测确认](waymo_collision_holdout/rounds/forecast_audit/confirmation/RESULTS.md)使用 4,096 个新的 AV2 日志。对恒转率的主比较中，36 个完整同初态配对的仿真中心线收益比实测多 0.65 米，区间 [0.08, 1.32]。缺失终点确定性界和导航敏感性检查均已完成。以汇入预测仿真评测为范围的[英文稿](waymo_collision_holdout/rounds/forecast_audit/MANUSCRIPT.md)与[复现实验入口](waymo_collision_holdout/rounds/forecast_audit/REPRODUCE.md)已整理。该论证独立于碰撞生成性能，采用原始交通策略运行配对。

## 持续执行

新一轮补齐了独立 Waymo 测试队列缺失的种子 4 原版回放。37 个场景、两个种子合计，合格汇入区碰撞为原版 **0/74**、平面风险 **9/74**、道路路线风险 **17/74**。道路路线风险相对原版的增益为 +23.0 个百分点（分片 95% CI 11.1–35.7），相对平面风险的区间仍跨零。固定 1.5 秒窗口中，道路路线风险相对平面风险的加速度和急动度仍显著偏大。[同口径碰撞与运动](waymo_collision_holdout/rounds/reference_motion_audit/RESULTS.md)

37 个 AV2 同初态实测配对确认原版仿真的急动度已高于真实日志。官方词表逐帧重建和递归重建的离线对照进一步定位出部分离散化误差。运动质量实验先比较真实尺度惩罚的权重 1 和 4，再区分软惩罚与可行候选子集。前两轮保留开发集 3/14 的合格碰撞，两项纵向运动的配对差中位数均为零。[真实日志与词表](waymo_collision_holdout/rounds/reference_motion_audit/RESULTS.md) · [权重 1](waymo_prospective/rounds/motion_prior_pilot/RESULTS.md) · [权重 4](waymo_prospective/rounds/motion_prior_strong_pilot/RESULTS.md)

外部复验新增扫描本地全部 7,287 个符合命名的 Waymo 验证快照，通过固定汇入筛选共 7 个场景。该队列用于小规模迁移检查，出现有方向性的结果也需扩大来源后确认。[新队列](waymo_validation_motion/cohort_testing.json)

运动边界版本在独立 Waymo 验证场景的合格碰撞为 **1/7**，平面风险 **2/7**。同初态 AV2 两种子中为 **3/26**，平面和道路基线均为 **2/26**；第三方碰撞随之增加。单步历史运动先验在开发集减少一个合格碰撞，未达到联合验收条件。保留这些结果，当前转向有真实数据支持的序列运动表示和扩展评估。[Waymo 独立迁移](waymo_validation_motion/rounds/motion_envelope_seed5/RESULTS.md) · [AV2 两种子](av2_motion_transfer_all_pairs/rounds/seeds6_7/RESULTS.md) · [历史运动先验](waymo_prospective/rounds/motion_temporal_pilot/RESULTS.md)

等预算词表序列搜索在两批真实日志中减小急动度。41 条只用历史估计参考轨迹的样本中，急动度 P95 配对差为 **−3.23 m/s³**（−3.73 至 −2.26），相对真实轨迹的终点误差差值约 **+0.18 mm**（−8.56 至 3.76 mm）。该收益目前只在离线解码中得到验证。另冻结了 4,096 个与所有既有 AV2 清单无交集的验证日志，下载及筛选使用新的输出目录。[离线配对结果](waymo_collision_holdout/rounds/reference_motion_audit/RESULTS.md) · [扩展清单](av2_motion_transfer_expansion/sources/av2_validation_ids.json)

扩展 4,096 条已全部下载并记录源文件摘要，固定筛选得到 9 个闭环场景。新来源复验确认离线序列降抖；冻结的因果短时预测器在新增 512 条日志上的 0.4 秒误差由 **0.206 m 降至 0.118 m**。开发集的四步匀速延续候选只有 2/14 合格事件，低于原道路对照 3/14。下一项已登记的单因素实验只把四步运动参考的匀速外推换成冻结的 0.4 秒预测器。[扩展队列](av2_motion_transfer_expansion/cohort_testing.json) · [四步在线诊断](waymo_prospective/rounds/motion_sequence_pilot/RESULTS.md) · [冻结实测预测器](waymo_collision_holdout/rounds/reference_motion_audit/RESULTS.md) · [闭环消融登记](waymo_prospective/rounds/motion_learned_pilot/plan.json)

新增 AV2 队列中道路风险与运动边界均为 3/9 合格碰撞，平面风险 1/9，原版 0/9。四组均无第三方碰撞。在 66 个独立场景的探索性跨队列汇总中，道路相对平面为 +6.1 个百分点（95% CI −2.3 至 +14.4），队列等权估计降至 +1.1 个百分点。冻结短时预测器换入四步在线排序后，开发集仍为 2/14，等长窗口的配对急动度差距区间跨零。[AV2 扩展结果](av2_motion_transfer_expansion/rounds/seed8/RESULTS.md) · [学习参考闭环消融](waymo_prospective/rounds/motion_learned_pilot/RESULTS.md)

开发集 269 个接触前时间窗用于比较道路中心距离与预测车辆轮廓间距。后续 2.4 秒内实际净距 ≤1 米的标签共有 47 个正窗口，来自 6 个场景。保持相同路径外推时，平均精度从中心距离的 0.809 降至轮廓距离的 0.700，当前保留中心距离。两种代理分数只比较相同对手、道路与时间窗，窗口重复不能当作独立场景。

从扩展日志中再筛出 16 个更早启动的独立场景。固定筛选时刻为日志第 39 或 44 帧，且不复用上轮 9 个来源。预登记种子 9 上的原版、目标 RTG、平面风险、道路风险和运动边界。另登记逐帧动作噪声的单因素开发消融，时序相关方法沿用候选预算和风险分数，改变抽样的时间相关性。相关噪声在连续动作探索中有先例，交通词表的闭环结果需独立验证。[启动时机队列](av2_motion_transfer_anchor_challenge/rounds/seed9/plan.json) · [时序噪声消融](waymo_prospective/rounds/correlated_sampling_pilot/plan.json) · [Colored Noise in PPO](https://arxiv.org/abs/2312.11091) · [Closed-Loop Supervised Fine-Tuning of Tokenized Traffic Models](https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_Closed-Loop_Supervised_Fine-Tuning_of_Tokenized_Traffic_Models_CVPR_2025_paper.html)

时序相关噪声的合格碰撞为 1/14，原道路风险为 3/14，第三方碰撞均为 2/14。配对急动度中位数下降 0.85 m/s³，区间跨零。旧开发场景种子 1、2 的前视离开走廊诊断显示，0.4 秒预测横向偏离的平均精度为 0.845，仅看当前横向偏离为 0.586。在原道路引导子组内对应为 0.810 与 0.600，种子 0 同子组未复现提升。预登记三个种子的闭环消融来判断这项筛选能否迁移到决策。另在 16 个 AV2 初态上冻结了 8 条回放预算的筛选排名，检验道路几何能否辅助分配回放预算。[噪声结果](waymo_prospective/rounds/correlated_sampling_pilot/RESULTS.md) · [种子 1、2 诊断](waymo_prospective/rounds/merge_proxy_audit_seeds1_2.json) · [闭环前视计划](waymo_prospective/rounds/corridor_lookahead/plan.json) · [冻结的初态排名](av2_motion_transfer_anchor_challenge/rounds/seed9/initial_risk_screen.json)

0.4 秒车道前视在 Waymo 开发集三个种子中为 9/42 合格事件，原道路风险为 8/42。两个 AV2 队列合计，两组均为 5/25，平面风险为 3/25。前视相对平面的第三方碰撞多 2/25，相对原道路组多 1/25，未复现开发阶段的联合改善。加入较早起点队列后，原道路风险相对平面风险在 82 个场景的探索性汇总为 +4.9 个百分点（95% CI −1.8 至 +11.6），队列等权为 +0.9 个百分点（−8.1 至 +9.6）。[车道前视开发](waymo_prospective/rounds/corridor_lookahead/RESULTS.md) · [车道前视 AV2 汇总](waymo_prospective/rounds/corridor_lookahead/av2_transfer_summary.json) · [较早启动 AV2 回放](av2_motion_transfer_anchor_challenge/rounds/seed9/RESULTS.md) · [五队列汇总](waymo_collision_holdout/rounds/reference_motion_audit/pooled_transfer_with_anchors.json)

INTERACTION 的发布档案通过 SHA-256 验证。两个地点的 26 段记录用于独立真实运动测量。严格按 Lanelet2 两侧端点连接时两张地图均无共同后继。在中国站点有两个宽度收至零的终止车道，与继续通行的相邻车道共享边界，且末端距离接收车道起点小于 3 米。按此规则只补两条连接。两条接收路径的可测下游长度约 38 至 39 米，因此独立挑战用 35 米最低地图覆盖，目标事件区仍止于汇入后 15 米。固定资格从 11 个记录文件中筛得 21 个同初态样本，按记录文件聚类。所有回放保留真实车长车宽。[无人机轨迹与测量可比性](waymo_collision_holdout/rounds/reference_motion_audit/RESULTS.md) · [闭环外部队列](interaction_taper_35m/rounds/seed10/plan.json)

初始相位对照将指定车辆置于前后 0.5 秒范围内的另一实测状态，要求候选仍符合支路接近、可见性及初始无重叠。两个干预组从相同的 11 个最大候选预算下筛出一个状态，分别使用固定随机抽样与道路前瞻距离。原初态作为第三组。每个条件沿用相同的原版闭环策略、场景名称和随机种子。离线选择使 21 个场景的预测最近距离中位数下降 2.20 米，实际闭环碰撞和运动误差单独评估。相位变更的车辆状态来自真实时间戳，两车改后的同步状态属于反事实。[初态评分审计](interaction_taper_35m/initial_phase_audit.json) · [随机相位组](interaction_initial_phase/random_phase/rounds/seed10/plan.json) · [道路相位组](interaction_initial_phase/road_phase/rounds/seed10/plan.json)

用真实录制轨迹做同一相位规则的离线对齐，净距 ≤1 米为原始时序 1/21、随机相位 7/21、道路相位 15/21，三组同处目标区均为 20/21。闭环前补登记了同候选集合内最小到达时间差的相位基线，其选择幅度更接近道路相位，且 17/21 个初态完全一致。到达时间基线的离线净距 ≤1 米为 14/21。改变时间关系和初态做仿真压力测试已有先例，当前检验的是只改变已测得的初态、随后运行原交通策略时，几何筛选的收益能否经过闭环并维持运动与第三方指标。[真实轨迹对齐诊断](interaction_initial_phase/observed_trajectory_alignment_with_eta.json) · [到达时间基线](interaction_initial_phase/eta_phase/rounds/seed10/plan.json) · [SAFE-Sim 补充实验](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03157-supp.pdf) · [不同起始时机的场景分析](https://arxiv.org/abs/2103.07403)

INTERACTION 同初态动作引导的合格碰撞为原版 0/21、平面风险 5/21、道路风险与车道前视各 1/21。把该队列加到跨来源汇总后，道路风险相对平面风险在 103 个场景上的探索性合格碰撞差为 0.0 个百分点（95% CI −7.0 至 +6.5）。换成只调整初始相位后，原初态、随机、道路排序、到达时间排序分别为 0、0、4、5 次，分母均为 21。加入 0.5 秒初段净空筛选后两个排序均为 3/21，第三方碰撞均为 0/21。结果支持真实状态的相位调整可改变碰撞检出，当前道路排名仍未建立对同预算强基线的优势。[外部动作引导](interaction_taper_35m/rounds/seed10/RESULTS.md) · [跨六队列汇总](waymo_collision_holdout/rounds/reference_motion_audit/pooled_transfer_with_interaction.json) · [相位对照](interaction_initial_phase/RESULTS.md) · [净空对照](interaction_initial_phase_clearance/RESULTS.md)

横向交叉的完整闭环开发组覆盖 GL 地点 14 个初态，外部验证覆盖 MA、EP1 的 17 个初态。固定交点各 8 米的空间窗口和启动后至少 0.5 秒的时间门槛。保留实测初始运动的车身轮廓在开发组为 3/14，平面与到达时间均为 4/14；外部组为 3/17，原版 2/17，平面和到达时间均为 1/17。外部组中候选相对原版的碰撞差 95% 区间 −11.8 至 +23.5 个百分点，真实急动度误差减小，但共同接触前窗口的走廊偏离由 5/17 增至 7/17。冻结的初态空间切换规则不提高外部检出。[开发对照](interaction_crossing_zone8/development/rounds/seed11/RESULTS.md) · [外部对照](interaction_crossing_zone8/holdout/rounds/seed12/RESULTS.md)

补入 4 个不同录像后，21 条外部初态的合格碰撞为原版 3、平面距离 1、到达时间 3、保留初始运动 4。候选相对原版和到达时间差均增加 4.8 个百分点，两项的 95% 区间均为 −9.5 至 +19.0。共同接触前、最多 2.4 秒的候选横向偏离超过 2 米为 5/21，原版 3/21，平面距离 9/21。对候选单独加 0.4 秒走廊筛选，在开发组中将配对偏离由 6/14 降至 4/14，合格接触保持 3/14。[合并外部数据](crossing_external_combined.json) · [横向阈值](crossing_lateral_sensitivity.json) · [走廊消融](interaction_crossing_zone8/development/rounds/approach_guard_seed11/RESULTS.md)

把干预移到录制初态后，GL 的原始初态、预计到达时间排序、预计车身净距排序各检出 3/14、5/14、4/14 次合格碰撞。两种排序均只使用同一个净空约束下的实测相位候选，之后都运行原版交通策略。17 个外部初态中仅 5 个存在符合该筛选的候选，继续分开报告完整队列和实际可调整范围。另冻结了 39 个未见录像的低速交叉案例，记录初速限制和地理划分。[初态相位开发结果](interaction_crossing_phase/development/RESULTS.md) · [低速队列说明](CROSSING_CAPACITY.md)

初态相位外部复验完成。同步录像初态、单一速度到达时间、多速度平面距离、多速度到达时间分别为 2/17、2/17、0/17、1/17。多速度到达时间相对单一速度在 1/17 个初态改变了选择，且丢失该场景的原合格碰撞。全程走廊偏离为 8/17，原始初态为 6/17。开发组的改善尚未外部复现。[相位外部对照](interaction_crossing_phase/holdout/RESULTS.md)

在 21 个外部横向交叉初态的逐场景核对中，保留初始运动相对原版和到达时间差均新增 2 个合格碰撞、丢失 1 个原有合格碰撞。相对平面距离新增 3 个，丢失 0 个，配对精确双侧检验 p=0.25。以上配对差异集中在 MA，样本不足以确认新地点上的效果。

事后空间敏感性检查保持 0.5 秒时间门槛与全部分母。把交点前后范围从预设 8 米缩到 6 米，候选与原版均为 3/21，到达时间为 2/21，平面为 1/21。放宽到 10 米，候选为 4/21，原版与到达时间均为 3/21，平面为 2/21。相对平面的三个新增主口径事件中，两个在平面组也有指定车对接触，但接触前已离开走廊；另一个平面组接触点距交点 9.51 米。结论应以预设 8 米为准，并报告对空间定义的敏感性。

低速外部组完成。平面距离为 2/7 合格检出，原版、到达时间与保留初始运动车身法均为 0/7，五组各有 1/7 第三方碰撞。加走廊筛选后，车身法合格检出升至 1/7，全程偏离从 4/7 降至 2/7，与原版、平面组相同。接触前共同窗口偏离从 3/7 降至 2/7。这一次新增合格接触在平面组已存在。将低速作为单独分层报告。[低速外部原对照](interaction_crossing_lower_speed/holdout/rounds/seed12/RESULTS.md) · [低速外部走廊筛选](interaction_crossing_lower_speed/holdout/rounds/approach_guard_seed12/RESULTS.md)

低速开发组离线核对 32 个独立录像的 83 个实测窗口，实际净距至多 1 米的窗口有 9 个，来自 5 个录像。平面预测对 1 米净距标签的 AP 为 0.757，保留初始运动为 0.476；按录像重采样的差值区间 −0.100 至 +0.667（2,500 次抽样，10 次无正例不纳入）。两种预测在 1 秒的相对位置误差为 0.567 和 0.672 米，2.4 秒为 3.571 和 2.849 米。长时位置更准与短时接近排名更好可同时分属不同模型。后续固定同预算平面参考，优先检验其与前视走廊筛选的组合及跨种子稳定性。[实测低速预测](interaction_crossing_lower_speed/development/real_forecast_audit.json)

平面评分复用原 0.4 秒走廊筛选后，在 GL 开发组从 4/14 升至 5/14，相对原版 3/14。唯一新合格事件源于接触前偏离消失。共同接触前窗口中平面两组偏离均为 3/14。低速外部种子 12 平面原版及加筛选均为 2/7，原模型和到达时间组均为 0/7。指定车全程偏离为 2/7 至 0/7，共同接触前窗为 1/7 至 0/7。两组第三方碰撞均为 1/7。开发组与低速组所有未实际剔除候选的 13 条回放逐帧相同。发现运动评估原先只按方法名称识别交叉试验后，改用队列场景类型，按原登记口径重新计算共同窗口。轨迹及碰撞判定不依赖该评估分支。[GL 结果](interaction_crossing_zone8/development/rounds/planar_guard_seed11/RESULTS.md) · [低速结果](interaction_crossing_lower_speed/holdout/rounds/planar_guard_seed12/RESULTS.md)

AuthSim 已用相对安全域区分压力强度与自然行为，CARS 用反事实的谨慎驾驶策略检查碰撞可避免性，Waymo Sim Agents 以实测和仿真分布评估多维现实性。本实验报告的合格接触约束空间、时间和第三方接触。它只能检验路线一致性和压力测试产出，碰撞责任或完整交通规则真实性需要其他证据。独立环岛组继续核对合格事件、第三方接触、走廊及真实运动误差。[AuthSim](https://doi.org/10.1109/TITS.2025.3586608) · [CARS](https://arxiv.org/abs/2605.13751) · [Waymo Sim Agents](https://arxiv.org/abs/2305.12032)

低速种子 13 复现两个平面组各 2/7 的结果。合并种子 12 和 13，以七个录像为独立单位，原版 0/14，平面与加筛选各 4/14，到达时间 1/14。加筛选相对平面的全程偏离 4/14 至 1/14，共同接触前窗口 3/14 至 1/14，第三方双方均 3/14。以原地图道路多边形做探索性车身面积核对，相对平面，偏差事件为 2/12 至 1/12，真实窗口为 0/12。测试已验证新增的矩形面积测量可处理完全覆盖、半覆盖、无覆盖、旋转及空轨迹。下一份录像集合来自未用过的环岛，计划与 40 个地图快照在仿真前已锁定。其 101 个真实短时观察窗口没有出现净距 1 米内正例，因此只报告预测位置误差与独立闭环结果。[两种子对照](interaction_crossing_lower_speed/holdout/rounds/planar_guard_seeds12_13/RESULTS.md) · [环岛容量](CROSSING_CAPACITY.md) · [环岛实测预测](interaction_roundabout_crossing/real_forecast_audit.json)

独立环岛 160 条闭环回放已完成。合格碰撞为原版 2/40、平面 4/40、到达时间 3/40、平面加筛选 6/40。相对平面净增 5.0 个百分点（95% 区间 0 至 +12.5，精确配对 p=0.50），两次增量均来自接触前偏离被消除，原四次检出保留。共同接触前偏离 32/40 至 16/40（差 −40.0 个百分点，区间 −55.0 至 −25.0），第三方保持 2/40。相对平面急动度误差中位差为零，区间 0 至 +0.89 m/s³。相对时间差的急动度误差中位差上升 0.99 m/s³。道路车身覆盖改善了平面对照中的一例，相对原版多一例。全部合格接触来自 FT 的同一车道对，该结论仍需在新场地及新种子上验证。后续优先复验跨来源，另针对时间差组的动力学优势检查平面排序本身的运动正则项。[环岛完整结果](interaction_roundabout_crossing/holdout/rounds/planar_guard_seed14/RESULTS.md)

已冻结并启动 56 个其他数据来源初态的 AV2 横向交叉对照。用真实通过筛出录像、提前到实际观测初态，统一记录 8 米物理窗口、0.5 秒门槛、指定车对、同预算平面和时间基线及种子 15。录像横跨六城，逐城报告，车辆尺寸使用固定类别常量。续接时先检查已落盘的 GPU 回放和以下计划，完整后做真实运动对齐和接触前走廊审计。[跨域冻结计划](av2_crossing_observed_cohort/rounds/planar_guard_seed15/plan.json)

补充三组同窗核对后，环岛 36 组中平面相对到达时间差的急动度误差中位差为 0.00 m/s³，平面加筛选相对到达时间差为 +0.78，位置反算速度时为 +0.56。现有回放不足以判断是硬筛选自身还是评分与筛选的交互作用。恒定转率和方向联合判定在筛选组中提高了离开走廊的预测命中，同时把误报从 1 帧提高到 24 帧。已冻结到达时间差加原筛选的交叉消融，保持 32 个候选、原 0.4 秒判断、回退规则和随机种子，复用已有对照；AV2 完整回放和运动报告结束后再串行使用 GPU。闭环离散交通模型的既有研究将推理分布偏移与学习阶段的邻近状态恢复作为关键问题，本实验只检验推理端排序和过滤的组合效果。[同窗复核](interaction_roundabout_crossing/holdout/rounds/planar_guard_seed14/RESULTS.md) · [GL 消融计划](interaction_crossing_zone8/development/rounds/eta_guard_factor_seed11/plan.json) · [环岛消融计划](interaction_roundabout_crossing/holdout/rounds/eta_guard_factor_seed14/plan.json) · [SMART](https://proceedings.neurips.cc/paper_files/paper/2024/hash/cef5c8dec67597b854f0162ad76d92d2-Abstract-Conference.html) · [CAT-K](https://arxiv.org/abs/2412.05334)

### 稀疏事件和真实路线复核

增加完整网格核验，逐场景列出合格事件新增和丢失，并对同一原始录像内全部种子联合交换方法标签。两种子低速组相对原版的 4 次新增来自 2 段录像，录像级双侧精确检验 p=0.50。环岛相对平面也是 2 段新增且无丢失，p=0.50，两个地点等权后的描述性差值为 +2.56 个百分点。去掉 FT 后只剩 EP 的 1 对且无合格事件，不能据此推断其他地点的效应。单录像单种子时，符号翻转与双侧条件精确 McNemar 一致；将多个种子视作独立录像会夸大证据。[环岛配对明细](interaction_roundabout_crossing/holdout/rounds/planar_guard_seed14/crossing_paired_evidence.json) · [低速配对明细](interaction_crossing_lower_speed/holdout/rounds/planar_guard_seeds12_13/crossing_paired_evidence.json) · [配对二元精确检验](https://doi.org/10.1186/1471-2288-13-91)

把真实轨迹两车的初态与冻结地图逐场景核对。AV2 2.4 秒内仅 3/56 对都曾进入交点 2.5 米范围，沿真实连续记录追踪到最多 8 秒时为 56/56，较迟进入的车辆距初态时间中位数为 4.1 秒。按冻结的 2 米偏移及方向判据，AV2 的 2.4 秒窗内 4/56 对在接近时至少一车已偏离参考路径，环岛为 23/40。真实驾驶也可能偏离冻结路径，因此走廊指标只衡量路线贴合。保留原定宽度和运动窗口，额外报告评分时改变宽度与延长共同可见的接触前窗口的敏感性，两项均不改动回放。环岛较长窗仍受最早碰撞和可见性限制，34 对共同窗口中位长度 2.6 秒，筛选版对到达时间差的急动度误差中位差为 +1.58 m/s³。不能将更长的上限理解为覆盖了整段交叉。[AV2 真实路线](av2_crossing_observed_cohort/recorded_route_audit.json) · [环岛真实路线](interaction_roundabout_crossing/holdout/recorded_route_audit.json) · [较长共同运动窗](interaction_roundabout_crossing/holdout/rounds/planar_guard_seed14/common_prefix_motion_factors_80steps.json)

只改变计分时的偏移容许值为 1.5、2.0、2.5、3.0 米，环岛筛选版相对平面的合格碰撞净增分别为 1、2、1、2 对，低速组四个宽度均持平。用 2 米重算的四组二元结果逐回放与冻结记录一致。环岛真实轨迹在接近阶段的偏离对数由 2 米的 23/40 降为 3 米的 11/40，说明环岛参考路径的近似仍有可观偏差。按真实短窗是否偏离分层，环岛筛选版相对平面在两层都各增加 1 次合格碰撞。这是探索性分层，保留全队列主结果。AV2 冻结回放结束后使用同一组敏感性分析，完整场景集到齐前不做效果判断。[环岛宽度敏感性](interaction_roundabout_crossing/holdout/rounds/planar_guard_seed14/crossing_corridor_width_sensitivity.json) · [低速宽度敏感性](interaction_crossing_lower_speed/holdout/rounds/planar_guard_seeds12_13/crossing_corridor_width_sensitivity.json)

从落盘回放核对等预算和平面筛选实际触发。环岛的 40 对、低速的 14 对均记录每步候选上限为 32。分别有 38/40、6/14 对至少一次筛掉候选。所有未触发筛除的配对，自车、背景车状态和可见性数组均完全一致。环岛配对的每步墙钟耗时中位差为 +1.55 毫秒，低速组为 +10.41 毫秒。这是整条回放的观测耗时，受不同轨迹长度、车辆数量和设备负载影响，候选上限相同不能保证墙钟耗时相同。[环岛预算核对](interaction_roundabout_crossing/holdout/rounds/planar_guard_seed14/crossing_budget_audit.json) · [低速预算核对](interaction_crossing_lower_speed/holdout/rounds/planar_guard_seeds12_13/crossing_budget_audit.json)

开发消融另外冻结一种仅对替换动作进行纵向正则的方案。保留平面风险、0.4 秒走廊判定、硬筛选和回退逻辑，以同一次随机抽样计算筛选前最佳候选。只有原动作被走廊筛掉时，才在剩余候选中以单位权重扣除既有的因果加速度和急动度惩罚。这样可以单独检验急动度代价是否集中在替换时，无需将运动惩罚施加到全部决策。GL 用于开发，先完成已冻结的 AV2 和到达时间差消融。最小干预是预测过滤器已有原则，本项只是离散候选下的组合验证，不能据此声称安全保证或算法原创。[替换动作消融计划](interaction_crossing_zone8/development/rounds/corridor_motion_seed11/plan.json) · [最小干预预测过滤](https://arxiv.org/abs/2102.11907) · [RiskFlow 原文](https://arxiv.org/abs/2606.06423)

复现记录增加 CtRL-Sim 权重、动作词表、共享模拟器、IDM、碰撞及词表辅助实现和配置的当前文件哈希，并记录回放解释器中的 Python、PyTorch、CUDA 构建和主要包版本。它补充冻结计划的候选代码与队列哈希，不能追溯证明旧进程已加载的全部内存状态。[共享回放环境](replay_environment_20261203.json)

AV2 六城的 224 条回放全部完成。主口径合格碰撞为原版 7/56、平面 10/56、到达时间差 9/56、平面加筛选 10/56。加筛选与平面在所有录像上完全一致，无法用该结果确认高于同预算强基线。筛选版在配对接触前窗中对平面的偏离由 18/56 降到 9/56，第三方接触均为 3/56。较长共同运动窗与平面相比各项误差中位差均为零，但急动度有 9/49 对增加、4/49 对减少。相对到达时间差，较长窗角速度误差中位差增加约 0.025 rad/s。跨来源支持的是路线贴合改善与维持已有检出，本批次没有联合证明碰撞增益与全面真实性保持。到达时间差控制下的筛选消融已开始运行，随后执行替换动作正则开发组。[AV2 完整结果](av2_crossing_observed_cohort/rounds/planar_guard_seed15/RESULTS.md)

到达时间差加筛选的 GL 开发消融已完成。与无筛选到达时间差相比，合格碰撞均为 4/14，配对接触前偏离从 6/14 降至 3/14，13 对共同窗口中的急动度误差中位差为 0。环岛复验已开始初始化，替换动作正则仍在其后排队。[GL 消融结果](interaction_crossing_zone8/development/rounds/eta_guard_factor_seed11/RESULTS.md)

环岛到达时间差加筛选完成。合格碰撞仍为 3/40，第三方均为 2/40；共同接触前窗口偏离由 26/40 降至 12/40（配对差 −35.0 个百分点，95% 区间 −50.0 至 −20.0），急动度误差配对中位差为零。相比平面距离加筛选，路线贴合更好，合格碰撞少 3 次，尚未同时超过同预算强基线。[环岛消融结果](interaction_roundabout_crossing/holdout/rounds/eta_guard_factor_seed14/RESULTS.md)

对完整 AV2 轨迹定位筛选版的两次新增原始接触。一次在接触前目标车已偏离指定路线，另一次首次接触时目标车距交点 9.64 米，超出固定范围。两种平面法均有 36/56 对出现符合路线、可见性、第三方和时间条件的共同交叉空间窗口，其中 35 对为同一录像。各自有效时间窗的最小车身净距在这 35 对上的配对中位差为零。这一诊断用于定位接近不足，不改变碰撞口径。[AV2 失败审计](av2_crossing_observed_cohort/rounds/planar_guard_seed15/crossing_failure_audit.json)

用开发实测轨迹评估两项交点时序预测。把中心到达时间扩展为带车长的交点占用代理，低速 83 个窗口的近接触平均精度为 0.415，匀速平面为 0.757。使用过去半秒速度差并衰减外推的平面预测缩小了 1 秒相对位置误差（0.567 至 0.435 米），近接触平均精度为 0.748。这些是离线代理比较，目前没有证据支持用这两个预测替换平面评分。[开发时序预测审计](interaction_crossing_lower_speed/development/real_forecast_timing_audit.json) · [交叉近失实测研究](https://www.nature.com/articles/s41598-023-36106-3)

GL 两轮纵向正则消融完成。沿用 Waymo 尺度时，8 个替换步骤全数保持原选择。使用 32 条互斥低速开发录像的实测标定尺度后，9 个替换步骤中的 4 次选择改变，影响 2/14 条轨迹。三组的合格碰撞均为 5/14，第三方碰撞均为 1/14，全程偏离均为 3/14。标定版一例的急动度误差下降 1.311 m/s³，13 个共同运动窗的中位差为零。外部验证保留平面加筛选，下一批从冻结的 4,052 个独立于此前横向交叉扫描和闭环队列的 AV2 录像开始筛选。[正则消融](interaction_crossing_zone8/development/rounds/corridor_motion_calibrated_seed11/RESULTS.md) · [冻结扫描清单](av2_crossing_confirmatory/scan_roster.json)

新一轮 AV2 预先固定种子 16、主要与同预算对照、到达时间差加走廊的消融，以及与实测轨迹的两种共同时间窗。配对统计增加基于分歧比例与方向的保守精确区间。旧 AV2 平面两组同为 10/56 且事件完全相同，使用该区间估计的差值范围为 −7.53 至 +7.53 个百分点。该范围反映有限录像的分辨率。确认批次由再现入口校验既有 17 份排除来源、扫描清单、初态与实测进路对齐，再运行配对仿真。[新一轮协议](av2_crossing_confirmatory/PROTOCOL.md) · [复现入口](run_av2_crossing_confirmatory.ps1)

新 AV2 批次锁定六城的 65 个录像初态，共登记 325 条配对回放。4,052 个录像已扫完，实测路线对齐与地图哈希校验通过。GPU 已启动并保存首批轨迹。续接先检查回放进度和进程，完整后核对自动生成的配对、走廊、运动和预算报告。[新批次计划](av2_crossing_confirmatory/rounds/seed16/plan.json) · [覆盖与城市分布](CROSSING_CAPACITY.md)

补充自车动力学核对。与指定背景车共用接触前结束时刻，最长 8 秒，将自车和对应录像驾驶员的速度、纵向加速度、急动度和角速度比较。旧 AV2 有 49 个四组共同窗，中位长度 3.7 秒，34 个窗内真实自车进入交点 2.5 米范围。平面筛选相对平面基线的四项误差中位差均为零，急动度 4 对改善、0 对变差，角速度 1 对变差。环岛有 34 个五组共同窗，中位长度 2.6 秒，30 个窗的真实自车进入交点范围。四项误差中位差也均为零，急动度 2 对变差。以上覆盖了接触前可比较的自车响应，背景车和道路真实性仍需各自衡量。真实交互包含车辆间距离和道路边界等不同维度。[AV2 自车数据](av2_crossing_observed_cohort/rounds/planar_guard_seed15/common_prefix_motion_factors_ego_80steps.json) · [环岛自车数据](interaction_roundabout_crossing/holdout/rounds/eta_guard_factor_seed14/common_prefix_motion_factors_ego_80steps.json) · [Waymo Sim Agents 指标](https://waymo.com/research/the-waymo-open-sim-agents-challenge/)

新批次的 GPU 解释器缺少读取实测轨迹所需的 pandas，复现入口已分开 GPU 回放和数据分析的解释器，另加入从已结算碰撞记录续接的分析模式。已验证独立分析环境可导入实测和配对统计依赖。当已启动的原进程写完碰撞与走廊结果后，由分析模式继续读取同一冻结轨迹，并增加自车运动复核。[续接入口](run_av2_crossing_confirmatory.ps1)

固定运动窗口存在事件相关的覆盖差异。旧 AV2 四组共同 2.4 秒窗口覆盖 28/56 条录像。其中至少一组检出合格碰撞的录像覆盖 2/17，其余录像覆盖 26/39。缩短到 1.5 秒后覆盖分别为 12/17 与 30/39。环岛五组 2.4 秒相应覆盖为 0/8 与 19/32。旧 AV2 对平面强基线的两组比较在 2.4 秒有 38/56 个运动配对，急动度误差 3 对改善、2 对变差、33 对持平，只有 2/10 个两组检出碰撞的录像保有完整窗口。将缺失结果分别按最不利和最有利方向计入时，改善比例减变差比例的范围为 −30.36 至 +33.93 个百分点。该范围用于缺失敏感性，按录像保留所有碰撞证据，运动误差结论限于可观察前缀。[AV2 窗口覆盖](av2_crossing_observed_cohort/rounds/planar_guard_seed15/motion_window_coverage.json) · [环岛窗口覆盖](interaction_roundabout_crossing/holdout/rounds/eta_guard_factor_seed14/motion_window_coverage.json)

开发消融对齐风险评分与主碰撞空间范围。沿用原平面匀速距离、每步 32 个候选和 0.4 秒筛选，唯一调整是两车均在实际交点前后各 8 米时才计算该时间步的接近代价。既有评分的物理范围为交点前 10 米至后 15 米。GL 的 34 个实测窗有 6 个预测评分变化，近接触 AP 保持 0.500；低速开发 83 个窗中有 12 个变化，近接触 AP 从 0.757 到 0.771。该离线比较有 9 个低速正窗口和 1 个 GL 正窗口。种子 11 的 14 个 GL 初态另登记闭环消融，等新 AV2 确认回放释放 GPU 后执行，已有的确认候选与结局门槛沿用原登记。[低速离线比较](interaction_crossing_lower_speed/development/crossing_window_forecast_audit.json) · [GL 开发闭环计划](interaction_crossing_zone8/development/rounds/crossing_window_seed11/plan.json)

评分机制复核显示，低速开发中 12 个被降权的 2.4 秒窗口均未发生实测净距至多 1 米的近接触。其中 6 个有共同进路窗口但净距超过 1 米，6 个缺少共同进路窗口。仅比较有共同进路窗口时，近接触 AP 仍由 0.757 至 0.771。按录像重采样的 AP 差区间为 0.000 至 0.047，2,487/2,500 次抽样包含可计算的正负例。另在旧 AV2 的 56 条录像上按 0.4 秒步长提取两车到交点前的有效窗口，218 个窗口中有 63 个被降权，来自 27 条录像。被降权的窗口中 46 个缺少共同进路窗口，17 个净距超过 1 米。旧 AV2 此口径下没有实测正例，且使用固定车身尺寸，仅用于核对评分覆盖。[低速评分机制](interaction_crossing_lower_speed/development/crossing_window_mechanism.json) · [旧 AV2 评分机制](av2_crossing_observed_cohort/crossing_window_mechanism.json)

用 AV2 原地图可行驶区域的平面并集计算车辆矩形落在区域外的面积，实测与所有仿真共用类别尺寸。沿用 INTERACTION 的事件判定，即任一等长接触前帧有超过 5% 的车身面积在区域外。旧 AV2 与平面基线的 49 个最长 2.4 秒窗口，实测、平面、筛选的指定车辆事件分别为 0、1、0。最长 8 秒的 49 个窗口分别为 1、3、2，筛选相对平面的事件配对差为 −2.04 个百分点（95% 区间 −10.20 至 +4.08）。同时间范围的自车在三组均为 0。逐条叠加后，平面到筛选从 18 至 9 次进路偏离，其中车身仍在可行驶面内的偏离从 15 降至 7。这表明目前观测的多数进路改善发生在道路内部。二维地图与固定尺寸只支持地图覆盖代理，信号、路权和多层路面需其他证据。新 AV2 完整回放后按同一口径补做。[旧 AV2 指定车覆盖](av2_crossing_observed_cohort/rounds/planar_guard_seed15/road_footprint_coverage_80steps.json) · [旧 AV2 自车覆盖](av2_crossing_observed_cohort/rounds/planar_guard_seed15/road_footprint_coverage_ego_80steps.json) · [AV2 地图规范](https://argoverse.github.io/user-guide/api/hd_maps.html)

逐帧核查平面评分加筛选的三个外部队列。旧 AV2 的 26/56 条回放触发实际筛除，有 19 条出现指定车状态变化，自车有 7 条变化。指定车首次分歧中位时刻为 2.9 秒，其中 13 条早于对应平面回放的首次路线偏离。两例新增接触均未通过合格门槛。环岛 38/40 条触发筛除，33 条指定车轨迹变化，首次分歧中位时刻 1.4 秒，27 条先于平面的偏离。两例新增合格事件在两种方法中都发生了接触，另有两例仅增加了不合格接触。低速七条录像各用两个种子，有 5/14 条指定车轨迹变更，合格及原始接触均未改变。该观察区分了筛选恢复接触前有效性、以及新接触的诱发两个结果，避免将两者合为同一种机制。[旧 AV2 筛选作用](av2_crossing_observed_cohort/rounds/planar_guard_seed15/crossing_filter_effect.json) · [环岛筛选作用](interaction_roundabout_crossing/holdout/rounds/planar_guard_seed14/crossing_filter_effect.json) · [低速筛选作用](interaction_crossing_lower_speed/holdout/rounds/planar_guard_seeds12_13/crossing_filter_effect.json)

为新 AV2 的第二自车策略复验准备了全部 65 个 GPUDrive 输入。使用仓库现有转换器，核对了每个场景的自车索引、所有参与者初态、原路线坐标和道路点的有限性，并冻结源快照、转换文件和规划器权重的哈希。此阶段只完成输入转换。GPUDrive 的参考路缘由原路线按项目既有约定侧向生成，AV2 原始可行驶面用于独立结果评估。跨规划器回放与当前 IDM 主结果分别报告。[GPUDrive 输入核对](av2_crossing_confirmatory/rl_map_conversion/manifest.json)

新 AV2 65 个初态的 325 条 IDM 回放完成。主口径合格碰撞为原版 5、平面 22、到达时间差 12、到达时间差加筛选 14、平面加筛选 24，分母均为 65。平面加筛选相对原版新增 19、丢失 0，双侧 p=0.0000038；相对平面新增 2、丢失 0，双侧 p=0.50，差值 +3.08 个百分点，保守 95% 区间 −9.26 至 +11.92。两次新增合格接触分别来自 Austin 和 Pittsburgh，对应平面回放均未发生指定车对接触。两平面组的共同接触前进路偏离从 17/65 降至 4/65，差 −20.0 个百分点，区间 −30.77 至 −10.77。第三方碰撞从 5/65 降至 4/65。到达时间差单加筛选由 12 至 14 个合格碰撞，第三方由 11 至 5。原版与最强同预算基线的配对结论仍不同，尚未达到对三组基线同时优效的预定门槛。[五组合格碰撞](av2_crossing_confirmatory/rounds/seed16/crossing_comparisons.json) · [录像级推断](av2_crossing_confirmatory/rounds/seed16/crossing_paired_evidence.json) · [等窗进路](av2_crossing_confirmatory/rounds/seed16/crossing_corridor_audit.json)

新 AV2 的 52 个最长 8 秒共同窗的中位时长为 2.55 秒。平面加筛选对平面的指定车四项误差中位差为零，急动度误差有 5 对改善、12 对变差，角速度有 4 对改善、10 对变差。相对到达时间差，角速度误差配对中位差 +0.100 rad/s，95% 区间 +0.016 至 +0.148。共同 2.4 秒固定窗覆盖 30/65 个初态，24 个至少一组检出合格碰撞的初态仅覆盖 4 个。较长的车身地图覆盖比较中，相对平面，两组指定车超出 5% 的事件从 3 降至 1，实测为 0。首次逐帧核查显示筛选改变 29/65 条指定车轨迹，两次新增合格接触均为新发生，另新增两次不合格接触并少三次不合格接触。GPU 回放过程正常完成，实测统计在含 pandas 的分析环境续跑通过。[新 AV2 配对报告](av2_crossing_confirmatory/rounds/seed16/PAIRED_RESULTS.md) · [道路覆盖](av2_crossing_confirmatory/rounds/seed16/road_footprint_coverage_80steps.json) · [筛选作用](av2_crossing_confirmatory/rounds/seed16/crossing_filter_effect.json)

GL 的空间范围对齐消融已完成。相对原平面加筛选，14 条回放有 6 条轨迹数组变化，合格碰撞均为同样的 5/14，第三方均为 1/14，共同接触前偏离均为 2/14。当前保留原平面筛选作为跨规划器对照，空间范围对齐继续留作开发负结果。[GL 范围消融](interaction_crossing_zone8/development/rounds/crossing_window_seed11/RESULTS.md)

GPUDrive 的五组策略迁移对照已开始。复用 65 个冻结初态与种子 16，核验全部输入哈希及原检查点，在独立回放位置保存第一个完整五组的轨迹，并确认五组的自车、背景车及可见性初态完全相同。统计入口按计划选择 IDM 或 GPUDrive 轨迹。迁移评价使用相同实测与配对口径，分开报告两种规划器的结果。[策略迁移方案](av2_crossing_confirmatory/GPU_DRIVE_PROTOCOL.md) · [冻结计划](av2_crossing_confirmatory/rounds/seed16_gpudrive/plan.json)

对下一种尚未锁定的方法预留新录像。启动 3,172 个此前未用于横向交叉扫描或闭环的本地 AV2 录像的实测交叉筛查，来自 validation 2,026、expansion 1,020、pilot 126。跨缓存按录像去重，并记录全部既有排除来源的 SHA-256。部分录像参与过其他任务的离线研究。先运行同一真实通过和有效初态资格规则，确认本批是否有足够的非重复车道和合格初态；闭环结果不参与入选。[Validation 清单](av2_crossing_reserve/scan_roster_validation.json) · [Expansion 清单](av2_crossing_reserve/scan_roster_expansion.json) · [Pilot 清单](av2_crossing_reserve/scan_roster_pilot.json)

另一项单因素消融解析求解平面匀速外推下的两车最小中心距离。对每个既有候选，在原预测时限和两车同时满足原进路区段的连续时间交集中求最小值，保留动作上限、筛选、模型与第三方代价。低速开发 83 个窗口的近接触 AP 从 0.757 到 0.799，按录像重采样差值区间 0 至 +0.133，9 个实测近接触窗口均发生评分变化。GL 的 34 个窗口仅一个实测正例，AP 保持 0.500。解析预报及交通冲突代理有既有研究，本实验考察从离线排序到同候选预算闭环的迁移。已冻结 32 个低速开发录像的五组消融，在 GPUDrive 释放运行位置后开始。[低速连续评分](interaction_crossing_lower_speed/development/continuous_forecast_difference.json) · [GL 连续评分](interaction_crossing_zone8/development/continuous_forecast_difference.json) · [开发计划](interaction_crossing_lower_speed/development/rounds/continuous_seed17/plan.json) · [交通冲突代理研究](https://www.fhwa.dot.gov/publications/research/safety/08051/index.cfm)

加密采样对照在同一低速 83 个实测窗口中复现了离线增益。200、100、50 毫秒和连续求解的 AP 分别为 0.757、0.801、0.799、0.799。在 GL 同一口径均为 0.500。按录像重采样，连续相对 100 毫秒的 AP 差值区间为 −0.011 至 0.000。任何低速 seed 17 回放生成前，将 100 毫秒平面评分加入已登记的闭环开发对照，现在为六组、192 条回放。加密组仅改指定车对的预测采样点，第三方代价继续沿用 200 毫秒网格，已对同一组输入核对一致性。前一版登记保存在轮次目录中。[低速加密采样结果](interaction_crossing_lower_speed/development/forecast_sampling_density_summary.json) · [GL 加密采样结果](interaction_crossing_zone8/development/forecast_sampling_density_summary.json) · [更新后闭环计划](interaction_crossing_lower_speed/development/rounds/continuous_seed17/plan.json)

完成三个单种子 IDM 外部队列的论文配对图。各行保持原录像分母，合格碰撞采用分歧比例和方向的保守精确区间，进路偏离采用录像重采样区间。与同预算平面基线相比，三个合格碰撞差的区间均包含零，三个接触前路线偏离差的区间均低于零。图使用英文轴标签，提供嵌入字体的矢量 PDF 和 300 dpi PNG，生成脚本从已落盘配对结果读取数据。[论文图 PDF](figures/crossing_paired_effects.pdf) · [PNG](figures/crossing_paired_effects.png) · [复现脚本](figures/gen_fig_crossing_paired.py)

其余本地 AV2 储备筛查完成。合并 3,172 条录像的结果后冻结 43 个初态，逐条核对与既有横向交叉扫描和闭环队列的互斥性，并保存地图及来源哈希。六城分布为迈阿密 17、奥斯汀 8、迪尔伯恩 6、匹兹堡 6、华盛顿 4、帕洛阿尔托 2。最长 8 秒实测连续窗口记录到两次过点的初态为 39/43。此批保留供后续锁定候选作独立验证，当前只完成观测与初态核对。[冻结储备初态](av2_crossing_reserve/cohort_testing.json) · [过点覆盖](av2_crossing_reserve/recorded_route_audit.json)

在 GPUDrive 仍运行期间登记补充的同录像迁移比较。每个录像分别计算两种自车策略下候选减参考的配对事件变化，再以两种变化之差衡量策略敏感性。对合格碰撞、原始指定车对接触和第三方碰撞按录像重采样，单列两种策略共同受益的录像。输入验证要求两种策略有完全相同的录像、初始地图、种子和完整五组结果。已用同一批完整记录的副本和只改变一条记录的对照验证零差和已知差值。此项是补充比较，主口径维持冻结方案。[策略差配对脚本](crossing_policy_transfer.py)

录像互斥之外核对同城交点的空间重叠。新确认 65 条录像中有 8 条的交点距第一批 AV2 的交点不超过 50 米。按 25、50、100 米的连接组重采样，新确认相对原版的 95% 区间下限仍大于 +18 个百分点，相对同预算平面的差值区间均触及零。储备 43 条录像中，34 条的交点距两批既有 AV2 交点超过 50 米。未来闭环报告全队列的主要结果和该无近邻子组的敏感性结果。[空间重复与聚类](av2_crossing_reserve/geographic_overlap_audit.json)

拆解 IDM 指定车的转向误差。新 AV2 共同窗相对实测的角速度 P95 有符号误差中位数，平面为 +0.249 rad/s，平面加筛选为 +0.258 rad/s，到达时间差为 +0.174 rad/s。筛选相对到达时间差的路径航向绝对误差中位差为 +0.012 rad，区间 +0.001 至 +0.038。将航向变化绝对量减去净转向幅度衡量回摆，组间误差中位差为零，区间含零。低速、GL 和旧 AV2 实测离线对照中，过去半秒角速度中位数预测 0.4 秒航向变化的平均绝对误差分别为 0.021、0.023、0.013 rad，低于基于地图切向的 0.034、0.050、0.027 rad。为检验能否保留碰撞检出同时改善转向，登记 GL 14 个初态的开发消融，只在原平面筛选的动作评分中启用既有时序正则的航向部分，沿用 0.3 rad/s 尺度与固定候选上限，闭环排在低速时间采样对照之后。[新 AV2 转向拆解](av2_crossing_confirmatory/rounds/seed16/crossing_turn_audit.json) · [GL 航向预测](interaction_crossing_zone8/development/heading_forecast_audit.json) · [开发计划](interaction_crossing_zone8/development/rounds/prior_turn_seed11/plan.json)

开始核对生成场景的横向交叉闭环容量。现有 75 个已后处理的原版环境中，33 个缺少满足速度条件的指定车辆对，41 个缺少得到两侧路线、初态清空和下游 8 米支持的横穿，只有 1 个满足条件。核验该环境的道路、原自车路线与所有参与者状态逐元素一致，新增数据仅为计分所需的两条交叉路径。随后启动旧生成缓存的扩大筛查，排除既有 75 个文件对应的场景，先用官方后处理器保留至少 100 米路线，再应用相同交叉资格。生成场景只提供初态，可用于验证对原生成器输出的闭环迁移，真实性对齐仍需带实测未来的独立队列。[75 个生成初态的覆盖](generated_crossing_capacity/cohort_testing.json) · [筛查及复现入口](prepare_generated_crossings.py)

扩大生成缓存筛查完成。排除重名后扫描 870 个初始环境，12 个符合资格，接受率 1.38%。其余分布为 116 个路线过短、29 个后处理后无有效路线、300 个缺少满足速度条件的车辆对、413 个缺少支持的横向交叉。12 个初态均存档，核对两条路径在登记弧长处达到同一交点。已锁定种子 18 的四组 48 条闭环，作为生成初态上的迁移小试，排在转向消融之后。该小试可核对同预算碰撞、第三方碰撞和进路贴合，运动真实性结论继续以实测队列验证。[12 个生成初态](generated_crossing_capacity_100m/cohort_testing.json) · [闭环计划](generated_crossing_capacity_100m/rounds/seed18/plan.json)

GPUDrive 的 325 条回放全部完成。合格碰撞从原版 7/65、平面距离 18/65 增至平面加筛选 20/65，到达时间差及其加筛选组各为 13/65。相对平面仍为新增 2、丢失 0，双侧 p=0.50。两例均为已有指定车接触因不再偏离进路而恢复合格，均来自 Austin，其中一条录像也在 IDM 受益。按录像比较两种策略的配对碰撞增益，点差为 0，重采样区间 −4.62 至 +4.62 个百分点。GPUDrive 的共同接触前偏离从 12/65 至 3/65，配对差 −13.85 个百分点，区间 −23.08 至 −6.15；第三方碰撞从 7/65 至 8/65。低速采样密度消融已接续启动并保存首个完整六组初态的轨迹。[GPUDrive 主结果](av2_crossing_confirmatory/rounds/seed16_gpudrive/crossing_comparisons.json) · [跨策略配对](av2_crossing_confirmatory/rounds/seed16_gpudrive/crossing_policy_transfer.json) · [路线核查](av2_crossing_confirmatory/rounds/seed16_gpudrive/crossing_corridor_audit.json)

GPUDrive 的后续统计全部完成。相对平面，50 个较长的共同实测窗口的指定车四项误差中位差为零，但急动度误差有 5 对改善、7 对变差，角速度误差有 2 对改善、6 对变差。最多 2.4 秒的 52 条车身地图配对中，超出可行驶区域 5% 的事件实测为 0、两平面组均为 1。所有五组共同的固定 2.4 秒窗口为 17/65，23 个有任一合格碰撞的初态仅覆盖 1 个。记录与分析以独立会话完成，第三方碰撞从 7/65 至 8/65 和窗口覆盖限制须与碰撞增益一起报告。[GPUDrive 配对报告](av2_crossing_confirmatory/rounds/seed16_gpudrive/PAIRED_RESULTS.md) · [较长实测运动](av2_crossing_confirmatory/rounds/seed16_gpudrive/common_prefix_motion_factors_80steps.json) · [道路覆盖](av2_crossing_confirmatory/rounds/seed16_gpudrive/road_footprint_coverage.json)

对下一批 43 个储备初态计算样本分辨率。沿用双侧 0.05 的精确配对检验，在独立录像、固定新增和丢失概率的设定下对分歧录像数积分。无丢失时至少需要 6 个新增事件才达到显著性。若真实净增益为目前点估计 +3.08 个百分点，丢失概率按 0%、1%、2% 做情景分析，43 条录像检出正向增益的概率约为 0.20%、0.53%、1.00%，80% 检验能力对应约 256、446、621 条配对录像。若净增益为 +10 个百分点，80% 检验能力的样本量为 78 至 114。该估计仅针对平面强基线的合格事件，对三组同时优效和运动真实性的联合证据要求更高。储备样本先用于独立区分具有较大效应的开发候选。[检验能力情景表](av2_crossing_reserve/paired_power_sensitivity.json) · [精确配对功效方法](https://pubmed.ncbi.nlm.nih.gov/1509223/)

低速六组运行期间复核评分算时。32 个候选和 16 个其他车辆的 64 组合成输入固定，三个评分器预热后在 CPU 交错运行 25 批。每步候选批评分耗时中位数为 200 毫秒采样 0.512 ms、100 毫秒采样 0.637 ms、连续求解 0.766 ms。相对原采样的配对耗时增量中位数分别为 0.105 和 0.244 ms。该数值只测评分函数，不包含交通生成、规划或回放。各闭环组保持相同候选上限，端到端耗时另用完整的回放日志比较。[算时结果](interaction_crossing_lower_speed/development/forecast_sampling_cost_timing.json) · [算时入口](benchmark_crossing_cost.py)

低速开发的 192 条闭环完成。原版 5/32、平面 7/32、到达时间差 11/32。0.2 秒、0.1 秒和连续最小化的三组平面筛选检出同样的 7/32，均为 0/32 第三方碰撞，目标车全程偏离均为 1/32。连续相对到达时间差新增 1、丢失 5 个合格事件，双侧 p=0.219。两个替代采样改变了部分轨迹，但未提高原筛选的合格事件检出。固定窗口仍主要覆盖无碰撞的录像。[闭环开发结果](interaction_crossing_lower_speed/development/rounds/continuous_seed17/RESULTS.md)

GL 航向正则的 14 个新回放执行完成。相对平面筛选，原有 5/14 合格事件完全保留，第三方均为 1/14，共同接触前偏离从 3/14 至 1/14。13 对相同运动窗口的角速度误差配对中位差为零，3 对改善、6 对变差。速度误差中位差为 +0.046 m/s，区间 +0.023 至 +0.104。仍使用原筛选作为已登记生成场景的比较方法，生成试验已启动。[航向开发结果](interaction_crossing_zone8/development/rounds/prior_turn_seed11/RESULTS.md)

原版生成初态小试的 48 条回放全部完成。原版、平面距离、到达时间差、平面加筛选的合格碰撞分别为 1、2、1、3 个。相对平面，筛选新增 1 个、丢失 0 个合格事件，双侧 p=1.00。新增事件此前已有指定车对接触，筛选后进路合格。第三方碰撞均为 4/12，目标车全程偏离 5/12 至 0/12。[生成场景迁移小试](generated_crossing_capacity_100m/rounds/seed18/RESULTS.md)

对原版回放的接触前状态离线枚举动作词表，检查通过几何筛选的动作能否改变指定车对风险评分。低速 32 条录像的 196 个可评分帧中，平面评分有 32 帧对所有动作给出同分，到达时间差有 155 帧同分。GL 开发集 73 帧分别为 12 和 42，新 AV2 的 339 帧分别为 69 和 267。到达时间差的同分帧全部触及窗口外默认代价。上述枚举未应用模型候选排序和第三方过滤，也未重放各方法改变后的状态。已锁定并启动低速开发集的同预算机制消融，将到达时间差的指定车对项固定为窗口外默认同分，保留速度、模型先验和第三方代价。[低速帧级结果](interaction_crossing_lower_speed/development/rounds/continuous_seed17/crossing_action_support.json) · [GL 帧级结果](interaction_crossing_zone8/development/rounds/prior_turn_seed11/crossing_action_support.json) · [AV2 帧级结果](av2_crossing_confirmatory/rounds/seed16/crossing_action_support.json) · [机制消融注册](interaction_crossing_lower_speed/development/rounds/eta_null_seed17/plan.json)

低速到达时间差消融的 32 条新增回放完成。相对固定指定车对代价的对照，保留到达时间差从 7/32 到 11/32，新增 4、丢失 0，双侧 p=0.125，第三方碰撞计数均为 1/32。随后锁定并启动到达时间差加路线筛选的开发对照，检验路线筛选能否保留同批到达时间差的合格事件并改善贴合。这一批仍保留开发用途。[机制消融](interaction_crossing_lower_speed/development/rounds/eta_null_seed17/RESULTS.md) · [路线筛选接续方案](interaction_crossing_lower_speed/development/rounds/eta_guard_seed17/plan.json)

低速开发 32 条中，平面筛选 7/32、到达时间差 11/32、到达时间差加筛选 12/32。相对平面筛选新增 5、丢失 0，双侧 p=0.0625，第三方均为 0/32，30 个共同窗口平均速度绝对误差增加中位 +0.098 m/s。跨路口另七段 EP0、MA 录像以两个冻结种子复验，结果为平面筛选 4/14、到达时间差 1/14、到达时间差加筛选 2/14。相对平面出现在同一 EP0 录像的两次丢失，第三方均为 3/14，接触前路线偏离 1/14 至 0/14。[GL 开发](interaction_crossing_lower_speed/development/rounds/eta_guard_seed17/RESULTS.md) · [EP0、MA 复验](interaction_crossing_lower_speed/holdout/rounds/eta_guard_seeds12_13/RESULTS.md)

对共同真实和仿真未接触前缀的尾随半秒补做固定时点运动分析。AV2 平面筛选与平面基线的合格事件录像在 0.5 秒全部可比较，IDM 24/24、GPUDrive 20/20，2.4 秒则降至 5/24、1/20。短时运动误差多数持平，短窗不能覆盖随后的运动变化。速度、纵向加速度和角速度用物理单位，缺失值附最有利和最不利的净改善比例界。该分析受 Waymo Sim Agents 按指标区分运动和交互的评估启发，仍是条件于本实验场景的配对指标。[分析入口](crossing_motion_censoring.py) · [Waymo 评估论文](https://waymo.com/research/the-waymo-open-sim-agents-challenge/)

为区分 ETA 稀疏评分与长时间平面评分，在开发集登记仅对目标车对评分的单因素消融。当 ETA 在经过既有可行性和路线筛选的候选间有差异时使用 ETA 目标项，否则使用原平面目标项。第三方与速度项保持原平面方法。新回放已启动，AV2 独立储备没有用于筛选方法。[门控消融计划](interaction_crossing_lower_speed/development/rounds/eta_gated_planar_seed17/plan.json)

开发集的切换评分检出 11/32，平面筛选为 7/32，到达时间差加筛选为 12/32。相对平面新增 4、丢失 0，双侧 p=0.125，第三方均为 0/32。全程偏离相对两组有筛选对照从 1/32 至 3/32。固定 1 秒最后半秒内，速度误差中位差在 30 个共同配对中为 0，在 9 个有合格碰撞的可比配对中为 +0.242 m/s。已登记并启动 EP0 和 MA 的诊断性复验，针对既有到达时间差加筛选失去的 EP0 事件，未使用 AV2 储备作闭环调参。[开发结果](interaction_crossing_lower_speed/development/rounds/eta_gated_planar_seed17/RESULTS.md) · [跨路口诊断方案](interaction_crossing_lower_speed/holdout/rounds/eta_gated_planar_seeds12_13/plan.json)

切换评分的跨路口诊断完成 14 条新增回放。相对到达时间差加筛选恢复了 EP0 同一录像的两个种子事件。与平面筛选检出完全相同的 4/14 个合格事件，原版 0/14。第三方和全程偏离与平面筛选计数相同，分别为 3/14 和 1/14。[外部诊断结果](interaction_crossing_lower_speed/holdout/rounds/eta_gated_planar_seeds12_13/RESULTS.md)

为扩大独立低速覆盖，按至少一车初速在 [1,3) m/s 筛查 AV2 的既有本地来源清单，排除包括储备在内的既有 AV2 队列记录。3,129 条录像的官方固定起始时刻版本未找到同时满足原路径几何和后续实测过点的配对。按真实过点选初态有一条录像、两个合格观测时刻，均因默认尺寸下的初态接触被拒。[筛查入口](scan_av2_low_speed_crossings.py) · [两种筛查结果](av2_low_speed_crossing_capacity/RESULTS.md)

逐帧比较外部组碰撞事件的速度。MA 录像两个种子的速度首次分歧分别在 0.4、0.5 秒，切换评分相对平面筛选分别快 1.452、0.623 m/s。EP0 的种子 12 无速度分歧，种子 13 的首次分歧是 0.8 秒减速 0.357 m/s。参考 STRIVE 对风险与轨迹先验的联合约束，在当前状态、同一动作候选和同一随机数下先求平面参考动作，再限制选择的单步速度差不超过既有加速度尺度对应的 0.311 m/s。该约束只作用于当前动作，闭环累计误差继续以实测轨迹评价。在 GL 开发集锁定并开始单因素消融。[速度逐帧图](figures/crossing_external_speed.pdf) · [单步速度约束计划](interaction_crossing_lower_speed/development/rounds/eta_speed_guard_seed17/plan.json) · [STRIVE](https://arxiv.org/abs/2112.05077)

单步速度约束的 32 条新增低速回放完成，849 次引导中有 62 次改变动作，来自 16 段录像。合格事件从切换评分的 11/32 降至 7/32，无新增、丢失 4，双侧 p=0.125。保留的七段与平面筛选逐场景完全相同，第三方均为零，全程偏离从 3/32 降至 1/32。1 秒时固定半秒共同窗口的速度误差相对平面筛选中位差为零，覆盖全部 32 对和七个合格事件。此消融支持在低速开发集上区分速度干预带来的碰撞收益与路线贴合收益，不能据此确认跨场景优效。[速度约束结果](interaction_crossing_lower_speed/development/rounds/eta_speed_guard_seed17/RESULTS.md)

在 56 条已有 AV2 录像上冻结连续中心距离与连续车身分离轴净距，两种评分仅替换目标车对项。512 组候选与 2,001 点密集参考验证最大误差约 2.3 毫米，第三方代价一致。两个评分的 112 条新增回放已经启动。原版和带路线筛选平面回放的离线 AP 都未见增益。在既有 AV2 回放上插值至 10 ms 后，平面与平面筛选的合格事件均由 10/56 增至 13/56，净差维持零。另 65 条录像中，IDM 平面与筛选从原帧 22/65、24/65 变成插值后 23/65、25/65，GPUDrive 从 18/65、20/65 变成 16/65、19/65。两种策略的增益方向对插值检查一致，配对 p 仍为 0.50 与 0.25。主结果仍使用原帧和冻结资格。[计划、离线评分与插值](av2_crossing_observed_cohort/rounds/continuous_footprint_seed15/DIAGNOSTICS.md) · [相关评分与真实性对照](https://arxiv.org/abs/2401.00391)

连续评分闭环完成 112 条新增回放。平面筛选、连续中心、连续车身的合格目标碰撞分别为 10、9、12/56。连续车身相对平面新增 3 次真实仿真接触并丢失 1 次合格碰撞，双侧 p=0.625，第三方碰撞从 3/56 至 5/56。10 ms 插值后两组由 13/56 至 15/56。49 个共同实测窗的运动误差中位差均为零，固定 1 秒窗的 13 个事件配对速度误差增加中位 +0.038 m/s。三例新增第三方接触均在已实现状态上有提前 0.6 秒的既有车身筛选提示，但只有一例提示时仍可使用现有引导。已启动在同一队列上的原生 CtRL-Sim 指定车回报倾斜对照，补充模型自身的条件控制基础比较。[连续评分结果](av2_crossing_observed_cohort/rounds/continuous_footprint_seed15/RESULTS.md) · [原生对照计划](av2_crossing_observed_cohort/rounds/native_return_seed15/plan.json)

原生 CtRL-Sim 指定车回报倾斜的 56 条新增回放完成。原版与原生回报对照均为 7/56 合格、7/56 第三方，合格事件逐场景一致。56 段录像都记录了指定车倾斜，总调用 2,403 次，51 对的仿真轨迹数组完全一致。同一批次的连续车身净距相对原生回报新增 7 个、丢失 2 个合格事件，双侧 p=0.180。[原生回报对照](av2_crossing_observed_cohort/rounds/native_return_seed15/RESULTS.md)

针对连续车身评分的第三方接触，离线核验三个新增事件的 18 个预警状态。按现有运动范围枚举所有 384 个词表动作，同一预警序列多数时刻无可行且预测无接触的动作。两个事件在初次预警时分别有 10 和 15 个这样的动作，第三个仅有一个较晚状态存在 1 个。使用其他车已实现的下一帧状态提供乐观上界，模型前 32 个动作仍待回放验证。已经锁定并启动第三方筛选开发轮，在原交叉范围内复用已有车身检查，退出后只在被改变过的目标车原生动作触发预警时替换。没有可行无接触动作时保留原生动作，退出后停止目标风险评分。[动作支持](av2_crossing_observed_cohort/rounds/continuous_footprint_seed15/third_party_feasible_action_scan.json) · [新轮计划](av2_crossing_observed_cohort/rounds/swept_third_party_seed15/plan.json)

在已经保存的连续车身回放上用连续匀速矩形诊断第三方预警。固定 1.2 秒标签，0.6、1.2、2.4 秒预测分别覆盖 11/24、21/24、21/24 个接触窗口，无接触窗口预警分别为 4/1,055、11/1,055、27/1,055。四段回放产生了全部阳性窗口。另在已有 AV2 实测窗核对速度定义，目标车 2.4 秒均速由速度字段改用位置差分的录像级绝对差中位为 0.104 m/s、P90 为 0.338 m/s。连续车身与同预算平面筛选比较的四项误差中位差仍为零，但急动度差的方向在 8/49 段录像内翻转。该结果是度量方法敏感性，未设为发表门槛。[预警时域](av2_crossing_observed_cohort/rounds/continuous_footprint_seed15/third_party_warning_horizon.json) · [实测运动约定](av2_crossing_observed_cohort/KINEMATIC_SENSITIVITY.md)

第三方筛选在六城 AV2 开发集的 56 条新回放完成。原版、同预算平面筛选、连续车身、连续车身加第三方筛选分别检出 7、10、12、13 个合格事件。相对平面筛选新增 4、丢失 1，净差 +5.36 个百分点、双侧 p=0.375。第三方碰撞由连续车身的 5/56 降至 3/56，与平面筛选计数相同，但涉及的录像有一增一舍。退出后实际改变 10 步，分布于两段录像。已锁定方法并在另一 65 条既有 AV2 录像启动种子 16 迁移复验，保持 43 条独立储备不变。[开发结果](av2_crossing_observed_cohort/rounds/swept_third_party_seed15/RESULTS.md) · [迁移计划](av2_crossing_confirmatory/rounds/swept_third_party_transfer_seed16/plan.json)

开始扩充独立验证规模。使用原 56 条开发结果的新增与丢失概率作功效假设，43 个独立录像的功效约为 4.5%，80% 功效约需 259 个，地理相关未计入。已冻结 AV2 公共验证集中超过四个既有本地缓存最大场景编号的 4,096 个 ID，并行缓存与筛查。筛查复用真实通过、8 米下游、初态净空和实测窗口规则，新数据尚无任何闭环评估。[扩大独立样本的登记](av2_crossing_capacity_extension/PROTOCOL.md)

65 条 AV2 迁移回放完成。原版、平面、平面加路线筛选及连续车身加第三方筛选的合格事件分别为 5、22、24、19 次。连续车身版对同预算路线筛选新增 2 次、丢失 7 次，第三方接触从 4 至 6 次。七个丢失场景均无第三方过滤或补救动作。已登记并启动沿用平面排序、仅在满足路线和第三方约束时补充预测接触机会的消融。本轮沿用已读过结果的 65 条录像，属于开发比较。[迁移结果](av2_crossing_confirmatory/rounds/swept_third_party_transfer_seed16/RESULTS.md) · [开发消融登记](av2_crossing_confirmatory/rounds/swept_opportunity_development_seed16/plan.json)

补充接触机会版检出 24/65，与平面路线筛选相同，新增 5 个、丢失 5 个。10 ms 插值时为 28/65 对 25/65，双侧 p=0.508。第三方碰撞由 4 至 6 次，目标车全程偏离由 6 至 11 次，保留平面路线筛选作为主对照。[开发消融结果](av2_crossing_confirmatory/rounds/swept_opportunity_development_seed16/RESULTS.md)

筛查官方单块生成缓存中固定的 2,048 个初态。官方路线采样后 184 个能提供 50 个一米重采样点，5 个能提供 100 个点，均未通过后续横向交叉资格。本批单块初态尚无闭环证据。[生成初态覆盖](generated_initial_crossing_capacity/RESULTS.md)

从 2.6 秒接触机会版的 42 个首次替换动作出发，采用共同自车状态复算更短时域。1.6 秒时仍预测新增接触的 11 个首次替换里，原回放有 2 个新增合格事件、0 个丢失合格事件及 2 个新增目标车路线偏离。该回算只覆盖已保存、最先分歧的动作。已登记并启动 1.6 秒闭环消融，其余动作筛选和 32 候选预算沿用既有配置。已同时启动第二批 4,096 条独立录像缓存与筛查。[首次替换诊断](av2_crossing_confirmatory/rounds/swept_opportunity_development_seed16/opportunity_first_override_audit.json) · [短时域登记](av2_crossing_confirmatory/rounds/swept_short_opportunity_development_seed16/plan.json) · [独立数据登记](av2_crossing_capacity_extension/PROTOCOL.md)

1.6 秒版完成 65 条开发回放，对同预算平面路线筛选从 24/65 至 27/65，新增 7 次、丢失 4 次，双侧 p=0.549。共同接触前路线偏离均为 5/65，第三方碰撞 4/65 至 5/65，全程路线偏离 6/65 至 8/65。实际动作替换 149 步，分布于 39 条录像。已锁定短时域规则，在另外 56 条旧录像启动迁移复验。首批新采集的 4,096 条录像全部筛完，76 条合格，49 个同已知旧交点分离的地理组代表已登记。[开发结果](av2_crossing_confirmatory/rounds/swept_short_opportunity_development_seed16/RESULTS.md) · [新队列结果](av2_crossing_capacity_extension/chunk01/RESULTS.md)

按 1.6 秒版开发结果重新估计配对功效，新增率不变且将丢失率减半时，80% 功效约需 197 条，按当前丢失率约需 656 条。用动作先验约束检查能否保留已有事件。新的单因素消融要求替换动作的温度调整后模型概率至少为当前平面筛选动作的二分之一，保持时域、第三方约束和候选预算。先在同一开发集诊断，回放排在 56 条迁移复验之后。该阈值在读取本轮结果前固定。[功效估计](av2_crossing_capacity_extension/short_horizon_power.json) · [先验约束消融](av2_crossing_confirmatory/rounds/swept_prior_opportunity_development_seed16/plan.json) · [STRIVE 学习先验](https://openaccess.thecvf.com/content/CVPR2022/papers/Rempe_Generating_Useful_Accident-Prone_Driving_Scenarios_via_a_Learned_Traffic_Prior_CVPR_2022_paper.pdf)

1.6 秒规则迁移到 56 条录像后，相对同预算平面路线筛选由 10/56 至 18/56，新增 10、丢失 2，双侧 p=0.039，保守 95% 区间 [−1.82, +35.25] 个百分点。原版为 7/56。共同接触前路线偏离均为 6/56。第三方碰撞由 3/56 至 5/56，三次新增分别涉及两次目标车和一次自车。49 个共同实测窗口内位置差分速度误差中位差 +0.009 m/s，其他三项中位差均为零。既有短时域开发和迁移两批合并只作功效假设，80% 功效约需 193 条独立录像。先验约束消融已经进入回放。[迁移报告](av2_crossing_observed_cohort/rounds/swept_short_opportunity_transfer_seed15/RESULTS.md) · [功效估计](av2_crossing_capacity_extension/short_horizon_power.json)

先验约束的 65 条开发回放完成。相对无约束 1.6 秒版，合格碰撞 27/65 至 25/65，第三方碰撞 5/65 至 4/65，全程路线偏离 8/65 至 6/65。目标替换动作累计 149 步至 42 步。较同预算平面路线筛选仅净增一次合格事件，p=1.00。先验约束的 56 条迁移已经冻结，等待当前 76 条独立回放完成。[开发结果](av2_crossing_confirmatory/rounds/swept_prior_opportunity_development_seed16/RESULTS.md) · [先验迁移协议](av2_crossing_observed_cohort/rounds/swept_prior_opportunity_transfer_seed15/plan.json)

第三方接触的动作审计证实，三例新增接触里有两例为目标车接触，且在碰撞前能找到绕开预测接触的词表动作，尚无模型前 32 个候选的在线证据。已登记三例定向诊断。在首个机会动作实际生效后才允许恢复分支，继续使用现有 0.6 秒告警及同预算约束，核查能否在不重排其余病例的前提下减少接触。三例按既发生的结果选取，结果只用于检验机制。[动作支持](av2_crossing_observed_cohort/rounds/swept_short_opportunity_transfer_seed15/new_third_party_action_support.json) · [诊断协议](av2_crossing_third_party_recovery_diagnostic/rounds/seed15/plan.json)

在 56 条短时域迁移队列按是否实际触发机会动作拆分运动误差。30 个触发替换且有共同实测窗口的录像速度误差中位差 +0.506 m/s，绝对角速度 P95 误差中位差 +0.103 rad/s。19 个未触发替换的窗逐条相同，解释了全队列中位数接近零。已将此诊断加入独立首批的运动汇总。第二批 4,096 条已筛得 53 条合格。第三批与最后 2,332 条官方验证录像仍在筛查，完成后按同规则冻结确认队列和已知旧路口之外的子集。[分层结果](av2_crossing_observed_cohort/rounds/swept_short_opportunity_transfer_seed15/motion_by_intervention.json) · [第二批计数](av2_crossing_capacity_extension/chunk02/capacity_summary.json)

对齐 56 条迁移录像中的首次动作差异。新增 10 条合格碰撞的前向和横向速度差中位数分别为 0.673 和 0.583 m/s，支持下一轮在保留前向速度自由度的同时检查能否降低横向扰动。从 65 条旧录像实测运动估计位置差分车角横向代理量的第 90 百分位为 0.613 m/s，使用 0.61 m/s 作为评分归一化尺度。新消融只重排已经满足短时接触预测、路线和第三方筛选的候选，仍为 32 个候选。它等待当前独立回放及已登记消融按序完成。另补测 56 条历史迁移的 AV2 可行驶区域覆盖，目标车辆超过 5% 车身面积离开区域的计数在 49 个配对窗内均为 2 次，自车均为零。[首次动作](av2_crossing_observed_cohort/rounds/swept_short_opportunity_transfer_seed15/first_action_motion.json) · [横向尺度](av2_crossing_confirmatory/observed_lateral_motion_calibration.json) · [横向排序消融](av2_crossing_confirmatory/rounds/swept_lateral_opportunity_development_seed16/plan.json)

已增加同城 100 米空间分组的交换检验与重采样，以及考虑接触后截断的固定窗运动评价。56 条短时域迁移的合格碰撞差按 52 个空间组重采样所得区间为 +3.45 至 +26.32 个百分点。任一组发生合格碰撞的 20 条录像在 1 秒均可比较，速度误差中位差按速度字段为 +0.473 m/s，按位置差分为 +0.675 m/s。2.4 秒只剩 1 条可比。用第一次发生动作差异的共同状态计算基线预测最小间隙，增益组与两组均碰撞的样本范围重叠，两个历史批次的中位数排序方向不同。目前没有证据支持用固定间隙阈值额外删减替换。首批新录像预先加入同口径的空间和固定窗核验。[历史空间与时间窗诊断](av2_crossing_observed_cohort/rounds/swept_short_opportunity_transfer_seed15/RESULTS.md) · [预测间隙诊断](av2_crossing_observed_cohort/rounds/swept_short_opportunity_transfer_seed15/first_action_forecast_gap.json) · [空间分组方法背景](https://www.ndph.ox.ac.uk/publication/527458)

新增短时域规则的跨自车策略复验，用 65 条历史开发录像和种子 16，固定原版、平面风险引导、同预算平面路线筛选及 1.6 秒候选四组。IDM 四组已经用保存轨迹重算。GPUDrive 复用三组已有对照，仅排队新增候选的 65 条回放。用同一地图及行为源代码哈希，分别报告两自车策略的效应及逐录像的效应差。该实验测量策略依赖性，独立录像上的确认单独报告。[IDM 配对登记](av2_crossing_confirmatory/rounds/swept_short_policy_transfer_seed16_idm/plan.json) · [GPUDrive 登记](av2_crossing_confirmatory/rounds/swept_short_policy_transfer_seed16_gpudrive/plan.json) · [Waymax 闭环评估](https://arxiv.org/abs/2310.08710) · [STRIVE 多规划器评估](https://openaccess.thecvf.com/content/CVPR2022/papers/Rempe_Generating_Useful_Accident-Prone_Driving_Scenarios_via_a_Learned_Traffic_Prior_CVPR_2022_paper.pdf)

首批 76 条独立录像的 304 次 IDM 闭环已完成。原版 CtRL-Sim 9/76，平面风险引导 11/76，同预算平面路线筛选 13/76，1.6 秒版 28/76。相对同预算强基线，新增 18 次、丢失 3 次，净增 19.74 个百分点，双侧配对 p=0.00149，100 米空间分组 95% 重采样区间 +9.21 至 +30.67 个百分点。第三方碰撞 6/76 至 5/76，全程路线偏离 13/76 至 10/76，共同接触前路线偏离 5/76 至 7/76。事件组首秒角速度误差增加约 0.121 rad/s。独立碰撞增益已经建立，运动真实性非劣尚待检验。[主结果](av2_crossing_capacity_extension/chunk01/evaluation/rounds/swept_short_prospective_seed19/RESULTS.md) · [真实性核验](av2_crossing_capacity_extension/chunk01/evaluation/rounds/swept_short_prospective_seed19/FIDELITY_AND_LIMITS.md) · [图表](figures/short_horizon_independent_fidelity.pdf)

概率约束的 56 条复验已跑完。无约束 1.6 秒版、概率约束版和强基线的合格碰撞分别为 18、12 和 10 次。约束版相对短时版新增 3 次、丢失 9 次。在三组任一组检出合格碰撞且首秒均可比的 21 条录像上，短时版相对强基线的速度和角速度误差中位差为 +0.679 m/s 和 +0.051 rad/s，约束版两项中位差为零。第三方接触三例定向恢复则去掉其中一例，样本均没有合格目标碰撞，后续若扩大恢复测试需同时覆盖有合格碰撞的录像。[概率约束复验](av2_crossing_observed_cohort/rounds/swept_prior_opportunity_transfer_seed15/RESULTS.md) · [第三方接触三例诊断](av2_crossing_third_party_recovery_diagnostic/rounds/seed15/RESULTS.md)

补充检查 65 条历史开发录像和 56 条历史迁移录像的实测转向。用上一帧角速度预测下一帧，在两个队列的绝对转向速度至少 0.1 rad/s 的分层中，每录像平均绝对误差的中位数为 0.023 和 0.014 rad/s。2、4、6 米中心线弦的最好结果仍为 0.091 和 0.053 rad/s。历史实测证据支持先验证基于角速度变化的机会动作排序。Waymo 原论文也将角速度和角加速度分别评价，同时保留最近车距、TTC 和地图离开等维度。本研究的条件风险场景另以指定车对事件衡量压力测试有效性，并按共同接触前时间窗报告运动相似性。[开发录像转向](av2_crossing_confirmatory/recorded_route_turn_reference.json) · [迁移录像转向](av2_crossing_observed_cohort/recorded_route_turn_reference.json) · [Waymo 指标定义](https://arxiv.org/html/2305.12032#A6)

横向排序的 65 条开发闭环保留短时版检出的全部 27 个合格事件。第三方接触均为 5 条，共同接触前路线偏离从 6 条降为 5 条。该规则实际改选 13 步，涉及 10 条录像。首秒可比的 26 条事件录像中，横向排序相对短时版有 2 条角速度误差改善、2 条恶化。下一轮已登记为角速度历史排序，复用既有半秒航向预测，仅扣除相对同状态强基线动作额外增加的预测误差。实测开发与迁移队列中，角速度逐帧变化量 P95 为 0.036 和 0.028 rad/s，同窗口强基线为 0.483 和 0.442 rad/s。该绝对差可能包含观测滤波与离散动作表示的差异，控制实验继续报告相对强基线的配对差。[横向排序结果](av2_crossing_confirmatory/rounds/swept_lateral_opportunity_development_seed16/RESULTS.md) · [角速度历史排序计划](av2_crossing_confirmatory/rounds/swept_turn_opportunity_development_seed16/plan.json)

GPUDrive 的 65 条同录像复验已完成。原版 7/65、平面引导 18/65、同预算强基线 20/65、短时版 20/65。短时版相对强基线原帧接触 33/65 至 36/65，合格事件新增 3 次、丢失 3 次。丢失均保留原始车对接触，因 2 次自车进路偏离与 1 次目标车进路偏离而失去资格。事件组首秒目标车速度、角速度和角加速度误差的配对中位差分别为 +0.045 m/s、+0.033 rad/s、+0.207 rad/s²。短时版的相对原版增益在两个策略下出现，对同预算强基线的增益仍依赖验证设置。SAFE-Sim 原论文也报告 IDM、学习与混合规划器之间显著不同的原始碰撞率，并单列碰撞相对速度和可行驶性，支持继续用多策略及独立运动指标测量。[跨策略报告](av2_crossing_confirmatory/rounds/swept_short_policy_transfer_seed16_gpudrive/RESULTS.md) · [SAFE-Sim 原论文](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03157.pdf#page=12)

角速度历史排序的 65 条 IDM 开发回放已完成。相对原 1.6 秒版，检出的 27 条合格事件逐条一致。实际改选 8 步，首秒对照中 2 条角运动误差改善，其余持平。相对同预算强基线的事件组首秒角速度误差中位差仍为 +0.024 rad/s，尚无法证明运动真实性保持稳定。[角速度历史排序结果](av2_crossing_confirmatory/rounds/swept_turn_opportunity_development_seed16/RESULTS.md)

发现机会动作预测的进路范围为真实交点前 10 米至后 15 米，合格结局采用前后各 8 米。用三个既有队列的共同状态重新计算首次动作差异，GPUDrive 的 2 个存在新增接触预测的合格收益均被窄区域保留，2 个此类损失中保留 1 个；首批独立 IDM 的对应收益保留 9/10。该离线核验只观察已执行的首次动作，不能推断新闭环结果。已登记并启动 GPUDrive 单因素消融，机会预测改用交点前后各 8 米，其他规则保持原配置。[GPUDrive 首次动作](av2_crossing_confirmatory/rounds/swept_short_policy_transfer_seed16_gpudrive/first_action_contact_windows.json) · [独立 IDM 首次动作](av2_crossing_capacity_extension/chunk01/evaluation/rounds/swept_short_prospective_seed19/first_action_contact_windows.json) · [交点范围消融](av2_crossing_confirmatory/rounds/swept_qualified_window_development_seed16_gpudrive/plan.json)

窄窗口 GPUDrive 消融完成。相对宽窗口 1.6 秒版，保留全部 20 个合格事件并新增 2 个。对同预算强基线新增 5 次、丢失 3 次，双侧 p=0.727。共同接触前目标车进路偏离强基线 2/65 至窄窗口 4/65，事件组首秒角速度误差中位差 +0.038 rad/s。36 条接触前出现动作分歧的录像中，窄窗口相对强基线的角速度误差在首个不同动作和之后半秒分别增加 0.088 和 0.100 rad/s。首批独立 IDM 中，18 条碰撞收益录像在初次动作变化后半秒仍有 +0.143 rad/s 的误差。基于这两条观察登记干预后转向恢复消融，保留实际接触机会动作，只在后续半秒对预测接触状态相同且速度差不超过 0.311 m/s 的动作使用既有航向模型排序。[窄窗口报告](av2_crossing_confirmatory/rounds/swept_qualified_window_development_seed16_gpudrive/RESULTS.md) · [首批独立动作诊断](av2_crossing_capacity_extension/chunk01/evaluation/rounds/swept_short_prospective_seed19/intervention_turn_trace_vs_risk_distance_corridor_lookahead.json) · [转向恢复计划](av2_crossing_confirmatory/rounds/swept_turn_recovery_development_seed16_gpudrive/plan.json)

GPUDrive 转向恢复已完成。215 个恢复检查步实际改选 15 步、涉及 13 条录像。相对窄窗口保留总数 22/65，逐条新增、丢失各 1。13 条首次改选的角速度误差有 10 条改善，中位差 −0.292 rad/s；相对同预算强基线，事件组首秒角速度误差仍为 +0.032 rad/s，目标车共同接触前进路偏离为 2/65 至 5/65。[恢复结果](av2_crossing_confirmatory/rounds/swept_turn_recovery_development_seed16_gpudrive/RESULTS.md)

在 64 条开发录像的 1,081 个位置上检查 CtRL-Sim 全部 384 个动作，航向预测误差不超过 0.30 rad/s 且速度在当前值前后 1.5 m/s 内的动作中位数为 19 个；这些动作的速度跨度中位数为 2.77 m/s。该核对使用完整词表，未引入在线概率、地图或接触筛选。已登记两个仍各评估 32 个几何动作的新对照，保留模型原始概率最高的 24 个，余下 8 个名额以原始概率和半秒航向一致性选择，执行排序使用原始模型分数。平面及接触预测分别使用这个候选池，以判断作用来自候选选择还是接触逻辑。[开发词表检查](av2_crossing_confirmatory/recorded_heading_vocabulary_support.json) · [等预算试验计划](av2_crossing_confirmatory/rounds/heading_proposal_development_seed16_gpudrive/plan.json) · [CtRL-Sim](https://openreview.net/forum?id=MfIUKzihC8) · [SMART 动作词表](https://proceedings.neurips.cc/paper_files/paper/2024/hash/cef5c8dec67597b854f0162ad76d92d2-Abstract-Conference.html)

新增按车道进度对齐的真实性诊断。在首批独立对照的 28 条共同可比事件中，1.6 秒版相对强基线的目标车航向及曲率误差配对中位差为 +2.82° 和 +1.09°/m。时间重排不能完全解释转向退化。开发与迁移两批实测运动另比较了五步航向变化和按行驶距离外推的局部曲率。按距离推算的预测误差未稳定低于直接使用前一帧角速度，暂不把曲率缩放用于候选选择。独立确认的首 36 条录制基线已完成，冻结的航向候选比较正在运行。[独立进度诊断](av2_crossing_capacity_extension/chunk01/evaluation/rounds/swept_short_prospective_seed19/progress_motion_vs_risk_distance_corridor_lookahead.json) · [历史开发的弧长预测](av2_crossing_confirmatory/heading_distance_audit.json) · [迁移的弧长预测](av2_crossing_observed_cohort/heading_distance_audit.json)

复查首次动作差异后发现五步航向模型覆盖不到多数早期改选。首批 76 条对照的 18 次新增合格碰撞中，16 次在前 0.5 秒首次改选，其中 12 次执行动作的航向与普通筛选动作相差不超过 0.030 rad。历史 IDM 的 5 次早期新增和 GPUDrive 窄窗口的 3 次早期新增均在该范围。离线核对只描述已执行动作。新消融在前五步内，以同状态普通动作的航向为参照限制候选，阈值沿用现有 0.30 rad/s 航向尺度，后续动作继续使用父方法。分别登记 GPUDrive 历史开发和 IDM 已阅样本复验，213 条确认集继续保留。[首批启动诊断](av2_crossing_capacity_extension/chunk01/evaluation/rounds/swept_short_prospective_seed19/first_action_turn_support.json) · [GPUDrive 启动诊断](av2_crossing_confirmatory/rounds/swept_qualified_window_development_seed16_gpudrive/first_action_turn_support.json) · [IDM 复验计划](av2_crossing_capacity_extension/chunk01/evaluation/rounds/startup_turn_followup_seed19_idm/plan.json) · [GPUDrive 开发计划](av2_crossing_confirmatory/rounds/startup_turn_development_seed16_gpudrive/plan.json)

等预算候选比较的 130 条新增轨迹均已完成。航向候选加平面筛选与原强基线均为 20/65，航向候选加窄窗口为 23/65，原窄窗口为 22/65。相对强基线新增 5 次、丢失 2 次，p=0.453。航向候选加窄窗口在 7 步实际执行了前 32 名以外的动作。事件组与强基线相比，固定首秒角速度误差中位差仍为 +0.038 rad/s、同车道位置航向误差为 +1.66°。启动阶段的相对航向约束已排入冻结的独立基线阶段之后。[等预算候选报告](av2_crossing_confirmatory/rounds/heading_proposal_development_seed16_gpudrive/RESULTS.md)

增加了冻结源哈希、预期轨迹矩阵及逐录像碰撞汇总的一致性核验，已通过 520 条 GPUDrive 历史轨迹和 304 条首批独立轨迹的实际复核。启动约束的代码验证检查航向跨 ±π、前五步生效及筛空候选时保留原选择。完整回放时会对照父方法的首个物理差异，任何首次差异出现在第六步以后或没有过滤记录时均无法通过。合成数据验证了审计会发现缺失轨迹、第六步才首次出现差异，以及相同轨迹登记了不同合格结局。IDM 启动约束已开始回放，GPUDrive 随后运行。[GPUDrive 完整性结果](av2_crossing_confirmatory/rounds/heading_proposal_development_seed16_gpudrive/round_integrity.json) · [两策略通用评价入口](run_startup_turn_analysis.ps1)

位置敏感性使用同一轨迹和冻结资格重新计算。首批独立的 6 米口径从 12/76 至 19/76，8 米主口径从 13/76 至 28/76。GPUDrive 航向候选版的 6 米口径从 17/65 至 16/65，8 米主口径从 20/65 至 23/65。之后在首次改选的共同状态上用同一预测计算 6 米和 8 米重叠。首次动作能新增 8 米预测重叠的合格收益，首批独立有 9 例，其中 4 例也满足 6 米。GPUDrive 航向候选版对应 4 例与 1 例。该复算没有枚举替代动作，提示硬收窄到 6 米会改动不少原本有用的机会，不宜据此直接删除。统一评价继续报告主指标及范围敏感性。[独立资格分析](av2_crossing_capacity_extension/chunk01/evaluation/rounds/swept_short_prospective_seed19/contact_threshold_sensitivity.json) · [独立首次动作重算](av2_crossing_capacity_extension/chunk01/evaluation/rounds/swept_short_prospective_seed19/first_action_centered_opportunities.json) · [GPUDrive 首次动作重算](av2_crossing_confirmatory/rounds/heading_proposal_development_seed16_gpudrive/first_action_centered_opportunities.json)

IDM 前五步航向硬限制已跑完 76 条并通过 380 条轨迹完整性审计，合格碰撞为 27/76，原 1.6 秒版 28/76，强基线 13/76。对强基线空间分组区间为 +8.54 至 +28.38 个百分点。相对原 1.6 秒版，首次改选的 13 条录像中有 12 条短时角速度误差下降，但变化到后续半秒很小，第三方接触多出两条。两条分别为 4.4 秒自车接触及 8 秒目标车接触，只有其中一条曾把机会候选全部筛空。下一轮已冻结前五步软排序作为单因素比较，按每 0.030 rad 航向差扣一分，继续保留可行候选。软排序的实际分支通过了航向跨 ±π、唯一候选保留、筛选掩码及第五步边界测试。在 GPUDrive 硬限制和随后一批冻结基线之后运行。[IDM 复验报告](av2_crossing_capacity_extension/chunk01/evaluation/rounds/startup_turn_followup_seed19_idm/RESULTS.md) · [软排序冻结计划](av2_crossing_capacity_extension/chunk01/evaluation/rounds/startup_turn_rank_followup_seed19_idm/plan.json)

GPUDrive 窄窗口加启动航向限制已完成 65 条新增回放和全部 390 条轨迹完整性核验。合格碰撞为 23/65，窄窗口父方法 22/65，强基线 20/65，原版 7/65。相对强基线新增 5、丢失 2，p=0.453。5 条实际改选中 4 条在首次分歧降低角速度误差，但改善随后变弱。目标车共同接触前偏离相对强基线 2/65 至 4/65。两策略的启动限制都只显示局部角速度改善，真实性仍未达到完整目标。独立基线继续按冻结计划分批生成。[GPUDrive 启动复验](av2_crossing_confirmatory/rounds/startup_turn_development_seed16_gpudrive/RESULTS.md)

启动软排序的 76 条 IDM 复验及 456 条轨迹核验已完成。56 步应用了排序，仅一条录像在首步实际改选。合格事件与父方法逐条相同，均为 28/76，目标车首秒角速度误差仍较强基线高 0.121 rad/s。用完整词表在首次改变动作的共同状态估算，首批独立样本 18 条合格收益中有 10 条可能存在低转向且预测接触的动作，历史 GPUDrive 窄窗口为 3/5。该估算使用实测回放中的第三方下一帧和近似进路条件，未检查在线前 32 候选支持。已登记只改变启动前五步候选池的等预算试验，预留 8 个位置给航向相近的动作，并保留同池平面对照。独立基线 84 条录像已核验，后续阶段正在运行。[软排序结果](av2_crossing_capacity_extension/chunk01/evaluation/rounds/startup_turn_rank_followup_seed19_idm/RESULTS.md) · [IDM 词表检查](av2_crossing_capacity_extension/chunk01/evaluation/rounds/swept_short_prospective_seed19/low_turn_action_support.json) · [启动候选计划](av2_crossing_confirmatory/rounds/startup_proposal_development_seed16_gpudrive/plan.json)

每轮先读本文件、`PROTOCOL.md` 以及最新的轮次报告。检查同一批次进程与轨迹文件，从缺失回放续跑。先登记假设、单因素变化、场景和种子，然后执行、评价和记录。研究进入下一轮前核对结果与日志，保存阶段性结论与下一项待检验假设。首次在新的执行环境核验仓库和项目 Python 的 CUDA，使用原 Windows 工作区运行仿真。

回放互斥使用 `.collision_research.lock` 的独占打开。实验目录中保留预登记 `plan.json`，每条完整轨迹独立落盘。开发消融产物位于 `waymo_prospective/rounds/collision_map_forecast_pilot`，确认队列位于 `waymo_collision_holdout`。项目必须从 `D:\scenario-dreamer` 打开并使用已有 `scenario-dreamer` Python 环境。

种子 1、2 的同预算复验入口为 `experiments/merge_event_control/run_collision_round.ps1 -Round experiments/merge_event_control/waymo_prospective/rounds/collision_map_forecast_replication`。入口检查计划中的输入与源码哈希、CUDA 和运行锁，自动复用已完成轨迹并汇总。确认队列筛选日志为 `waymo_collision_holdout/prepare.log`，清单生成前继续等待或按原参数恢复扫描。
