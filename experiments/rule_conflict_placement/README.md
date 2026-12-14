# 规则冲突放置：计划与仅耗时测算

本步只修订、冻结计划，并执行用户明确允许的 **5 场景仅耗时测算**。不运行正式实验，不抽取正式 500 场景名单，不训练模型，不修改 `models/` 或 `nn_modules/`。

最终冻结状态、精确计划 SHA-256 和测时完成状态以 `clarification_resolution.json`、`planning_status.json`、`plan.json` 的 `runtime_notes` 为准。本目录不生成正式 RESULTS.md，也不保留试点碰撞、TTC、JSD、成功率、放置成功率或轨迹结果。

## 已确定的方法口径

- 真实速度仅用官方真实测试集速度严格大于 0.5 m/s 的车辆；平均绝对车道曲率分为 [0,0.01)、[0.01,0.05)、[0.05,+∞)（单位 1/m），再按冲突区标记、前驱数、后继数（0、1、2+）联合分档。主实验取 P50，空档回退全局真实运动车辆 P50，禁止生成速度。曲率、冲突区与车道归属详见计划。
- c/d 的 P25、P75 敏感性仍使用同一 500 场景、两种策略、三个种子，只报告、不选优、不替换 P50 决策；额外 12,000 次闭环，含主实验共 24,000 次。
- Best-of-8 在模型外恢复地图、自车和路线后，先剔除与恢复后的自车或其他车辆重叠的候选，再按初态最小 TTC 选择。八个均无效则原样退回 a，正式报告披露比例。这是初态 TTC 代理选择，不是 rollout 选择。推理技术失败不能伪装成候选剔除。
- 仿真路线保留同一完整几何路径及原始端点，统一转为官方约 1 m 间距表示，以符合 GPUDrive RL 的观察范围；不裁短、延长或换路。四组、策略及种子共用这一表示。
- c/d 任一不可放置时，两组均返回原样 a，仍保留在 500 场景配对分母中。a 禁止通过删车后处理来美化初始重叠率。

## 真实性与决策

- 六项官方 JSD 每组使用 500 个初始化场景，共用独立固定种子抽取的 500 个真实参考场景。官方函数按生成场景数遍历 GT，不能把传入 50,000 GT 文件误称为全部参与了 500 场景 JSD。速度分档和车辆级参考仍使用完整 50,000 真实场景。
- 每个配对 bootstrap 内重算六项 JSD 相对增幅及其最大值，要求最大值的 95% CI 上界 ≤10%；另报 a 对 a 的重复抽样波动，不扣除噪声、不放宽预算。
- 放置车辆另报速度、最近车辆中心距离、绝对航向偏差，对照相同分档与交叉/汇入结构的真实车辆。预定自然包络为真实分布 P01–P99，三项异常率上界均须 ≤10%，至少 100 个有参考支持的成功放置场景；支持不足或区间跨界为未知。
- 前 2 s 加速度/急动度 P95 报告相对 a 的差值与区间。决策要求完整两秒覆盖率 ≥80%、至少 100 个贡献场景，两项 P95 相对增加上界均 ≤20%；近零基线使用预定绝对预算。截断轨迹不补零，也不冒充完整两秒。
- 三个主比较 c-a、c-b、c-d 均按场景整体配对 bootstrap，保留策略/种子块；使用 Bonferroni 校正区间判定显著，同时展示普通 95% 区间。
- **规则已足够**：三组提升均显著，JSD 上界过关，车辆级分布、动力学和盲审均过关，必需记录完整。
- **学习方法有空间**：c 相对 a 的提升显著，且存在预定的明确真实性失真证据。
- **证据不足**：其余所有情况，包括只胜 a、未胜 b/d、区间跨阈值、参考支持不足或记录缺失。三者互斥且穷尽。结论只适用于本固定规则和评估范围。

## 5 场景测时

字面文件名排序末尾反向检查得到的五个场景：`0_9999.pkl`、`0_9998.pkl`、`0_9997.pkl`、`0_9996.pkl`、`0_9994.pkl`。已写入计划，正式 500 场景抽样池必须排除它们；正式名单尚未抽取。

四种构造、两种自车策略、一个种子，最多 40 次闭环；b 每场景八次 LDM 采样。只保留耗时、每步耗时和 GPU 峰值分配/保留字节数及所需 ID。临时条件输入自动清理；不保留任何试点科学指标、轨迹或图片。

方法参数及阈值在测时前确定，测时不用于调参。bootstrap/报告不在试点实测范围内；历史日志外推必须与试点实测分列。预算超过 604,800 s（7 天）停止，不自行缩减样本、种子、候选或敏感性分析。

## 需要提交的文件

1. plan.json
2. clarification_resolution.json
3. check_preregistration.py
4. timing_only.py
5. planning_status.json
6. README.md
7. .gitattributes（固定 LF，保证提交/检出后的计划字节哈希稳定）
8. baseline_loading.py（只归档原配置/权重加载函数，无其他实验入口）

本步不提交。此前 Git 索引写入被权限拒绝；在有权限终端核对最终哈希后，只提交以上八个文件。本目录尚无正式实验执行器；运行前检查不会启动实验，仅耗时脚本完成后会拒绝重跑。冻结完成后停止，不自动运行正式实验。

```powershell
cd D:/scenario-dreamer
git add -- experiments/rule_conflict_placement/plan.json experiments/rule_conflict_placement/clarification_resolution.json experiments/rule_conflict_placement/check_preregistration.py experiments/rule_conflict_placement/timing_only.py experiments/rule_conflict_placement/planning_status.json experiments/rule_conflict_placement/README.md experiments/rule_conflict_placement/.gitattributes experiments/rule_conflict_placement/baseline_loading.py
git diff --cached --stat
git commit -m "Freeze rule conflict placement evaluation plan"
```

## 本步最终冻结状态

冻结时间：2026-12-06T20:04:18+09:00。计划 SHA-256：`f3d1c85577b3bfad501b11c635b47520935c853d4edb12fa863e150c7171dbdf`。

仅 5 场景、40 次短闭环测时完成；40 个 LDM 条件候选的耗时已记录。未抽正式 500 场景、未运行正式实验、未保留任何试点效果指标，临时输入已清理。

按五场景平均单次耗时外推并加上历史未加速 JSD 统计预算，约 **9.08 天**；按预定的完整 91 步保守口径约 **19.11 天**。仅实测组件的保守预算已约 13.45 天。均超过 7 天，因此已停止，不自行缩减任何工作量。统计预算来自已有 50k 基线日志的时间外推，并非本步运行 JSD；未知的其余统计和绘图开销未伪造。

PyTorch 峰值 allocated/reserved 分别为 2747660800 / 2764046336 字节（约 2.56 / 2.57 GiB），包含驻留共享模型，不包含驱动或其他进程。详细每场景耗时与显存只在 plan.json 的 runtime_notes 中保存。

此处没有“规则已足够/学习方法有空间”的实验结论；两者只能由后续获准的正式实验依预注册条件判定。
