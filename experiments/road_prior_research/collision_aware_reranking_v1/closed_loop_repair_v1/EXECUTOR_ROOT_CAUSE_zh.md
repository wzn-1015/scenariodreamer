# 自车首步位置不连续的根因

记录 **89**、种子 **261215**、候选 **0** 的归档自车状态，经 WOMD 世界坐标与模型平面坐标之间的变换和 ego-first 到 ego-last 的重排进入 Simulator。旧回放的 t0 与归档逐值一致。Simulator 将自车八列物理状态和一列活动标志交给 IDM，原始 0.1 s 时间步用于规划与执行。 [旧适配与回放入口](../closed_loop_validation_v1/rollouts.py) · [旧轨迹](../closed_loop_validation_v1/trajectories/smoke/57060a0d9b45b9c_261215_0.npz)

原生 IDM 按指定路线建立内部路径。首步把用于积分的自车位置替换为当前车道上最近的**离散**采样点。此处实际自车中心离原始车道仅 **0.102 m**，离稀疏采样点却有 **2.802 m**。采样点位于车后，随后按当前速度前进 **1.007 m**，最终相对真实仿真初态后移 **1.795423 m**，超过该步 **1.773349 m** 的上限。旧日志中 Simulator 写入位置与规划器的绝对坐标完全相同。仿真初始化、世界变换和两组件间时间基准一致。 [IDM 实现](../../../../policies/idm_policy.py) · [Simulator](../../../../simulator.py) · [独立数值复核](../closed_loop_validation_v1/logs/stop_causal_diagnosis.json) · [历史首步图](../closed_loop_validation_v1/figures/ego_first_step_snap.png)

原生规划的路径内状态与环境物理状态在首步发生分叉。稀疏车道点仍可用于路线、跟驰与航向决策。执行位置应从当下物理状态积分。
