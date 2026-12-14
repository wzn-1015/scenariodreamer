# 控制策略审计

**A 原生 CtRL-Sim。** `simulator.py::CtRLSimBehaviourModel.predict` 原生采样回报与动作。活动车辆均由当前观测重新决策。保留官方配置 tilt=+10、temperature=1，固定发布 checkpoint。

**B 事件条件化几何动作重选。** 复用已有实现。E1 为 `route_headway_pilot/run.py::intervention(..., route_near)`。E2 为 `merge_event_control/controller.py::steer(..., schedule_ahead)`。E3 为 `steer(..., crossing_eta_guard)`。三者都在本步原模型动作提议上做道路/时距或时空冲突判断，再为指定目标车辆选择至多 32 个候选中的一个动作。E1 目的是压缩同道时距，E2 控制汇入车的过门顺序，E3 对横穿车施加 ETA 和走廊约束。三者以事件为公开输入的固定策略家族，不能把跨事件的差异归因于同一个固定打分器。

这是一项 `原生采样 vs 几何反馈动作重选` 对照。两边共享行为骨干、目标车身份、初态、背景原生策略、原 IDM、后端和种子规则。不同点来自独立的动作决策逻辑。可执行性须以冒烟中实际动作变化和全轨迹验证。候选联合分布和元计算代价需要在实测后汇报。

另查阅现有目标车负 RTG 倾斜、尾部专家、日志回放、Scenario Dreamer LDM 初态生成。前者只改回报分布，可留作未来强对照。LDM 产生新初态且不保同一场景，日志回放使用未来真值。以上均不作为本轮 B。既有碰撞/顺序实验用过部分同一初态，所有新回放标记为历史开发探索。
