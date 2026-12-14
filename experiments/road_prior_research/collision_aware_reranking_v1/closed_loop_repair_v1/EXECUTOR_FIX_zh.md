# 连续执行器复用

直接导入项目已有 `ContinuousIDM`。该类调用原 `VectorizedIDM` 的路线与跟驰决策，采用其期望速度与航向，从当前仿真位置和速度做梯形积分。复用实现中，指令航向变化上限为 **1.35 rad/s**，速度矢量变化上限为 **8 m/s²**。用于验收的旧跳变阈值仍是 `max(前后速度) × 0.1 s + 0.75 m`。本轮修改发生在自车动作到绝对位置的执行连接处。 [原执行器](../../../../research_dynamic/crossing_followup/run_continuous_ego.py) · [历史执行器协议](../../../../research_dynamic/crossing_followup/executor_protocol.json) · [独立运行入口](run_repair.py)

此处复用连续自车类。历史执行器实验同时使用过的背景动作过滤器在本轮未装载。各样本均使用原 Simulator、原 CtRL-Sim checkpoint、RTG +10、temperature 1.0、全类型对象、0.1 s 间隔和 80 步上限。每步都检查 Planner 的 8 列观测状态等于环境的自车状态，并把第 9 列活动标志单独校验。执行后检查 Planner 的位置、航向及速度与环境写入值一致，并独立核对梯形积分。 [运行配置及源码哈希](logs/runtime.json)

首次校验脚本曾将 9 列 Planner 观测与 8 列环境状态直接比较，在执行任何一步前停止。按 Simulator 的真实观测格式更正比较后，保留该零步记录与报错。历史 33 条回放和 768 个候选未改动。 [校验器零步记录](logs/harness_preflight/regression.json) · [冻结协议](EXPERIMENT_PROTOCOL.json)
