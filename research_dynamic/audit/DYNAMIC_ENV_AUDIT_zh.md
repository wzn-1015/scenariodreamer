# 动态仿真环境审计

- Windows 本机已实际导入 `simulator` 并验证 CUDA 可用。项目可执行路径是原生 Python `Simulator.reset/step`，其 RL 观测适配代码可读取 GPUDrive 格式。Nocturne 及 PufferDrive 未安装，GPUDrive 通用 Python 命名空间存在，独立 GPUDrive 原生仿真未验证。环境审计不依赖这三者。
- 默认 WOMD 仿真 pickle 路径在本机缺失。既有 `experiments/merge_event_control/waymo_test/maps`、`waymo_prospective/maps` 等含转换后的 WOMD 动态仿真初态。生成场景映射与 INTERACTION 已用开发子队列另有本机缓存。原始 WOMD protobuf 包未安装，使用许可范围内的已有初态快照。
- `simulator.py` 在每步接收自车动作，更新自车并计算逆运动 token，调用行为模型用最新状态、前序动作、RTG、mask 和局部地图重新推理，执行 k-disks token 推进可见交通，再给出新观测。IDM 由项目原实现固定。动作采样每步重新执行，可用不同一组种子重复整个回合。
- `CtRLSimBehaviourModel.get_motion_data` 使用 32 帧上下文、最多 24 个参与者的补齐输入及分块对应表。回报头为 350 个离散 bin，动作头为 384 个 k-disks。先采样加指数倾斜的回报，再条件化采样动作；自车由外部 IDM 控制。输出是每个可见非自车参与者的下一动作 token 和 RTG，逐步组成轨迹。
- 旧 `experiments/merge_event_control/rollout.py` 及日志证明曾记录同初态的轨迹、可见性和 wall time，支持按轨迹文件续跑。新入口会在冒烟内重新验证，独立存储实际动作与观测、全程状态、端到端计时和哈希。
- 原生后端支持 0.1 s 动作执行，但物理是项目的运动学模拟。其自带 off-route 与地图中心线阈值是代理量。完整道路边界、信号与未来真值须另行核验。
- 官方静态基线和历史 5×250 闭环来自原始 JSON 和历史日志。历史分母与本轮使用的开发首屏相互独立统计，本轮未重新运行它们。
