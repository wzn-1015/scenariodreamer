# Scenario Dreamer 横向偏移校准与关系消融 · 2026-12-11

## 范围和判断口径

本轮复用官方解码器、限幅投影及独立生成校准池的既有产物。拟合使用 448 个生成校准样本和 448 个匹配数据版本的 Waymo 真实训练样本。读数使用该池的固定 64 个验证样本、固定 64 个开发真实参考，涉及 479 辆车。首次端到端验证用 32 个拟合源和 8 个验证源。前两次初验在结果写入时遇到 NumPy 布尔序列化，已统一转成 Python 布尔值，第三次通过。原日志和候选保留。

初始开发门槛要求相对官方中心线距离至少改善 0.005 m，横偏及间距 JSD 各允许最多增加 0.005，初始碰撞率不得上升，车辆数、尺寸与速度指标逐项一致。门槛属于开发筛选。64 场景已用来提出后续间距约束，确认数据继续封存。所有结果使用官方 JSD 缩放。中心线是道路代理。固定地图和原车辆属性，更新的状态字段为车辆 XY。碰撞守卫的口径为官方近似五圆车辆碰撞。闭环和确认集保持暂停。

## 同批静态结果

| 方法 | 中心线距离 m ↓ | 横偏 JSD ↓ | 间距 JSD ↓ | 初始碰撞率 % ↓ | 决定 |
| --- | ---: | ---: | ---: | ---: | --- |
| 官方解码器 | 0.34388 | 0.06199 | 0.24478 | 3.9666 | 主对照 |
| 旧限幅投影 | 0.26869 | 0.16455 | 0.26026 | 3.9666 | 几何对照 |
| 全局偏移尾部修正 | 0.32446 | 0.08107 | 0.25571 | 3.9666 | 停止推进 |
| 速度条件分位数 | 0.30560 | 0.03692 | 0.25618 | 3.9666 | 保留为无间距约束消融 |
| 条件分位数＋局部关系 | 0.30963 | 0.04897 | 0.25724 | 3.9666 | 仅保留作关系消融 |
| 生成样本对齐回归头 | 0.34173 | 0.06367 | 0.24584 | 3.9666 | 停止推进 |
| 边权聚合对齐回归头 | 0.34196 | 0.06927 | 0.24931 | 3.9666 | 停止推进 |
| 受限车辆潜变量修正 | 0.31574 | 0.06670 | 0.24138 | 3.9666 | 保留为开发候选，横偏仅勉强通过 |
| 条件分位数＋最近邻间距约束 | 0.31485 | 0.03961 | 0.24478 | 3.9666 | 保留为优先开发候选 |

所有组 479 辆，车长 JSD 2.09040、车宽 0.77072、速度 2.37813 完全一致，速度、车长和车宽标准差分别为 4.87269 m/s、0.48588 m 和 0.15525 m。完整指标、门槛、代码与权重摘要见 [合并三线表](lateral_spacing_validation/three_line_table.html)、[精确结果](lateral_spacing_validation/completion.json)、[配对探索性区间](lateral_spacing_validation/paired_intervals.json)。

速度条件映射按 2 和 8 m/s 划分三组，以生成和真实分位数拟合偏移目标，向目标移动 75%，每车限幅 0.25 m。局部关系消融限制 8 m 内邻边变化 0.15 m，拒绝 11 次改动，仍未保住间距 JSD。生成样本对齐回归头冻结官方解码器，使用解码中间特征拟合候选位置残差，关系头额外聚合局部边信息。两种回归头均未通过道路收益门槛。潜变量消融用 5 步 Adam 和 0.08 潜变量逐车半径，惩罚副作用并以发布权重解码位置，经过限幅和碰撞检查后合并到原状态。当前实现属于位置读出。对齐和潜变量读数的 [协议](lateral_readout_validation/protocol.json) 和 [明细](lateral_readout_validation/completion.json) 可复核。

最近邻间距约束是在首轮间距指标上升后提出的追加消融。它逐车保留官方 1 m 最近邻分箱，并将最近邻连续距离变化限制在 0.15 m、8 m 内车辆边长变化限制在 0.20 m。428 个候选位置接受 402 个，10 个因跨最近邻分箱拒绝，16 个因连续间距约束拒绝。道路均值差为 −0.02904 m，2,000 次场景配对 bootstrap 的点态 95% 区间为 [−0.03540, −0.02376] m。>1.5 m 比例保持 2.29645%。间距 JSD 一致是约束的直接结果，连续距离的 Wasserstein 对真实参考从 0.59108 增至 0.59366 m，逐车最大最近邻变化 0.14325 m，不能据分箱相同宣称连续间距改善。

点估计与官方评估逐项一致后才生成配对区间。最近邻约束的横偏 JSD 变化为 −0.02238，点态 95% 区间为 [−0.10239, +0.06299]。受限潜变量修正的中心线距离差区间为 [−0.03398, −0.02293] m，横偏和间距 JSD 差区间均跨零。间距约束的开发优势主要来自道路均值改善和显式控制分布代价，横偏真实提升的证据仍有限。

### 两车预算静态比较

从相同候选位移中每场最多尝试处理两辆车，使用同一个间距与碰撞检查。原点是场景坐标原点。按中心线收益逐车比较，是本轮离线候选排名，后续 CtRL-Sim 的行为影响仍需时间序列反事实检验。

| 排名 | 中心线距离 m | 横偏 JSD | 最近邻 JSD | 实际移动数 |
| --- | ---: | ---: | ---: | ---: |
| 距场景原点最近 | 0.33649 | 0.05652 | 0.24478 | 115 |
| 候选位移最大 | 0.32709 | 0.04306 | 0.24478 | 101 |
| 实测中心线收益最大 | 0.32704 | 0.04306 | 0.24478 | 101 |

稀疏预算下，实测收益排名超过空间近邻，和最大位移基线只差 0.000047 m。保留最大位移这个强对照。此结果暂不支持把排名规则本身作为论文贡献。见 [两车预算三线表](lateral_sparse_validation/three_line_table.html)、[逐场景选择和区间](lateral_sparse_validation/completion.json)。

## 文献与论文候选

- Scenario Dreamer 的场景生成器以矢量 LDM 生成初始地图和车辆，行为端用 CtRL-Sim。VectorWorld 的关系 DiT 在异构边上用相对关系特征做注意力 logit 偏置和 value 门控。ΔSim 的物理改进还包括离散动作加连续残差、推理时运动学代价和训练时 DKAL。本轮的边权聚合回归头只检验给位置残差增加图关系是否有帮助。 [Scenario Dreamer 正文](https://openaccess.thecvf.com/content/CVPR2025/papers/Rowe_Scenario_Dreamer_Vectorized_Latent_Diffusion_for_Generating_Driving_Simulation_Environments_CVPR_2025_paper.pdf) · [VectorWorld §3.3 / §3.6](https://arxiv.org/html/2603.17652v1)
- CCDiff 确实按交互图排名选少量关键车辆并只对它们施加轨迹扩散引导。碰撞是其压力测试目标之一，论文也评估自然多车和长时行为。Safe-Sim 已做受控对抗车辆和部分扩散。AdvScene 已对初始场景的关键车辆进行基于闭环奖励的后训练。仅把关键车辆选择、图注意力或碰撞引导接到 CtRL-Sim 上，与这些已公开方法高度重合。 [CCDiff 方法](https://arxiv.org/html/2412.17920) · [Safe-Sim 方法](https://arxiv.org/html/2401.00391) · [AdvScene 方法](https://arxiv.org/html/2609.20103)
- 当前更有区分度的假设是 **固定解码先验下，按可测的局部干预收益分配稀疏预算，并约束自然交通分布**。在初始化阶段，中心线收益和对邻车的间距代价可配对测量。行为阶段可先用固定记录的历史片段离线比较遮蔽某一辆车前后的预测误差与运动学可行性，和最近车辆、最大初始偏移、全车等预算对照。后续闭环研究可比较单位预算下的有效近失覆盖与自然性，并控制行为发生前的重叠、轨迹有效性和交互前的可用反应时间。已有 SceneControl 使用地图图网络和采样约束，PriorAug 也区分结构和交互先验的可靠性。论文贡献需由等预算对照、连续指标和跨道路拓扑的独立验证支撑。 [SceneControl 正文](https://research-assets.waabi.ai/SceneControl/paper.pdf) · [PriorAug 正文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13469362/)

## AI-Scientist 与本机复现

已从 [qurore/ai-scientist-cli](https://github.com/qurore/ai-scientist-cli) 安装项目级 AI-Scientist 入口和六个配套技能到 `.agents/skills`，逐文件核对复制前后的 SHA256。它是参考 Sakana 研究流程的 Codex 技能。本轮使用构想、初验、消融、结果和负结果记录的流程，实验继续由现有本地 Python 入口执行。第三方运行框架、云执行桥和自动发布未启用。桌面重新加载项目技能后可调用 `$ai-scientist`。

以下命令从项目根目录执行，已完成的目标目录有完成标记。任何更改均使用新输出目录。日志和源 SHA256 与精确结果同存。

```powershell
$py = 'D:\download_software\3anaconda\envs\scenario-dreamer\python.exe'
$p = 'experiments/road_prior_research'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '4'
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = '1'
& $py -u "$p/lateral_calibration.py" --smoke --output "$p/lateral_smoke_r3"
& $py -u "$p/lateral_calibration.py" --output "$p/lateral_validation"
& $py -u "$p/lateral_latent_readout.py" --smoke --output "$p/lateral_readout_smoke"
& $py -u "$p/lateral_latent_readout.py" --output "$p/lateral_readout_validation"
& $py -u "$p/lateral_spacing.py" --smoke --output "$p/lateral_spacing_smoke"
& $py -u "$p/lateral_spacing.py" --output "$p/lateral_spacing_validation"
& $py -u "$p/lateral_intervals.py"
& $py -u "$p/lateral_sparse.py" --output "$p/lateral_sparse_validation"
```

RTX 4060 Laptop GPU，PyTorch 2.2.0+cu121。启动前显存约 1.2 GiB，未发现其他 Python 计算。校准和三消融约 22.65 秒、峰值 249 MiB。对齐头和潜变量三消融约 19.38 秒、峰值 258 MiB。间距约束和稀疏预算比较复用解码缓存。未来确认、CtRL-Sim 行为实验及完整论文均为待办。
