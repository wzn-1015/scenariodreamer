# Scenario Dreamer (CVPR 2025) 复现报告

> 论文: *Scenario Dreamer: Vectorized Latent Diffusion for Generating Driving
> Simulation Environments* (Rowe et al., CVPR 2025, Mila / Princeton / Torc)
> 代码: https://github.com/princeton-computational-imaging/scenario-dreamer

## 1. 复现环境

| 项目 | 配置 |
|---|---|
| 机器 | Windows 11, RTX 4060 Laptop 8 GB, CUDA 12.7 |
| 代码位置 | `D:\scenario-dreamer`（官方仓库 main 分支） |
| Python | 3.10.22（conda 环境 `scenario-dreamer`，位于 `D:\download_software\3anaconda\envs\scenario-dreamer`） |
| 核心依赖 | torch 2.2.0+cu121, pytorch-lightning 2.4.0, torch_geometric 2.6.1, torch-ema 0.3, hydra-core 1.3.2 |
| 未安装 | tensorflow / waymo-open-dataset（仅数据预处理需要，Windows 无官方 wheel，见 §6） |

权重（官方 Google Drive，存放于 `D:\scenario-dreamer\checkpoints\`）：

| 模型 | 大小 | 用途 | 状态 |
|---|---|---|---|
| Autoencoder (Waymo) | 362 MB | 场景编解码 | ✅ 已下载并校验 |
| LDM Large (Waymo) | 13.07 GB | 初始场景生成 | ⏳ 563/779 个完整分块（约 9.45 / 13.07 GB；Drive 当前限流） |
| CtRL-Sim 1M steps (Waymo) | 87 MB | 闭环行为仿真 | ✅ 已下载并校验 |

> **LDM 权重状态（2026-10-21）**：目标文件应为 13,068,645,146 字节，官方 SHA-256 为
> 06a1a65e9949f55c3398aeadacde388b03a6705f2661bc273cf43e7319de4cd5。
> 当前有 563/779 个完整分块（9,445,572,608 字节）；目录里还有部分未完成临时块，
> 但尚未组装出可加载的 last.ckpt。截至 2026-10-21 18:04，有 563 个完整分块；最新一次 Google Drive 重试仍返回配额 HTML。
> 下载已切换为单线程断点续传，配额响应采用 5 分钟起步、逐次加倍的退避（当前 LDM 下载等待 40 分钟），避免持续高频请求。正式 LDM 生成尚未运行。
> Windows 监视脚本正以持续会话运行，待文件大小达到目标后会校验官方 SHA-256，
> 再调用完整推理收尾流程。不要同时启动其他下载器或监视器，以免并发写入相同临时分块。
>
作者预处理包 `scenario_dreamer_ae_preprocess_waymo.tar`（13,750,707,044 字节）也已从公开数据目录定位，并由单独的低频断点下载会话获取；截至 18:04 下载请求仍受 Google Drive 配额限制（0/13.75 GB，当前等待 20 分钟）。下载完成后会自动检查 tar 索引、解压，并在生成任务结束后补跑论文指标。

scripts/passive_supervisor.sh 提供每 30 分钟检查下载配额并在恢复后限速续传的备用方案，目前未启用。Windows 监视流程运行 scripts/repro_watch.bat，权重通过 SHA-256 校验后调用 scripts/finalize_repro.sh。收尾脚本按论文评估规模分块生成 50,000 个初始场景，再生成 250 个 500 m 仿真环境并运行 RL 闭环评估；LDM batch size 为 1，生成支持断点续跑。LDM checkpoint 使用 mmap 加载以避免将未使用的训练状态整体读入 RAM。Waymo 测试集预处理文件缺失时会明确跳过论文分布指标。
## 2. 复现内容与结果

### 2.1 生成链路冒烟测试（已完成 ✅）

`scripts/smoke_test_generate.py`：随机初始化的 LDM-Large（647 M 参数）+ 官方
Autoencoder 权重，跑通「概率矩阵采样场景规模 → 100 步 latent 扩散采样 →
自编码器解码 → BEV 可视化」全链路。RTX 4060 上单个场景约 10 s。

输出: `viz_smoke_test/`（随机权重，仅验证代码通路，图像无意义）。

### 2.2 预训练模型生成初始场景

（仍待完整官方 LDM 权重；当前断点块未构成可加载检查点，进度见 §1。权重到齐后计划运行 50,000 场景生成、250 个 500 m 环境生成及 RL 闭环评估。Waymo 测试集指标还需预处理测试数据。）

### 2.3 闭环仿真（IDM 自车 + CtRL-Sim 交互车辆）（已完成 ✅）

数据：仓库自带的 75 个官方预生成 Waymo 仿真环境
（`metadata/simulation_environment_datasets/scenario_dreamer_waymo_200m_pickles`，
200 m 路由，无需任何数据集下载）。行为模型为官方 CtRL-Sim 1M-step checkpoint。

**全量 75 个场景聚合（400 步 @10 Hz，`runs/sim75`）**：

| 指标 | 复现结果（75 场景） | 20 场景子集 |
|---|---|---|
| collision rate | **0.347**（26/75） | 0.40 |
| off route rate | **0.000** | 0.00 |
| completed rate | **0.613**（46/75） | 0.55 |
| progress（平均行驶路程） | **148.3 m** | 138.7 m |

全部 75 个环境的自车**无一偏离路由**（off-route = 0），约 61% 完成 200 m 全程，
平均行驶 148.3 ± 73.4 m；碰撞率 34.7% 主要来自 IDM 规则自车在密集车流中的保守/激进失衡，
与论文附录 Table 5 中 IDM 基线「Planner Collision 5.8%」不在同一评测设定
（论文在 Waymo 真值场景、80 m FOV、1000 场景下统计），此处仅作链路验证。

逐场景明细与统计图：

- `runs/perscene/sim_perscene.csv` — 75 行逐场景指标
- `runs/perscene/closed_loop_summary.png` — 路程分布直方图 + 完成率/碰撞率柱状图
  （呈明显双峰：约一半场景跑满 200 m，其余在开局 50 m 内因密集车流碰撞终止）

单场景明细（2 个示例）：

| 场景 | collision rate | off route rate | completed | progress |
|---|---|---|---|---|
| 0_2.pkl | 1.00 | 0.00 | 0.00 | 39.6 m |
| 0_7.pkl | 0.00 | 0.00 | 1.00 | 196.7 m |

可视化视频（自车红色、CtRL-Sim 控制车辆蓝色，74 帧 lightweight）：
`movies/0.mp4`（场景 0_7，自车完成全部 200 m 路由）。

> 说明：IDM 是较弱的规则自车策略，单场景指标随机性很大（CtRL-Sim 每步采样动作）。
> 论文 Table 3 用的是 RL 策略 + 250 个环境，这里的绝对值不可直接对比，
> 只验证「环境 → 行为模型 → 指标统计」这条链路正确。

### 2.4 预训练 RL 策略闭环评估（补充）

修复 Windows 文件名分隔符后，仓库提供的 RL policy checkpoint
metadata/gpudrive_checkpoint/pretrained.pt 与 CtRL-Sim 1M-step 行为模型可在
75 个本地场景上运行。该轮模拟全部交通参与者，agent_scale=0.7，400 步：

| 指标 | RL policy（75 场景） |
|---|---:|
| collision rate | 0.466667 |
| off route rate | 0.066667 |
| completed rate | 0.466667 |
| progress | 128.707 m |

完整输出保存在 runs/rl75_aligned_verified/stdout.log。评估的是 75 个本地 200 m
预生成环境，设置与论文 250 个 Waymo 测试场景不同，不能作为论文 Table 3/4 的数值复现。
Windows 路径修复位于 simulator.py：用 os.path.basename 解析场景文件名。

## 3. 快速上手（Windows）

```bat
:: 生成初始场景（默认 8 个）
D:\scenario-dreamer\scripts\generate_scenes.bat 8 1

:: 闭环仿真（默认 3 个场景）
D:\scenario-dreamer\scripts\run_sim.bat 3 0
```

环境变量脚本: `scripts\env_win.bat`（SCRATCH_ROOT / PROJECT_ROOT 等均已指向
`D:\scenario-dreamer`；评测阶段自动禁用 wandb 交互登录）。

## 4. 与论文的对应关系

- **向量化 latent 扩散**：场景不用栅格图，而是「车道段 polyline + agent 包围盒」
  的向量化集合。Autoencoder 把每条 20 点车道段编码为 24 维 latent、每个 agent
  编为 8 维 latent；扩散模型（因子化 DiT，lane/agent 两条注意力轴）在 latent
  空间去噪。对应代码：`nn_modules/autoencoder.py`、`nn_modules/ldm.py`、`nn_modules/dit.py`。
- **场景规模可控**：生成时从 `metadata/initial_prob_matrix_waymo.pt` 采样
  (车道数, agent 数) 组合 → 对应论文 Fig.3 的 FOV 密度控制。
- **场景外推（inpainting）**：对部分场景重归一化后用扩散补全，可拼出无界环境
  （`ldm.eval.mode=inpainting` / `simulation_environments`）。
- **CtRL-Sim 行为模型**：return-to-go 条件的自回归 Transformer，控制除自车外的
  交通参与者；指数倾斜 tilt 可制造对抗行为（对应论文 §3.3）。
- 论文指标（LDM Large Waymo, 250k 步 checkpoint）：route_length_mean 38.80 m、
  collision_rate 4.01% 等（README 有完整表格，完整复现需生成 5 万场景后跑
  `ldm.eval.mode=metrics`，并需要预处理的 Waymo 测试集）。

## 5. 已知限制 / Windows 适配说明

1. **训练未复现**：论文训练 AE ≈ 36-40 h (A100)、LDM ≈ 32-36 h (8×A100)，
   本机 RTX 4060 Laptop 8 GB 不具备条件；本次采用官方预训练权重做推理。当前整机内存约 15.2 GB，观测可用内存约 1 GB；已加入 mmap checkpoint 装载和 batch size 1，但模型启动时仍需释放足够系统内存。
2. **数据预处理**：原始 Waymo 数据预处理依赖 Linux 环境；作者公开的
   `scenario_dreamer_ae_preprocess_waymo.tar`（13.75 GB）包含评测所需预处理数据，
   已找到文件并与 LDM 权重分开续传。解压监视器会在归档完整后自动解压；正式指标计算（JSD 等）依赖其中 50,000 条测试数据。
3. **2D 可视化**：BEV 静态图 + mp4 视频（`sim.visualize=True`），
   没有 Nocturne 3D 渲染（那是另一套渲染器）。
4. GPUDrive 子模块（RL 策略训练）未编译，属可选扩展；run_simulation.py 评估仓库提供的 RL policy checkpoint 不依赖 GPUDrive。Windows 路径解析已修正，并在 75 个场景上跑通。
5. Windows 批处理文件原先使用 LF 换行，cmd 无法正确读取环境变量；现已统一为 CRLF，并验证 PROJECT_ROOT、SCRATCH_ROOT、PYTHONPATH 和 PY 设置正确。

## 6. 如果要在 Linux 上完整复现

```bash
conda env create -f environment.yml && conda activate scenario-dreamer
# Waymo 数据 + 12h×2 预处理，或直接下载作者提供的预处理包
bash scripts/extract_waymo_data.sh && bash scripts/preprocess_waymo_dataset.sh
python train.py dataset_name=waymo model_name=autoencoder   # AE
python eval.py   dataset_name=waymo model_name=autoencoder ae.eval.cache_latents.enable_caching=True  # 缓存 latent
python train.py  dataset_name=waymo model_name=ldm          # LDM
python eval.py   dataset_name=waymo model_name=ldm ldm.eval.mode=initial_scene ldm.eval.num_samples=50000 ldm.eval.cache_samples=True
python eval.py   dataset_name=waymo model_name=ldm ldm.eval.mode=metrics  # 论文指标
```

## 7. 自动续传与复现运行状态（2026-10-21 18:15）

- 官方 LDM checkpoint 分块下载器、Waymo 预处理包下载器、checkpoint 校验/推理监控器和数据包解压/补跑监控器均已确认仍在运行。
- LDM checkpoint 目前保留 784 个分块，共 9,480,335,752 / 13,068,645,146 字节（约 72.5%）；官方完整文件 `last.ckpt` 尚未组装，SHA-256 校验与推理尚未开始。下载器处于 Google Drive 限流后的退避等待。
- Waymo 预处理包目标大小 13,750,707,044 字节，目前没有有效数据分块；解压和论文指标暂不能开始，下载器处于退避等待。
- 当前策略保持低频自动续传，避免在限流期间高频请求；每个完整资产到齐后会由监控器自动校验/解压并继续既定推理与指标流程。本节记录的是截至上方时间点的状态，下载状态会随续传变化。


## 8. 自动重试结果（2026-10-21 18:23）

18:23:07 的 Waymo 预处理包重试取得了新的 Google Drive UUID，但 18:23:09 下载请求再次收到 quota HTML。下载器按退避策略将等待延长至 2,400 秒（40 分钟），数据包仍为 0/13,750,707,044 字节；LDM checkpoint 仍为 9,480,335,752/13,068,645,146 字节，最近一次权重重试预计在 18:44 左右。两个下载器及后处理监控器均仍在运行。

## 9. 手动下载资产接入与正式推理启动（2026-10-22）

- 用户将官方文件下载到 `D:\浏览器下载`。`last.ckpt` 大小为 13,068,645,146 字节，SHA-256 为 `06a1a65e9949f55c3398aeadacde388b03a6705f2661bc273cf43e7319de4cd5`，与官方 README 一致；文件已同盘移动到 `checkpoints\scenario_dreamer_ldm_large_waymo\last.ckpt`。
- Waymo 包大小为 13,750,707,044 字节，实际是 gzip 压缩的 tar（官方文件名仍为 `.tar`）。Windows tar 对不存在的归档父目录无法创建嵌套 `test` 目录；预先创建父目录后解压正常。`test` 目录有 120,354 个 pickle；`metadata/waymo_eval_set.pkl` 中 50,000 个评测文件名全部存在（缺失 0）。归档还含 `train` 目录；当前指标与预训练推理只需测试集，解压在进入训练数据时停止，保留已解出的部分训练分片。
- 原 PortableGit Bash 启动时出现 `NtCreateDirectoryObject ... 0xC0000022`，因此 Bash finalizer 未能运行。已新增 Windows PowerShell 版断点续跑驱动 `scripts\finalize_repro_windows.ps1`，并修正原 shell finalizer 与数据监控脚本：评测条件按官方 `*-of-*_*_0_*.pkl` 规则及 50,000 条 eval 清单核验，不再错误要求 test 目录所有 pickle 恰好为 50,000。
- 官方 LDM 初始场景生成已实际启动。首批 500 个中的运行检查点为 35/500；GPU 为 RTX 4060 Laptop，显存约 5.3/8.0 GB，当前未见 OOM。单样本耗时约 7.5 秒，50,000 个初始样本估计约 104 小时（约 4.3 天），后续还需生成 250 个闭环环境、JSON、RL 评测及论文指标。
- 当前流水线继续由 `finalize_repro_windows.ps1` 自动执行；checkpoint SHA-256 已在该驱动中再次核验，测试集评测清单完整性已验证。
- 11:58 运行状态：首批已生成 57/500，约 6.8 秒/样本，GPU 显存约 5.2 GiB；Windows 续跑驱动已完成第二次官方 SHA-256 检查，正在等待首批退出。
- 为防止每次启动 Hydra 后都复用 seed 0，后续初始场景分块已设置 `ldm.eval.seed=sample_offset`（首批偏移量 0 保持 seed 0），使分块间随机序列可复现且不同。
