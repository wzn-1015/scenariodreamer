# 道路先验重新研究归档 · 2026-12-12

| 交付 | 位置 |
|---|---|
| 历史实验审计和去留 | [报告](HISTORY_zh.md) · [历史三线表](historical_three_line.html) · [可核验证据](historical_evidence.json) |
| 文献查新 | [12 篇近期论文、SceneGen 与技术对照矩阵](../literature_review/MATRIX_zh.md) |
| 地图数据可用性 | [报告](../data_audit/WOMD_zh.md) · [字段及协议统计](../data_audit/audit_results.json) |
| 道路占据诊断 | [报告](../occupancy_diagnostic/DIAGNOSTIC_zh.md) · [完整分布与失败记录](../occupancy_diagnostic/results.json) · [三线表](../occupancy_diagnostic/three_line_table.html) |
| 科研候选 | [三个候选、结构图与实验设计](../innovation_candidates/CANDIDATES_zh.md) |
| 研究和确认决策 | [研究 Go/No-Go](DECISION_zh.md) · [确认协议与 JSD](CONFIRMATION_zh.md) |
| 复现材料 | 本页命令、各目录源码、运行日志、原始入口及历史协议。 |

## 复现

从仓库根目录运行。以下脚本只使用本地 CPU 和已经存在的开发材料，输出限定于本轮新增目录。Python 解释器采用本机现有 Scenario Dreamer 环境，图形脚本使用 Matplotlib，PKL 读取采用仓库已有 PyTorch/PyG 依赖。旧实验、真实确认文件及模型权重无需改动。

```powershell
$py = 'D:/download_software/3anaconda/envs/scenario-dreamer/python.exe'
$p = 'experiments/road_prior_research'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
& $py "$p/reports/audit_history.py" 2>&1 | Tee-Object "$p/reports/history_run.log"
& $py "$p/data_audit/audit_data.py" 2>&1 | Tee-Object "$p/data_audit/run.log"
& $py -u "$p/occupancy_diagnostic/diagnose.py" 2>&1 | Tee-Object "$p/occupancy_diagnostic/run.log"
& $py "$p/occupancy_diagnostic/probe.py" 2>&1 | Tee-Object "$p/occupancy_diagnostic/probe.log"
& $py "$p/occupancy_diagnostic/tail_intervals.py" 2>&1 | Tee-Object "$p/occupancy_diagnostic/tail_run.log"
& $py "$p/reports/independent_jsd.py" --verify-development 2>&1 | Tee-Object "$p/reports/jsd_verification.log"
```

诊断配置与入口同存。histogram 范围、各指标的 1000 次 bootstrap、分支、参考清单及拓扑类别见 diagnose.py 和 results.json。关联探针和尾部读数使用独立的 2000 次抽样，固定随机种子分别在相应脚本中。场景级输入清单、哈希及旧跑数配置在结果索引。首次只读样本审计遇到字段计数调用错误，诊断探针首次尝试依赖了环境里未安装的 Pandas。各自保留首跑日志，改用标准库计数与 SciPy 后完成。GPU 环境检查识别 RTX 4060 Laptop 8 GiB，本轮没有启动训练或模型推理。
