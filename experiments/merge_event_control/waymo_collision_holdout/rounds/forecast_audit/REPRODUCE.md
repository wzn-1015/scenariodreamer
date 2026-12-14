# 汇入预测审计复现

从 Scenario Dreamer 仓库根目录运行。仿真使用项目 Python 及现有 CtRL-Sim 和 GPUDrive 权重。AV2 使用具有 NumPy、pandas 和 Parquet 读取器的 Python。预登记文件和输入清单在本目录。

## 已保存回放

```powershell
$study = 'experiments/merge_event_control'
$cohort = "$study/waymo_collision_holdout"
$out = "$cohort/rounds/forecast_audit"
$env:PYTHONPATH = (Get-Location).Path
python "$study/forecast_audit.py" $cohort --seed 3 --policy idm --output "$out/holdout_idm.json"
python "$study/forecast_audit.py" $cohort --seed 3 --policy rl --output "$out/holdout_rl.json"
python "$study/forecast_policy_compare.py" "$out/holdout_idm.json" "$out/holdout_rl.json" "$out/holdout_policy_comparison.json"
```

补跑 GPUDrive 前先检查 CUDA 和共享实验锁。使用项目原有转换器将 `maps` 转成 `maps_rl`。设置 Hydra 输出目录，避免 Windows 将含盘符的路径参数拼进默认日志目录名。随后用种子 3 和 `original` 生成缺失轨迹。

```powershell
$env:PROJECT_ROOT = $env:SCRATCH_ROOT = $env:DATASET_ROOT = (Get-Location).Path
$env:WANDB_MODE = 'disabled'
$lock = [IO.File]::Open((Resolve-Path "$study/.collision_research.lock"), 'Open', 'ReadWrite', 'None')
try {
    python -m data_processing.waymo.convert_pickles_to_jsons "convert_pickles_to_jsons.path_to_pickles=$cohort/maps" "convert_pickles_to_jsons.path_to_jsons=$cohort/maps_rl" 'convert_pickles_to_jsons.dataset_size=37' "hydra.run.dir=$out/conversion" 'hydra.job.chdir=false' 'hydra.output_subdir=null'
    if ($LASTEXITCODE) { throw 'Map conversion failed' }
    python "$study/rollout.py" --cohort-dir $cohort --ego-policy rl --seeds 3 --arms original
    if ($LASTEXITCODE) { throw 'GPUDrive replay failed' }
} finally {
    $lock.Dispose()
}
```

## Argoverse 2 实测轨迹

下载脚本以试点清单的末尾作为复验的起点。重跑时读取已冻结的复验清单，并复用已经完整保存的数据文件。文件下载使用官方公共 S3，数据许可证与归属见官方说明。[AV2 数据使用与下载](https://www.argoverse.org/av2.html)

```powershell
$cache = 'datasets/argoverse2/forecast_validation'
python "$study/av2_validation_download.py" $cache "$out/av2_pilot_ids.json" $out --count 2048
python "$study/av2_forecast_audit.py" $cache "$out/av2_validation_ids.json" "$out/av2_validation.json"
python "$study/av2_turn_rate_baseline.py" $cache "$out/av2_validation.json" "$out/av2_validation_turn_rate.json"
python "$study/av2_route_support.py" $cache "$out/av2_validation.json" "$out/av2_route_support.json"
& "$study/run_av2_matched.ps1" -Cache $cache -Source "$out/av2_validation.json" -Cohort "$out/matched_sim_validation"
python "$study/av2_matched_summary.py" "$out/matched_sim_validation/comparison.json" "$out/matched_sim_validation/summary.json"
python "$study/av2_route_gate.py" $cache "$out/av2_validation_turn_rate.json" "$out/route_gate_development.json"
python "$study/plot_forecast_results.py" $out "$out/forecast_results"
```

## 同初态复验与导航敏感性

```powershell
& "$study/run_av2_matched.ps1" -Cache $cache -Source "$out/av2_validation.json" -Cohort "$out/matched_sim_validation" -Seeds 1,2
& "$study/run_av2_navigation_sensitivity.ps1" -Cache $cache -Source "$out/av2_validation.json" -Original "$out/matched_sim_validation" -Output "$out/navigation_anchor_sensitivity"
$case = (Get-Content -LiteralPath "$out/matched_sim_validation/seed0_influence.json" -Raw | ConvertFrom-Json).planar.largest[0].scene
python "$study/plot_av2_route_case.py" $cache "$out/matched_sim_validation" "$out/navigation_anchor_sensitivity" $case "$out/route_case"
```

## 4,096 段未见日志的确认

```powershell
$confirmation = "$out/confirmation"
$confirmationCache = 'datasets/argoverse2/forecast_confirmation'
python "$study/av2_validation_download.py" $confirmationCache "$out/av2_validation_ids.json" $confirmation --count 4096
& "$study/run_av2_confirmation.ps1" -Cache $confirmationCache -Round $confirmation
& "$study/run_av2_navigation_sensitivity.ps1" -Cache $confirmationCache -Source "$confirmation/av2_confirmation.json" -Original "$confirmation/matched_sim" -Output "$confirmation/navigation_sensitivity"
python "$study/av2_turn_rate_bounds.py" $confirmationCache "$confirmation/av2_confirmation_turn_rate.json" "$confirmation/matched_sim/turn_rate_seed0.json" "$confirmation/matched_sim/turn_rate_seed1.json" --output "$confirmation/turn_rate_censor_bounds.json"
python "$study/plot_forecast_results.py" $out "$out/forecast_results"
```

## 论文 PDF

```powershell
Push-Location -LiteralPath $out
try {
    tectonic MANUSCRIPT.tex
} finally {
    Pop-Location
}
```
