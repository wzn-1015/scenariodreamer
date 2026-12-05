@echo off
REM ============================================================
REM  用预训练 LDM(Large, Waymo) 生成初始场景并可视化
REM  用法:  scripts\generate_scenes.bat [num_samples] [batch_size]
REM ============================================================
call "%~dp0env_win.bat"
cd /d %PROJECT_ROOT%

set N=%1
if "%N%"=="" set N=8
set B=%2
if "%B%"=="" set B=1

echo === Generating %N% initial scenes (batch %B%) ===
"%PY%" eval.py ^
  "hydra.run.dir=%PROJECT_ROOT%/slurm_logs/latest" ^
  dataset_name=waymo ^
  model_name=ldm ^
  ldm.eval.mode=initial_scene ^
  ldm.model.num_l2l_blocks=3 ^
  ldm.eval.run_name=scenario_dreamer_ldm_large_waymo ^
  ldm.model.autoencoder_run_name=scenario_dreamer_autoencoder_waymo ^
  ldm.eval.num_samples=%N% ^
  ldm.eval.batch_size=%B% ^
  ldm.eval.visualize=True ^
  ldm.eval.cache_samples=True

echo === Done. Visualizations: %PROJECT_ROOT%\viz_gen_samples_scenario_dreamer_ldm_large_waymo ===
