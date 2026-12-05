@echo off
REM ============================================================
REM  生成带路由的仿真环境（初始场景生成 + 多轮 inpainting 外推）
REM  用法: scripts\generate_sim_envs.bat [数量] [路由长度m]
REM ============================================================
call "%~dp0env_win.bat"
cd /d %PROJECT_ROOT%

set N=%1
if "%N%"=="" set N=2
set R=%2
if "%R%"=="" set R=300

echo === Generating %N% simulation environments (route >= %R%m) ===
"%PY%" eval.py ^
  "hydra.run.dir=%PROJECT_ROOT%/slurm_logs/latest" ^
  dataset_name=waymo ^
  model_name=ldm ^
  ldm.eval.mode=simulation_environments ^
  ldm.model.num_l2l_blocks=3 ^
  ldm.eval.run_name=scenario_dreamer_ldm_large_waymo ^
  ldm.model.autoencoder_run_name=scenario_dreamer_autoencoder_waymo ^
  ldm.eval.num_samples=%N% ^
  ldm.eval.batch_size=4 ^
  ldm.eval.sim_envs.route_length=%R% ^
  ldm.eval.sim_envs.nocturne_compatible_only=False ^
  ldm.eval.visualize=True

echo === Done. Output: %SCRATCH_ROOT%\checkpoints\scenario_dreamer_ldm_large_waymo\viz_sim_envs_waymo ===
