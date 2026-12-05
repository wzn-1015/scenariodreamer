@echo off
REM ============================================================
REM  在预生成的 Scenario Dreamer 仿真环境中跑闭环仿真
REM  (IDM 自车策略 + CtRL-Sim 反应式交通参与者)
REM  用法: scripts\run_sim.bat [场景数] [是否可视化 0/1]
REM ============================================================
call "%~dp0env_win.bat"
cd /d %PROJECT_ROOT%

set N=%1
if "%N%"=="" set N=3
set V=%2
if "%V%"=="" set V=0

REM 从官方预生成的 75 个 Waymo 仿真环境中取前 N 个
set SUBSET=%PROJECT_ROOT%\runs\sim_subset_%N%
if not exist "%SUBSET%\pickles" (
  echo === Preparing subset of %N% scenarios ===
  mkdir "%SUBSET%\pickles"
  powershell -Command "$f=Get-ChildItem '%PROJECT_ROOT%\metadata\simulation_environment_datasets\scenario_dreamer_waymo_200m_pickles\*.pkl' | Select-Object -First %N%; Copy-Item $f.FullName '%SUBSET%\pickles\'"
  mkdir "%SUBSET%\jsons"
  powershell -Command "$f=Get-ChildItem '%PROJECT_ROOT%\metadata\simulation_environment_datasets\scenario_dreamer_waymo_200m_jsons\*.json' | Select-Object -First %N%; Copy-Item $f.FullName '%SUBSET%\jsons\'"
)

echo === Running closed-loop simulation on %N% scenarios (visualize=%V%) ===
"%PY%" run_simulation.py ^
  "hydra.run.dir=%PROJECT_ROOT%/slurm_logs/latest" ^
  sim.dataset_path="%SUBSET%\pickles" ^
  sim.json_path="%SUBSET%\jsons" ^
  sim.visualize=%V% ^
  sim.lightweight=True

echo === Metrics above are averaged over %N% scenarios ===
