@echo off
REM ============================================================
REM  Scenario Dreamer 一键全流程复现（Windows）
REM    1) 生成初始场景并可视化
REM    2) 生成带路由的仿真环境（inpainting 外推）
REM    3) 在官方预生成环境上跑闭环仿真（IDM + CtRL-Sim）
REM  用法: scripts\run_full_pipeline.bat [生成场景数] [仿真环境数] [仿真场景数]
REM ============================================================
setlocal
call "%~dp0env_win.bat"
cd /d %PROJECT_ROOT%

set N1=%1
if "%N1%"=="" set N1=8
set N2=%2
if "%N2%"=="" set N2=1
set N3=%3
if "%N3%"=="" set N3=3

echo.
echo [1/3] Generating %N1% initial scenes ...
call "%~dp0generate_scenes.bat" %N1% 1

echo.
echo [2/3] Generating %N2% simulation environment(s), route 300m ...
call "%~dp0generate_sim_envs.bat" %N2% 300

echo.
echo [3/3] Closed-loop simulation on %N3% pre-generated scenarios ...
call "%~dp0run_sim.bat" %N3% 0

echo.
echo === Full pipeline finished ===
echo Visualizations : %PROJECT_ROOT%\viz_gen_samples_scenario_dreamer_ldm_large_waymo
echo Sim envs       : %SCRATCH_ROOT%\checkpoints\scenario_dreamer_ldm_large_waymo\viz_sim_envs_waymo
endlocal
