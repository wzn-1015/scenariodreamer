@echo off
REM ============================================================
REM  Scenario Dreamer - Windows 环境变量（所有脚本共用）
REM ============================================================
set PROJECT_ROOT=D:\scenario-dreamer
set SCRATCH_ROOT=D:\scenario-dreamer
set DATASET_ROOT=D:\scenario-dreamer
set PYTHONPATH=%PROJECT_ROOT%;%PYTHONPATH%
set PYTHONUTF8=1
REM 无显示环境下用 Agg 后端保存图片
set MPLBACKEND=Agg
REM 关掉 wandb 交互式登录（评测阶段不需要）
set WANDB_MODE=disabled
set PY=D:\download_software\3anaconda\envs\scenario-dreamer\python.exe
