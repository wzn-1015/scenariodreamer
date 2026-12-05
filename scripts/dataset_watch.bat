@echo off
setlocal
set "ROOT=D:\scenario-dreamer"
set "ARCHIVE=%ROOT%\scenario_dreamer_ae_preprocess_waymo.tar"
set "EXPECTED=13750707044"
set "LOG=%ROOT%\checkpoints\dataset_extract.log"
set "BASH=D:\LenovoSoftstore\Install\WorkBuddy\resources\vendor\PortableGit\bin\bash.exe"
set "GTDIR=%ROOT%\scenario_dreamer_ae_preprocess_waymo\test"
set "METRICS=%ROOT%\checkpoints\scenario_dreamer_ldm_large_waymo\metrics.pkl"

echo [%date% %time%] waiting for official Waymo preprocessing archive (%EXPECTED% bytes) >> "%LOG%"
:WAIT_ARCHIVE
set "SIZE=0"
if exist "%ARCHIVE%" for %%F in ("%ARCHIVE%") do set "SIZE=%%~zF"
if not "%SIZE%"=="%EXPECTED%" (
  powershell -NoProfile -Command "Start-Sleep -Seconds 60"
  goto WAIT_ARCHIVE
)

powershell -NoProfile -Command "Start-Sleep -Seconds 30"
echo [%date% %time%] archive size reached target; validating tar index >> "%LOG%"
"%BASH%" -lc "tar -tf /d/scenario-dreamer/scenario_dreamer_ae_preprocess_waymo.tar > /dev/null" >> "%LOG%" 2>&1
if errorlevel 1 (
  echo [%date% %time%] ERROR: tar index validation failed >> "%LOG%"
  exit /b 1
)

echo [%date% %time%] extracting official preprocessing archive >> "%LOG%"
"%BASH%" -lc "tar -xf /d/scenario-dreamer/scenario_dreamer_ae_preprocess_waymo.tar -C /d/scenario-dreamer" >> "%LOG%" 2>&1
if errorlevel 1 (
  echo [%date% %time%] ERROR: tar extraction failed >> "%LOG%"
  exit /b 1
)

set "COUNT=0"
for /f %%C in ('powershell -NoProfile -Command "(Get-ChildItem -LiteralPath '%GTDIR%' -File -Filter '*-of-*_*_0_*.pkl' -ErrorAction SilentlyContinue | Measure-Object).Count"') do set "COUNT=%%C"
echo [%date% %time%] eligible Waymo test pickle count=%COUNT% >> "%LOG%"
if %COUNT% LSS 50000 (
  echo [%date% %time%] ERROR: need at least 50000 eligible Waymo test pickles >> "%LOG%"
  exit /b 1
)
:WAIT_PIPELINE
if exist "%METRICS%" (
  echo [%date% %time%] paper metrics already exist; data preparation complete >> "%LOG%"
  exit /b 0
)
findstr /C:"FULL INFERENCE PIPELINE FINISHED" "%ROOT%\finalize.log" >nul 2>&1
if errorlevel 1 (
  powershell -NoProfile -Command "Start-Sleep -Seconds 60"
  goto WAIT_PIPELINE
)

echo [%date% %time%] generated scenes ready; rerunning finalizer so Waymo metrics use the extracted test set >> "%LOG%"
:RUN_METRICS
"%BASH%" "%ROOT%/scripts/finalize_repro.sh" >> "%LOG%" 2>&1
if exist "%METRICS%" (
  echo [%date% %time%] paper metrics created; data preparation complete >> "%LOG%"
  exit /b 0
)
echo [%date% %time%] finalizer did not create metrics; retrying in 30 minutes >> "%LOG%"
powershell -NoProfile -Command "Start-Sleep -Seconds 1800"
goto RUN_METRICS
