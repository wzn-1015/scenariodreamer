@echo off
setlocal
call "%~dp0env_win.bat"
set "CKPT=%SCRATCH_ROOT%\checkpoints\scenario_dreamer_ldm_large_waymo\last.ckpt"
set "LOG=%SCRATCH_ROOT%\checkpoints\auto_generate.log"
set "EXPECTED=13068645146"
set "EXPECTED_SHA=06a1a65e9949f55c3398aeadacde388b03a6705f2661bc273cf43e7319de4cd5"
echo [%date% %time%] waiting for complete official LDM checkpoint >> "%LOG%"
:WAIT
set "SIZE=0"
if exist "%CKPT%" for %%F in ("%CKPT%") do set "SIZE=%%~zF"
if "%SIZE%"=="%EXPECTED%" goto VERIFY
set /a TICK+=1
if "%TICK%"=="10" (
  echo [%date% %time%] still waiting; checkpoint bytes=%SIZE% >> "%LOG%"
  set "TICK=0"
)
powershell -NoProfile -Command "Start-Sleep -Seconds 60"
goto WAIT
:VERIFY
 echo [%date% %time%] checkpoint size verified; calculating SHA-256 >> "%LOG%"
powershell -NoProfile -Command "Start-Sleep -Seconds 30"
set "HASH="
for /f "delims=" %%H in ('powershell -NoProfile -Command "(Get-FileHash -LiteralPath '%CKPT%' -Algorithm SHA256).Hash.ToLowerInvariant()"') do set "HASH=%%H"
if /I not "%HASH%"=="%EXPECTED_SHA%" (
  echo [%date% %time%] ABORT: SHA-256 mismatch: %HASH% >> "%LOG%"
  exit /b 1
)
echo [%date% %time%] SHA-256 verified; running full Waymo inference finalization pipeline >> "%LOG%"
:FINALIZE
echo [%date% %time%] starting/resuming full reproduction pipeline >> "%LOG%"
"D:\LenovoSoftstore\Install\WorkBuddy\resources\vendor\PortableGit\bin\bash.exe" "D:/scenario-dreamer/scripts/finalize_repro.sh" >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
echo [%date% %time%] full pipeline exit=%RC% >> "%LOG%"
if "%RC%"=="0" exit /b 0
echo [%date% %time%] pipeline failed; retaining outputs and retrying in 30 minutes >> "%LOG%"
powershell -NoProfile -Command "Start-Sleep -Seconds 1800"
goto FINALIZE
