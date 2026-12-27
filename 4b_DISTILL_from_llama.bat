@echo off
cd /d "%~dp0"
set PYCMD=
for %%V in (3.13 3.12 3.11 3.14 3.10) do (
  py -%%V --version >nul 2>&1 && set PYCMD=py -%%V && goto :found
)
if not defined PYCMD set PYCMD=python
:found
echo Using: %PYCMD%
echo.
echo DISTILL your 12B GGUF (via llama-server on port 8080) into NeuroCrystal.
echo Prerequisite: 4a_START_llama_server.bat must be running in another window.
echo Ctrl+C stops and saves what was learned so far. Progress saves every 20 samples.
echo.
%PYCMD% distill.py --teacher llamacpp --samples 200
if errorlevel 1 (
  echo.
  echo !!! Distillation stopped - see the short message above (nothing is lost).
  echo Fix the server, then double-click this again.
  pause & exit /b 1
)
echo.
echo DONE! Now run 3_RUN_NeuroCrystal.bat and test it.
pause
