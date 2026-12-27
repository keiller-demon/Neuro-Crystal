@echo off
cd /d "%~dp0"
set PYCMD=
for %%V in (3.13 3.12 3.11 3.14 3.10) do (
  py -%%V --version >nul 2>&1 && set PYCMD=py -%%V && goto :found
)
if not defined PYCMD set PYCMD=python
:found
echo Using: %PYCMD%
echo Training proper grammar into NeuroCrystal...
%PYCMD% grammar_training.py
if errorlevel 1 (
  echo.
  echo !!! Training failed - screenshot the error above and send to Freecode.
  pause & exit /b 1
)
echo.
echo DONE! Now double-click  3_RUN_NeuroCrystal.bat
pause
