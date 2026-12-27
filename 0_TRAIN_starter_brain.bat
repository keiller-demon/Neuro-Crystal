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
echo Building the STARTER BRAIN from starter_knowledge.txt
echo (basic English a 10-year-old would know - no personal data).
echo This takes under a minute. Run 1_INSTALL_first.bat first if needed.
echo.
%PYCMD% distill.py --teacher corpus --file starter_knowledge.txt --fresh
if errorlevel 1 (
  echo.
  echo !!! Training failed - run 1_INSTALL_first.bat, then try again.
  pause & exit /b 1
)
echo.
echo DONE! neuro_crystal_brain.npz is ready. Now run 3_RUN_NeuroCrystal.bat
pause
