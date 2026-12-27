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
echo DISTILL your already-installed Ollama model (e.g. your 12B Q2) into NeuroCrystal.
echo No download needed: --model auto picks your BIGGEST installed model.
echo.
echo To use a specific model instead, run in PowerShell:
echo     ollama list
echo     py -3.12 distill.py --teacher ollama --model YOUR_MODEL_NAME --samples 200
echo.
echo This generates 200 teacher paragraphs and crystallises them into the brain.
echo A 12B teacher is smarter but slower per paragraph -- that's normal.
echo Ctrl+C stops and saves what was learned so far.
echo.
echo NOTE: having the model file is NOT the same as Ollama running.
echo distill.py will try to start Ollama automatically (ollama serve).
echo If it still fails: open the Ollama app once, or run:  ollama list
echo.
%PYCMD% distill.py --teacher ollama --model auto --samples 200
if errorlevel 1 (
  echo.
  echo !!! Distillation stopped - see the short message above (no crash = nothing lost).
  echo Your brain file was still saved. Fix Ollama, then double-click this again.
  pause & exit /b 1
)
echo.
echo DONE! Now run 3_RUN_NeuroCrystal.bat and test it.
pause
