@echo off
cd /d "%~dp0"
echo ============================================================
echo  START your 12B GGUF as a llama.cpp server (keep this open!)
echo ============================================================
echo.
echo INSTRUCTIONS:
echo  1. Find your .gguf file (wherever you normally run it from).
echo  2. Edit the line below: replace  YOURMODEL.gguf  with its full path,
echo     e.g.  -m C:\Models\qwen2.5-12b-q2_k.gguf
echo  3. Save, double-click this file, wait until it says running/listening.
echo  4. Leave this window OPEN, then run 4b_DISTILL_from_llama.bat
echo.
echo You can also just type this yourself in PowerShell:
echo     llama-server -m "FULL\PATH\TO\your-model.gguf" --port 8080 -c 4096
echo.
set "GGUF=%~dp0YOURMODEL.gguf"
echo Starting with: %GGUF%
echo (If this errors 'file not found', edit GGUF= above to your real path.)
echo.
llama-server -m "%GGUF%" --port 8080 -c 4096
pause
