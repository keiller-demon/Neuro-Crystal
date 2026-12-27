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
echo AI-to-AI LEARNING: NeuroCrystal asks questions, your local AIs answer
echo and correct its drafts, and it learns from both.
echo.
echo BEFORE you continue:
echo   1. QUIT the tray app (F12) - it saves the same brain file.
echo   2. Ollama app must be ON (for your neurocrystal-qwen).
echo   3. OPTIONAL for your 12B: open 4a_START_llama_server.bat in another
echo      window and leave it open. (Skip it to learn from Qwen only.)
echo.
echo It will run 30 conversation rounds, saving as it goes. Ctrl+C stops
echo and saves. You will SEE each question, answer and correction.
echo.
pause
%PYCMD% ai_chat_learn.py --teacher both --rounds 30
if errorlevel 1 (
  echo.
  echo !!! It stopped - read the short message above.
  echo Qwen path: open Ollama, check "ollama list".
  echo 12B path:  start 4a_START_llama_server.bat first.
  pause & exit /b 1
)
echo.
echo DONE! Run 3_RUN_NeuroCrystal.bat and ask it the same questions.
pause
