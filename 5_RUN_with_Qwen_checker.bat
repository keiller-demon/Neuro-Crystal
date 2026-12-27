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
echo NeuroCrystal WITH Qwen draft-checker ON.
echo   Brain drafts -^> neurocrystal-qwen (1.5B) checks/cleans -^> final reply.
echo Prerequisite: Ollama running with neurocrystal-qwen installed.
echo   Check in PowerShell:  ollama list
echo If it is not there, install/pull it first, e.g.:
echo   ollama pull qwen2.5:1.5b-instruct
echo then (optional) rename/alias it as neurocrystal-qwen, or set:
echo   set NEUROCRYSTAL_DRAFTER_MODEL=qwen2.5:1.5b-instruct
echo.
set NEUROCRYSTAL_DRAFTER=ollama
set NEUROCRYSTAL_DRAFTER_MODEL=neurocrystal-qwen:latest
set NEUROCRYSTAL_DRAFTER_TIMEOUT=20
echo Starting... look for its icon near your clock. F9=voice, F12=stop.
echo (If Qwen is unreachable, replies just fall back to the plain brain draft.)
%PYCMD% tray_app.py
pause
