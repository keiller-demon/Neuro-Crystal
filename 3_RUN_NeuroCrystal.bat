@echo off
cd /d "%~dp0"
set PYCMD=
for %%V in (3.13 3.12 3.11 3.14 3.10) do (
  py -%%V --version >nul 2>&1 && set PYCMD=py -%%V && goto :found
)
if not defined PYCMD set PYCMD=python
:found
echo Using: %PYCMD%
echo Starting NeuroCrystal... look for its icon near your clock (bottom-right).
echo Press F9 to talk, F12 to stop everything. Close this window to quit.
%PYCMD% tray_app.py
pause
