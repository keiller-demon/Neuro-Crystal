@echo off
cd /d "%~dp0"
echo Finding a Python that can install everything...
set PYCMD=
for %%V in (3.13 3.12 3.11 3.14 3.10) do (
  py -%%V --version >nul 2>&1 && set PYCMD=py -%%V && goto :found
)
if not defined PYCMD python --version >nul 2>&1 && set PYCMD=python
if not defined PYCMD (
  echo.
  echo ERROR: No Python found. Please screenshot this window and send it to Freecode.
  pause & exit /b 1
)
:found
echo Using: %PYCMD%
%PYCMD% --version
echo.
echo Installing everything (this takes a few minutes)...
%PYCMD% -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo !!! Install FAILED for %PYCMD% - please screenshot the red/error text above and send to Freecode.
  pause & exit /b 1
)
%PYCMD% -m playwright install chromium
echo.
echo SUCCESS! Installed into: %PYCMD%
echo Now double-click  2_TRAIN_grammar.bat
pause
