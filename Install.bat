@echo off
setlocal
cd /d "%~dp0"
title Voice Call - Setup

set "PY="
where py >nul 2>nul && set "PY=py"
if not defined PY (where python >nul 2>nul && set "PY=python")

if not defined PY (
  echo.
  echo  Python 3.10+ is required but was not found on this computer.
  echo  Opening the download page now. During install, tick "Add python.exe to PATH".
  echo  Then run Install again.
  echo.
  start "" https://www.python.org/downloads/
  pause
  exit /b 1
)

%PY% installer.py
pause
