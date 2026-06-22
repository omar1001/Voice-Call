@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Run setup.bat first.
  pause & exit /b 1
)
call ".venv\Scripts\activate.bat"

rem Make sure LM Studio's local server is up (no-op if already running).
lms server start >nul 2>nul

python -m app.server
pause
