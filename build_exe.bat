@echo off
setlocal
cd /d "%~dp0"
title Build VoiceCall-Setup.exe

if not exist ".venv\Scripts\python.exe" (
  echo Run Install.bat (or setup.bat) first to create the .venv environment.
  pause & exit /b 1
)
call ".venv\Scripts\activate.bat"

echo Installing PyInstaller...
pip install pyinstaller

echo Building the setup executable...
pyinstaller --onefile --console --name "VoiceCall-Setup" installer.py

echo.
echo Done. Your installer is at:  dist\VoiceCall-Setup.exe
echo (Share that single file — double-clicking it runs the setup wizard.)
pause
