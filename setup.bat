@echo off
setlocal
cd /d "%~dp0"
echo ============================================
echo   Voice Call - one-time setup
echo ============================================
echo.

where py >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python launcher "py" not found. Install Python 3.10+ from python.org.
  pause & exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment (.venv)...
  py -m venv .venv
)
call ".venv\Scripts\activate.bat"

echo Upgrading pip...
python -m pip install --upgrade pip

echo.
echo Installing PyTorch (CUDA 12.8 build for the RTX 50-series GPU)...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
  echo [WARN] cu128 wheels failed; falling back to default PyTorch index...
  pip install torch torchaudio
)

echo.
echo Installing Python dependencies...
pip install -r requirements.txt

echo.
echo Importing roleplay models into LM Studio (hard-link = no extra disk, keeps originals)...
if exist "..\L3-8B-Stheno-v3.2-Q4_K_M-imat.gguf" (
  lms import "..\L3-8B-Stheno-v3.2-Q4_K_M-imat.gguf" -L -y < nul
)
if exist "..\MN-Violet-Lotus-12B.Q4_K_M.gguf" (
  lms import "..\MN-Violet-Lotus-12B.Q4_K_M.gguf" -L -y < nul
)

echo.
echo Making sure the LM Studio server is running...
lms server start

echo.
echo Downloading + importing the Orpheus TTS voice model...
python download_orpheus.py

echo.
echo ============================================
echo   Setup finished.
echo   Double-click  start_voice_call.bat  to launch.
echo ============================================
pause
