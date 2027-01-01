@echo off
setlocal
cd /d "%~dp0"
set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo Run setup.bat --private first. 1>&2
    exit /b 1
)
set "ENABLE_VISION=1"
set "CROWD_SIM_DEVICE=cuda:0"
set "CROWD_VISION_DEVICE=cuda:0"
set "CROWDGUARD_PRIVATE_GPU=1"
set "YOLO_AUTOINSTALL=False"
if not defined CROWDGUARD_FFMPEG if exist "ffmpeg-path.local.txt" set /p "CROWDGUARD_FFMPEG="<"ffmpeg-path.local.txt"
if not defined CROWDGUARD_FFMPEG set "CROWDGUARD_FFMPEG=ffmpeg"
"%CROWDGUARD_FFMPEG%" -version >nul 2>&1
if errorlevel 1 (
    echo FFmpeg is required. Set CROWDGUARD_FFMPEG to the full path of ffmpeg.exe. 1>&2
    exit /b 1
)
echo Checking GPU models before serving http://127.0.0.1:8001/
"%VENV_PY%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 --workers 1 --no-proxy-headers --no-access-log
exit /b %errorlevel%
