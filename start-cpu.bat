@echo off
setlocal
cd /d "%~dp0"
set "CROWD_VISION_DEVICE=cpu"
set "CROWD_SIM_DEVICE=cpu"
echo Starting Crowd Guard with CPU detection and CPU simulation...

if not exist ".venv\Scripts\python.exe" (
    echo Please run setup.bat first!
    exit /b 1
)

echo   YOLO, ByteTrack, and crowd physics simulation use the CPU. Optional SmolVLM2 uses its setup device.
echo   Dashboard: http://localhost:8001/static/index.html
echo.

start "" "http://localhost:8001/static/index.html"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
