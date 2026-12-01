@echo off
setlocal
cd /d "%~dp0"
echo Starting Crowd Flow Optimiser...
if not exist ".venv\Scripts\python.exe" (
    echo Please run setup.bat first!
    exit /b 1
)
echo Starting server...
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8001 --no-proxy-headers
