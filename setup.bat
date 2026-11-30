@echo off
setlocal
cd /d "%~dp0"

set "MODE=%~1"
if not "%~2"=="" goto usage
if "%MODE%"=="" set "MODE=--cuda"
if "%MODE%"=="--cuda" goto setup
if "%MODE%"=="--cpu" goto setup
if "%MODE%"=="--simulation-only" goto setup
goto usage

:setup
set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    py -3.12 -m venv .venv || exit /b 1
)
"%VENV_PY%" -c "import sys; sys.exit(sys.version_info < (3, 12))" || goto bad_venv

if "%MODE%"=="--simulation-only" (
    "%VENV_PY%" -m pip install -r requirements-deploy.txt || exit /b 1
) else (
    if "%MODE%"=="--cuda" (
        "%VENV_PY%" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 torchvision==0.26.0+cu128 || exit /b 1
    ) else (
        "%VENV_PY%" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu torchvision==0.26.0+cpu || exit /b 1
    )
    "%VENV_PY%" -m pip install -r requirements.txt || exit /b 1
    "%VENV_PY%" download_models.py || exit /b 1
)

"%VENV_PY%" -m pip check || exit /b 1
if "%MODE%"=="--simulation-only" goto done

echo.
echo YOLO uses CUDA when available. ByteTrack associates tracks on the CPU.
set "VLM_DEVICE=cuda"
if "%MODE%"=="--cpu" set "VLM_DEVICE=cpu"
choice /c YN /m "Install and enable the optional VLM for live scene descriptions"
if errorlevel 2 goto done
if not errorlevel 1 goto done
"%VENV_PY%" scripts\setup_vlm.py --device "%VLM_DEVICE%" || goto vlm_failed

:done
echo Setup complete. See docs\edge-pilot.md for startup and smoke tests.
exit /b 0

:vlm_failed
echo Optional VLM setup failed. Standard edge setup succeeded. 1>&2
exit /b 1

:bad_venv
echo The .venv environment could not run Python 3.12 or later. 1>&2
echo Rename that directory, then rerun setup with Python 3.12 installed. 1>&2
exit /b 1

:usage
echo Usage: setup.bat [--cuda ^| --cpu ^| --simulation-only] 1>&2
exit /b 2
