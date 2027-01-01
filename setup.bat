@echo off
setlocal
cd /d "%~dp0"

set "MODE=%~1"
if not "%~2"=="" goto usage
if "%MODE%"=="" set "MODE=--cuda"
if "%MODE%"=="--private" goto setup
if "%MODE%"=="--cuda" goto setup
if "%MODE%"=="--cpu" goto setup
if "%MODE%"=="--simulation-only" goto setup
goto usage

:setup
set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    where py >nul 2>&1
    if errorlevel 1 (
        python3.12 -m venv .venv || goto bad_venv
    ) else (
        py -3.12 -m venv .venv || goto bad_venv
    )
)
"%VENV_PY%" -c "import sys; sys.exit(sys.version_info < (3, 12))" || goto bad_venv

if "%MODE%"=="--simulation-only" (
    "%VENV_PY%" -m pip install -r requirements-core.txt || exit /b 1
) else (
    if not "%MODE%"=="--cpu" (
        "%VENV_PY%" -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.13.0+cu126 torchvision==0.28.0+cu126 || exit /b 1
    ) else (
        "%VENV_PY%" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu torchvision==0.28.0+cpu || exit /b 1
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
if "%MODE%"=="--private" goto install_vlm
choice /c YN /m "Install and enable the optional VLM for live scene descriptions"
if errorlevel 2 goto done
if not errorlevel 1 goto done
:install_vlm
"%VENV_PY%" scripts\setup_vlm.py --device "%VLM_DEVICE%" || goto vlm_failed

:done
if "%MODE%"=="--private" (
    echo Private setup complete. See docs\windows-private.md and run start-private.bat.
    exit /b 0
)
echo Setup complete. See docs\edge-pilot.md for startup and smoke tests.
exit /b 0

:vlm_failed
if "%MODE%"=="--private" (
    echo Private setup incomplete. CUDA scene model verification failed. 1>&2
    exit /b 1
)
echo Optional VLM setup failed. Standard edge setup succeeded. 1>&2
exit /b 1

:bad_venv
echo The .venv environment could not run Python 3.12 or later. 1>&2
echo Rename that directory, then rerun setup with Python 3.12 installed. 1>&2
exit /b 1

:usage
echo Usage: setup.bat [--private ^| --cuda ^| --cpu ^| --simulation-only] 1>&2
exit /b 2
