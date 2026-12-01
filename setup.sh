#!/usr/bin/env bash
# Create a simulation-only or edge-vision environment on macOS or Linux.
set -eu
cd "$(dirname "$0")"

mode=--simulation-only
if [ "$#" -eq 1 ]; then
    mode="$1"
fi
case "$#:$mode" in
    0:--simulation-only|1:--simulation-only|1:--vision|1:--cuda) ;;
    *) echo "Usage: ./setup.sh [--simulation-only | --vision | --cuda]" >&2; exit 2 ;;
esac

platform="$(uname -s)"
if [ "$mode" = "--cuda" ] && [ "$platform" != "Linux" ]; then
    echo "The CUDA profile requires Linux on this setup script." >&2
    exit 2
fi
venv_python=./.venv/bin/python
if [ ! -x "$venv_python" ]; then
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' || {
        echo "Install Python 3.12 or later before creating the environment." >&2
        exit 1
    }
    python3 -m venv .venv
fi
"$venv_python" -c 'import sys; sys.exit(sys.version_info < (3, 12))' || {
    echo "The .venv environment could not run Python 3.12 or later. Rename it and rerun setup." >&2
    exit 1
}

if [ "$mode" = "--simulation-only" ]; then
    "$venv_python" -m pip install -r requirements-deploy.txt
else
    if [ "$platform" = "Linux" ]; then
        if [ "$mode" = "--cuda" ]; then
            torch_profile=cu126
        else
            torch_profile=cpu
        fi
        "$venv_python" -m pip install \
            --index-url "https://download.pytorch.org/whl/$torch_profile" \
            "torch==2.13.0+$torch_profile" "torchvision==0.28.0+$torch_profile"
    fi
    "$venv_python" -m pip install -r requirements.txt
    "$venv_python" download_models.py
fi
"$venv_python" -m pip check
echo "Setup complete. See docs/edge-pilot.md for startup and smoke tests."
