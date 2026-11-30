"""Install and verify the optional Windows live scene description worker."""

import argparse
import subprocess
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.vision import vlm
from backend.vision.vlm import LiveSceneVLM, VLM_ENABLED_FILE, download_vlm


WINDOWS_CPU_WHEEL = (
    "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.36/"
    "llama_cpp_python-0.3.36-py3-none-win_amd64.whl"
    "#sha256=ae5e88a2cf464e5a2dde7c8898c2d5c71cc24d03cac6396bf7509456bde0b9fb"
)
WINDOWS_CUDA_WHEEL = (
    "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.36-cu124/"
    "llama_cpp_python-0.3.36-py3-none-win_amd64.whl"
    "#sha256=7086b98420cf9cca5e3f14181edc4332038bfb0a0e380370a693806bb527911f"
)


def install(device="cuda"):
    import numpy as np

    use_gpu = device == "cuda"
    wheel = WINDOWS_CUDA_WHEEL if use_gpu else WINDOWS_CPU_WHEEL
    print(f"Installing the SmolVLM2 {device.upper()} runtime into the project environment...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", wheel], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "diskcache==5.6.3"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    # Importing the wheel alone does not detect incompatible CPU instructions.
    if use_gpu:
        probe = [sys.executable, str(Path(vlm.__file__).resolve()), "--check-cuda"]
    else:
        probe = [sys.executable, "-c", "import llama_cpp; llama_cpp.llama_backend_init()"]
    subprocess.run(probe, check=True)
    download_vlm()

    print("Checking local image inference. This can take a moment...", flush=True)
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    image[48:176, 48:176] = (0, 0, 255)
    summary = LiveSceneVLM(device=device).describe(image)
    staged_marker = VLM_ENABLED_FILE.with_suffix(".tmp")
    staged_marker.write_text(device + "\n", encoding="ascii")
    staged_marker.replace(VLM_ENABLED_FILE)
    print(f"Live scene descriptions enabled. Test result: {summary}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    try:
        install(args.device)
    except Exception as exc:
        sys.exit(f"VLM setup failed: {exc}")
