"""On-demand jobs only. Run through run_modal.py after checking billing."""
from pathlib import Path

import modal

app = modal.App("crowdguard-trial")
root = Path(__file__).resolve().parent
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "libxcb1", "libgomp1")
    .workdir("/root")
    .add_local_file(root / "requirements-core.txt", "/root/requirements-core.txt", copy=True)
    .add_local_file(root / "requirements.txt", "/root/requirements.txt", copy=True)
    .run_commands(
        "python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu torchvision==0.28.0+cpu",
        "python -m pip install -r requirements.txt httpx==0.29.0",
        "python -m pip install https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.36/"
        "llama_cpp_python-0.3.36-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
        "#sha256=c8a3e98093e950d7a770f794842e36f2db82b2933e8762ed7b5ffd435011e8e4",
        "python -m pip check",
    )
    .add_local_file(root / "download_models.py", "/root/download_models.py", copy=True)
    .add_local_dir(root / "backend", "/root/backend", copy=True,
                   ignore=lambda p: p.suffix != ".py" and p.name != "arrival_profiles.json")
    .run_commands("python download_models.py --with-vlm && echo cpu > weights/.live-vlm")
    .env({"YOLO_AUTOINSTALL": "False", "ENABLE_VISION": "1", "OMP_NUM_THREADS": "2",
          "CROWDGUARD_MODAL": "1", "CROWD_VISION_DEVICE": "cpu", "CROWD_SIM_DEVICE": "cpu"})
    .add_local_dir(root / "frontend", "/root/frontend", ignore=lambda p: p.name not in
                   {"app.js", "index.html", "styles.css"})
    .add_local_file(root / "scripts/check_shibuya.py", "/root/check_shibuya.py")
)


@app.function(image=image, cpu=2, memory=8192, timeout=1800,
              min_containers=0, max_containers=1, scaledown_window=2)
def session(clip: bytes | None, password_hash: bytes):
    import asyncio
    import tempfile
    import uvicorn
    from backend.main import app as dashboard
    from backend.cloud_session import CloudSession

    if clip is not None:
        from check_shibuya import verify
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shibuya.mp4"
            path.write_bytes(clip)
            yield verify(path)
        return

    with modal.forward(8000) as tunnel:
        protected = CloudSession(dashboard, tunnel.url, password_hash)
        server = uvicorn.Server(uvicorn.Config(protected, host="0.0.0.0", port=8000,
                                               proxy_headers=False, access_log=False))

        async def serve():
            task = asyncio.create_task(server.serve())
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=600)
            except asyncio.TimeoutError:
                server.should_exit = True
                await task

        yield tunnel.url
        asyncio.run(serve())
