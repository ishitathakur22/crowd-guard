import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.vision.pipeline import VisionPipeline


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    pipeline = SimpleNamespace(
        video_paths=VisionPipeline.video_paths,
        initialize=lambda: {"loaded": True},
        prepare=lambda: None,
        stop=lambda: None,
    )
    monkeypatch.setattr(main.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(main, "ENABLE_VISION", True)
    monkeypatch.setattr(main, "vision_pipeline", pipeline)
    monkeypatch.setattr(main, "camera_registry", None)
    monkeypatch.setattr(main, "vision_task", None)
    monkeypatch.setattr(main, "vision_lock", asyncio.Lock())
    monkeypatch.setattr(main, "pilot_models", None)
    monkeypatch.setattr(main, "latest_vision_update", {})
    return pipeline


URL = "/api/vision/upload?extension=.MP4&camera_id=test-camera"
HEADERS = {"Content-Type": "application/octet-stream"}


def test_upload_uses_same_replay_and_removes_file_after_stop(pipeline, tmp_path):
    async def run():
        stop = asyncio.Event()
        started = asyncio.Event()
        captured = []

        async def scan(paths, camera_id):
            captured.append((paths[0], camera_id))
            started.set()
            await stop.wait()

        pipeline.scan_videos = scan
        pipeline.stop = lambda: stop.set() if started.is_set() else None
        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 5000))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            body = b"recording" * 40000  # Larger than the normal command limit.
            response = await client.post(URL, content=body, headers=HEADERS)
            assert response.json() == {"status": "scanning", "mode": "video"}
            await asyncio.wait_for(started.wait(), timeout=2)
            path, camera = captured[0]
            assert camera == "test-camera"
            assert path.parent == tmp_path and path.suffix == ".mp4"
            assert path.read_bytes() == body
            assert (await client.post("/api/vision/stop")).json()["status"] == "stopped"
            assert not path.exists()

    asyncio.run(run())


def test_upload_rejects_untrusted_and_invalid_requests(pipeline, monkeypatch, tmp_path):
    client = TestClient(main.app, base_url="http://localhost", client=("127.0.0.1", 5000))
    assert client.post(URL, headers={**HEADERS, "Origin": "https://example.org"}, content=b"x").status_code == 403
    assert client.post(URL.replace(".MP4", "../x.mp4"), headers=HEADERS, content=b"x").status_code == 415
    assert client.post(URL, headers=HEADERS, content=b"").status_code == 422
    monkeypatch.setattr(main, "VIDEO_UPLOAD_LIMIT", 4)
    assert client.post(URL, headers=HEADERS, content=b"12345").status_code == 413
    pipeline.video_paths = lambda paths: []
    assert client.post(URL, headers=HEADERS, content=b"1234").json()["status"] == "error"
    assert not list(tmp_path.glob("crowdguard-*"))


def test_private_startup_requires_both_detectors_and_cuda_scene_model(pipeline, monkeypatch):
    monkeypatch.setenv("CROWDGUARD_PRIVATE_GPU", "1")
    models = ["crowd"]
    pipeline.initialize = lambda: {"device": "cuda:0", "models": models, "unavailable": {}}
    pipeline._scene_model = None
    pipeline.warm_cuda_scene_model = lambda: VisionPipeline.warm_cuda_scene_model(pipeline)

    async def start():
        async with main.lifespan(main.app):
            pytest.fail("Private startup accepted incomplete GPU support")

    with pytest.raises(RuntimeError, match="CUDA detectors"):
        asyncio.run(start())
    models.append("traffic")
    with pytest.raises(RuntimeError, match="CUDA scene"):
        asyncio.run(start())
