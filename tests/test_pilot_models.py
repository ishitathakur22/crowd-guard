"""Recorded model replay, activation, and rollback through operator endpoints."""

import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
httpx = pytest.importorskip("httpx")
torchvision = pytest.importorskip("torchvision")

from backend import main
from backend.pilot_models import MODEL_FAMILIES, PilotModels
from backend.vision import pilot
from backend.vision.pipeline import VisionPipeline


def test_incomplete_pilot_replay_never_records_evidence(tmp_path, monkeypatch):
    recording = tmp_path / "recording.avi"
    recording.write_bytes(b"video")
    replay_error = "Video stopped after 8 of 20 expected frames."
    pipeline = SimpleNamespace(
        stream_status="error", scan_videos=AsyncMock(),
        capture_health=lambda: {"replay_error": replay_error}, pilot_runtime=None,
    )
    candidate = SimpleNamespace(calls={"detection": 8}, close=Mock())
    registry = SimpleNamespace(record_replay=Mock())
    active = object()
    monkeypatch.setattr(main, "vision_pipeline", pipeline)
    monkeypatch.setattr(main, "pilot_models", registry)
    monkeypatch.setattr(main, "latest_vision_update", {})

    asyncio.run(main._replay_candidate(recording, "west", candidate, active))

    assert main.latest_vision_update["pilot_replay"] == {"status": "error", "detail": replay_error}
    registry.record_replay.assert_not_called()
    candidate.close.assert_called_once()
    assert pipeline.pilot_runtime is active


def _bundle(registry, task, version, labels, prep, weights, *, family=None, format="pt"):
    directory = registry.directory / version
    directory.mkdir(parents=True)
    path = directory / f"model.{format}"
    if isinstance(weights, Path):
        shutil.copyfile(weights, path)
    elif format == "safetensors":
        from safetensors.torch import save_file

        save_file(weights, path)
    else:
        torch.save(weights, path)
    (directory / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "task": task, "model_family": family or MODEL_FAMILIES[task][0], "version": version,
        "labels": labels, "preprocessing": prep, "metrics": {}, "weights": path.name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }), encoding="utf-8")
    return registry.read(version)


class _Tracker:
    def __init__(self, _path=None, _task=None, **options):
        self.loaded = False
        self.load_error = None
        self.registration_name = options.get("registration_name")
        self.model = self
        self.names = {0: "person"}

    def load(self):
        self.loaded = True
        return True

    def reset_tracking(self):
        pass

    def predict(self, _frame):
        return [{"center": [10, 10], "class": 0, "track_id": "person-a", "conf": .9}]


@pytest.mark.parametrize("gru_format", ["pt", "safetensors"] + (
    ["rust"] if os.environ.get("CROWDGUARD_NATIVE_FORECAST_FIXTURE") else []
))
def test_recorded_models_replay_activate_and_roll_back(tmp_path, monkeypatch, gru_format):
    registry = PilotModels(tmp_path / "models")
    trajectory = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    for parameter in trajectory.parameters():
        parameter.data.zero_()
    trajectory[-1].bias.data[:] = torch.tensor([1.0, 2.0])
    forecast_prep = {"history_steps": 2, "future_steps": 1, "hidden_size": 4,
                     "coordinate_units": "meters", "sample_interval_sec": .1}
    forecast = _bundle(registry, "forecast", "forecast-a", [], forecast_prep, trajectory.state_dict())
    broken = _bundle(registry, "forecast", "forecast-b", [], forecast_prep, {})
    encoder = torch.nn.GRU(2, 4, batch_first=True)
    head = torch.nn.Linear(4, 2)
    for parameter in (*encoder.parameters(), *head.parameters()):
        parameter.data.zero_()
    head.bias.data[:] = torch.tensor([8.0, 12.0])
    gru_weights = {**{f"encoder.{name}": value for name, value in encoder.state_dict().items()},
                   **{f"head.{name}": value for name, value in head.state_dict().items()}}
    expected_offset = [2., 3.]
    if gru_format == "rust":
        fixture = Path(os.environ["CROWDGUARD_NATIVE_FORECAST_FIXTURE"])
        gru_weights = fixture / "model.safetensors"
        expected_offset = json.loads((fixture / "expected-offset.json").read_text(encoding="utf-8"))
    alternate = _bundle(registry, "forecast", "forecast-c", [], forecast_prep, gru_weights,
                        family="crowd-trajectory-gru-v1", format="pt" if gru_format == "pt" else "safetensors")
    condition_net = torchvision.models.video.mc3_18(weights=None)
    condition_net.fc = torch.nn.Linear(condition_net.fc.in_features, 1)
    condition_net.fc.weight.data.zero_()
    condition_net.fc.bias.data.fill_(4)
    condition = _bundle(registry, "condition", "condition-a", ["queueing"], {
        "size": 32, "frames": 2, "window_sec": .2, "threshold": .5, "mean": [0., 0., 0.], "std": [1., 1., 1.],
    }, condition_net.state_dict())
    detector = _bundle(registry, "detection", "detector-a", ["person"], {"imgsz": 64}, {})
    recording = tmp_path / "fixture.avi"
    video = cv2.VideoWriter(str(recording), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 60))
    try:
        assert video.isOpened()
        for i in range(5):
            video.write(np.full((60, 80, 3), i, dtype=np.uint8))
    finally:
        video.release()
    zone_path = tmp_path / "zones.json"
    zone_path.write_text(json.dumps({"west": {"frame_size": [80, 60], "zones": {
        "Gate A": [[0, 0], [25, 0], [25, 25], [0, 25]],
    }}}), encoding="utf-8")
    pipeline = VisionPipeline(grid_width=40, grid_height=30,
                              calibration_path=tmp_path / "calibration.json",
                              include_traffic=False, include_scene_descriptions=False)
    assert pipeline.save_calibration(
        [[0, 0], [80, 0], [80, 60], [0, 60]], [[0, 0], [40, 0], [40, 30], [0, 30]],
        camera_id="west", frame_size=[80, 60],
        coverage_polygon_grid=[[0, 0], [40, 0], [40, 30], [0, 30]],
    )
    monkeypatch.setattr(_Tracker, "DEFAULT_CONF", .2, raising=False)
    monkeypatch.setattr(pilot, "YOLOWorker", _Tracker)
    monkeypatch.setattr(pilot.model_manager, "device", "cpu")
    monkeypatch.setattr(main, "vision_pipeline", pipeline)
    monkeypatch.setattr(main, "vision_task", None)
    monkeypatch.setattr(main, "vision_lock", asyncio.Lock())
    monkeypatch.setattr(main, "ENABLE_VISION", True)
    monkeypatch.setattr(main, "camera_registry", None)
    monkeypatch.setattr(main, "pilot_models", registry)
    monkeypatch.setattr(main, "_pilot_active_loaded", False)
    monkeypatch.setattr(main, "PILOT_ZONES_PATH", zone_path)
    monkeypatch.setattr(main, "latest_vision_update", {})
    pipeline.on_vision_update = lambda data: setattr(main, "latest_vision_update", data)
    prefix = "/api/vision/pilot-models"
    results = {"detection": detector, "forecast": forecast, "condition": condition}
    versions = {task: model.version for task, model in results.items()}

    async def run():
        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 5000))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            request = {"task": "forecast", **forecast.reference()}
            assert (await client.post(prefix + "/activate", json=request)).status_code == 409
            response = await client.post("/api/vision/scan-video", json={
                "camera_id": "west", "paths": [str(recording)], "pilot_versions": versions,
            })
            assert response.status_code == 200 and response.json()["status"] == "scanning"
            await main.vision_task
            status = (await client.get("/api/vision/status")).json()
            assert status["pilot_replay"]["status"] == "completed"
            assert all(value > 0 for value in status["pilot_replay"]["calls"].values())
            output = status["pilot_models"]
            assert output["models"] == {task: model.reference() for task, model in results.items()}
            assert np.asarray(output["paths"][0]["points"]) == pytest.approx(np.array([[5., 5.], [6., 7.]]))
            assert output["detection_count"] == 1
            assert {item["zone_id"]: item["labels"] for item in output["conditions"]} == {
                None: ["queueing"], "Gate A": ["queueing"],
            }
            registry.record_replay({"forecast": broken}, "fixture", "west", 5)
            for task, model in results.items():
                activated = await client.post(prefix + "/activate", json={"task": task, **model.reference()})
                assert activated.status_code == 200, activated.text
            assert (await client.post("/api/vision/scan-video", json={
                "camera_id": "west", "paths": [str(recording)],
                "pilot_versions": {"detection": detector.version, "forecast": alternate.version},
            })).status_code == 200
            await main.vision_task
            assert (await client.get("/api/vision/status")).json()["pilot_replay"]["status"] == "completed"
            updated = (await client.get("/api/vision/status")).json()["pilot_models"]
            assert np.asarray(updated["paths"][0]["points"]) == pytest.approx(
                np.array([[5., 5.], [5. + value for value in expected_offset]]))
            assert (await client.post(prefix + "/activate", json={
                "task": "forecast", **alternate.reference(),
            })).status_code == 200
            assert (await client.post(prefix + "/activate", json={"task": "forecast", **broken.reference()})).status_code == 409
            assert registry.state()["active"]["forecast"] == alternate.reference()
            pipeline.pilot_runtime.close()
            pipeline.pilot_runtime = None
            main._pilot_active_loaded = False
            await main._load_active_pilot()
            assert pipeline.pilot_runtime.exports["forecast"].reference() == alternate.reference()
            assert (await client.post(prefix + "/rollback", json={"task": "forecast"})).status_code == 200
            assert pipeline.pilot_runtime.exports["forecast"].reference() == forecast.reference()
            assert (await client.post("/api/vision/scan-video", json={
                "camera_id": "west", "paths": [str(recording)],
            })).status_code == 200
            await main.vision_task
            rolled_back = (await client.get("/api/vision/status")).json()["pilot_models"]
            assert rolled_back["paths"] == output["paths"]
            for task in ("detection", "condition"):
                response = await client.post(prefix + "/rollback", json={"task": task})
                assert response.status_code == 200, response.text
            assert set(registry.state()["active"]) == {"forecast"}

    try:
        asyncio.run(run())
    finally:
        if pipeline.pilot_runtime:
            pipeline.pilot_runtime.close()
        pipeline.executor.shutdown()
