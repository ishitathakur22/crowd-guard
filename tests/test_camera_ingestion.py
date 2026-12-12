"""Synthetic camera/HTTP inputs exercise the same immutable observation path."""

import asyncio
from io import StringIO
import json
from types import SimpleNamespace
import time

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("torch")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from backend import main
from backend.observations import ObservationFrame
from backend.simulation import SimulationEngine
from backend.vision import pipeline as vision_module
from backend.vision.models import YOLOWorker
from backend.vision.pipeline import VisionPipeline
from scripts import export_vision


@pytest.fixture
def camera(tmp_path):
    pipeline = VisionPipeline(grid_width=40, grid_height=30,
                              calibration_path=tmp_path / "calibration.json")
    data = {
        "camera_id": "west",
        "frame_size": [80, 60],
        "reference_points_img": [[0, 0], [80, 0], [80, 60], [0, 60]],
        "reference_points_grid": [[0, 0], [40, 0], [40, 30], [0, 30]],
        "coverage_polygon_grid": [[0, 0], [10, 0], [10, 10], [0, 10]],
        "check_points_img": [[10, 10]],
        "check_points_grid": [[5, 5]],
    }
    assert pipeline.save_calibration(**data)
    yield pipeline, data
    pipeline.executor.shutdown()


def test_bound_calibration_reload_rejects_wrong_resolution_and_self_intersection(camera):
    camera, data = camera
    calibrated = camera.calibration
    assert calibrated.check_rmse_m == pytest.approx(0, abs=1e-7)
    assert camera.load_calibration()
    assert camera.calibration.revision == calibrated.revision
    assert camera.matching_calibration("other", (80, 60)) is None
    assert camera.matching_calibration("west", (80, 40)) is None
    data["coverage_polygon_grid"] = [[0, 0], [10, 10], [8, 0], [0, 10]]
    assert not camera.save_calibration(**data)
    assert camera.calibration.revision == calibrated.revision


def test_http_observation_changes_engine_and_disconnect_clears_it(camera, monkeypatch):
    camera, _ = camera
    engine = SimulationEngine(shadow_mode=True, observation_max_age_sec=10)
    engine.prediction_engine.horizon_minutes = 1
    monkeypatch.setattr(main, "vision_pipeline", camera)
    monkeypatch.setattr(main, "vision_task", None)
    monkeypatch.setattr(main, "ENABLE_VISION", True)
    monkeypatch.setattr(main, "VISION_TOKEN", "local-fixture")
    monkeypatch.setattr(main, "sim_engine", engine)
    remote = TestClient(main.app, client=("192.0.2.1", 5000))
    local = TestClient(main.app, base_url="http://localhost", client=("127.0.0.1", 5000))
    token = {"Authorization": "Bearer local-fixture"}
    payload = {
        "camera_id": "west", "session_id": "test", "sequence": 1, "timestamp": time.time(),
        "frame_size": [80, 60], "calibration_revision": camera.calibration.revision,
        "detections": [{"x": 6.2, "y": 6.2, "track_id": 7, "confidence": 0.9}],
    }
    assert remote.post("/ingest/vision", json=payload).status_code == 401
    assert remote.post("/ingest/vision", json={**payload, "frame_size": [80, 40]},
                       headers=token).status_code == 409
    assert remote.post("/ingest/vision", json=payload, headers=token).json()["processed"] == 1
    assert remote.post("/ingest/vision", json=payload, headers=token).status_code == 409
    assert remote.get("/api/state", headers=token).status_code == 403
    assert local.get("/api/state", headers={"Origin": "http://example.org"}).status_code == 403
    engine.update()
    observation = local.get("/api/state").json()["observation"]
    assert observation["status"] == "fresh"
    assert observation["observed_count"] == 1
    forecast = local.get("/simulation/predictions").json()
    assert forecast["predictions"] and forecast["forecast_source"] == "mixed"
    assert forecast["forecast_observation"]["session_id"] == observation["session_id"]
    assert remote.delete("/ingest/vision/test", headers=token).json()["status"] == "stopped"
    assert local.get("/api/state").json()["observation"]["status"] == "unavailable"
    assert local.get("/simulation/predictions").json()["predictions"] == []
    assert local.post("/api/ingress", json={"enabled": True}).status_code == 409


class FixtureCapture:
    def __init__(self, frame_count=2, readable_frames=2):
        self.frame = 0
        self.frame_count = frame_count
        self.readable_frames = readable_frames
        self.released = False

    def get(self, prop):
        return {
            cv2.CAP_PROP_FRAME_COUNT: self.frame_count,
            cv2.CAP_PROP_FPS: 25,
            cv2.CAP_PROP_POS_MSEC: 40 * (self.frame - 1),
        }.get(prop)

    def read(self):
        if self.frame == self.readable_frames:
            return False, None
        self.frame += 1
        return True, np.zeros((60, 80, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class FixtureWorker:
    def __init__(self):
        self.resets = 0
        self.inferences = 0

    def reset_tracking(self):
        self.resets += 1

    def predict(self, _image):
        self.inferences += 1
        if self.inferences == 2:
            return []
        return [
            {"center": [10, 10], "class": 0, "track_id": "p1", "conf": .9},
            {"center": [60, 40], "class": 0, "track_id": "p2", "conf": .9},
            {"center": [12, 12], "class": 2, "track_id": "car", "conf": .9},
        ]


def test_replay_emits_measured_person_empty_frame_and_end(camera):
    camera, _ = camera
    capture, worker = FixtureCapture(), FixtureWorker()
    camera.workers = {"crowd": worker}
    observations, ended = [], []
    engine = SimulationEngine(shadow_mode=True)
    camera.on_observation = lambda frame: (observations.append(frame), engine.ingest_observation(frame))
    camera.on_observation_lost = lambda session: (ended.append(session), engine.clear_observation(session))
    asyncio.run(camera.run_capture(capture, "replay", "west", realtime=False, require_calibration=True))
    assert capture.released and camera.stream_status == "ended"
    assert worker.resets == 1
    assert [frame.captured_at for frame in observations] == [0, 0.04]
    first, second = observations
    assert first.source == second.source == "replay"
    assert first.calibration_revision == second.calibration_revision == camera.calibration.revision
    assert (first.people[0].x, first.people[0].y) == pytest.approx((5, 5))
    assert [p.track_id for p in first.people] == ["p1"]
    assert second.people == ()
    assert ended == [first.session_id]
    assert engine.get_state()["observation"]["status"] == "unavailable"
    health = camera.capture_health()
    assert health["source"] == "replay"
    assert health["processed_frames"] == health["latency_sample_count"] == 2
    assert health["read_failures"] == 0
    assert health["hardware_dropped_frames"] is None


@pytest.mark.parametrize("reported, readable, validation_error, expected", [
    (20, 8, None, "error"),
    (0, 0, None, "error"),
    (0, 2, None, "unverified"),
    (0, 2, "FFmpeg found corruption", "error"),
])
def test_replay_distinguishes_truncation_from_end_of_stream(
    camera, monkeypatch, reported, readable, validation_error, expected,
):
    camera, _ = camera
    camera.workers = {"crowd": FixtureWorker()}
    capture = FixtureCapture(frame_count=reported, readable_frames=readable)
    paths = ["first.avi", "second.avi"]
    opened = []

    async def open_capture(path):
        opened.append(path)
        return capture

    async def verify(path, count, stop):
        assert path == "first.avi" and count == readable and not stop.is_set()
        return validation_error

    monkeypatch.setattr("backend.vision.pipeline._verify_unknown_length_replay", verify)
    monkeypatch.setattr(camera, "open_capture", open_capture)
    asyncio.run(camera.scan_videos(paths))
    assert capture.released and camera.stream_status == expected
    assert opened == ["first.avi"]
    health = camera.capture_health()
    assert health["processed_frames"] == readable
    assert health["read_failures"] == (expected == "error")
    assert health["replay_error"]


def test_capture_health_tracks_disconnect_recovery_and_stop(camera, monkeypatch):
    camera, _ = camera
    camera.workers = {"crowd": FixtureWorker()}
    camera._scene_model = None
    first, recovered = FixtureCapture(), FixtureCapture()
    captures = iter((None, recovered))
    observations, states, opens = [], [], []

    async def reopen(_source):
        opens.append(camera.capture_health()["reconnect_attempts"])
        return next(captures)

    def observe(frame):
        observations.append(frame)
        if len(observations) == 3:
            camera.stop()

    camera.on_observation = observe
    camera.on_vision_update = lambda event: states.append((event["stream_status"], camera.capture_health()))
    monkeypatch.setattr(camera, "open_capture", reopen)
    monkeypatch.setattr(vision_module, "LIVE_RETRY_SEC", 0)
    asyncio.run(camera.run_capture(first, "camera", "west"))

    assert first.released and recovered.released
    assert opens == [1, 2]
    assert observations[0].session_id == observations[1].session_id != observations[2].session_id
    disconnected = next(health for status, health in states if status == "disconnected")
    assert disconnected["processed_frames"] == 2 and disconnected["read_failures"] == 1
    assert disconnected["latest_frame_age_sec"] >= 0
    health = camera.capture_health()
    assert camera.stream_status == "stopped"
    assert health["source"] == "camera"
    assert health["processed_frames"] == health["latency_sample_count"] == 3
    assert health["read_failures"] == health["reconnect_successes"] == 1
    assert health["reconnect_attempts"] == 2
    assert health["capture_to_observation_p95_ms"] >= 0


def test_supplemental_surveillance_reports_separate_counts_and_isolates_failure(camera):
    camera, _ = camera

    class Supplemental:
        loaded = True

        def predict(self, _image):
            if updates:
                raise RuntimeError("supplemental inference failed")
            return [{"class": 0} for _ in range(10)]

    updates, observations = [], []
    camera.workers = {"crowd": FixtureWorker(), "surveillance": Supplemental()}
    camera.on_observation = observations.append
    camera.on_vision_update = lambda event: updates.append(event) if event.get("detections") is not None else None
    capture = FixtureCapture()
    asyncio.run(camera.run_capture(capture, "replay", "west", realtime=False))

    assert capture.released and camera.stream_status == "ended"
    assert [[person.track_id for person in frame.people] for frame in observations] == [["p1"], []]
    assert updates[0]["detections"]["surveillance"] == 10
    assert updates[0]["total_detections"] == updates[0]["detections"]["crowd"]
    assert "surveillance" not in updates[1]["detections"]
    assert camera.capture_health()["surveillance"]["error"] == "Supplemental detection failed during capture."


def test_capture_health_bounds_latency_and_refreshes_in_status_and_stream(camera, monkeypatch):
    camera, _ = camera
    now = 125.125
    monkeypatch.setattr(vision_module, "time", SimpleNamespace(monotonic=lambda: now))
    camera._capture_latency_ms.extend(range(130))
    camera._latest_capture_monotonic = 122.0
    monkeypatch.setattr(main, "vision_pipeline", camera)
    monkeypatch.setattr(main, "ENABLE_VISION", True)
    monkeypatch.setattr(main, "latest_vision_update", {"stream_status": "disconnected"})
    client = TestClient(main.app, base_url="http://localhost", client=("127.0.0.1", 5000))
    health = client.get("/api/vision/status").json()["capture_health"]
    assert health["latency_sample_count"] == 120
    assert health["capture_to_observation_p95_ms"] == 123
    assert health["latest_frame_age_sec"] == 3.125

    async def publish(update):
        assert update["type"] == "vision_update"
        assert update["data"]["stream_status"] == "disconnected"
        streamed = update["data"]["capture_health"]
        assert streamed["capture_to_observation_p95_ms"] == 123
        assert streamed["latest_frame_age_sec"] == 4.125
        raise asyncio.CancelledError

    now += 1
    monkeypatch.setattr(main, "manager", SimpleNamespace(active_connections=[object()], broadcast=publish))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main.broadcast_vision_state())


def test_live_depth_configuration_error_is_visible_after_replay(camera, monkeypatch):
    from backend.vision.live_depth import LiveDepth

    camera, _ = camera
    camera._capture_source = "replay"
    camera._metric_depth = LiveDepth("fixture-depth.json")
    monkeypatch.setattr(camera, "initialize", lambda: pytest.fail("camera initialized despite the unmatched binding"))
    monkeypatch.setattr(main, "vision_pipeline", camera)
    monkeypatch.setattr(main, "vision_task", None)
    monkeypatch.setattr(main, "camera_registry", None)
    monkeypatch.setattr(main, "ENABLE_VISION", True)
    client = TestClient(main.app, base_url="http://localhost", client=("127.0.0.1", 5000))

    response = client.post("/api/vision/start", json={"camera_id": "other"}).json()
    assert response["status"] == "error"
    assert response["metric_depth"]["status"] == "unavailable"
    assert "measured calibration" in response["detail"]


def test_boxes_are_read_from_named_yolo_fields():
    class Boxes:
        xyxy = np.array([[2, 4, 8, 14], [9, 2, 12, 14]])
        conf = np.array([.91, .73])
        cls = np.array([0, 0])
        id = np.array([27, 32])

        def __len__(self):
            return len(self.xyxy)

        def cpu(self):
            return self

        def numpy(self):
            return self

    class Model:
        names = {0: "person"}

        def track(self, _, **kwargs):
            assert kwargs["tracker"] == "bytetrack.yaml"
            return [SimpleNamespace(boxes=Boxes())]

    worker = YOLOWorker("dummy.pt", "test_predict", classes=[0], track=True)
    worker.model, worker.loaded = Model(), True
    results = worker.predict(None)
    assert [(result["class"], result["conf"], result["track_id"]) for result in results] == [
        (0, .91, "test_predict_27"), (0, .73, "test_predict_32"),
    ]
    assert results[0]["center"] == [5, 14]


def test_missing_tracker_reports_preflight_error_without_opening_camera(camera, monkeypatch, tmp_path):
    from backend.vision import models

    pipeline, _ = camera
    # A custom path keeps this tracker check independent of the local pinned checkpoint.
    monkeypatch.setattr(pipeline.workers["crowd"], "model_path", str(tmp_path / "fixture.pt"))
    pipeline.workers = {"crowd": pipeline.workers["crowd"]}
    monkeypatch.setattr(main, "vision_pipeline", pipeline)
    monkeypatch.setattr(main, "vision_task", None)
    monkeypatch.setattr(main, "ENABLE_VISION", True)

    def missing_lap(name):
        assert name == "lap"
        raise ImportError("missing test dependency")

    async def unexpected_capture(_source):
        pytest.fail("camera opened before tracking dependencies were ready")

    monkeypatch.setattr(models, "import_module", missing_lap)
    monkeypatch.setattr(pipeline, "open_capture", unexpected_capture)
    local = TestClient(main.app, base_url="http://localhost", client=("127.0.0.1", 5000))
    result = local.post("/api/vision/start").json()
    assert result["status"] == "error"
    assert result["detail"] == "ByteTrack requires a compatible lap installation"


def test_offline_export_reuses_calibrated_frames(camera, monkeypatch, tmp_path):
    from hashlib import sha256

    camera, _ = camera
    capture = FixtureCapture()
    camera.workers = {"crowd": FixtureWorker()}

    async def open_capture(_source):
        return capture

    monkeypatch.setattr(camera, "open_capture", open_capture)
    monkeypatch.setattr(camera, "initialize", lambda: {"loaded": True})
    monkeypatch.setattr(export_vision, "VisionPipeline", lambda **kwargs: camera)
    output = StringIO()
    video = tmp_path / "fixture.mp4"
    video.write_bytes(b"fixture recording")
    asyncio.run(export_vision.export_observations(
        video, camera.CALIBRATION_FILE, tmp_path / "fixture.pt", output,
    ))
    first, second = map(json.loads, output.getvalue().splitlines())
    assert [first["timestamp_sec"], second["timestamp_sec"]] == [0, 0.04]
    assert first["camera_id"] == "west" and second["camera_id"] == "west"
    assert first["calibration_sha256"] == sha256(camera.CALIBRATION_FILE.read_bytes()).hexdigest()
    assert second["calibration_sha256"] == first["calibration_sha256"]
    assert first["video_sha256"] == second["video_sha256"] == sha256(video.read_bytes()).hexdigest()
    assert first["people"][0]["track_id"] == "p1"
    assert second["people"] == []


def test_stop_timeout_invalidates_observations_and_keeps_task_for_cleanup(camera, monkeypatch):
    camera, _ = camera
    engine = SimulationEngine(shadow_mode=True)
    engine.ingest_observation(ObservationFrame("camera", "west", "open", 1,
                                               time.time(), time.monotonic(), ()))
    monkeypatch.setattr(main, "vision_pipeline", camera)
    monkeypatch.setattr(main, "sim_engine", engine)
    monkeypatch.setattr(main, "CAPTURE_STOP_TIMEOUT_SEC", 0.001)

    async def exercise():
        finished = asyncio.Event()
        task = asyncio.create_task(finished.wait())
        monkeypatch.setattr(main, "vision_task", task)
        assert not await main._stop_capture()
        assert main.vision_task is task and not task.done()
        assert camera.stream_status == "stopping"
        assert engine.get_state()["observation"]["status"] == "unavailable"
        finished.set()
        assert await main._stop_capture()
        assert main.vision_task is None

    asyncio.run(exercise())
