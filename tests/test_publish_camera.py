import asyncio
from io import BytesIO
import json
from types import SimpleNamespace
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from backend.observations import ObservationFrame, ObservationPerson
from scripts import publish_camera


CALIBRATION = SimpleNamespace(camera_id="north & east", frame_size=(800, 600), revision="measured-v1")


def _frame(session="first", sequence=1):
    return ObservationFrame(
        "camera", CALIBRATION.camera_id, session, sequence, 1_765_000_001.5, 10.0,
        (ObservationPerson(2.5, 3.3, "track-2", 0.9),), calibration_revision=CALIBRATION.revision,
    )


class RecordRequests:
    def __init__(self):
        self.requests = []

    def open(self, request, *, timeout):
        self.requests.append(request)
        assert timeout == publish_camera.REQUEST_TIMEOUT_SEC
        return BytesIO(b'{"status":"success"}' if request.method == "POST" else b'{"status":"stopped"}')


def test_publish_positions_and_scope_disconnect_to_camera():
    publisher = publish_camera.ObservationPublisher("http://localhost:8001", "dummy-token", CALIBRATION)
    transport = RecordRequests()
    publisher.opener = transport
    publisher.publish(_frame(session="old/path"))
    publisher.publish(_frame(session="new", sequence=2))
    publisher.disconnect("old/path")
    publisher.close()

    first, previous_end, second, last_end = transport.requests
    assert first.full_url == "http://localhost:8001/ingest/vision"
    assert first.get_header("Authorization") == "Bearer dummy-token"
    assert json.loads(first.data) == {
        "camera_id": "north & east", "session_id": "old/path", "sequence": 1,
        "timestamp": 1_765_000_001.5, "frame_size": [800, 600], "calibration_revision": "measured-v1",
        "detections": [{"x": 2.5, "y": 3.3, "track_id": "track-2", "confidence": 0.9}],
    }
    assert json.loads(second.data)["session_id"] == "new"
    assert [request.method for request in transport.requests] == ["POST", "DELETE", "POST", "DELETE"]
    assert urlsplit(previous_end.full_url).path == "/ingest/vision/old%2Fpath"
    assert parse_qs(urlsplit(last_end.full_url).query) == {"camera_id": ["north & east"]}
    assert publisher.active_session is None


def test_missing_post_reply_preserves_session_for_cleanup_without_leaking_token():
    publisher = publish_camera.ObservationPublisher("https://localhost", "dummy-token", CALIBRATION)

    class LostReply(RecordRequests):
        def open(self, request, *, timeout):
            if request.method == "POST":
                raise URLError("transport failure with dummy-token")
            return super().open(request, timeout=timeout)

    transport = LostReply()
    publisher.opener = transport
    with pytest.raises(RuntimeError, match="Could not reach the observation server") as exc:
        publisher.publish(_frame())
    assert "dummy-token" not in str(exc.value)
    publisher.close()
    assert len(transport.requests) == 1 and transport.requests[0].method == "DELETE"
    assert publisher.active_session is None


@pytest.mark.parametrize("server", ["https://camera-server.example", "http://localhost:8001",
                                     "http://127.0.0.1:8001", "http://[::1]:8001"])
def test_publisher_accepts_tls_and_same_machine_targets(server):
    assert publish_camera.ingest_url(server) == f"{server}/ingest/vision"


def test_publisher_rejects_cleartext_remote_targets_before_creating_transport(monkeypatch):
    def unexpected_transport(*args):
        pytest.fail("Created transport for a non-loopback HTTP server")

    monkeypatch.setattr(publish_camera, "build_opener", unexpected_transport)
    with pytest.raises(ValueError, match="HTTPS server URL or a loopback HTTP URL"):
        publish_camera.ObservationPublisher("http://camera-server.example", "fixture-token", CALIBRATION)


def test_publisher_enables_only_measured_person_capture(tmp_path, monkeypatch):
    from backend.vision import pipeline

    config = tmp_path / "camera.json"
    config.write_text('{"grid_width":8.0,"grid_height":6}', encoding="utf-8-sig")
    weights = tmp_path / "model.pt"
    weights.touch()
    state = SimpleNamespace(shutdown=False, options=None)
    transport = RecordRequests()
    monkeypatch.setattr(publish_camera, "build_opener", lambda *args: transport)

    class FixturePipeline:
        def __init__(self, **options):
            self.calibration = CALIBRATION
            self.executor = SimpleNamespace(shutdown=self.shutdown)
            self.stream_status = "stopped"
            state.options = options

        def shutdown(self):
            state.shutdown = True

        def initialize(self):
            return {"loaded": True, "device": "cpu"}

        def prepare(self):
            pass

        async def open_capture(self, source):
            assert source == 2
            return SimpleNamespace()

        async def run_capture(self, cap, source, camera_id, *, require_calibration):
            assert source == "camera" and camera_id == CALIBRATION.camera_id
            assert require_calibration is True
            self.on_observation(_frame())
            self.on_observation_lost("first")

    monkeypatch.setattr(pipeline, "VisionPipeline", FixturePipeline)
    asyncio.run(publish_camera.publish_camera(2, config, weights, "https://localhost", "dummy-token"))

    assert state.options["include_traffic"] is False
    assert state.options["include_scene_descriptions"] is False
    assert type(state.options["grid_width"]) is int and state.options["grid_width"] == 8
    assert state.options["person_weights"] == weights
    assert state.shutdown
    assert [request.method for request in transport.requests] == ["POST", "DELETE"]
