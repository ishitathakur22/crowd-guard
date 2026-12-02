import asyncio
from io import BytesIO
import json
from ssl import SSLCertVerificationError
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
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


def test_live_delivery_resumes_with_new_observations_after_lost_reply(monkeypatch, caplog):
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(publish_camera, "monotonic", lambda: clock.now)
    publisher = publish_camera.ObservationPublisher("https://localhost", "dummy-token", CALIBRATION)

    class LostFirstReply(RecordRequests):
        def open(self, request, *, timeout):
            if not self.requests:
                self.requests.append(request)
                raise URLError("transport failure with dummy-token")
            return super().open(request, timeout=timeout)

    transport = LostFirstReply()
    publisher.opener = transport
    publisher.publish_live(_frame(sequence=1))
    assert publisher.active_session == "first"
    publisher.publish_live(_frame(sequence=2))
    clock.now += publish_camera.LIVE_RETRY_START_SEC
    publisher.publish_live(_frame(sequence=3))
    publisher.publish_live(_frame(sequence=4))

    frames = [json.loads(request.data) for request in transport.requests]
    assert [frame["sequence"] for frame in frames] == [1, 3, 4]
    assert all(frame["session_id"] == "first" for frame in frames)
    assert all(frame["detections"][0]["track_id"] == "track-2" for frame in frames)
    assert "retry with a fresh observation" in caplog.text
    assert "dummy-token" not in caplog.text


def test_live_delivery_backoff_is_bounded_on_repeated_gateway_errors(monkeypatch):
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(publish_camera, "monotonic", lambda: clock.now)
    monkeypatch.setattr(publish_camera, "LIVE_RETRY_START_SEC", 1.0)
    monkeypatch.setattr(publish_camera, "LIVE_RETRY_MAX_SEC", 2.0)
    publisher = publish_camera.ObservationPublisher("https://localhost", "dummy-token", CALIBRATION)
    tried = []

    def unavailable(request, *, timeout):
        tried.append(clock.now)
        raise HTTPError(request.full_url, 503, "Unavailable", {}, BytesIO(b"Service unavailable"))

    publisher.opener = SimpleNamespace(open=unavailable)
    for next_frame in range(10):
        publisher.publish_live(_frame(sequence=next_frame))
        clock.now += 0.5

    assert tried == [10.0, 11.0, 13.0]


@pytest.mark.parametrize("code,body", [
    (401, b'{}'), (403, b'{}'), (409, b'{"detail":"Camera and calibration revision must match"}'), (422, b'{}'),
    (503, b'{"detail":"External observation ingest is disabled"}'),
])
def test_live_delivery_fails_on_permanent_server_errors(code, body):
    publisher = publish_camera.ObservationPublisher("https://localhost", "dummy-token", CALIBRATION)

    def rejected(request, *, timeout):
        raise HTTPError(request.full_url, code, "Rejected", {}, BytesIO(body))

    publisher.opener = SimpleNamespace(open=rejected)
    with pytest.raises(RuntimeError, match=f"HTTP {code}|ingest is disabled") as exc:
        publisher.publish_live(_frame())
    assert not isinstance(exc.value, publish_camera.TransientDeliveryError)


def test_live_delivery_fails_on_untrusted_tls_certificate():
    publisher = publish_camera.ObservationPublisher("https://localhost", "dummy-token", CALIBRATION)

    def untrusted(request, *, timeout):
        raise URLError(SSLCertVerificationError("test certificate verification failure"))

    publisher.opener = SimpleNamespace(open=untrusted)
    with pytest.raises(RuntimeError, match="Could not verify the observation server's TLS certificate"):
        publisher.publish_live(_frame())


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


@pytest.mark.parametrize("with_depth", [False, True])
def test_publisher_enables_only_measured_person_capture(tmp_path, monkeypatch, capsys, with_depth):
    from backend.vision import pipeline

    config = tmp_path / "camera.json"
    config.write_text('{"grid_width":8.0,"grid_height":6}', encoding="utf-8-sig")
    weights = tmp_path / "model.pt"
    weights.touch()
    state = SimpleNamespace(shutdown=False, options=None, prepared_camera=None)
    options = {}
    if with_depth:
        venue = tmp_path / "venue.json"
        venue.write_text(json.dumps({"width": 8, "height": 6, "walls": [[4, 3]], "exits": [[7, 5]],
                                     "gates": [{"id": "gate", "position": [1, 1], "line": [[1, 0], [1, 2]],
                                                "inward": [1, 0]}]}), encoding="utf-8")
        options = {"metric_depth_config": tmp_path / "depth.json", "metric_depth_mode": "fuse",
                   "metric_depth_venue": venue, "metric_depth_timeout": 0.5}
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

        def prepare_metric_depth(self, camera_id):
            state.prepared_camera = camera_id
            return True

        def metric_depth_status(self):
            return {"status": "ready", "mode": "fuse", "device": "cuda:0", "worker_restarts": 1,
                    "detail": "private://input", "model_sha256": "private model fingerprint"}

        def prepare(self):
            pass

        async def open_capture(self, source):
            assert source == 2
            return SimpleNamespace()

        async def close_metric_depth(self):
            pass

        async def run_capture(self, cap, source, camera_id, *, require_calibration):
            assert source == "camera" and camera_id == CALIBRATION.camera_id
            assert require_calibration is True
            self.on_observation(_frame())
            self.on_observation_lost("first")

    monkeypatch.setattr(pipeline, "VisionPipeline", FixturePipeline)
    asyncio.run(publish_camera.publish_camera(2, config, weights, "https://localhost", "dummy-token", **options))

    assert state.options["include_traffic"] is False
    assert state.options["include_scene_descriptions"] is False
    assert type(state.options["grid_width"]) is int and state.options["grid_width"] == 8
    assert state.options["person_weights"] == weights
    assert state.shutdown
    assert [request.method for request in transport.requests] == ["POST", "DELETE"]
    diagnostics = capsys.readouterr().err.splitlines()
    payload = json.loads(transport.requests[0].data)
    if with_depth:
        assert state.prepared_camera == CALIBRATION.camera_id
        assert state.options["metric_depth_config"] == options["metric_depth_config"]
        assert state.options["metric_depth_mode"] == "fuse"
        assert state.options["metric_depth_timeout"] == 0.5
        assert state.options["metric_depth_walls"] == ((4, 3),)
        assert payload["metric_depth"] == {
            "status": "ready", "mode": "fuse", "device": "cuda:0", "frames_sampled": 0, "frames_timed_out": 0,
            "worker_restarts": 1, "worker_recoveries": 0, "worker_timeouts": 0, "worker_failures": 0,
            "worker_retry_in_sec": 0.0,
        }
        assert "private" not in json.dumps(payload)
        assert len(diagnostics) == 2
    else:
        assert state.prepared_camera is None
        assert "metric_depth" not in payload
        assert not diagnostics
