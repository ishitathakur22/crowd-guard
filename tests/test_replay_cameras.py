from hashlib import sha256
from io import BytesIO
import json
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts import publish_camera, replay_cameras


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def inputs(tmp_path):
    venue = _write(tmp_path / "venue.json", {
        "width": 10, "height": 6, "walls": [], "exits": [[9, 3]],
        "gates": [{"id": "entry", "position": [0, 2], "line": [[0, 1], [0, 3]], "inward": [1, 0]}],
    })
    registry = _write(tmp_path / "cameras.json", {"cameras": ["north.json", "south.json"]})
    manifest = _write(tmp_path / "replay.json", {"streams": {
        "south": {"observations": "south.jsonl", "offset_sec": 0.25},
        "north": {"observations": "north.jsonl", "offset_sec": -1},
    }})
    for name, left, right, times in (("north", 0, 6, [1, 1.5]), ("south", 4, 10, [0, 1.25])):
        calibration = _write(tmp_path / f"{name}.json", {
            "camera_id": name, "frame_size": [100, 60], "grid_width": 10, "grid_height": 6,
            "reference_points_img": [[0, 0], [100, 0], [100, 60], [0, 60]],
            "reference_points_grid": [[0, 0], [10, 0], [10, 6], [0, 6]],
            "coverage_polygon_grid": [[left, 0], [right, 0], [right, 6], [left, 6]],
        })
        rows = [{
            "timestamp_sec": stamp, "camera_id": name,
            "calibration_sha256": sha256(calibration.read_bytes()).hexdigest(), "video_sha256": "a" * 64,
            "people": [{"x": 5, "y": 3, "track_id": 1, "confidence": 0.8}] if index == 0 else [],
        } for index, stamp in enumerate(times)]
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return venue, registry, manifest


class FakeTime:
    now = 0.0

    def monotonic(self):
        return self.now

    def time(self):
        return 1_800_000_000 + self.now

    def sleep(self, delay):
        self.now += delay


class Transport:
    def __init__(self, status, clock):
        self.state = {"mode": "external", "cameras": [
            {**entry, "observation": {"status": "unavailable"}} for entry in status
        ]}
        self.clock = clock
        self.calls = []
        self.fail = None

    def open(self, request, *, timeout):
        assert timeout == publish_camera.REQUEST_TIMEOUT_SEC
        if isinstance(request, str):
            assert request == "http://127.0.0.1:9001/api/vision/status"
            self.calls.append(("GET", self.clock.now, None))
            return BytesIO(json.dumps(self.state).encode())
        assert request.get_header("Authorization") == "Bearer synthetic-replay-token"
        assert urlsplit(request.full_url).hostname == "127.0.0.1"
        if request.method == "POST":
            payload = json.loads(request.data)
            self.calls.append(("POST", self.clock.now, payload))
            if self.fail == (payload["camera_id"], payload["sequence"]):
                raise URLError("local test failure")
            return BytesIO(b'{"status":"success"}')
        camera = parse_qs(urlsplit(request.full_url).query)["camera_id"][0]
        self.calls.append(("DELETE", self.clock.now, camera))
        return BytesIO(b'{"status":"stopped"}')


@pytest.fixture
def transport(inputs, monkeypatch):
    registry, _ = replay_cameras.load_replay(*inputs)
    clock = FakeTime()
    transport = Transport(registry.status(), clock)
    monkeypatch.setattr(replay_cameras, "time", clock)
    monkeypatch.setattr(publish_camera, "build_opener", lambda *handlers: transport)
    return transport


def _replay(inputs):
    return replay_cameras.replay(*inputs, port=9001, token="synthetic-replay-token")


def test_replay_paces_aligned_files_preserves_empty_frames_and_ends_each_camera(inputs, transport):
    assert _replay(inputs) == 4
    assert [(method, timestamp) for method, timestamp, _ in transport.calls] == [
        ("GET", 0), ("POST", 0), ("POST", 0.25), ("POST", 0.5),
        ("DELETE", 1), ("POST", 1.5), ("DELETE", 2),
    ]
    posts = [body for method, _, body in transport.calls if method == "POST"]
    assert [body["camera_id"] for body in posts] == ["north", "south", "north", "south"]
    assert [body["sequence"] for body in posts] == [1, 1, 2, 2]
    assert [body["timestamp"] for body in posts] == [1_800_000_000 + n for n in [0, 0.25, 0.5, 1.5]]
    assert posts[2]["detections"] == posts[3]["detections"] == []
    assert [body for method, _, body in transport.calls if method == "DELETE"] == ["north", "south"]
    previous_sessions = {body["session_id"] for body in posts}
    assert len(previous_sessions) == 2
    transport.calls.clear()
    assert _replay(inputs) == 4
    assert not previous_sessions.intersection(
        body["session_id"] for method, _, body in transport.calls if method == "POST"
    )


def test_replay_retires_both_sessions_if_a_post_response_is_lost(inputs, transport):
    transport.fail = ("north", 2)
    with pytest.raises(RuntimeError, match="Could not reach the observation server for POST"):
        _replay(inputs)
    assert [body for method, _, body in transport.calls if method == "DELETE"] == ["south", "north"]


@pytest.mark.parametrize("change, message", [
    (lambda state: state.update(mode="webcam"), "camera registry mode"),
    (lambda state: state["cameras"].reverse(), "same camera registry"),
    (lambda state: state["cameras"][1]["observation"].update(status="stale"), "dedicated replay server"),
])
def test_replay_refuses_mismatched_or_running_server(inputs, transport, change, message):
    change(transport.state)
    with pytest.raises(ValueError, match=message):
        _replay(inputs)
    assert [method for method, _, _ in transport.calls] == ["GET"]


@pytest.mark.parametrize("change, message", [
    ({"calibration_sha256": "b" * 64}, "different camera calibration"),
    ({"video_sha256": "invalid"}, "video fingerprint"),
    ({"people": [{"x": 2, "y": 3, "confidence": 0.8}]}, "unsuitable for ingestion"),
    ({"people": [{"x": 5, "y": 3, "confidence": 1.3}]}, "unsuitable for ingestion"),
])
def test_replay_validates_other_streams_before_connecting(inputs, transport, change, message):
    south = inputs[2].with_name("south.jsonl")
    rows = [dict(json.loads(line), **change) for line in south.read_text(encoding="utf-8").splitlines()]
    south.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _replay(inputs)
    assert transport.calls == []
