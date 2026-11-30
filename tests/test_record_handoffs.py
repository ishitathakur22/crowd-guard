from contextlib import nullcontext
import json
import sys

import pytest

from scripts import eval_handoffs, record_handoffs


def camera(camera_id, captured_at, *, status="fresh"):
    return {"camera_id": camera_id, "captured_at": captured_at, "status": status}


def person(camera_id, track_id, *, x=1.5, y=2.0):
    return {"camera_id": camera_id, "track_id": track_id, "x": x, "y": y,
            "camera_track_id": 10, "confidence": 0.65, "image": "source-frame"}


def update(sequence, cameras, people, *, status="fresh", source_id="multi-camera"):
    return {
        "type": "state_update",
        "state": {
            "observation": {"source": "camera", "source_id": source_id, "status": status,
                            "sequence": sequence, "cameras": cameras},
            "real_agents": people,
        },
        "heatmap": {"frame": "source-frame"},
    }


class FakeDashboard:
    def __init__(self, monkeypatch, updates, *, port=8001):
        self.now = 8.0
        self.updates = iter(updates)
        self.transport = object()
        self.port = port
        self.timeouts = []
        monkeypatch.setattr(record_handoffs, "monotonic", lambda: self.now)
        monkeypatch.setattr(record_handoffs.socket, "create_connection", self.open_socket)
        monkeypatch.setattr(record_handoffs, "connect", self.connect)

    def open_socket(self, address, *, timeout):
        assert address == ("127.0.0.1", self.port)
        assert timeout == 5
        return nullcontext(self.transport)

    def connect(self, uri, **kwargs):
        assert uri == f"ws://127.0.0.1:{self.port}/ws"
        assert kwargs["sock"] is self.transport
        assert kwargs["proxy"] is None
        return nullcontext(self)

    def recv(self, *, timeout):
        self.timeouts.append(timeout)
        try:
            message = next(self.updates)
        except StopIteration:
            self.now += timeout
            raise TimeoutError from None
        assert timeout >= 0.25
        self.now += 0.25
        return json.dumps(message)


def test_record_cli_whitelists_fresh_fused_data_and_scorer_loads_it(tmp_path, monkeypatch, capsys):
    captured_at = 1_780_000_003.25
    cameras = [camera("north", captured_at), camera("east", captured_at + 0.1),
               camera("west", captured_at - 10, status="stale")]
    dashboard = FakeDashboard(monkeypatch, [
        {"type": "vision_update", "image": "source-frame"},
        update(1, cameras, [person("north", "single-camera")], source_id="north"),
        update(2, cameras, [person("north", "stale")], status="stale"),
        update(3, cameras, [person("north", "venue-1"), person("east", None)]),
        update(3, cameras, [person("north", "repeated")]),
        update(2, cameras, [person("north", "older")]),
        update(4, cameras, [person("east", "venue-1", x=2.0)]),
        update(5, cameras, []),
    ], port=8910)
    output = tmp_path / "fused.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "record_handoffs", "--port", "8910", "--duration-sec", "3", "--out", str(output),
    ])

    record_handoffs.main()

    assert capsys.readouterr().out.startswith("Saved 3 fresh fused snapshots")
    assert dashboard.now == 11
    assert max(dashboard.timeouts) <= 1
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    timestamps = {"north": captured_at, "east": captured_at + 0.1}
    assert rows == [
        {"timestamp_sec": 0, "camera_timestamps_sec": timestamps, "people": [
            {"camera_id": "north", "track_id": "venue-1", "x": 1.5, "y": 2},
            {"camera_id": "east", "track_id": None, "x": 1.5, "y": 2},
        ]},
        {"timestamp_sec": 0.75, "camera_timestamps_sec": timestamps, "people": [
            {"camera_id": "east", "track_id": "venue-1", "x": 2, "y": 2},
        ]},
        {"timestamp_sec": 1, "camera_timestamps_sec": timestamps, "people": []},
    ]
    predictions = eval_handoffs.load_snapshots(output, reference=False)
    point = eval_handoffs.TrackPoint
    reference = {0: [point("north", 1.5, 2, "ref-1")], 0.75: [point("east", 2, 2, "ref-1")]}
    report = eval_handoffs.evaluate_handoffs(reference, predictions, radius=0.5, max_gap=2)
    assert report["handoffs"]["retained_ids"] == 1


def test_record_keeps_existing_output_without_connecting(tmp_path, monkeypatch):
    output = tmp_path / "existing.jsonl"
    output.write_text("previous recording\n", encoding="utf-8")

    def fail_if_connected(*args, **kwargs):
        pytest.fail("existing output should be detected before opening a socket")

    monkeypatch.setattr(record_handoffs.socket, "create_connection", fail_if_connected)
    with pytest.raises(FileExistsError):
        record_handoffs.record_predictions(output, port=8001, duration=10)
    assert output.read_text(encoding="utf-8") == "previous recording\n"


def test_record_rejects_invalid_new_registry_update_and_keeps_previous_row(tmp_path, monkeypatch):
    cameras = [camera("north", 1_780_000_003.25)]
    FakeDashboard(monkeypatch, [
        update(1, cameras, [person("north", "valid")]),
        update(2, cameras, [person("north", "invalid", x=float("nan"))]),
    ])
    output = tmp_path / "partial.jsonl"
    with pytest.raises(ValueError, match="finite floor coordinates"):
        record_handoffs.record_predictions(output, port=8001, duration=1)
    assert len(output.read_text(encoding="utf-8").splitlines()) == 1


def test_silent_dashboard_ends_without_a_prediction(tmp_path, monkeypatch, capsys):
    dashboard = FakeDashboard(monkeypatch, [])
    output = tmp_path / "empty.jsonl"
    monkeypatch.setattr(sys, "argv", ["record_handoffs", "--duration-sec", "1.5", "--out", str(output)])
    record_handoffs.main()
    assert dashboard.timeouts == [1, 0.5]
    assert output.read_bytes() == b""
    assert capsys.readouterr().out.startswith("No fresh fused snapshots received.")


@pytest.mark.parametrize("duration", ["0", "nan", "inf", "-1"])
def test_cli_requires_positive_finite_duration(tmp_path, monkeypatch, capsys, duration):
    output = tmp_path / "never-opened.jsonl"
    monkeypatch.setattr(sys, "argv", ["record_handoffs", "--duration-sec", duration, "--out", str(output)])
    with pytest.raises(SystemExit) as exc:
        record_handoffs.main()
    assert exc.value.code == 2
    assert "duration-sec must be finite and positive" in capsys.readouterr().err
    assert not output.exists()
