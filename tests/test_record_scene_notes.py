from contextlib import nullcontext
import json

import pytest

from scripts import record_scene_notes


def vision_update(camera_id="north", timestamp=1_780_000_000.25, summary="A queue forms near the entrance.",
                  status="streaming"):
    return {"type": "vision_update", "data": {
        "stream_status": status, "active_agent_ids": [12], "image": "unretained-frame",
        "vlm_analysis": {"camera_id": camera_id, "captured_at": timestamp, "summary": summary,
                         "image": "unretained-description-frame"},
    }}


class FakeDashboard:
    def __init__(self, monkeypatch, messages):
        self.now = 10.0
        self.messages = iter(messages)
        self.timeouts = []
        monkeypatch.setattr(record_scene_notes, "monotonic", lambda: self.now)
        monkeypatch.setattr(record_scene_notes, "open_dashboard_websocket", self.connect)

    def connect(self, port):
        assert port == 8001
        return nullcontext(self)

    def recv(self, *, timeout):
        self.timeouts.append(timeout)
        message = next(self.messages, None)
        if message is None:
            self.now += timeout
            raise TimeoutError
        self.now += 0.25
        return json.dumps(message)


def test_records_only_valid_notes_and_deduplicates_broadcast_frame_keys(tmp_path, monkeypatch):
    initial = vision_update()
    dashboard = FakeDashboard(monkeypatch, [
        {"type": "state_update", "state": {"summary": "unrelated"}},
        {"type": "vision_update", "data": {"stream_status": "streaming", "vlm_analysis": None}},
        initial, vision_update(summary="Changed duplicate text"),
        vision_update(camera_id="south", summary="The concourse is open."),
        vision_update(timestamp=1_780_000_010.25), initial,
        vision_update(timestamp=1_780_000_011.25, status="disconnected"),
    ])
    output = tmp_path / "scene-notes.jsonl"

    assert record_scene_notes.record_scene_notes(output, port=8001, duration=3) == 3
    assert dashboard.now == 13
    assert all(0 < timeout <= 1 for timeout in dashboard.timeouts)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {"camera_id": "north", "captured_at_unix_sec": 1_780_000_000.25,
         "summary": "A queue forms near the entrance.", "machine_generated": True},
        {"camera_id": "south", "captured_at_unix_sec": 1_780_000_000.25,
         "summary": "The concourse is open.", "machine_generated": True},
        {"camera_id": "north", "captured_at_unix_sec": 1_780_000_010.25,
         "summary": "A queue forms near the entrance.", "machine_generated": True},
    ]


def test_scene_received_after_deadline_is_ignored(tmp_path, monkeypatch):
    FakeDashboard(monkeypatch, [vision_update()])
    output = tmp_path / "scene-notes.jsonl"
    assert record_scene_notes.record_scene_notes(output, port=8001, duration=0.1) == 0
    assert output.read_bytes() == b""


@pytest.mark.parametrize(("updates", "error"), [
    ({"camera_id": "rtsp://camera"}, "camera label"),
    ({"summary": "   "}, "nonempty scene description"),
    ({"timestamp": float("nan")}, "capture timestamp"),
    ({"timestamp": True}, "capture timestamp"),
])
def test_malformed_note_is_rejected_without_writing_its_payload(tmp_path, monkeypatch, updates, error):
    FakeDashboard(monkeypatch, [vision_update(), vision_update(**updates)])
    output = tmp_path / "scene-notes.jsonl"
    with pytest.raises(ValueError, match=error):
        record_scene_notes.record_scene_notes(output, port=8001, duration=2)
    assert len(output.read_bytes().splitlines()) == 1


def test_existing_output_is_preserved_before_opening_connection(tmp_path, monkeypatch):
    output = tmp_path / "scene-notes.jsonl"
    output.write_bytes(b"existing output\n")
    monkeypatch.setattr(record_scene_notes, "open_dashboard_websocket", lambda port: pytest.fail("unexpected connection"))
    with pytest.raises(FileExistsError):
        record_scene_notes.record_scene_notes(output, port=8001, duration=2)
    assert output.read_bytes() == b"existing output\n"


@pytest.mark.parametrize("duration", [0, -5, float("inf")])
def test_invalid_duration_fails_before_creating_output(tmp_path, duration):
    output = tmp_path / "scene-notes.jsonl"
    with pytest.raises(ValueError, match="duration must be finite and positive"):
        record_scene_notes.record_scene_notes(output, port=8001, duration=duration)
    assert not output.exists()
