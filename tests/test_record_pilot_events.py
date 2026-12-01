from contextlib import nullcontext
from copy import deepcopy
import json

import pytest

from scripts import record_pilot_events


def sample_update():
    return {
        "type": "state_update",
        "heatmap": {"image": "camera-frame"},
        "state": {
            "observation": {
                "shadow_mode": True,
                "status": "fresh",
                "source": "camera",
                "source_id": "multi-camera",
                "captured_at": 1_780_000_001.25,
                "age_sec": 0.25,
                "coverage": [[True, True, False]],
                "observed_count": 4,
                "cameras": [
                    {"camera_id": "north", "status": "fresh", "owned_cells": 1, "calibration_revision": "r1",
                     "session_id": "private-session", "stream_url": "rtsp://private-camera"},
                    {"camera_id": "south", "status": "fresh", "owned_cells": 1, "calibration_revision": "r2"},
                ],
            },
            "predictions": [{"timestamp_offset_sec": 60}],
            "forecast_source": "mixed",
            "forecast_warnings": [{"warning_id": "pileup_1_0", "source": "observed", "eta_sec": 50,
                                   "peak_density": 3.7, "current_breach": False,
                                   "origin_gate": "entry", "target_gate": "side", "divert_pct": 45,
                                   "private_data": "input-only"}],
            "gate_advisories": [
                {"gate_id": "entry", "action": "THROTTLE_FLOW", "source": "mixed", "rate": 2,
                 "downstream_density": 2.35, "shadow": True},
                {"gate_id": "simulate-only", "action": "CLOSE", "shadow": False},
            ],
            "agents": [{"id": 1, "pos": {"x": 1.1, "y": 0.25}}],
            "real_agents": [{"track_id": "venue-private", "x": 1.1, "y": 0.25}],
        },
    }


class FakeDashboard:
    def __init__(self, monkeypatch, messages):
        self.now = 10.0
        self.messages = iter(messages)
        self.timeouts = []
        monkeypatch.setattr(record_pilot_events, "monotonic", lambda: self.now)
        monkeypatch.setattr(record_pilot_events, "time", lambda: 1_780_000_000 + self.now)
        monkeypatch.setattr(record_pilot_events, "open_dashboard_websocket", self.connect)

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


def test_record_deduplicates_ticks_and_keeps_status_coverage_and_advisory_changes(tmp_path, monkeypatch):
    first = sample_update()
    volatile_change = deepcopy(first)
    volatile_state = volatile_change["state"]
    volatile_state["observation"].update(age_sec=0.4, captured_at=1_780_000_001.5, observed_count=5)
    volatile_state["observation"]["cameras"].reverse()
    volatile_state["forecast_warnings"][0].update(eta_sec=48, peak_density=3.75)
    volatile_state["gate_advisories"][0]["downstream_density"] = 2.4

    changed_coverage = deepcopy(volatile_change)
    changed_coverage["state"]["observation"]["coverage"] = [[False, True, True]]
    partial_loss = deepcopy(changed_coverage)
    north = partial_loss["state"]["observation"]["cameras"][1]
    north.update(status="stale", owned_cells=None, fallback_reason="frame_stale")
    breach = deepcopy(partial_loss)
    breach["state"]["forecast_warnings"][0].update(current_breach=True, eta_sec=0)
    all_stale = deepcopy(breach)
    state = all_stale["state"]
    state["observation"].update(status="stale", coverage=None, observed_count=None, fallback_reason="frame_stale")
    state["observation"]["cameras"][0].update(status="stale", owned_cells=None, fallback_reason="frame_stale")
    state.update(predictions=[], gate_advisories=[], forecast_source=None)

    dashboard = FakeDashboard(monkeypatch, [
        {"type": "vision_update", "image": "camera-frame"}, first, volatile_change,
        changed_coverage, partial_loss, breach, all_stale, first,
    ])
    output = tmp_path / "events.jsonl"

    assert record_pilot_events.record_pilot_events(output, port=8001, duration=3) == 6
    assert dashboard.now == 13
    data = output.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in data.splitlines()]
    assert [row["elapsed_sec"] for row in rows] == [0.5, 1, 1.25, 1.5, 1.75, 2]
    assert rows[0]["recorded_at_unix_sec"] == 1_780_000_010.5
    assert [row["observation"]["covered_cells"] for row in rows] == [2, 2, 2, 2, None, 2]
    assert rows[0]["observation"]["coverage_sha256"] != rows[1]["observation"]["coverage_sha256"]
    assert rows[2]["observation"]["cameras"][0]["status"] == "stale"
    assert rows[3]["forecast_warnings"][0]["current_breach"]
    assert rows[4]["observation"]["fallback_reason"] == "frame_stale"
    assert rows[4]["forecast_warnings"] == rows[4]["gate_advisories"] == []
    assert rows[5]["forecast_warnings"] == rows[0]["forecast_warnings"]
    assert rows[0]["gate_advisories"] == [{"action": "THROTTLE_FLOW", "gate_id": "entry", "source": "mixed",
                                         "rate": 2, "downstream_density": 2.35}]
    for private in ("agents", "track_id", "venue-private", "private-session", "rtsp://", "camera-frame",
                    "input-only", "simulate-only", '"coverage"', '"x"', '"y"'):
        assert private not in data


def test_record_rejects_non_shadow_mode(tmp_path, monkeypatch):
    message = sample_update()
    message["state"]["observation"]["shadow_mode"] = False
    FakeDashboard(monkeypatch, [message])
    output = tmp_path / "simulation.jsonl"
    with pytest.raises(ValueError, match="must be in shadow mode"):
        record_pilot_events.record_pilot_events(output, port=8001, duration=1)
    assert output.read_bytes() == b""


def test_periodic_headcounts_require_a_new_fresh_capture_and_keep_transitions(tmp_path, monkeypatch):
    first = sample_update()
    second = deepcopy(first)
    second["state"]["observation"].update(captured_at=1_780_000_001.5, observed_count=0)
    changed_advice = deepcopy(second)
    changed_advice["state"]["forecast_warnings"][0]["divert_pct"] = 30
    stale = deepcopy(changed_advice)
    stale["state"]["observation"].update(status="stale", captured_at=1_780_000_003, observed_count=8)
    FakeDashboard(monkeypatch, [first, first, first, second, changed_advice, changed_advice, stale, stale, stale])
    output = tmp_path / "sampled-events.jsonl"

    assert record_pilot_events.record_pilot_events(output, port=8001, duration=3, sample_interval_sec=0.5) == 4
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["elapsed_sec"] for row in rows] == [0.25, 1, 1.25, 1.75]
    assert rows[1]["observation"]["observed_count"] == 0
    assert rows[2]["forecast_warnings"][0]["divert_pct"] == 30
    assert rows[3]["observation"]["status"] == "stale"
    assert set(rows[0]) == set(rows[1])


@pytest.mark.parametrize("interval", [0, -1, float("nan"), float("inf")])
def test_invalid_sampling_interval_creates_no_file(tmp_path, interval):
    output = tmp_path / "events.jsonl"
    with pytest.raises(ValueError, match="sample interval must be finite and positive"):
        record_pilot_events.record_pilot_events(output, port=8001, duration=1, sample_interval_sec=interval)
    assert not output.exists()


def test_heartbeat_records_fallback_and_uses_only_received_snapshots(tmp_path, monkeypatch):
    fresh = sample_update()
    stale = deepcopy(fresh)
    stale["state"]["observation"].update(status="stale", coverage=None, observed_count=None)
    FakeDashboard(monkeypatch, [fresh, stale, stale, stale, None, stale, fresh])
    output = tmp_path / "heartbeat-events.jsonl"

    assert record_pilot_events.record_pilot_events(output, port=8001, duration=3, heartbeat_interval_sec=0.5) == 5
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["elapsed_sec"] for row in rows] == [0.25, 0.5, 1.0, 2.25, 2.5]
    assert [row["observation"]["status"] for row in rows] == ["fresh", "stale", "stale", "stale", "fresh"]


def test_heartbeat_and_count_sampling_share_one_row_when_both_are_due(tmp_path, monkeypatch):
    first = sample_update()
    second = deepcopy(first)
    second["state"]["observation"].update(captured_at=1_780_000_001.5, observed_count=0)
    FakeDashboard(monkeypatch, [first, first, second])
    output = tmp_path / "sampled-heartbeats.jsonl"

    assert record_pilot_events.record_pilot_events(output, port=8001, duration=1, sample_interval_sec=0.5,
                                                  heartbeat_interval_sec=0.5) == 2
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["observation"]["observed_count"] for row in rows] == [4, 0]


def test_record_refuses_to_replace_existing_output(tmp_path, monkeypatch):
    output = tmp_path / "previous.jsonl"
    output.write_bytes(b"previous log\n")

    def open_dashboard(_port):
        pytest.fail("The output should be checked before opening a dashboard connection")

    monkeypatch.setattr(record_pilot_events, "open_dashboard_websocket", open_dashboard)
    with pytest.raises(FileExistsError):
        record_pilot_events.record_pilot_events(output, port=8001, duration=1)
    assert output.read_bytes() == b"previous log\n"


def test_record_reports_malformed_update_without_saving_payload(tmp_path, monkeypatch):
    message = sample_update()
    message["state"]["observation"]["cameras"][0]["camera_id"] = "rtsp://private-camera"
    FakeDashboard(monkeypatch, [sample_update(), message])
    output = tmp_path / "partial.jsonl"
    with pytest.raises(ValueError, match="Expected a dashboard label"):
        record_pilot_events.record_pilot_events(output, port=8001, duration=1)
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "private-camera" not in lines[0]
