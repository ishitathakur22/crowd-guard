from contextlib import nullcontext
import json
from threading import Event

import pytest

from scripts import relay_live_advisories as live


EPOCH = 1_780_000_000.0
WARNING_ID = "pileup_1_0"


def snapshot(stamp, warning=False, *, session="camera-session", coverage=None, status="fresh", source="camera",
             seed_age=0.25, breach=False, warning_source="observed"):
    observation = {
        "shadow_mode": True,
        "status": status,
        "source": source,
        "source_id": "camera-fixture",
        "session_id": session,
        "calibration_revision": "fixture-r1",
        "captured_at": stamp - 0.25,
        "age_sec": 0.25,
        "max_age_sec": 2,
        "coverage": [[True, True, False]] if coverage is None else coverage,
        "observed_count": 5,
    }
    return {"type": "state_update", "state": {
        "observation": observation,
        "forecast_observation": {**observation, "captured_at": stamp - seed_age, "refresh_interval_sec": 5},
        "forecast_source": "mixed",
        "predictions": [{"timestamp_offset_sec": 60}],
        "forecast_warnings": ([{"warning_id": WARNING_ID, "source": warning_source, "current_breach": breach,
                                "eta_sec": 12, "private_field": "private-value"}] if warning else []),
        "real_agents": [{"track_id": "private-id", "x": 1, "y": 0}],
    }}


class Dashboard:
    def __init__(self, monkeypatch, steps):
        self.steps = iter(steps)
        self.now = 1.0
        monkeypatch.setattr(live, "monotonic", lambda: self.now)
        monkeypatch.setattr(live, "time", lambda: EPOCH + self.now)

    def recv(self, *, timeout):
        try:
            delay, values = next(self.steps)
        except StopIteration:
            self.now += timeout
            raise TimeoutError from None
        self.now += delay
        if isinstance(values, OSError):
            raise values
        return json.dumps(snapshot(EPOCH + self.now, **values))


def test_live_relay_only_emits_new_predictive_advisories_on_continuous_coverage(monkeypatch):
    socket = Dashboard(monkeypatch, [
        (0.25, {"warning": True}),  # Already active when the relay starts.
        (0.25, {"warning": True}),
        (0.25, {}),
        (0.25, {"warning": True, "seed_age": 4.5}),  # Still within normal forecast cadence.
        (0.25, {"warning": True}),
        (0.25, {"warning": True, "status": "stale"}),
        (0.25, {"warning": True}),
        (0.25, {}),
        (0.25, {"warning": True, "coverage": [[False, True, True]]}),
        (0.25, {}),
        (0.25, {"warning": True, "session": "replacement"}),
        (0.25, {"session": "replacement"}),
        (0.25, {"warning": True, "session": "replacement", "seed_age": 8}),
        (0.25, {"warning": True, "session": "replacement"}),
        (0.25, {"session": "replacement"}),
        (0.25, {"warning": True, "session": "replacement", "breach": True}),
        (0.25, {"session": "replacement"}),
        (0.25, {"warning": True, "session": "replacement", "warning_source": "mixed"}),
        (0.25, {"session": "replacement"}),
        (1.25, {"warning": True, "session": "replacement"}),  # Snapshot gap.
    ])
    emitted = []

    live.follow_connection(socket, deadline=8, max_gap=1,
                           emit=lambda payload, expiry: emitted.append((payload, expiry)), discard=lambda: None)

    [(payload, expiry)] = emitted
    assert payload["event_type"] == live.LIVE_EVENT_TYPE
    assert payload["warning_id"] == WARNING_ID
    assert payload["first_seen_unix_sec"] == EPOCH + 2
    assert payload["forecast_eta_sec_at_first_seen"] == 12
    assert expiry == 3.75
    assert set(payload) == {"schema_version", "event_type", "advisory_id", "warning_id", "first_seen_unix_sec",
                            "forecast_eta_sec_at_first_seen"}


@pytest.mark.parametrize("mutate", [
    lambda state: state["observation"].update(captured_at=EPOCH - 3),
    lambda state: state["observation"].update(captured_at=EPOCH + 1.0),
    lambda state: state["observation"].update(coverage=[[False, False, False]]),
    lambda state: state["forecast_observation"].update(session_id="previous"),
    lambda state: state["forecast_observation"].update(calibration_revision="previous-r1"),
    lambda state: state["forecast_observation"].update(refresh_interval_sec=None),
])
def test_live_snapshot_rejects_buffered_frames_and_old_forecast_seeds(mutate):
    message = snapshot(EPOCH)
    mutate(message["state"])

    assert live.read_snapshot(message, stamp=EPOCH, received=1).source is None


def test_preview_reconnect_resets_episode_and_never_posts(monkeypatch, capsys, tmp_path):
    socket = Dashboard(monkeypatch, [
        (0.25, {}), (0.25, {"warning": True}), (0.25, OSError()),
        (0.25, {"warning": True}), (0.25, {"warning": True}),
        (0.25, {}), (0.25, {"warning": True}),
    ])
    monkeypatch.setattr(live, "sleep", lambda delay: setattr(socket, "now", socket.now + delay))
    report = tmp_path / "relay-health.json"
    dashboard_states = []

    def open_dashboard(_port):
        dashboard_states.append(json.loads(report.read_text(encoding="utf-8"))["dashboard_status"])
        return nullcontext(socket)

    monkeypatch.setattr(live, "open_dashboard_websocket", open_dashboard)
    monkeypatch.setenv(live.WEBHOOK_ENV, "not-an-endpoint")
    monkeypatch.setattr(live, "send_advisories", lambda *args: pytest.fail("Preview attempted delivery"))
    monkeypatch.setattr("sys.argv", ["relay_live_advisories.py", "--duration-sec", "4", "--health-report", str(report)])

    live.main()

    output = capsys.readouterr()
    rows = [json.loads(line) for line in output.out.splitlines()]
    assert [row["first_seen_unix_sec"] for row in rows] == [EPOCH + 1.5, EPOCH + 3.75]
    assert rows[0]["advisory_id"] != rows[1]["advisory_id"]
    assert "Reconnecting" in output.err
    assert dashboard_states == ["connecting", "reconnecting"]
    health = json.loads(report.read_text(encoding="utf-8"))
    assert health["mode"] == "preview"
    assert health["relay_status"] == "stopped" and health["dashboard_status"] == "disconnected"
    assert health["previewed"] == 2 and health["dashboard_errors"] == 1
    assert not {"observation", "warning_id", "webhook_url", "endpoint"} & health.keys()


def test_health_report_needs_a_new_file_before_relay_runs(monkeypatch, capsys, tmp_path):
    report = tmp_path / "existing.json"
    report.write_text("previous report", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["relay_live_advisories.py", "--health-report", str(report)])
    monkeypatch.setattr(live, "follow_dashboard", lambda **kwargs: pytest.fail("Relay ran with an existing report"))

    with pytest.raises(SystemExit) as error:
        live.main()

    assert error.value.code == 2
    assert "new file" in capsys.readouterr().err
    assert report.read_text(encoding="utf-8") == "previous report"


def test_dashboard_must_be_in_shadow_mode():
    message = snapshot(EPOCH)
    message["state"]["observation"]["shadow_mode"] = False
    with pytest.raises(ValueError, match="must be in shadow mode"):
        live.read_snapshot(message, stamp=EPOCH, received=1)


def test_webhook_retries_once_with_same_payload_and_deadline(monkeypatch, capsys, tmp_path):
    sent = []
    report = tmp_path / "relay-health.json"
    health = live.RelayHealth("send", report)
    delivery = live.LiveDelivery("http://127.0.0.1:9001/fixture?credential=fixture-secret", 5, health)
    monkeypatch.setattr(live, "monotonic", lambda: 1.0)
    monkeypatch.setattr(delivery.closed, "wait", lambda seconds: None)

    def request(payloads, endpoint, timeout):
        sent.append((payloads, endpoint, timeout))
        if len(sent) == 1:
            raise live.WebhookDeliveryError("transient", retryable=True)

    monkeypatch.setattr(live, "send_advisories", request)
    payload = {"advisory_id": "fixture-id"}

    delivery._deliver(payload, 2.5, delivery.generation)

    assert sent == [([payload], delivery.endpoint, 1.5)] * 2
    assert "acknowledged" in capsys.readouterr().err
    health.publish(force=True)
    status = report.read_text(encoding="utf-8")
    assert "fixture-secret" not in status and "fixture-id" not in status
    counters = json.loads(status)
    assert counters["delivered"] == counters["retried"] == counters["delivery_errors"] == 1
    assert counters["delivery_in_flight"] is False


def test_webhook_skips_expired_and_discarded_alerts_and_bounds_pending(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(live, "MAX_PENDING_ADVISORIES", 1)
    report = tmp_path / "relay-health.json"
    health = live.RelayHealth("send", report)
    delivery = live.LiveDelivery("http://127.0.0.1:9001/fixture", 5, health)
    monkeypatch.setattr(live, "monotonic", lambda: 1.0)
    monkeypatch.setattr(live, "send_advisories", lambda *args: pytest.fail("Invalid advisory attempted delivery"))
    payload = {"advisory_id": "fixture-id"}

    delivery.enqueue(payload, 2)
    delivery.enqueue(payload, 2)
    assert delivery.pending.qsize() == 1
    delivery.discard()
    assert delivery.pending.empty()
    delivery._deliver(payload, 2, delivery.generation - 1)
    delivery._deliver(payload, 1, delivery.generation)

    err = capsys.readouterr().err
    assert "queue was full" in err
    assert "Discarded 1" in err
    assert "expired" in err
    health.publish(force=True)
    assert json.loads(report.read_text(encoding="utf-8"))["dropped"] == 4


def test_relay_shutdown_is_bounded_when_a_webhook_request_blocks(monkeypatch, capsys, tmp_path):
    entered, unblock = Event(), Event()

    def blocking_request(*_args):
        entered.set()
        unblock.wait(timeout=5)

    monkeypatch.setattr(live, "send_advisories", blocking_request)
    monkeypatch.setattr(live, "SHUTDOWN_WAIT_SEC", 0.01)
    report = tmp_path / "relay-health.json"
    health = live.RelayHealth("send", report)
    delivery = live.LiveDelivery("http://127.0.0.1:9001/fixture", 5, health)
    try:
        with delivery:
            expires = live.monotonic() + 10
            delivery.enqueue({"advisory_id": "blocked"}, expires)
            assert entered.wait(timeout=2)
            delivery.enqueue({"advisory_id": "waiting"}, expires)
        health.publish(force=True)
        assert delivery.thread.is_alive() and delivery.thread.daemon
        assert "outcome is unknown" in capsys.readouterr().err
        status = json.loads(report.read_text(encoding="utf-8"))
        assert status["shutdown_incomplete"] and status["delivery_in_flight"]
        assert status["delivered"] == 0 and status["dropped"] == 1
    finally:
        unblock.set()
        delivery.thread.join(timeout=2)
    assert not delivery.thread.is_alive()
