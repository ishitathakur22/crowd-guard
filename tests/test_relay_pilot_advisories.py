from contextlib import nullcontext
import json
from urllib.error import HTTPError

import pytest

from scripts import relay_pilot_advisories as relay


def event(stamp, warning_ids=(), *, status="fresh", warning_source="observed"):
    return {
        "recorded_at_unix_sec": stamp,
        "observation": {"status": status, "source": "camera", "coverage_sha256": "a" * 64,
                        "observed_count": 19, "private_camera_metadata": "camera-east"},
        "forecast_available": True,
        "forecast_source": "observed",
        "forecast_warnings": [
            {"warning_id": warning_id, "source": warning_source, "current_breach": False,
             "eta_sec": 8, "staff_notes": "private"}
            for warning_id in warning_ids
        ],
        "gate_actions": [{"target_gate": "north"}],
    }


def write_recording(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def argv_for(path, *args):
    return ["relay_pilot_advisories.py", "--events", str(path), "--max-event-gap-sec", "2", *args]


def test_prepare_only_relays_confirmed_appearances_and_gives_each_episode_a_stable_id():
    warning = ("pileup_1_2",)
    recording = [event(1, warning), event(2, warning), event(3), event(4, warning), event(5, warning),
                 event(10, warning), event(11, status="stale"), event(12, warning), event(13),
                 event(14, ("pileup_9_9",), warning_source="simulation"), event(15, warning)]
    payloads = relay.prepare_advisories(recording, 2)

    assert [payload["first_seen_unix_sec"] for payload in payloads] == [4, 15]
    assert {payload["warning_id"] for payload in payloads} == {"pileup_1_2"}
    assert payloads[0]["advisory_id"] != payloads[1]["advisory_id"]
    assert payloads == relay.prepare_advisories(recording, 2)
    assert set(payloads[0]) == {"schema_version", "event_type", "advisory_id", "warning_id", "first_seen_unix_sec",
                                "forecast_eta_sec_at_first_seen"}


def test_default_preview_uses_no_webhook_and_exposes_only_advisory_metadata(tmp_path, monkeypatch, capsys):
    path = tmp_path / "events.jsonl"
    write_recording(path, [event(1), event(2, ("pileup_1_2",))])
    monkeypatch.setattr("sys.argv", argv_for(path))
    monkeypatch.setenv(relay.WEBHOOK_ENV, "invalid-url")
    monkeypatch.setattr(relay, "build_opener", lambda *args: pytest.fail("Preview attempted HTTP"))

    relay.main()

    output = capsys.readouterr().out
    preview = json.loads(output)
    assert preview["mode"] == "preview"
    assert preview["advisories"][0]["event_type"] == "crowdguard_recorded_shadow_advisory"
    assert preview["advisories"][0]["forecast_eta_sec_at_first_seen"] == 8
    assert all(secret not in output for secret in ("camera-east", "staff_notes", "observed_count", "gate_actions"))


def test_explicit_send_posts_json_to_configured_webhook_with_idempotency_and_timeout(tmp_path, monkeypatch, capsys):
    class Receiver:
        def __init__(self):
            self.posts = []

        def open(self, request, timeout):
            self.posts.append((request, json.loads(request.data), timeout))
            return nullcontext()

    receiver = Receiver()
    path = tmp_path / "events.jsonl"
    write_recording(path, [event(1), event(2, ("pileup_1_2",)), event(3, ("pileup_1_2",))])
    monkeypatch.setattr("sys.argv", argv_for(path, "--send", "--webhook-env", "FIXTURE_WEBHOOK", "--timeout-sec", "3"))
    monkeypatch.setenv("FIXTURE_WEBHOOK", "http://127.0.0.1:9001/recorded-advisories")
    monkeypatch.setattr(relay, "build_opener", lambda *args: receiver)

    relay.main()

    assert len(receiver.posts) == 1
    request, payload, timeout = receiver.posts[0]
    assert request.get_method() == "POST"
    assert request.full_url == "http://127.0.0.1:9001/recorded-advisories"
    assert request.get_header("Content-type") == "application/json"
    assert request.get_header("Idempotency-key") == payload["advisory_id"]
    assert timeout == 3
    assert "acknowledged 1" in capsys.readouterr().out


@pytest.mark.parametrize("url", [None, "http://receiver.example.invalid", "https://user@receiver.example.invalid",
                                 "https://receiver.example.invalid:0", "https://receiver.example.invalid/#fragment"])
def test_webhook_address_validation(url):
    with pytest.raises(ValueError, match="Configure an HTTPS webhook"):
        relay.webhook_url(url)


def test_delivery_stops_after_first_failure_without_retrying_or_printing_destination(monkeypatch):
    requests = []
    payload = relay.prepare_advisories([event(1), event(2, ("pileup_1_2",))], 2)[0]

    def receive(request, timeout):
        requests.append(request)
        if len(requests) == 2:
            raise HTTPError(request.full_url, 307, "redirect", None, None)
        return nullcontext()

    class Receiver:
        open = staticmethod(receive)

    monkeypatch.setattr(relay, "build_opener", lambda *args: Receiver())
    with pytest.raises(RuntimeError, match=r"stopped after 1 acknowledged advisories \(HTTP 307\)") as error:
        relay.send_advisories([payload] * 3, "http://localhost:9001/private-webhook-path", 5)
    assert len(requests) == 2
    assert "private-webhook-path" not in str(error.value)


def test_validation_finishes_before_sending(tmp_path, monkeypatch, capsys):
    path = tmp_path / "events.jsonl"
    write_recording(path, [event(1), event(2, ("pileup_1_2",)), event(3, ("example-unknown-warning",))])
    monkeypatch.setattr("sys.argv", argv_for(path, "--send"))
    monkeypatch.setenv(relay.WEBHOOK_ENV, "http://127.0.0.1:9001/recorded-advisories")
    monkeypatch.setattr(relay, "build_opener", lambda *args: pytest.fail("Invalid recording attempted HTTP"))

    with pytest.raises(SystemExit) as exc:
        relay.main()
    assert exc.value.code == 2
    assert "Expected a pileup_x_y warning ID" in capsys.readouterr().err
