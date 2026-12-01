"""Preview or deliver new live shadow-pilot advisories from a local dashboard."""

import argparse
from dataclasses import dataclass
import json
from math import inf
import os
from pathlib import Path
from queue import Empty, Full, Queue
import sys
from threading import Event, Thread
from time import monotonic, sleep, time

from websockets.exceptions import WebSocketException

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.record_handoffs import finite_number, open_dashboard_websocket
from scripts.record_pilot_events import extract_pilot_state
from scripts.relay_pilot_advisories import (DEFAULT_TIMEOUT_SEC, MAX_TIMEOUT_SEC, WEBHOOK_ENV,
                                            WebhookDeliveryError, prepare_advisories, send_advisories, webhook_url)
from scripts.review_pilot_advisories import validate_advisory_event


LIVE_EVENT_TYPE = "crowdguard_live_shadow_advisory"
MAX_PENDING_ADVISORIES = 32
RECONNECT_DELAY_SEC = 1.0
RETRY_DELAY_SEC = 0.25
CAPTURE_CLOCK_SKEW_SEC = 0.5


@dataclass(frozen=True)
class Snapshot:
    source: tuple[str, str, str | None, str] | None
    received: float
    expires: float
    event: dict

    def continues(self, previous, max_gap):
        return (self.source is not None and previous is not None and self.source == previous.source
                and self.received <= previous.expires and self.received - previous.received <= max_gap
                and self.event["recorded_at_unix_sec"] > previous.event["recorded_at_unix_sec"])


def forecast_seed_lifetime(seed, observation, stamp, max_age):
    if (not isinstance(seed, dict) or seed.get("status") != "fresh" or seed.get("source") != "camera"
            or any(seed.get(key) != observation.get(key) for key in ("source_id", "session_id", "calibration_revision"))):
        return 0
    cadence = seed.get("refresh_interval_sec")
    captured = seed.get("captured_at")
    if (not finite_number(cadence) or cadence <= 0 or not finite_number(captured)
            or captured > observation["captured_at"]):
        return 0
    return max_age + cadence - (stamp - captured)


def read_snapshot(message, *, stamp, received):
    try:
        state = extract_pilot_state(message)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed CrowdGuard state update") from exc
    if state is None:
        return None

    event = {"recorded_at_unix_sec": stamp, **state}
    validate_advisory_event(event)
    observation = state["observation"]
    raw_observation = message["state"]["observation"]
    captured = observation["captured_at"]
    age = observation["age_sec"]
    max_age = raw_observation.get("max_age_sec")
    session = raw_observation.get("session_id")
    eligible = (observation["status"] == "fresh" and observation["source"] == "camera"
                and observation["covered_cells"] and state["forecast_available"]
                and state["forecast_source"] in ("observed", "mixed") and observation["source_id"]
                and isinstance(session, str) and session and age is not None and captured is not None
                and finite_number(max_age) and max_age > 0 and captured <= stamp + CAPTURE_CLOCK_SKEW_SEC)
    if eligible:
        seed = message["state"].get("forecast_observation")
        remaining = min(max_age - max(age, stamp - captured), forecast_seed_lifetime(seed, raw_observation, stamp, max_age))
        if remaining > 0:
            source = (observation["source_id"], session, observation["calibration_revision"], observation["coverage_sha256"])
            return Snapshot(source, received, received + remaining, event)
    return Snapshot(None, received, received, event)


class LiveDelivery:
    def __init__(self, endpoint, timeout):
        self.endpoint = endpoint
        self.timeout = timeout
        self.pending = Queue(maxsize=MAX_PENDING_ADVISORIES)
        self.closed = Event()
        self.generation = 0
        self.thread = Thread(target=self._run, name="crowdguard-webhook")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.closed.set()
        self.discard()
        self.thread.join()

    def enqueue(self, payload, expires):
        try:
            self.pending.put_nowait((payload, expires, self.generation))
        except Full:
            print(f"Advisory {payload['advisory_id']} dropped while the webhook queue was full.", file=sys.stderr)

    def discard(self):
        self.generation += 1
        dropped = 0
        while True:
            try:
                self.pending.get_nowait()
            except Empty:
                break
            self.pending.task_done()
            dropped += 1
        if dropped:
            print(f"Discarded {dropped} queued advisories after the live feed changed or stopped.", file=sys.stderr)

    def _run(self):
        while not self.closed.is_set():
            try:
                payload, expires, generation = self.pending.get(timeout=RETRY_DELAY_SEC)
            except Empty:
                continue
            try:
                self._deliver(payload, expires, generation)
            finally:
                self.pending.task_done()

    def _deliver(self, payload, expires, generation):
        for attempt in range(2):
            remaining = expires - monotonic()
            if self.closed.is_set() or generation != self.generation:
                return
            if remaining <= 0:
                print(f"Advisory {payload['advisory_id']} expired before webhook delivery.", file=sys.stderr)
                return
            try:
                send_advisories([payload], self.endpoint, min(self.timeout, remaining))
            except WebhookDeliveryError as exc:
                if attempt or not exc.retryable or expires - monotonic() <= RETRY_DELAY_SEC:
                    print(f"Advisory {payload['advisory_id']} failed. {exc}", file=sys.stderr)
                    return
                self.closed.wait(RETRY_DELAY_SEC)
            else:
                print(f"Webhook acknowledged advisory {payload['advisory_id']}.", file=sys.stderr)
                return


def follow_connection(socket, *, deadline, max_gap, emit, discard):
    previous = None
    while (remaining := deadline - monotonic()) > 0:
        try:
            raw = socket.recv(timeout=min(remaining, max_gap, 1.0))
        except TimeoutError:
            if previous is not None and monotonic() > min(previous.expires, previous.received + max_gap):
                previous = None
                discard()
            continue
        received = monotonic()
        if received >= deadline:
            break
        current = read_snapshot(json.loads(raw), stamp=time(), received=received)
        if current is None:
            continue
        if current.continues(previous, max_gap):
            for payload in prepare_advisories((previous.event, current.event), max_gap, event_type=LIVE_EVENT_TYPE):
                emit(payload, current.expires)
        elif previous is not None and previous.source is not None:
            discard()
        previous = current


def follow_dashboard(*, port, duration, max_gap, emit, discard):
    deadline = monotonic() + duration
    while monotonic() < deadline:
        try:
            with open_dashboard_websocket(port) as socket:
                follow_connection(socket, deadline=deadline, max_gap=max_gap, emit=emit, discard=discard)
        except (OSError, WebSocketException):
            discard()
            remaining = deadline - monotonic()
            if remaining > 0:
                print("Dashboard connection unavailable. Reconnecting to the local server.", file=sys.stderr)
                sleep(min(remaining, RECONNECT_DELAY_SEC))


def preview(payload, _expires):
    print(json.dumps(payload, allow_nan=False, separators=(",", ":")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001, help="local CrowdGuard port (default: 8001)")
    parser.add_argument("--max-event-gap-sec", type=float, default=2, help="largest continuous snapshot gap (default: 2)")
    parser.add_argument("--duration-sec", type=float, help="stop after this many seconds (default: until interrupted)")
    parser.add_argument("--send", action="store_true", help="post to the configured webhook instead of previewing")
    parser.add_argument("--webhook-env", default=WEBHOOK_ENV, help="environment variable containing the webhook URL")
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC, help="maximum timeout per request")
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    for label, value in (("event gap", args.max_event_gap_sec), ("duration", args.duration_sec),
                         ("timeout", args.timeout_sec)):
        if value is not None and (not finite_number(value) or value <= 0):
            parser.error(f"{label} must be finite and positive")
    if args.timeout_sec > MAX_TIMEOUT_SEC:
        parser.error(f"timeout must be at most {MAX_TIMEOUT_SEC} seconds")

    options = {"port": args.port, "duration": args.duration_sec or inf, "max_gap": args.max_event_gap_sec}
    try:
        if args.send:
            with LiveDelivery(webhook_url(os.environ.get(args.webhook_env)), args.timeout_sec) as delivery:
                follow_dashboard(emit=delivery.enqueue, discard=delivery.discard, **options)
        else:
            follow_dashboard(emit=preview, discard=lambda: None, **options)
    except ValueError as exc:
        parser.exit(2, f"Live advisory relay stopped. {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Live advisory relay stopped.\n")


if __name__ == "__main__":
    main()
