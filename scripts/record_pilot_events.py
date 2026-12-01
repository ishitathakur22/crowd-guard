"""Record local CrowdGuard shadow-pilot status and advisories to JSONL."""

import argparse
import json
from pathlib import Path
import sys
from time import monotonic, time

from websockets.exceptions import WebSocketException

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.observations import summarize_coverage_mask
from scripts.record_handoffs import finite_number, open_dashboard_websocket


def _optional_number(value):
    if value is not None and (not finite_number(value) or value < 0):
        raise ValueError("Expected a finite nonnegative number in shadow-pilot metadata")
    return value


def _metadata_label(value):
    if value is not None and (not isinstance(value, str) or not value.strip() or "://" in value):
        raise ValueError("Expected a dashboard label in shadow-pilot metadata")
    return value


def _camera_status(row):
    return {
        "camera_id": _metadata_label(row["camera_id"]),
        "status": _metadata_label(row["status"]),
        "fallback_reason": _metadata_label(row.get("fallback_reason")),
        "calibration_revision": _metadata_label(row.get("calibration_revision")),
        "owned_cells": _optional_number(row.get("owned_cells")),
    }


def _forecast_warning(row):
    if type(row["current_breach"]) is not bool:
        raise ValueError("Expected a boolean breach flag in shadow-pilot metadata")
    return {
        "warning_id": _metadata_label(row["warning_id"]),
        "source": _metadata_label(row.get("source")),
        "current_breach": row["current_breach"],
        "eta_sec": _optional_number(row.get("eta_sec")),
        "peak_density": _optional_number(row.get("peak_density")),
        "origin_gate": _metadata_label(row.get("origin_gate")),
        "target_gate": _metadata_label(row.get("target_gate")),
        "divert_pct": _optional_number(row.get("divert_pct")),
    }


def _gate_advisory(row):
    return {
        "gate_id": _metadata_label(row["gate_id"]),
        "action": _metadata_label(row["action"]),
        "source": _metadata_label(row.get("source")),
        "rate": _optional_number(row.get("rate")),
        "downstream_density": _optional_number(row.get("downstream_density")),
    }


def extract_pilot_state(message):
    """Return only the fields consumed by the shadow-pilot event log."""
    if not isinstance(message, dict) or message.get("type") != "state_update":
        return None
    state = message["state"]
    observation = state["observation"]
    if observation.get("shadow_mode") is not True:
        raise ValueError("The local CrowdGuard server must be in shadow mode")
    covered_cells, coverage_sha256 = summarize_coverage_mask(observation.get("coverage"))
    cameras = sorted((_camera_status(camera) for camera in observation.get("cameras", [])),
                     key=lambda row: row["camera_id"])
    forecast_available = bool(state.get("predictions"))
    warnings = state.get("forecast_warnings", []) if forecast_available else []
    return {
        "observation": {
            "status": _metadata_label(observation["status"]),
            "source": _metadata_label(observation.get("source")),
            "source_id": _metadata_label(observation.get("source_id")),
            "fallback_reason": _metadata_label(observation.get("fallback_reason")),
            "calibration_revision": _metadata_label(observation.get("calibration_revision")),
            "captured_at": _optional_number(observation.get("captured_at")),
            "age_sec": _optional_number(observation.get("age_sec")),
            "observed_count": _optional_number(observation.get("observed_count")),
            "covered_cells": covered_cells,
            "coverage_sha256": coverage_sha256,
            "cameras": cameras,
        },
        "forecast_available": forecast_available,
        "forecast_source": _metadata_label(state.get("forecast_source")),
        "forecast_warnings": sorted((_forecast_warning(row) for row in warnings), key=lambda row: row["warning_id"]),
        "gate_advisories": sorted((_gate_advisory(row) for row in state.get("gate_advisories", [])
                                   if row.get("shadow") is True), key=lambda row: row["gate_id"]),
    }


def _event_signature(pilot_state):
    observation = {key: value for key, value in pilot_state["observation"].items()
                   if key not in {"age_sec", "captured_at", "observed_count"}}
    warnings = [{key: value for key, value in row.items() if key not in {"eta_sec", "peak_density"}}
                for row in pilot_state["forecast_warnings"]]
    gates = [{key: value for key, value in row.items() if key != "downstream_density"}
             for row in pilot_state["gate_advisories"]]
    return observation, pilot_state["forecast_available"], pilot_state["forecast_source"], warnings, gates


def record_pilot_events(output, *, port, duration, sample_interval_sec=None, heartbeat_interval_sec=None):
    for label, interval in (("sample", sample_interval_sec), ("heartbeat", heartbeat_interval_sec)):
        if interval is not None and (not finite_number(interval) or interval <= 0):
            raise ValueError(f"{label} interval must be finite and positive")
    count = 0
    previous = None
    last_capture_at = None
    with (output.open("x", encoding="utf-8", newline="\n") as stream,
          open_dashboard_websocket(port) as websocket):
        started_at = monotonic()
        last_written_at = started_at
        deadline = started_at + duration
        while (remaining := deadline - monotonic()) > 0:
            try:
                raw = websocket.recv(timeout=min(remaining, 1.0))
            except TimeoutError:
                continue
            received_at = monotonic()
            if received_at > deadline:
                break
            try:
                pilot_state = extract_pilot_state(json.loads(raw))
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError("Malformed CrowdGuard state update") from exc
            if pilot_state is None:
                continue
            signature = _event_signature(pilot_state)
            observation = pilot_state["observation"]
            capture_at = (observation["captured_at"] if observation["status"] == "fresh"
                          and observation["observed_count"] is not None and observation["covered_cells"] else None)
            since_last_row = received_at - last_written_at
            sample_due = (sample_interval_sec is not None and since_last_row >= sample_interval_sec
                          and capture_at is not None and capture_at != last_capture_at)
            heartbeat_due = heartbeat_interval_sec is not None and since_last_row >= heartbeat_interval_sec
            if signature == previous and not (sample_due or heartbeat_due):
                continue
            previous = signature
            last_capture_at = capture_at
            last_written_at = received_at
            event = {"recorded_at_unix_sec": time(), "elapsed_sec": received_at - started_at, **pilot_state}
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001, help="local CrowdGuard port (default: 8001)")
    parser.add_argument("--duration-sec", type=float, required=True, help="recording duration in seconds")
    parser.add_argument("--sample-interval-sec", type=float, help="also save fresh headcounts at this interval")
    parser.add_argument("--heartbeat-interval-sec", type=float, help="also save received status at this interval")
    parser.add_argument("--out", type=Path, required=True, help="new event JSONL file")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not finite_number(args.duration_sec) or args.duration_sec <= 0:
        parser.error("--duration-sec must be finite and positive")
    try:
        count = record_pilot_events(args.out, port=args.port, duration=args.duration_sec,
                                    sample_interval_sec=args.sample_interval_sec,
                                    heartbeat_interval_sec=args.heartbeat_interval_sec)
    except (OSError, ValueError, WebSocketException) as exc:
        parser.exit(1, f"Recording stopped. {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Recording interrupted. Any saved events remain in the output file.\n")
    if count:
        print(f"Saved {count} shadow-pilot event snapshots to {args.out}")
    else:
        print(f"No shadow-pilot snapshots received. Output is empty at {args.out}")


if __name__ == "__main__":
    main()
