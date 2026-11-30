"""Export venue tracking snapshots from a local CrowdGuard dashboard."""

import argparse
import json
from math import inf, isfinite, nextafter
from pathlib import Path
import socket
from time import monotonic

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect


def finite_number(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def extract_prediction(message, last_sequence):
    if not isinstance(message, dict) or message.get("type") != "state_update":
        return None
    state = message["state"]
    observation = state["observation"]
    if (observation.get("source") != "camera" or observation.get("source_id") != "multi-camera"
            or observation.get("status") != "fresh"):
        return None
    sequence = observation.get("sequence")
    if type(sequence) is not int or sequence < 0:
        raise ValueError("fresh registry state must include an aggregate sequence")
    if sequence <= last_sequence:
        return None

    camera_timestamps = {}
    for camera in observation["cameras"]:
        if camera["status"] != "fresh":
            continue
        camera_id, captured_at = camera["camera_id"], camera["captured_at"]
        if (not isinstance(camera_id, str) or not camera_id.strip()
                or camera_id in camera_timestamps or not finite_number(captured_at) or captured_at < 0):
            raise ValueError("fresh cameras must have unique IDs and valid capture timestamps")
        camera_timestamps[camera_id] = captured_at
    if not camera_timestamps:
        raise ValueError("fresh registry state must include a fresh camera")

    people = []
    for person in state["real_agents"]:
        camera_id, track_id, x, y = (person[field] for field in ("camera_id", "track_id", "x", "y"))
        if camera_id not in camera_timestamps or not finite_number(x) or not finite_number(y):
            raise ValueError("a prediction must have a fresh camera and finite floor coordinates")
        if track_id is not None and not (
            type(track_id) is int or (isinstance(track_id, str) and track_id.strip())
        ):
            raise ValueError("invalid track_id in fresh registry state")
        people.append({"camera_id": camera_id, "track_id": track_id, "x": x, "y": y})
    return sequence, {"camera_timestamps_sec": camera_timestamps, "people": people}


def record_predictions(output, *, port, duration):
    host = "127.0.0.1"
    written = 0
    last_sequence = -1
    last_timestamp = -inf
    first_received = None
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        # A preconnected loopback socket also prevents WebSocket redirects.
        with socket.create_connection((host, port), timeout=5) as transport:
            with connect(f"ws://{host}:{port}/ws", sock=transport, proxy=None,
                         legacy=False, open_timeout=5, close_timeout=2) as websocket:
                deadline = monotonic() + duration
                while (remaining := deadline - monotonic()) > 0:
                    try:
                        raw = websocket.recv(timeout=min(remaining, 1.0))
                    except TimeoutError:
                        continue
                    received = monotonic()
                    if received > deadline:
                        break
                    try:
                        result = extract_prediction(json.loads(raw), last_sequence)
                    except (KeyError, TypeError, AttributeError) as exc:
                        raise ValueError("malformed CrowdGuard state update") from exc
                    if result is None:
                        continue
                    last_sequence, prediction = result
                    if first_received is None:
                        first_received = received
                    timestamp = max(received - first_received, nextafter(last_timestamp, inf))
                    stream.write(json.dumps({"timestamp_sec": timestamp, **prediction}, allow_nan=False) + "\n")
                    last_timestamp = timestamp
                    written += 1
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001, help="local CrowdGuard port (default: 8001)")
    parser.add_argument("--duration-sec", type=float, required=True, help="recording duration in seconds")
    parser.add_argument("--out", type=Path, required=True, help="new prediction JSONL file")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not isfinite(args.duration_sec) or args.duration_sec <= 0:
        parser.error("--duration-sec must be finite and positive")
    try:
        written = record_predictions(args.out, port=args.port, duration=args.duration_sec)
    except (OSError, ValueError, WebSocketException) as exc:
        parser.exit(1, f"Recording stopped. {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Recording interrupted. Any saved snapshots remain in the output file.\n")
    if written:
        print(f"Saved {written} fresh fused snapshots to {args.out}")
    else:
        print(f"No fresh fused snapshots received. Output is empty at {args.out}")


if __name__ == "__main__":
    main()
