"""Save opted-in CrowdGuard scene descriptions to a new local JSONL file."""

import argparse
import json
from pathlib import Path
import sys
from time import monotonic

from websockets.exceptions import ConnectionClosedOK, WebSocketException

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.record_handoffs import finite_number, open_dashboard_websocket


def extract_scene_note(message):
    if not isinstance(message, dict) or message.get("type") != "vision_update":
        return None
    data = message.get("data")
    if not isinstance(data, dict):
        raise ValueError("Expected vision update data")
    if data.get("stream_status") != "streaming" or data.get("vlm_analysis") is None:
        return None
    scene = data["vlm_analysis"]
    if not isinstance(scene, dict):
        raise ValueError("Expected a scene description object")
    summary, camera_id, captured_at = (scene.get(key) for key in ("summary", "camera_id", "captured_at"))
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Expected nonempty scene description text")
    if not isinstance(camera_id, str) or not camera_id.strip() or "://" in camera_id:
        raise ValueError("Expected a camera label")
    if not finite_number(captured_at) or captured_at < 0:
        raise ValueError("Expected a finite nonnegative capture timestamp")
    return {"camera_id": camera_id, "captured_at_unix_sec": captured_at, "summary": summary,
            "machine_generated": True}


def record_scene_notes(output, *, port, duration):
    if not finite_number(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    seen = set()
    with (output.open("x", encoding="utf-8", newline="\n") as stream,
          open_dashboard_websocket(port) as websocket):
        deadline = monotonic() + duration
        while (remaining := deadline - monotonic()) > 0:
            try:
                raw = websocket.recv(timeout=min(remaining, 1.0))
            except TimeoutError:
                continue
            except ConnectionClosedOK:
                break
            if monotonic() > deadline:
                break
            note = extract_scene_note(json.loads(raw))
            if note is None:
                continue
            key = note["camera_id"], note["captured_at_unix_sec"]
            if key in seen:
                continue
            stream.write(json.dumps(note, allow_nan=False) + "\n")
            seen.add(key)
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001, help="local CrowdGuard port (default: 8001)")
    parser.add_argument("--duration-sec", type=float, required=True, help="recording duration in seconds")
    parser.add_argument("--out", type=Path, required=True, help="new scene notes JSONL file")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        count = record_scene_notes(args.out, port=args.port, duration=args.duration_sec)
    except (OSError, ValueError, WebSocketException) as exc:
        parser.exit(1, f"Scene notes recording stopped. {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Recording interrupted. Any saved notes remain in the output file.\n")
    print(f"Saved {count} machine-generated scene notes to {args.out}")


if __name__ == "__main__":
    main()
