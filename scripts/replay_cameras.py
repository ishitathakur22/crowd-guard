"""Replay calibrated camera observation exports into a local registry dashboard."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from heapq import merge
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.observations import ObservationFrame, ObservationPerson
from backend.venue import VenueLayout
from backend.vision.calibration import CameraCalibration
from backend.vision.registry import CameraRegistry
from scripts.eval_venue import load_frames
from scripts.publish_camera import ObservationPublisher, REQUEST_TIMEOUT_SEC


@dataclass(frozen=True)
class ReplayStream:
    calibration: CameraCalibration
    frames: tuple[tuple[float, tuple[ObservationPerson, ...]], ...]
    end_sec: float

    def events(self):
        camera_id = self.calibration.camera_id
        for sequence, (stamp, people) in enumerate(self.frames, start=1):
            yield stamp, camera_id, sequence, people
        yield self.end_sec, camera_id, len(self.frames) + 1, None


def load_replay(venue_path, registry_path, manifest_path):
    venue = VenueLayout.load(venue_path)
    grid_size = venue.width, venue.height
    registry = CameraRegistry.load(registry_path, grid_size)
    paths = json.loads(registry_path.read_text(encoding="utf-8-sig"))["cameras"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    inputs = manifest.get("streams") if isinstance(manifest, dict) else None
    if not isinstance(inputs, dict) or not inputs or inputs.keys() - set(registry.camera_ids):
        raise ValueError("Replay manifest needs a nonempty streams object keyed by registered camera ID")

    streams = []
    for entry, name in zip(registry.status(), paths, strict=True):
        camera_id = entry["camera_id"]
        if camera_id not in inputs:
            continue
        spec = inputs[camera_id]
        observations = spec.get("observations") if isinstance(spec, dict) else None
        offset = spec.get("offset_sec") if isinstance(spec, dict) else None
        if (not isinstance(observations, str) or not observations.strip()
                or type(offset) not in (float, int) or not isfinite(offset)):
            raise ValueError(f"Replay stream {camera_id!r} needs an observations path and finite offset_sec")

        calibration = registry.matching_calibration(camera_id, entry["frame_size"])
        raw_calibration = (registry_path.parent / name).read_bytes()
        verified = CameraCalibration.from_data(json.loads(raw_calibration), grid_size)
        if verified is None or verified.revision != calibration.revision:
            raise ValueError("Camera registry or calibration changed during replay preflight")

        path = manifest_path.parent / observations
        provenance = {}
        frames = load_frames(path, expected_camera=camera_id, provenance=provenance,
                             expected_calibration_sha256=sha256(raw_calibration).hexdigest())
        video_hash = provenance["video_sha256"]
        if not provenance["calibration_verified"] or not isinstance(video_hash, str) or not re.fullmatch(
            r"[0-9a-f]{64}", video_hash
        ):
            raise ValueError(f"{path} needs its matching camera calibration fingerprint and a video fingerprint")

        aligned = []
        for stamp, people in frames.items():
            shifted = stamp + offset
            if not isfinite(shifted) or (aligned and shifted <= aligned[-1][0]):
                raise ValueError(f"{path} has invalid times after applying its offset")
            if len(people) > 10_000 or any(
                type(p.x) not in (float, int) or type(p.y) not in (float, int)
                or type(p.confidence) not in (float, int) or not 0 <= p.confidence <= 1
                or not calibration.contains(p.x, p.y)
                for p in people
            ):
                raise ValueError(f"{path} has detections unsuitable for ingestion at {stamp}s")
            aligned.append((shifted, people))
        # Leave the final frame visible through its last interval, capped for sparse clips.
        tail = min(0.5, aligned[-1][0] - aligned[-2][0]) if len(aligned) > 1 else 0.5
        end_sec = aligned[-1][0] + tail
        if not isfinite(end_sec) or end_sec <= aligned[-1][0]:
            raise ValueError(f"{path} has no representable end time after applying its offset")
        streams.append(ReplayStream(calibration, tuple(aligned), end_sec))
    if not isfinite(max(stream.end_sec for stream in streams) - min(stream.frames[0][0] for stream in streams)):
        raise ValueError("The aligned replay duration must be finite")
    return registry, tuple(streams)


def verify_server(server, registry, opener):
    try:
        with opener.open(f"{server}/api/vision/status", timeout=REQUEST_TIMEOUT_SEC) as response:
            status = json.load(response)
    except (OSError, ValueError) as exc:
        raise RuntimeError("Could not read vision status from the local replay server") from exc
    if not isinstance(status, dict) or status.get("mode") != "external":
        raise ValueError("Start a local CrowdGuard server in camera registry mode before replaying")
    keys = ("camera_id", "calibration_revision")
    expected = [tuple(camera[key] for key in keys) for camera in registry.status()]
    try:
        cameras = status["cameras"]
        actual = [tuple(camera[key] for key in keys) for camera in cameras]
        idle = all(camera["observation"]["status"] == "unavailable" for camera in cameras)
    except (KeyError, TypeError) as exc:
        raise ValueError("The local replay server returned incomplete camera status") from exc
    if expected != actual:
        raise ValueError("The server and replay need the same camera registry and calibration revisions")
    if not idle:
        raise ValueError("Use a dedicated replay server without active or stale camera sessions")


def replay(venue_path, registry_path, manifest_path, *, port, token):
    registry, streams = load_replay(venue_path, registry_path, manifest_path)
    server = f"http://127.0.0.1:{port}"
    publishers = {
        stream.calibration.camera_id: ObservationPublisher(server, token, stream.calibration) for stream in streams
    }
    begin = min(stream.frames[0][0] for stream in streams)
    timeline = merge(*(stream.events() for stream in streams), key=lambda event: event[0])
    sessions = {camera_id: f"replay-{uuid4().hex}" for camera_id in publishers}
    published = 0
    with ExitStack() as cleanup:
        for publisher in publishers.values():
            cleanup.callback(publisher.close)
        verify_server(server, registry, next(iter(publishers.values())).opener)
        wall_start, monotonic_start = time.time(), time.monotonic()
        print(f"Replay start {wall_start:.6f} Unix seconds at aligned time {begin:.6f} s", flush=True)
        for aligned_time, camera_id, sequence, people in timeline:
            offset = aligned_time - begin
            scheduled = monotonic_start + offset
            delay = scheduled - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            publisher = publishers[camera_id]
            if people is None:
                publisher.close()
                continue
            calibration = publisher.calibration
            publisher.publish(ObservationFrame(
                source="camera", camera_id=camera_id, session_id=sessions[camera_id], sequence=sequence,
                captured_at=wall_start + offset, received_at=time.monotonic(), people=people,
                calibration_revision=calibration.revision, coverage=calibration.coverage,
                capture_monotonic=scheduled,
            ))
            published += 1
    return published


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venue", required=True, type=Path, help="venue layout JSON")
    parser.add_argument("--registry", required=True, type=Path, help="camera registry JSON")
    parser.add_argument("--manifest", required=True, type=Path, help="replay stream manifest JSON")
    parser.add_argument("--port", type=int, default=8001, help="loopback dashboard port (default: 8001)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        count = replay(args.venue, args.registry, args.manifest, port=args.port,
                       token=os.environ.get("CROWDGUARD_VISION_TOKEN"))
    except (KeyError, OSError, OverflowError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f"Replay stopped. {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Replay interrupted.\n")
    print(f"Published {count} calibrated frames to the local dashboard")


if __name__ == "__main__":
    main()
