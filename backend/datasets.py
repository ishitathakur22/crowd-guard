"""Load canonical OpenTraj frame/id/x/y CSV exports with scene metadata."""

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrajectoryScene:
    scene_id: str
    split: str
    fps: float
    bounds: tuple[float, float, float, float]
    exits: tuple[tuple[float, float], ...]
    walls: tuple[tuple[int, int], ...]
    frames: dict[int, dict[int, tuple[float, float]]]
    exit_frames: dict[int, int] | None
    contacts_measured: bool
    fingerprint: str
    source: str
    capture_group: str | None = None

    @property
    def grid_size(self) -> tuple[int, int]:
        x_min, y_min, x_max, y_max = self.bounds
        return math.ceil(x_max - x_min), math.ceil(y_max - y_min)


def _point(values, size):
    if not isinstance(values, list) or len(values) != size:
        raise ValueError(f"expected {size} coordinates")
    result = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in result):
        raise ValueError("coordinates must be finite")
    return result


def _within(point, bounds):
    x, y = point
    x_min, y_min, x_max, y_max = bounds
    return x_min <= x <= x_max and y_min <= y <= y_max


def _read_frames(path, bounds):
    frames = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"frame", "id", "x", "y"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: CSV requires frame,id,x,y columns")
        for row in reader:
            try:
                frame, person = int(row["frame"]), int(row["id"])
                point = (float(row["x"]), float(row["y"]))
                if frame < 0 or not _within(point, bounds):
                    raise ValueError("frame or coordinates outside scene bounds")
                people = frames.setdefault(frame, {})
                if person in people:
                    raise ValueError("duplicate frame/id")
                people[person] = point
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    if not frames:
        raise ValueError(f"{path}: empty trajectory")
    return frames


def _read_exits(path, frames):
    if path is None:
        return None
    events = {}
    last_observed = {}
    for frame in sorted(frames):
        last_observed.update(dict.fromkeys(frames[frame], frame))
    upper = max(frames)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"frame", "id"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: exit CSV requires frame,id columns")
        for row in reader:
            try:
                frame, person = int(row["frame"]), int(row["id"])
                if (person in events or person not in last_observed
                        or not last_observed[person] <= frame <= upper):
                    raise ValueError("exit must occur at or after that person's last sample")
                events[person] = frame
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    return events


def _fingerprint(spec, paths):
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
    for path in paths:
        file_digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(65536), b""):
                file_digest.update(chunk)
        digest.update(file_digest.digest())
    return digest.hexdigest()


def _trajectory_key(fps, frames):
    """Identify the same parsed observations regardless of CSV row order."""
    digest = hashlib.sha256(repr(fps).encode())
    for frame, observations in sorted(frames.items()):
        points = [(person, (x + 0.0, y + 0.0)) for person, (x, y) in sorted(observations.items())]
        digest.update(repr((frame, points)).encode())
    return digest.hexdigest()


def load_trajectory_scenes(manifest: str | Path) -> list[TrajectoryScene]:
    """Resolve relative data paths beside a metre-space, scene-split manifest.

    Coordinates in both trajectories and exits use the manifest bounds' coordinate
    frame. Optional wall_cells use integer one-metre cell indices from bounds' lower
    corner. Frame numbers may start anywhere and must use the declared effective fps.
    Declare the same capture_group for scenes cut from the same underlying recording.
    """
    manifest = Path(manifest).resolve()
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("units") != "metres":
        raise ValueError("manifest must declare units as 'metres'")
    if not isinstance(data.get("scenes"), list) or not data["scenes"]:
        raise ValueError("manifest must contain a nonempty scenes list")

    scenes = []
    ids = set()
    files = set()
    trajectory_splits = {}
    group_splits = {}
    for spec in data["scenes"]:
        try:
            scene_id = spec["id"]
            if not isinstance(scene_id, str) or not scene_id.strip() or scene_id in ids:
                raise ValueError("scene IDs must be unique nonempty strings")
            split = spec["split"]
            if split not in ("train", "test"):
                raise ValueError("split must be 'train' or 'test'")
            source = spec["source"]
            if not isinstance(source, str) or not source.strip():
                raise ValueError("source must identify the dataset and scene")
            capture_group = spec.get("capture_group")
            if capture_group is not None:
                if not isinstance(capture_group, str) or not capture_group.strip():
                    raise ValueError("capture_group must identify a recording or venue")
                capture_group = capture_group.strip()
                if group_splits.setdefault(capture_group, split) != split:
                    raise ValueError(f"capture_group {capture_group!r} spans train and held-out scenes")
            fps = float(spec["fps"])
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("fps must be positive and finite")
            bounds = _point(spec["bounds"], 4)
            width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
            if not all(math.isfinite(size) and size > 0 for size in (width, height)):
                raise ValueError("scene bounds must have positive finite width and height")
            exits = tuple(_point(point, 2) for point in spec["exits"])
            if any(not _within(point, bounds) for point in exits):
                raise ValueError("exit is outside scene bounds")
            walls = tuple(_point(point, 2) for point in spec.get("wall_cells", ()))
            if any(x != int(x) or y != int(y)
                   or not (0 <= x < math.ceil(width) and 0 <= y < math.ceil(height))
                   for x, y in walls):
                raise ValueError("wall cells must be integer indices within the scene")
            walls = tuple((int(x), int(y)) for x, y in walls)
            contacts_measured = spec.get("contacts_measured", False)
            if not isinstance(contacts_measured, bool):
                raise ValueError("contacts_measured must be a boolean")
            path = (manifest.parent / spec["trajectories"]).resolve()
            if path in files:
                raise ValueError("a trajectory file may only be assigned to one scene")
            event_path = ((manifest.parent / spec["exit_events"]).resolve()
                          if "exit_events" in spec else None)
            if event_path is not None and not exits:
                raise ValueError("exit events require mapped exit locations")
            frames = _read_frames(path, bounds)
            trajectory_key = _trajectory_key(fps, frames)
            if trajectory_splits.setdefault(trajectory_key, split) != split:
                raise ValueError("duplicate trajectory observations span train and held-out scenes")
            events = _read_exits(event_path, frames)
            paths = (path,) if event_path is None else (path, event_path)
            scenes.append(TrajectoryScene(
                scene_id=scene_id,
                split=split,
                fps=fps,
                bounds=bounds,
                exits=exits,
                walls=walls,
                frames=frames,
                exit_frames=events,
                contacts_measured=contacts_measured,
                fingerprint=_fingerprint(spec, paths),
                source=source,
                capture_group=capture_group,
            ))
            files.add(path)
            ids.add(scene_id)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{manifest}: invalid scene {spec!r}: {exc}") from exc
    return scenes
