"""Per-camera observation contract shared by ingestion and the engine."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite

import numpy as np

from .publisher_health import PublisherDepthHealth


@dataclass(frozen=True)
class ObservationPerson:
    x: float
    y: float
    track_id: int | str | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class ObservationFrame:
    source: str
    camera_id: str
    session_id: str
    sequence: int
    captured_at: float
    received_at: float
    people: tuple[ObservationPerson, ...]
    calibration_revision: str | None = None
    coverage: tuple[tuple[float, float], ...] | None = None
    capture_monotonic: float | None = None
    metric_depth: PublisherDepthHealth | None = None

    def __post_init__(self):
        if self.source not in {"camera", "replay"}:
            raise ValueError("observation source must be camera or replay")
        if not self.camera_id or not self.session_id or self.sequence < 0:
            raise ValueError("an observation needs a camera, session and nonnegative sequence")
        for timestamp in (self.captured_at, self.received_at, self.capture_monotonic):
            if timestamp is not None and not isfinite(timestamp):
                raise ValueError("observation timestamps must be finite")
        object.__setattr__(self, "people", tuple(self.people))
        if self.coverage is not None:
            vertices = tuple((float(x), float(y)) for x, y in self.coverage)
            if len(vertices) < 3 or not all(isfinite(v) for point in vertices for v in point):
                raise ValueError("coverage needs at least three finite vertices")
            object.__setattr__(self, "coverage", vertices)

    def age(self, now_monotonic: float) -> float:
        timestamp = self.received_at
        if self.capture_monotonic is not None:
            timestamp = min(timestamp, self.capture_monotonic)
        return max(0.0, now_monotonic - timestamp)


def rasterize_coverage(coverage, width: int, height: int) -> np.ndarray:
    """Select grid cells whose centres are inside the measured polygon."""
    y, x = np.ogrid[0.5:height:1.0, 0.5:width:1.0]
    return coverage_contains(coverage, x, y)


def coverage_contains(coverage, x, y) -> np.ndarray:
    """Test positions against the measured polygon, including its boundary."""
    inside = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    on_boundary = np.zeros_like(inside)
    if coverage is None:
        return inside
    for (ax, ay), (bx, by) in zip(coverage, (*coverage[1:], coverage[0])):
        dx, dy = bx - ax, by - ay
        if not (dx or dy):
            continue
        if dy:
            crosses = (ay > y) != (by > y)
            inside ^= crosses & (x < ax + (y - ay) * dx / dy)
        on_boundary |= (
            (np.abs((x - ax) * dy - (y - ay) * dx) < 1e-9)
            & (min(ax, bx) <= x) & (x <= max(ax, bx))
            & (min(ay, by) <= y) & (y <= max(ay, by))
        )
    return inside | on_boundary


def covered_people(people, coverage):
    """Yield valid floor positions, counting a stable track once per frame."""
    height, width = coverage.shape
    seen = set()
    for person in people:
        if not (0 <= person.x < width and 0 <= person.y < height):
            continue
        if not coverage[int(person.y), int(person.x)]:
            continue
        if person.track_id is not None:
            if person.track_id in seen:
                continue
            seen.add(person.track_id)
        yield person


def summarize_coverage_mask(mask):
    """Return the covered cell count and canonical fingerprint of a JSON mask."""
    if mask is None:
        return None, None
    if not isinstance(mask, list) or not all(
        isinstance(row, list) and all(type(cell) is bool for cell in row) for row in mask
    ):
        raise ValueError("Expected a boolean coverage grid")
    fingerprint = sha256(json.dumps(mask, separators=(",", ":")).encode("ascii")).hexdigest()
    return sum(sum(row) for row in mask), fingerprint


def namespaced_track_id(frame: ObservationFrame, track_id: int | str) -> str:
    """Keep camera-local tracker IDs distinct across cameras and sessions."""
    return json.dumps((frame.camera_id, frame.session_id, track_id), separators=(",", ":"))
