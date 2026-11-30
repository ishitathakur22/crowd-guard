"""Measured venue geometry in one-metre grid cells."""

import json
from dataclasses import dataclass
from math import ceil, hypot, isfinite
from pathlib import Path

from .models import CellType


GATE_COVERAGE_MARGIN_M = 0.5
GATE_COVERAGE_SPACING_M = 0.5


def _point(raw):
    x, y = map(float, raw)
    if not (isfinite(x) and isfinite(y)):
        raise ValueError("venue points must be finite")
    return x, y


@dataclass(frozen=True)
class VenueGate:
    gate_id: str
    position: tuple[float, float]
    line: tuple[tuple[float, float], tuple[float, float]]
    inward: tuple[float, float]

    def crossing_check_points(self, grid_size):
        """Sample the counting line and parallel bands half a metre to either side."""
        (ax, ay), (bx, by) = self.line
        width, height = grid_size
        if not all(0 <= x < width and 0 <= y < height for x, y in self.line):
            return ()
        dx, dy = bx - ax, by - ay
        length = hypot(dx, dy)
        nx, ny = -dy / length * GATE_COVERAGE_MARGIN_M, dx / length * GATE_COVERAGE_MARGIN_M
        if not all(0 <= x + side * nx < width and 0 <= y + side * ny < height
                   for x, y in self.line for side in (-1, 1)):
            return ()
        segments = max(1, ceil(length / GATE_COVERAGE_SPACING_M))
        return tuple(
            (ax + dx * index / segments + side * nx, ay + dy * index / segments + side * ny)
            for index in range(segments + 1) for side in (-1, 0, 1)
        )

    def inward_crossing_fraction(self, before, after) -> float | None:
        """Return progress along the track segment at an inward crossing."""
        (x, y), (end_x, end_y) = self.line
        dx, dy = end_x - x, end_y - y
        sign = 1 if dx * self.inward[1] - dy * self.inward[0] > 0 else -1
        first = sign * (dx * (before[1] - y) - dy * (before[0] - x))
        second = sign * (dx * (after[1] - y) - dy * (after[0] - x))
        if not first < 0 <= second:
            return None
        weight = -first / (second - first)
        x_at_crossing = before[0] + weight * (after[0] - before[0])
        y_at_crossing = before[1] + weight * (after[1] - before[1])
        distance = (x_at_crossing - x) * dx + (y_at_crossing - y) * dy
        return weight if 0 <= distance <= dx * dx + dy * dy else None


@dataclass(frozen=True)
class VenueLayout:
    width: int
    height: int
    origin_m: tuple[float, float]
    walls: tuple[tuple[int, int], ...]
    gates: tuple[VenueGate, ...]
    exits: tuple[tuple[float, float], ...]
    concessions: tuple[tuple[float, float], ...]

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data):
        width, height = data["width"], data["height"]
        if type(width) is not int or type(height) is not int or min(width, height) < 2:
            raise ValueError("venue needs integer width and height of at least two cells")
        if data.get("cell_size_m", 1) != 1:
            raise ValueError("the physics and density model require one-metre cells")

        def in_grid(raw):
            x, y = _point(raw)
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"point outside venue grid: {(x, y)}")
            return x, y

        walls = []
        for raw in data.get("walls", []):
            x, y = in_grid(raw)
            if x != int(x) or y != int(y):
                raise ValueError("walls identify whole cells")
            walls.append((int(x), int(y)))

        gates = []
        for entry in data["gates"]:
            start, end = map(_point, entry["line"])
            ix, iy = _point(entry["inward"])
            length = hypot(ix, iy)
            position = in_grid(entry["position"])
            side = (end[0] - start[0]) * iy - (end[1] - start[1]) * ix
            if start == end or not length or abs(side) < 1e-9:
                raise ValueError("gate line needs a nonparallel inward direction")
            if not isinstance(entry["id"], str) or not entry["id"].strip():
                raise ValueError("gate ID must be a nonempty string")
            gates.append(VenueGate(entry["id"], position, (start, end), (ix / length, iy / length)))
        exits = tuple(map(in_grid, data["exits"]))
        concessions = tuple(map(in_grid, data.get("concessions", [])))
        if not gates or not exits or len({gate.gate_id for gate in gates}) != len(gates):
            raise ValueError("venue needs uniquely named gates and at least one exit")
        cells = [(int(x), int(y)) for x, y in [*(gate.position for gate in gates), *exits, *concessions]]
        if len(set(cells) | set(walls)) != len(cells) + len(set(walls)):
            raise ValueError("gates, exits and concessions must occupy distinct free cells")
        return cls(width, height, _point(data.get("origin_m", (0, 0))), tuple(walls),
                   tuple(gates), exits, concessions)

    def world_to_grid(self, position):
        x, y = _point(position)
        return x - self.origin_m[0], y - self.origin_m[1]

    def grid(self):
        grid = [[CellType.EMPTY.value] * self.width for _ in range(self.height)]
        for x, y in self.walls:
            grid[y][x] = CellType.WALL.value
        for cell_type, points in (
            (CellType.GATE, (gate.position for gate in self.gates)),
            (CellType.EXIT, self.exits),
            (CellType.CONCESSION, self.concessions),
        ):
            for x, y in points:
                grid[int(y)][int(x)] = cell_type.value
        return grid
