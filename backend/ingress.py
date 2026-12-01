"""
Arrival Model — turns real pedestrian sensor curves into gate ingress rates.

The forecaster needs to know how many people are still *coming*, not just how
the people already inside will disperse. This module supplies that term from
measured data rather than a hand-drawn bell curve.

Curves come from the City of Melbourne Pedestrian Counting System (CC BY 4.0),
reduced to three venue zone archetypes by `scripts/build_arrival_profiles.py`.
Each curve is 24 normalised hourly weights summing to 1.0, so it scales to any
attendance figure.

Typical use:

    model = ArrivalModel(archetype="gate", attendance=30_000, start_hour=16.0)
    model.rate_at(0.0)      # people/sec arriving at sim t=0 (16:00)
    model.arrivals_in(0.0, 60.0)   # expected arrivals over the next minute
"""

import json
import os
from math import isfinite
from pathlib import Path
from typing import List, Optional

from .rng import Rng

_PROFILE_PATH = os.path.join(os.path.dirname(__file__), "data", "arrival_profiles.json")

# Used when the profile file is missing so the simulation still runs. Flat curve.
_FALLBACK_CURVE = [1.0 / 24.0] * 24


def parse_gate_count_windows(data, gate_ids):
    """Validate independently counted inward crossings for named venue gates."""
    if not isinstance(data, list):
        raise ValueError("gate counts must be a JSON list of manually counted windows")
    known = set(gate_ids)
    rows = []
    seen = set()
    for row in data:
        if not isinstance(row, dict) or not {"gate_id", "start_sec", "end_sec", "count"} <= row.keys():
            raise ValueError("each gate count requires gate_id, start_sec, end_sec and count")
        gate_id, start, end, count = (row[key] for key in ("gate_id", "start_sec", "end_sec", "count"))
        if not isinstance(gate_id, str) or gate_id not in known:
            raise ValueError(f"gate count references an unknown gate: {gate_id!r}")
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not 0 <= start < end < float("inf") or type(count) is not int or count < 0):
            raise ValueError("gate counts need ordered finite nonnegative times and a nonnegative integer count")
        start, end = float(start), float(end)
        if start >= end:
            raise ValueError("gate times must define a representable window in seconds")
        window = gate_id, start, end
        if window in seen:
            raise ValueError(f"duplicate gate count window for {gate_id}")
        seen.add(window)
        rows.append({"gate_id": gate_id, "count": count, "start_sec": start, "end_sec": end})
    return tuple(rows)


class MeasuredGateArrivals:
    """Expected arrivals per gate for explicitly measured time intervals."""

    def __init__(self, source, intervals):
        if not isinstance(source, str) or not source.strip():
            raise ValueError("a measured profile needs a named data source")
        self.source = source
        self.intervals = {}
        for gate_id, rows in intervals.items():
            if not isinstance(gate_id, str) or not gate_id.strip():
                raise ValueError("arrival gate IDs must be nonempty strings")
            periods = []
            for row in rows:
                start, end = float(row["start_sec"]), float(row["end_sec"])
                count = row["count"]
                if (not isfinite(start) or not isfinite(end) or not 0 <= start < end
                        or type(count) is not int or count < 0):
                    raise ValueError("arrival intervals need nonnegative counts and ordered finite times")
                rate = count / (end - start)
                if not isfinite(rate):
                    raise ValueError("arrival interval rate must be finite")
                periods.append((start, end, rate))
            periods.sort()
            if not periods or any(a[1] > b[0] for a, b in zip(periods, periods[1:])):
                raise ValueError("each measured gate needs nonoverlapping intervals")
            self.intervals[gate_id] = tuple(periods)
        if not self.intervals:
            raise ValueError("a measured profile needs at least one gate")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["source"], data["gates"])

    @property
    def gate_ids(self) -> tuple[str, ...]:
        return tuple(self.intervals)

    def expected_by_gate(self, start_sec: float, duration_sec: float) -> dict[str, float]:
        """Integrate the rate; only the supplied time windows contribute."""
        end_sec = start_sec + duration_sec
        return {
            gate_id: sum(
                rate * max(0.0, min(end_sec, end) - max(start_sec, start))
                for start, end, rate in periods
            )
            for gate_id, periods in self.intervals.items()
        }

    def expected_for_complete_window(self, gate_id: str, start_sec: float, end_sec: float) -> float | None:
        """Return an expectation for scoring only when training covers the whole window."""
        cursor, expected = start_sec, 0.0
        for left, right, rate in self.intervals.get(gate_id, ()):
            if right <= cursor:
                continue
            if left > cursor:
                break
            stop = min(right, end_sec)
            expected += rate * (stop - cursor)
            if stop == end_sec:
                return expected
            cursor = stop
        return None

    def describe(self) -> dict:
        return {"source": self.source, "profile_type": "measured_per_gate",
                "gate_ids": list(self.intervals)}


class ArrivalModel:
    """
    Maps simulation time onto a real-world hourly arrival curve.

    Args:
        archetype:  "gate", "concourse" or "food" — which sensor profile to use.
        attendance: total people expected across the whole 24h curve.
        start_hour: wall-clock hour the simulation begins at (16.0 = 16:00).
        weekend:    use the weekend curve instead of the weekday one.
        scale:      multiplier for tuning intensity without touching attendance.
    """

    def __init__(
        self,
        archetype: str = "gate",
        attendance: int = 30_000,
        start_hour: float = 16.0,
        weekend: bool = False,
        scale: float = 1.0,
        profile_path: Optional[str] = None,
        rng: Optional[Rng] = None,
    ):
        self.archetype = archetype
        self.attendance = attendance
        self.start_hour = start_hour
        self.weekend = weekend
        self.scale = scale

        # Arrival randomness lives on a derived substream so that later work
        # (Poisson arrivals) does not shift the physics draws.
        self.rng = rng or Rng()
        self.curve, self.meta = self._load_curve(profile_path or _PROFILE_PATH)
        # Expected arrivals accumulated but not yet drawn, so a rate below one
        # person per tick still produces people. Retained from the deterministic
        # implementation, where it converted a fractional expectation into whole
        # people; with Poisson sampling it is now redundant for that purpose but
        # still records the residual for diagnostics.
        self._carry = 0.0

    def _load_curve(self, path: str):
        """Load the 24-value curve for this archetype, falling back to flat."""
        try:
            with open(path) as f:
                data = json.load(f)
            entry = data["archetypes"][self.archetype]
            curve = entry["weekend" if self.weekend else "weekday"]
            meta = {
                "source": data.get("source", "unknown"),
                "sensor_id": entry.get("sensor_id"),
                "days_observed": entry.get("days_observed"),
                "peak_hour": entry.get("peak_hour_weekday"),
            }
            return list(curve), meta
        except (OSError, KeyError, json.JSONDecodeError):
            return list(_FALLBACK_CURVE), {"source": "fallback (flat curve)"}

    def hour_at(self, sim_time_sec: float) -> float:
        """Wall-clock hour (0-24, fractional) corresponding to a sim timestamp."""
        return (self.start_hour + sim_time_sec / 3600.0) % 24.0

    def rate_at(self, sim_time_sec: float) -> float:
        """
        Arrivals per second at the given simulation time.

        The hourly curve is linearly interpolated so the rate ramps smoothly
        instead of stepping at each hour boundary.
        """
        hour = self.hour_at(sim_time_sec)
        lo = int(hour) % 24
        hi = (lo + 1) % 24
        frac = hour - int(hour)

        share = self.curve[lo] * (1.0 - frac) + self.curve[hi] * frac
        people_this_hour = share * self.attendance * self.scale
        return people_this_hour / 3600.0

    def arrivals_in(self, sim_time_sec: float, duration_sec: float) -> float:
        """Expected (fractional) arrivals over a window starting at sim_time_sec."""
        return self.rate_at(sim_time_sec) * duration_sec

    def draw_arrivals(self, sim_time_sec: float, duration_sec: float) -> int:
        """
        People arriving in a window, drawn from a Poisson process.

        Why Poisson rather than a deterministic accumulator: pedestrian arrivals are
        a counting process with variance equal to the mean. The previous
        implementation carried a fractional remainder and emitted `floor(carry)`, so
        given the same configuration it produced *exactly* the same sequence every
        time and had zero variance. That is not a small statistical nicety - it makes
        arrival surges structurally impossible, and surges are what actually create
        bottlenecks. A simulator that cannot generate a surge cannot be used to test
        whether the forecast would have predicted one. It also understated every
        queueing statistic, because real crowds bunch up and an evenly-spaced stream
        never does.

        Poisson keeps the same expectation - `E[N] = rate * duration` - so attendance
        totals and the arrival curve are unchanged; only the dispersion is added.
        Draws come from the seeded generator, so a run is still exactly reproducible.

        The integral uses the rate at the start of the window (left-endpoint
        rectangle). At the tick granularity used here (0.5 s against an hourly curve)
        the error is well under 0.1%.
        """
        expected = self.arrivals_in(sim_time_sec, duration_sec)
        if expected <= 0.0:
            return 0
        # Record the expectation for diagnostics; not used to produce the count.
        self._carry = expected
        return int(self.rng.gen.poisson(expected))

    def describe(self) -> dict:
        """Summary for the API/dashboard so the data source is visible in the UI."""
        return {
            "archetype": self.archetype,
            "attendance": self.attendance,
            "start_hour": self.start_hour,
            "weekend": self.weekend,
            "scale": self.scale,
            **self.meta,
        }
