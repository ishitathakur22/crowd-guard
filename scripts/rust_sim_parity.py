"""Record or compare deterministic CrowdGuard snapshots for the Rust kernel cutover."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.observations import ObservationFrame, ObservationPerson
from backend.rust_sim import LIBRARY_ENV
from backend.simulation import SimulationEngine
from backend.venue import VenueLayout


FIXTURE = ROOT / "tests" / "fixtures" / "rust_sim_replay.json"


def capture(fixture, library=None):
    if fixture["schema"] != 1:
        raise ValueError("Expected CrowdGuard Rust replay fixture schema 1")
    result = {}
    with patch.dict(os.environ):
        if library is None:
            os.environ.pop(LIBRARY_ENV, None)
        else:
            os.environ[LIBRARY_ENV] = str(Path(library).resolve(strict=True))
        for scenario in fixture["scenarios"]:
            result[scenario["name"]] = capture_scenario(scenario)
    return result


def capture_scenario(scenario):
    clock = SimpleNamespace(now=100.0)
    clock.monotonic = lambda: clock.now
    clock.time = lambda: clock.now + 1_700_000_000
    with patch("backend.simulation.time", clock), patch("backend.density.time", clock), patch("backend.autopilot.time", clock):
        venue = VenueLayout.from_dict(scenario["venue"]) if "venue" in scenario else None
        engine = SimulationEngine(venue=venue, seed=scenario["seed"], observation_max_age_sec=1)
        engine.autopilot.enabled = False
        engine.auto_ingress = False
        engine.prediction_interval = 4
        engine.prediction_engine.horizon_minutes = 0.05
        engine.prediction_engine.snapshot_interval_sec = 0.5
        if scenario.get("camera_priority"):
            engine.configure_camera_priority(tuple(scenario["camera_priority"]))
        if scenario["prefill"]:
            engine.spawn_agents(scenario["prefill"])

        ticks, durations = [], []
        for tick in range(scenario["ticks"]):
            clock.now = 100.0 + 0.5 * tick
            for command in scenario.get("gate_commands", ()):
                if command["tick"] == tick:
                    if not engine.actuate_gate(command["gate_id"], command["action"], command["rate"]):
                        raise ValueError(f"Fixture gate command was rejected at tick {tick}")
            for observation in scenario.get("observations", ()):
                if observation["tick"] == tick:
                    camera = observation["camera_id"]
                    frame = ObservationFrame(
                        "camera", camera, f"fixture-{camera}", observation["sequence"], clock.time(),
                        clock.now, tuple(ObservationPerson(*person) for person in observation["people"]),
                        calibration_revision="fixture", coverage=scenario["camera_coverage"][camera],
                    )
                    if not engine.ingest_multi_observation(frame):
                        raise ValueError(f"Fixture observation was rejected at tick {tick}")

            start = perf_counter()
            engine.update()
            durations.append((perf_counter() - start) * 1000)
            state, heatmap = engine.get_snapshot_pair()
            # UUIDs identify alert instances and are intentionally random across runs.
            state = {**state, "alerts": [{k: v for k, v in alert.items() if k != "alert_id"}
                                        for alert in state["alerts"]]}
            ticks.append({"state": state, "heatmap": heatmap})

    return {"snapshots": ticks, "median_tick_ms": round(median(durations), 3)}


def parity(reference, candidate):
    if reference.keys() != candidate.keys():
        raise AssertionError("The simulation scenarios differ")
    summary = {}
    for name, expected in reference.items():
        actual = candidate[name]
        if len(expected["snapshots"]) != len(actual["snapshots"]):
            raise AssertionError(f"{name}: number of simulation ticks differs")
        for tick, (left, right) in enumerate(zip(expected["snapshots"], actual["snapshots"], strict=True), 1):
            for section in ("state", "heatmap"):
                if left[section] != right[section]:
                    fields = sorted(k for k in set(left[section]) | set(right[section])
                                    if left[section].get(k) != right[section].get(k))
                    raise AssertionError(f"{name} tick {tick} {section} differs in {', '.join(fields)}")
        summary[name] = {
            "matched_ticks": len(actual["snapshots"]),
            "python_median_tick_ms": expected["median_tick_ms"],
            "rust_kernels_median_tick_ms": actual["median_tick_ms"],
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="Path to the native simulation library to compare")
    parser.add_argument("--baseline", type=Path, help="Compare against a previously captured reference")
    parser.add_argument("--output", type=Path, help="Write snapshots and timing evidence to this local JSON file")
    args = parser.parse_args()
    if args.baseline and not args.library:
        parser.error("--baseline requires --library")
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    reference = (json.loads(args.baseline.read_text(encoding="utf-8"))["python"]
                 if args.baseline else capture(fixture))
    report = {"schema": 1, "python": reference}
    if args.library:
        report["rust_kernels"] = capture(fixture, args.library)
        report["parity"] = parity(reference, report["rust_kernels"])
        print(json.dumps(report["parity"], indent=2))
    else:
        print(f"Captured Python reference for {len(reference)} simulation scenarios")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
