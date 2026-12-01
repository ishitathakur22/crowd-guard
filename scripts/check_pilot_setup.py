"""Check a local shadow pilot's venue, registry, and selected counting gates."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.ingress import MeasuredGateArrivals
from backend.models import CellType
from backend.physics_parameters import SFMParameters
from backend.venue import VenueLayout
from backend.vision.registry import CameraRegistry


EXIT_CODES = {"pass": 0, "fail": 1, "insufficient_data": 3}


def load_config(label, loader, *args):
    try:
        return loader(*args)
    except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label}. {exc}") from exc


def load_physics_profile(path):
    return SFMParameters(**json.loads(Path(path).read_text(encoding="utf-8"))["parameters"])


def assess_camera(camera, limit):
    rmse = camera["check_rmse_m"]
    reasons = []
    if camera["covered_walkable_cells"] == 0:
        reasons.append("no_walkable_coverage")
    if rmse is not None and rmse > limit:
        reasons.append("projection_error_above_limit")

    status = "fail" if reasons else "pass"
    if rmse is None:
        reasons.append("missing_independent_check_points")
        if status == "pass":
            status = "insufficient_data"

    return {
        "camera_id": camera["camera_id"],
        "priority": camera["priority"],
        "calibration_revision": camera["calibration_revision"],
        "covered_walkable_cells": camera["covered_walkable_cells"],
        "check_rmse_m": rmse,
        "status": status,
        "reasons": reasons,
    }


def assess_gate(gate_id, coverage):
    gate = coverage.get(gate_id)
    if gate is None:
        return {"gate_id": gate_id, "status": "fail", "coverage": "unknown_gate", "cameras": []}

    cameras = gate["cameras_covering_crossing"]
    mode = "uncovered"
    if gate["union_covers_crossing"]:
        mode = "single_camera_available" if cameras else "requires_handoff"
    return {"gate_id": gate_id, "status": "fail" if mode == "uncovered" else "pass",
            "coverage": mode, "cameras": cameras}


def check_metric_depth(registry, camera_rows, entries, device, walls):
    configs = dict(entries)
    if len(configs) != len(entries):
        raise ValueError("Specify only one metric-depth config per camera")
    frame_sizes = {camera["camera_id"]: camera["frame_size"] for camera in camera_rows}
    unknown = sorted(configs.keys() - frame_sizes.keys())
    if unknown:
        raise ValueError(f"Metric-depth configs name unknown cameras. {', '.join(unknown)}")

    from backend.vision.depth_worker import DepthWorker, WorkerUnavailable

    results = []
    for camera_id, path in configs.items():
        calibration = registry.matching_calibration(camera_id, frame_sizes[camera_id])
        worker = DepthWorker(Path(path), calibration, walls, device)
        try:
            worker.open()
            depth = worker.status()
        except (OSError, ValueError, WorkerUnavailable) as exc:
            raise ValueError(f"Metric-depth model probe failed for {camera_id}. {exc}") from exc
        finally:
            worker.close()
        results.append({"camera_id": camera_id, "calibration_revision": calibration.revision,
                        "frame_size": calibration.frame_size, "status": "probed", **depth})
    return results


def check_setup(venue_path, registry_path=None, *, max_calibration_rmse_m, count_gates=(),
                arrival_profile=None, physics_profile=None, metric_depth_configs=(),
                calibration_path=None, metric_depth_device="auto"):
    if not isfinite(max_calibration_rmse_m) or max_calibration_rmse_m < 0:
        raise ValueError("Calibration RMSE limit must be finite and nonnegative")

    venue = load_config("venue layout", VenueLayout.load, venue_path)
    if (registry_path is None) == (calibration_path is None):
        raise ValueError("Supply a camera registry or one camera calibration")
    grid_size = (venue.width, venue.height)
    if registry_path is None:
        registry = load_config("camera calibration", CameraRegistry.load_single, calibration_path, grid_size)
    else:
        registry = load_config("camera registry", CameraRegistry.load, registry_path, grid_size)
    venue_gate_ids = [gate.gate_id for gate in venue.gates]

    arrivals = {"status": "not_configured", "gate_ids": []}
    if arrival_profile is not None:
        profile = load_config("arrival profile", MeasuredGateArrivals.load, arrival_profile)
        unknown = sorted(set(profile.gate_ids) - set(venue_gate_ids))
        if unknown:
            raise ValueError(f"Arrival profile names unknown venue gates. {', '.join(unknown)}")
        arrivals = {"status": "validated", "gate_ids": list(profile.gate_ids)}

    physics = "default"
    if physics_profile is not None:
        load_config("physics profile", load_physics_profile, physics_profile)
        physics = "validated"

    walkable = [[cell != CellType.WALL.value for cell in row] for row in venue.grid()]
    requested = list(dict.fromkeys(count_gates))
    selected = [gate for gate in venue.gates if gate.gate_id in requested]
    summary = registry.coverage_summary(walkable, gates=selected)
    coverage_by_gate = {gate["gate_id"]: gate for gate in summary["gates"]}
    cameras = [assess_camera(camera, max_calibration_rmse_m) for camera in summary["cameras"]]
    gates = [assess_gate(gate_id, coverage_by_gate) for gate_id in requested]
    statuses = {check["status"] for check in (*cameras, *gates)}
    status = "fail" if "fail" in statuses else "insufficient_data" if "insufficient_data" in statuses else "pass"
    report = {
        "format_version": 1,
        "status": status,
        "venue_grid": {"width": venue.width, "height": venue.height, "gate_ids": venue_gate_ids},
        "coverage": {key: summary[key] for key in ("walkable_cells", "covered_walkable_cells",
                                                   "uncovered_walkable_cells", "overlap_walkable_cells")},
        "max_calibration_rmse_m": max_calibration_rmse_m,
        "cameras": cameras,
        "counting_gates": gates,
        "arrival_profile": arrivals,
        "physics_profile": {"status": physics},
    }
    if metric_depth_configs:
        report["metric_depth"] = check_metric_depth(registry, summary["cameras"], metric_depth_configs,
                                                  metric_depth_device, venue.walls)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venue", type=Path, required=True, help="measured venue layout JSON")
    cameras = parser.add_mutually_exclusive_group(required=True)
    cameras.add_argument("--registry", type=Path, help="priority-ordered camera registry JSON")
    cameras.add_argument("--calibration", type=Path, help="one measured camera calibration JSON")
    parser.add_argument("--max-calibration-rmse-m", type=float, required=True, help="agreed check point RMSE limit in metres")
    parser.add_argument("--count-gate", action="append", default=[], help="gate to check for counting, repeat for others")
    parser.add_argument("--arrival-profile", type=Path, help="optional CROWD_GATE_ARRIVALS JSON")
    parser.add_argument("--physics-profile", type=Path, help="optional CROWD_SFM_PROFILE JSON")
    parser.add_argument("--metric-depth", action="append", nargs=2, default=[], metavar=("CAMERA_ID", "CONFIG"),
                        help="load the pinned local metric-depth model for this camera, repeat for others")
    parser.add_argument("--metric-depth-device", default="auto", help="model probe device (auto, cpu, cuda or cuda:N)")
    parser.add_argument("--out", type=Path, help="new report path, defaults to stdout")
    args = parser.parse_args()

    try:
        report = check_setup(args.venue, args.registry, max_calibration_rmse_m=args.max_calibration_rmse_m,
                             count_gates=args.count_gate, arrival_profile=args.arrival_profile,
                             physics_profile=args.physics_profile, metric_depth_configs=args.metric_depth,
                             calibration_path=args.calibration, metric_depth_device=args.metric_depth_device)
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(output, end="")
        else:
            with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Pilot setup check failed. {exc}\n")
    raise SystemExit(EXIT_CODES[report["status"]])


if __name__ == "__main__":
    main()
