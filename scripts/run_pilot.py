"""Run a single-camera Phase 2 replay from a validated local manifest."""

import argparse
import asyncio
from bisect import bisect_right
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from backend.model_checkpoints import CROWD_MODEL_SPECS, get_crowd_model_spec
from scripts import eval_venue


DEFAULT_WEIGHTS = REPOSITORY / "weights" / "yolov8n.pt"
SCORING_SOURCES = (
    "scripts/run_pilot.py",
    "scripts/prepare_pilot.py",
    "scripts/eval_venue.py",
    "backend/density.py",
    "backend/ingress.py",
    "backend/models.py",
    "backend/observations.py",
    "backend/pathfinding.py",
    "backend/physics.py",
    "backend/physics_parameters.py",
    "backend/prediction.py",
    "backend/rng.py",
    "backend/simulation.py",
    "backend/venue.py",
    "backend/vision/aggregator.py",
    "backend/vision/calibration.py",
)
EXPORT_SOURCES = (
    "scripts/export_vision.py",
    "backend/vision/model_manager.py",
    "backend/vision/models.py",
    "backend/vision/pipeline.py",
)


def select_cuts(camera_frames, requested, tolerance):
    """Pick available detector frames at or before each planned forecast cut."""
    times = sorted(camera_frames)
    selected = []
    for cut in requested:
        index = bisect_right(times, cut) - 1
        if index < 0 or cut - times[index] > tolerance:
            raise ValueError(f"no recorded detector frame at or before cut {cut:g}s within {tolerance:g}s")
        actual = times[index]
        selected.append({"planned_sec": cut, "forecast_origin_sec": actual,
                         "frame_age_sec": cut - actual})
    if len({row["forecast_origin_sec"] for row in selected}) != len(selected):
        raise ValueError("planned cuts select the same detector frame")
    return selected


def _require_file(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"expected a local file: {path}")
    return path


def _export_video(bundle, weights, output):
    os.environ["YOLO_AUTOINSTALL"] = "False"
    from scripts.export_vision import export_observations

    with output.open("w", encoding="utf-8") as stream:
        asyncio.run(export_observations(bundle.video_path, bundle.calibration_path, weights, stream))


def _publish_report(staging, output):
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    staging.rename(output)


def _runtime_versions(generated):
    import cv2
    import numpy
    import pydantic

    versions = {"opencv": cv2.__version__, "numpy": numpy.__version__, "pydantic": pydantic.__version__}
    if generated:
        for package in ("torch", "torchvision", "ultralytics", "lap"):
            try:
                versions[package] = version(package)
            except PackageNotFoundError:
                versions[package] = None
    return versions


def run_pilot(manifest, output, *, weights=None, detections=None, keep_detections=False):
    """Score a recorded pilot and publish a complete run to a new directory."""
    from scripts.prepare_pilot import load_pilot_inputs

    started = time.perf_counter()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if detections is not None and weights is not None:
        raise ValueError("select either pre-exported detections or detector weights")
    source_paths = SCORING_SOURCES + EXPORT_SOURCES if detections is None else SCORING_SOURCES
    code_fingerprints = {path: eval_venue.fingerprint(REPOSITORY / path) for path in source_paths}
    bundle = load_pilot_inputs(manifest, inspect_video=True)
    fingerprints = {**bundle.fingerprints}
    source_files = {
        "manifest": bundle.manifest_path, "venue": bundle.venue_path, "calibration": bundle.calibration_path,
        "video": bundle.video_path, "annotations": bundle.annotations_path, "headcounts": bundle.headcounts_path,
        "gate_counts": bundle.gate_counts_path, "arrival_profile": bundle.arrival_profile_path,
    }
    if detections is None:
        weights = _require_file(weights or DEFAULT_WEIGHTS)
        fingerprints["weights"] = eval_venue.fingerprint(weights)
        source_files["weights"] = weights
    else:
        detections = _require_file(detections)
        if any(path is not None and path.samefile(detections) for path in source_files.values()):
            raise ValueError("detector output must be separate from the manifest and study inputs")
        fingerprints["provided_detections"] = eval_venue.fingerprint(detections)
        source_files["provided_detections"] = detections
    ready = time.perf_counter()

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".crowdguard-pilot-", dir=output.parent) as temporary:
        staging = Path(temporary)
        export_path = staging / "detections.jsonl"
        if detections is None:
            _export_video(bundle, weights, export_path)
            frame_path = export_path
        else:
            frame_path = detections
        exported = time.perf_counter()
        provenance = {}
        frames = eval_venue.load_frames(frame_path, expected_camera=bundle.calibration.camera_id,
                                        expected_calibration_sha256=fingerprints["calibration"],
                                        expected_video_sha256=fingerprints["video"],
                                        provenance=provenance)
        if not provenance["calibration_verified"]:
            raise ValueError("detector output needs the verified camera ID and calibration fingerprint")
        first, last = next(iter(frames)), next(reversed(frames))
        video = bundle.video_info
        if video is not None and video.duration_sec is not None and last > video.duration_sec + bundle.tolerance:
            raise ValueError("detector timestamps extend beyond the inspected recording")
        fingerprints["scored_detections"] = eval_venue.fingerprint(frame_path)

        polygon = bundle.calibration.coverage
        manual_counts = (eval_venue.score_manual_headcounts(
            bundle.venue, frames, polygon, bundle.headcounts, bundle.tolerance
        ) if bundle.headcounts else None)
        selected = []
        forecast = {"status": "not_scored", "reason": "independent spatial annotations were not supplied"}
        if bundle.annotations:
            selected = select_cuts(frames, bundle.cuts, bundle.tolerance)
            scored = eval_venue.evaluate(
                bundle.venue, frames, bundle.annotations, polygon,
                [row["forecast_origin_sec"] for row in selected], bundle.horizons, bundle.step,
                bundle.tolerance, bundle.seed, bundle.arrivals,
            )
            has_snapshot_scores = any(scored["observations_per_horizon"].values())
            has_warning_scores = any(
                row["cuts_with_future_reference"] for row in scored["warning_summary_by_horizon_sec"].values()
            )
            status = "scored" if has_snapshot_scores or has_warning_scores else "no_paired_reference"
            forecast = {"status": status, **scored}
        gates = eval_venue.score_gate_count_windows(
            frames, bundle.venue, bundle.gate_counts, bundle.max_track_gap,
            arrivals=bundle.arrivals, coverage_contains=bundle.calibration.contains,
        )
        scored_at = time.perf_counter()
        for name, path in source_files.items():
            if path is not None and eval_venue.fingerprint(path) != fingerprints[name]:
                raise ValueError(f"{name} changed during replay; run again with stable inputs")
        for path, digest in code_fingerprints.items():
            if eval_venue.fingerprint(REPOSITORY / path) != digest:
                raise ValueError(f"{path} changed during replay; run again with stable source files")
        if keep_detections and detections is not None:
            shutil.copyfile(detections, export_path)
            if eval_venue.fingerprint(export_path) != fingerprints["scored_detections"]:
                raise ValueError("provided detections changed during replay")
        elif not keep_detections and detections is None:
            export_path.unlink()

        report = {
            "format_version": 1,
            "reference_label": bundle.reference_label,
            "inputs_sha256": fingerprints,
            "implementation": {
                "source_sha256": code_fingerprints,
                "runtime_versions": _runtime_versions(detections is None),
            },
            "calibration": {
                "camera_id": bundle.calibration.camera_id,
                "revision": bundle.calibration.revision,
                "check_rmse_m": bundle.calibration.check_rmse_m,
                "frame_size": bundle.calibration.frame_size,
                "coverage_polygon_grid": polygon,
                "homography_image_to_grid": bundle.calibration.aggregator.homography_matrix.tolist(),
            },
            "venue_grid": {
                "width": bundle.venue.width, "height": bundle.venue.height,
                "origin_m": bundle.venue.origin_m, "cell_size_m": 1,
            },
            "video": (None if video is None else {
                "frame_size": video.frame_size, "fps": video.fps, "frame_count": video.frame_count,
                "duration_sec": video.duration_sec,
            }),
            "detector_export": {
                **provenance, "source": "provided" if detections is not None else "generated",
                "frames": len(frames), "first_sec": first, "last_sec": last,
                "retained_file": export_path.name if keep_detections else None,
            },
            "evaluation_protocol": {
                "horizons_sec": bundle.horizons, "step_sec": bundle.step,
                "timestamp_tolerance_sec": bundle.tolerance, "seed": bundle.seed,
                "max_track_gap_sec": bundle.max_track_gap, "forecast_cuts": selected,
            },
            "manual_headcounts": manual_counts,
            "gate_crossings": gates,
            "spatial_forecast": forecast,
            "timing_sec": {
                "validate_inputs": round(ready - started, 3),
                "generate_detections": round(exported - ready, 3) if detections is None else None,
                "score": round(scored_at - exported, 3),
                "total": round(time.perf_counter() - started, 3),
            },
            "python_version": sys.version.split()[0],
        }
        (staging / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        _publish_report(staging, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the pilot report")
    detector = parser.add_mutually_exclusive_group()
    detector.add_argument("--weights", type=Path, help="local detector checkpoint")
    detector.add_argument("--crowd-model", choices=tuple(CROWD_MODEL_SPECS), help="built-in crowd detector profile")
    detector.add_argument("--detections", type=Path, help="existing calibrated detector JSONL")
    parser.add_argument("--keep-detections", action="store_true",
                        help="retain per-person detector coordinates in the output directory")
    args = parser.parse_args()
    weights = args.weights
    if weights is None and args.crowd_model is not None:
        weights = get_crowd_model_spec(args.crowd_model, weights_dir=REPOSITORY / "weights")["path"]
    try:
        report = run_pilot(args.manifest, args.out, weights=weights,
                           detections=args.detections, keep_detections=args.keep_detections)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Pilot report {args.out / 'report.json'}")
    print(f"Spatial forecast {report['spatial_forecast']['status']}")


if __name__ == "__main__":
    main()
