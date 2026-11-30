"""Create a manifest or validate the inputs for one fixed-camera pilot replay."""

import argparse
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from backend.density import local_density
from backend.ingress import MeasuredGateArrivals
from backend.models import CellType
from backend.observations import ObservationPerson, rasterize_coverage
from backend.venue import VenueLayout
from backend.vision.calibration import CameraCalibration
from scripts.eval_venue import fingerprint, load_frames, load_manual_headcounts, nearest_timestamp


MANIFEST_TEMPLATE = {
    "format_version": 1,
    "reference_label": None,
    "venue": "venue.json",
    "calibration": "calibration.json",
    "video": "venue.mp4",
    "headcounts": "headcounts.json",
    "annotations": None,
    "gate_counts": None,
    "arrival_profile": None,
    "cuts": [],
    "horizons": [60, 180, 300],
    "step": 60,
    "tolerance": 0.25,
    "max_track_gap": 1.0,
    "seed": 1337,
    "max_calibration_rmse_m": None,
}


@dataclass(frozen=True)
class VideoInfo:
    frame_size: tuple[int, int]
    fps: float | None
    frame_count: int | None

    @property
    def duration_sec(self):
        return self.frame_count / self.fps if self.frame_count is not None and self.fps else None


@dataclass(frozen=True)
class PilotInputs:
    manifest_path: Path
    venue_path: Path
    calibration_path: Path
    video_path: Path
    headcounts_path: Path | None
    annotations_path: Path | None
    gate_counts_path: Path | None
    arrival_profile_path: Path | None
    venue: VenueLayout
    calibration: CameraCalibration
    headcounts: tuple[dict, ...]
    annotations: dict[float, tuple[ObservationPerson, ...]]
    gate_counts: tuple[dict, ...]
    arrivals: MeasuredGateArrivals | None
    reference_label: str
    cuts: tuple[float, ...]
    horizons: tuple[int, ...]
    step: int
    tolerance: float
    max_track_gap: float
    seed: int
    video_info: VideoInfo | None
    fingerprints: dict[str, str]

    def describe(self):
        times = list(self.annotations)
        pairs = {
            str(horizon): sum(nearest_timestamp(times, cut + horizon, self.tolerance) is not None
                              for cut in self.cuts)
            for horizon in self.horizons
        }
        return {
            "status": "inputs_validated",
            "reference_label": self.reference_label,
            "camera_id": self.calibration.camera_id,
            "calibration_revision": self.calibration.revision,
            "projection_check_rmse_m": self.calibration.check_rmse_m,
            "video": ({**asdict(self.video_info), "duration_sec": self.video_info.duration_sec}
                      if self.video_info is not None else None),
            "headcount_samples": len(self.headcounts),
            "spatial_reference_samples": len(self.annotations),
            "gate_count_windows": len(self.gate_counts),
            "forecast_reference": "spatial_annotations" if self.annotations else "unavailable",
            "nominal_cut_horizon_reference_matches": pairs,
            "inputs_sha256": self.fingerprints,
        }


def _read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _finite_number(value, field):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def _load_gate_counts(path, venue):
    data = _read_json(path)
    if not isinstance(data, list):
        raise ValueError("gate counts must be a JSON list of manually counted windows")
    known = {gate.gate_id for gate in venue.gates}
    rows = []
    seen_windows = set()
    for row in data:
        if not isinstance(row, dict) or not {"gate_id", "start_sec", "end_sec", "count"} <= row.keys():
            raise ValueError("each gate count requires gate_id, start_sec, end_sec and count")
        gate_id, count = row["gate_id"], row["count"]
        if not isinstance(gate_id, str) or gate_id not in known:
            raise ValueError(f"gate count references an unknown gate: {gate_id!r}")
        start = _finite_number(row["start_sec"], "gate start_sec")
        end = _finite_number(row["end_sec"], "gate end_sec")
        if not 0 <= start < end or type(count) is not int or count < 0:
            raise ValueError("gate counts need ordered nonnegative times and a nonnegative integer count")
        window = gate_id, start, end
        if window in seen_windows:
            raise ValueError(f"duplicate gate count window for {gate_id}")
        seen_windows.add(window)
        rows.append({"gate_id": gate_id, "count": count, "start_sec": start, "end_sec": end})
    return tuple(rows)


def _inspect_video(path):
    # A resolved, existing local file is required before reaching VideoCapture.
    capture = cv2.VideoCapture(str(path))
    try:
        success, frame = capture.read()
        if not success:
            raise ValueError("video has no readable first frame")
        height, width = frame.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        return VideoInfo((width, height), fps if isfinite(fps) and fps > 0 else None,
                         int(count) if isfinite(count) and count >= 1 else None)
    finally:
        capture.release()


def _load_calibration(path, venue, ceiling):
    data = _read_json(path)
    grid_size = (venue.width, venue.height)
    if not isinstance(data, dict) or (data.get("grid_width"), data.get("grid_height")) != grid_size:
        raise ValueError("calibration grid dimensions must match the venue")
    camera = CameraCalibration.from_data(data, grid_size)
    if camera is None:
        raise ValueError("camera calibration must include valid geometry, resolution and coverage")
    if camera.check_rmse_m is None:
        raise ValueError("calibration needs independently measured check point pairs")
    if ceiling is not None and camera.check_rmse_m > ceiling:
        raise ValueError(f"projection check RMSE {camera.check_rmse_m:.3f} m exceeds "
                         f"the selected {ceiling:g} m limit")
    walkable = np.asarray(venue.grid()) != CellType.WALL.value
    coverage = rasterize_coverage(camera.coverage, *grid_size)
    if not (coverage & walkable).any():
        raise ValueError("calibration coverage contains no walkable cell centres")
    has_neighborhood = bool((coverage & walkable & (local_density(coverage | ~walkable) >= 1)).any())
    return camera, has_neighborhood


def load_pilot_inputs(path, *, inspect_video=False) -> PilotInputs:
    """Resolve paths relative to the manifest and validate the pilot's evidence."""
    path = Path(path).resolve()
    data = _read_json(path)
    if not isinstance(data, dict) or not (type(data.get("format_version", 1)) is int
                                         and data.get("format_version", 1) == 1):
        raise ValueError("expected a version 1 pilot manifest object")

    paths = {"manifest": path}
    for name in ("venue", "calibration", "video", "headcounts",
                 "annotations", "gate_counts", "arrival_profile"):
        value = data.get(name)
        if value is None and name not in {"venue", "calibration", "video"}:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"manifest must provide a local file path for {name}")
        asset = (path.parent / value).resolve()
        if not asset.is_file():
            raise ValueError(f"{name} file does not exist: {asset}")
        if asset in paths.values():
            raise ValueError(f"{name} must be a separate input file")
        paths[name] = asset

    if "headcounts" not in paths and "annotations" not in paths:
        raise ValueError("provide independent headcounts, spatial annotations or both")
    label = data.get("reference_label")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("provide a nonempty reference_label for this recording")
    step = data.get("step", 60)
    seed = data.get("seed", 1337)
    horizons = data.get("horizons", [60, 180, 300])
    cuts = data.get("cuts", [])
    tolerance = _finite_number(data.get("tolerance", 0.25), "tolerance")
    max_gap = _finite_number(data.get("max_track_gap", 1.0), "max_track_gap")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(step) is not int or step < 1:
        raise ValueError("step must be a positive integer number of seconds")
    if (not isinstance(horizons, list) or not horizons
            or any(type(horizon) is not int or horizon < step or horizon % step for horizon in horizons)):
        raise ValueError("horizons must be positive integer multiples of step")
    if not isinstance(cuts, list) or ("annotations" in paths and not cuts):
        raise ValueError("provide a list of cut timestamps for spatial annotations")
    cuts = tuple(_finite_number(cut, "cut timestamp") for cut in cuts)
    if any(cut < 0 for cut in cuts) or len(set(cuts)) != len(cuts):
        raise ValueError("cut timestamps must be distinct and nonnegative")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be distinct")
    if not 0 <= tolerance < step / 2 or max_gap <= 0:
        raise ValueError("tolerance must be below half a step and max_track_gap must be positive")
    ceiling = data.get("max_calibration_rmse_m")
    if ceiling is not None:
        ceiling = _finite_number(ceiling, "max_calibration_rmse_m")
        if ceiling < 0:
            raise ValueError("max_calibration_rmse_m cannot be negative")

    venue = VenueLayout.load(paths["venue"])
    camera, has_neighborhood = _load_calibration(paths["calibration"], venue, ceiling)
    if "annotations" in paths and not has_neighborhood:
        raise ValueError("spatial forecasts need a complete walkable scoring neighborhood")
    headcounts = load_manual_headcounts(paths["headcounts"]) if "headcounts" in paths else ()
    annotations = load_frames(paths["annotations"]) if "annotations" in paths else {}
    gate_counts = _load_gate_counts(paths["gate_counts"], venue) if "gate_counts" in paths else ()
    arrivals = MeasuredGateArrivals.load(paths["arrival_profile"]) if "arrival_profile" in paths else None
    if arrivals is not None and set(arrivals.gate_ids) - {gate.gate_id for gate in venue.gates}:
        raise ValueError("arrival profile references a gate absent from the venue")

    video_info = _inspect_video(paths["video"]) if inspect_video else None
    if video_info is not None:
        if video_info.frame_size != camera.frame_size:
            raise ValueError(f"decoded video resolution {video_info.frame_size} does not match "
                             f"calibration resolution {camera.frame_size}")
        duration = video_info.duration_sec
        if duration is not None:
            requested = (*cuts, *(row["timestamp_sec"] for row in headcounts), *annotations,
                         *(row["end_sec"] for row in gate_counts))
            if requested and max(requested) > duration + max(tolerance, 1 / video_info.fps):
                raise ValueError("a cut or independent reference timestamp is outside the video duration")

    return PilotInputs(
        manifest_path=path, venue_path=paths["venue"], calibration_path=paths["calibration"],
        video_path=paths["video"], headcounts_path=paths.get("headcounts"),
        annotations_path=paths.get("annotations"), gate_counts_path=paths.get("gate_counts"),
        arrival_profile_path=paths.get("arrival_profile"), venue=venue, calibration=camera,
        headcounts=headcounts, annotations=annotations, gate_counts=gate_counts, arrivals=arrivals,
        reference_label=label.strip(), cuts=tuple(sorted(cuts)), horizons=tuple(sorted(horizons)),
        step=step, tolerance=tolerance, max_track_gap=max_gap, seed=seed, video_info=video_info,
        fingerprints={name: fingerprint(asset) for name, asset in paths.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("init", "create a blank manifest template"),
        ("check", "validate local records and decode the first video frame"),
    ):
        subparser = commands.add_parser(command, help=help_text)
        subparser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "init":
            with args.manifest.open("x", encoding="utf-8") as stream:
                json.dump(MANIFEST_TEMPLATE, stream, indent=2)
                stream.write("\n")
            print(f"Created {args.manifest}")
        else:
            pilot = load_pilot_inputs(args.manifest, inspect_video=True)
            print(json.dumps(pilot.describe(), indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
