"""Compare metric-depth and calibrated homography floor positions offline."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import hypot, sqrt
from pathlib import Path
from statistics import mean
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.venue import VenueLayout
from backend.vision.calibration import CameraCalibration
from scripts.check_pilot_report import is_finite_number, read_json_file
from scripts.review_pilot_events import read_jsonl


def vector(value, size, label):
    if not isinstance(value, list) or len(value) != size or not all(map(is_finite_number, value)):
        raise ValueError(f"{label} must contain {size} finite numbers")
    return tuple(map(float, value))


@dataclass(frozen=True)
class MetricCamera:
    intrinsics: tuple[float, float, float, float]
    rotation: np.ndarray
    origin: np.ndarray

    @classmethod
    def from_data(cls, data, calibration):
        if not isinstance(data, dict) or type(data.get("format_version")) is not int or data["format_version"] != 1:
            raise ValueError("expected a version 1 metric camera model")
        size = data.get("frame_size")
        if (data.get("camera_id") != calibration.camera_id or not isinstance(size, list)
                or any(type(axis) is not int for axis in size) or tuple(size) != calibration.frame_size):
            raise ValueError("metric camera ID and frame size must match the calibration")

        intrinsics = data.get("intrinsics_px")
        if not isinstance(intrinsics, dict):
            raise ValueError("intrinsics_px must include fx, fy, cx, and cy")
        values = vector([intrinsics.get(key) for key in ("fx", "fy", "cx", "cy")], 4, "intrinsics_px")
        if min(values[:2]) <= 0:
            raise ValueError("fx and fy must be positive")

        rows = data.get("camera_to_grid_rotation")
        if not isinstance(rows, list) or len(rows) != 3:
            raise ValueError("camera_to_grid_rotation must be a 3-by-3 matrix")
        rotation = np.array([vector(row, 3, "camera_to_grid_rotation row") for row in rows])
        with np.errstate(over="ignore", invalid="ignore"):
            orthonormal = np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
        if not orthonormal or np.linalg.det(rotation) <= 0:
            raise ValueError("camera_to_grid_rotation must be a proper rotation")
        origin = np.array(vector(data.get("camera_origin_grid_m"), 3, "camera_origin_grid_m"))
        return cls(values, rotation, origin)

    def project(self, pixel, depth):
        fx, fy, cx, cy = self.intrinsics
        u, v = pixel
        ray = np.array(((u - cx) / fx, (v - cy) / fy, 1.0))
        with np.errstate(over="ignore", invalid="ignore"):
            return self.origin + self.rotation @ (depth * ray)


def validate_sample(row):
    if not isinstance(row, dict) or not {"pixel", "reference_grid", "depth_m"} <= row.keys():
        raise ValueError("expected pixel, reference_grid, and depth_m")
    vector(row["pixel"], 2, "pixel")
    if row["reference_grid"] is not None:
        vector(row["reference_grid"], 2, "reference_grid")
    if row["depth_m"] is not None and type(row["depth_m"]) not in (int, float):
        raise ValueError("depth_m must be numeric or null")


def project_homography(calibration, pixel):
    matrix = calibration.aggregator.homography_matrix
    point = np.array((*pixel, 1.0))
    with np.errstate(over="ignore", invalid="ignore"):
        homogeneous = matrix @ point
        scale = np.abs(matrix[2]) @ np.abs(point)
    if not np.all(np.isfinite(homogeneous)) or abs(homogeneous[2]) <= 1e-12 * scale:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        return homogeneous[:2] / homogeneous[2]


def coverage_contains(venue, calibration, walls, point):
    x, y = map(float, point)
    return (0 <= x < venue.width and 0 <= y < venue.height
            and (int(x), int(y)) not in walls and calibration.contains(x, y))


def score_homography(venue, calibration, walls, pixel, reference):
    point = project_homography(calibration, pixel)
    if point is None or not np.all(np.isfinite(point)):
        return "invalid_projection", None
    if not coverage_contains(venue, calibration, walls, point):
        return "outside_walkable_coverage", None
    return "scored", hypot(float(point[0]) - reference[0], float(point[1]) - reference[1])


def score_depth(venue, calibration, walls, camera, pixel, depth, reference, floor_tolerance):
    if depth is None:
        return "missing_depth", None
    if not is_finite_number(depth) or depth <= 0:
        return "invalid_depth", None
    point = camera.project(pixel, float(depth))
    if not np.all(np.isfinite(point)):
        return "invalid_projection", None
    if abs(point[2]) > floor_tolerance:
        return "outside_floor_tolerance", None
    if not coverage_contains(venue, calibration, walls, point[:2]):
        return "outside_walkable_coverage", None
    return "scored", hypot(float(point[0]) - reference[0], float(point[1]) - reference[1])


def error_summary(errors):
    return {
        "scored_samples": len(errors),
        "mean_error_m": mean(errors) if errors else None,
        "rmse_m": hypot(*errors) / sqrt(len(errors)) if errors else None,
    }


def evaluate(venue, calibration_data, model_data, samples, *, floor_tolerance):
    if not is_finite_number(floor_tolerance) or floor_tolerance < 0:
        raise ValueError("floor tolerance must be finite and nonnegative")
    grid_size = (venue.width, venue.height)
    if (not isinstance(calibration_data, dict)
            or (calibration_data.get("grid_width"), calibration_data.get("grid_height")) != grid_size):
        raise ValueError("calibration grid dimensions must match the venue")
    calibration = CameraCalibration.from_data(calibration_data, grid_size)
    if calibration is None:
        raise ValueError("expected a valid measured floor calibration")
    camera = MetricCamera.from_data(model_data, calibration)
    fit_pixels = {tuple(map(float, point)) for point in calibration_data["reference_points_img"]}
    walls = set(venue.walls)
    width, height = calibration.frame_size
    exclusions, homography_status, depth_status = Counter(), Counter(), Counter()
    homography_errors, depth_errors, paired_homography, paired_depth = [], [], [], []
    rows = []
    for index, sample in enumerate(samples, 1):
        pixel = tuple(sample["pixel"])
        reference = sample["reference_grid"]
        if reference is None:
            reason = "missing_reference"
        elif not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
            reason = "pixel_outside_frame"
        elif pixel in fit_pixels:
            reason = "homography_fit_pixel"
        elif not coverage_contains(venue, calibration, walls, reference):
            reason = "reference_outside_walkable_coverage"
        else:
            reason = None
        if reason is not None:
            exclusions[reason] += 1
            rows.append({"sample_index": index, "status": "excluded", "reason": reason})
            continue

        h_status, h_error = score_homography(venue, calibration, walls, pixel, reference)
        d_status, d_error = score_depth(venue, calibration, walls, camera, pixel, sample["depth_m"], reference,
                                       floor_tolerance)
        homography_status[h_status] += 1
        depth_status[d_status] += 1
        if h_error is not None:
            homography_errors.append(h_error)
        if d_error is not None:
            depth_errors.append(d_error)
        if h_error is not None and d_error is not None:
            paired_homography.append(h_error)
            paired_depth.append(d_error)
        rows.append({
            "sample_index": index,
            "status": "eligible",
            "homography": {"status": h_status, "error_m": h_error},
            "metric_depth": {"status": d_status, "error_m": d_error},
        })

    return {
        "format_version": 1,
        "status": "compared" if paired_depth else "insufficient_data",
        "camera_id": calibration.camera_id,
        "frame_size": calibration.frame_size,
        "calibration_revision": calibration.revision,
        "floor_tolerance_m": floor_tolerance,
        "input_samples": len(rows),
        "eligible_samples": len(rows) - sum(exclusions.values()),
        "excluded_by_reason": dict(exclusions),
        "homography": {**error_summary(homography_errors), "status_counts": dict(homography_status)},
        "metric_depth": {**error_summary(depth_errors), "status_counts": dict(depth_status)},
        "paired": {
            "samples": len(paired_depth),
            "homography": error_summary(paired_homography),
            "metric_depth": error_summary(paired_depth),
            "mean_depth_minus_homography_error_m": mean(d - h for h, d in zip(paired_homography, paired_depth))
            if paired_depth else None,
        },
        "samples": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venue", required=True, type=Path, help="measured venue layout JSON")
    parser.add_argument("--calibration", required=True, type=Path, help="measured floor calibration JSON")
    parser.add_argument("--camera-model", required=True, type=Path, help="metric intrinsics and camera-to-grid pose JSON")
    parser.add_argument("--samples", required=True, type=Path, help="held-out pixels, measured floor points, and depths JSONL")
    parser.add_argument("--floor-tolerance-m", required=True, type=float, help="maximum absolute height above or below floor")
    parser.add_argument("--out", type=Path, help="new report path, defaults to stdout")
    args = parser.parse_args()

    try:
        venue_data, venue_hash = read_json_file(args.venue)
        calibration_data, calibration_hash = read_json_file(args.calibration)
        model_data, model_hash = read_json_file(args.camera_model)
        samples, samples_hash = read_jsonl(args.samples, validate_sample)
        report = evaluate(VenueLayout.from_dict(venue_data), calibration_data, model_data, samples,
                          floor_tolerance=args.floor_tolerance_m)
        report["inputs_sha256"] = {"venue": venue_hash, "calibration": calibration_hash,
                                  "camera_model": model_hash, "samples": samples_hash}
        document = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(document, end="")
        else:
            with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(document)
    except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
        parser.exit(2, f"Metric depth evaluation failed. {exc}\n")


if __name__ == "__main__":
    main()
