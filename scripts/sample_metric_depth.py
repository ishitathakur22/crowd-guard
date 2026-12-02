"""Export metric depth at independently marked pixels from a local image."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.vision.calibration import CameraCalibration
from backend.vision.metric_depth import MetricDepth
from scripts.check_pilot_report import read_json_file
from scripts.eval_metric_depth import validate_sample
from scripts.review_pilot_events import read_jsonl


def validate_reference(row):
    if not isinstance(row, dict) or set(row) != {"pixel", "reference_grid"}:
        raise ValueError("expected pixel and independent reference_grid")
    validate_sample({**row, "depth_m": None})


def sample_image(image_path, references_path, calibration_path, config_path, *, device="cpu"):
    references, references_hash = read_jsonl(references_path, validate_reference)
    if not references:
        raise ValueError("provide at least one marked pixel")
    data, calibration_hash = read_json_file(calibration_path)
    if not isinstance(data, dict):
        raise ValueError("expected measured floor calibration")
    grid_size = (data.get("grid_width"), data.get("grid_height"))
    if any(type(axis) is not int or axis <= 0 for axis in grid_size):
        raise ValueError("calibration requires positive grid dimensions")
    calibration = CameraCalibration.from_data(data, grid_size)
    if calibration is None:
        raise ValueError("expected measured floor calibration")
    image_bytes = image_path.read_bytes()
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    width, height = calibration.frame_size
    if image is None or image.shape[:2] != (height, width):
        raise ValueError("image dimensions must match the measured camera calibration")
    runtime = MetricDepth.from_file(config_path, calibration, device=device)
    depth_map = runtime.predict(image)
    provenance = {
        "image_sha256": sha256(image_bytes).hexdigest(),
        "reference_sha256": references_hash,
        "calibration_sha256": calibration_hash,
        "model_sha256": runtime.model_sha256,
        "device": runtime.device,
    }
    rows = []
    for row in references:
        x, y = row["pixel"]
        depth = float(depth_map[int(y), int(x)]) if 0 <= x < width and 0 <= y < height else None
        rows.append({**row, "depth_m": depth if depth is not None and isfinite(depth) and depth > 0 else None,
                     "provenance": provenance})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True, help="JSONL with pixel and independent reference_grid")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--depth-config", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="cpu, auto, cuda or cuda:N")
    parser.add_argument("--out", type=Path, required=True, help="new evaluator-compatible JSONL file")
    args = parser.parse_args()
    try:
        rows = sample_image(args.image, args.references, args.calibration, args.depth_config, device=args.device)
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    except (OSError, ValueError, OverflowError, cv2.error) as exc:
        parser.exit(2, f"Metric-depth sample export failed. {exc}\n")


if __name__ == "__main__":
    main()
