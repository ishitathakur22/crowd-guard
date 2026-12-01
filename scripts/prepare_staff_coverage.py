"""Export the expected staff counting area for a set of registered camera views."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.models import CellType
from backend.observations import summarize_coverage_mask
from backend.venue import VenueLayout
from backend.vision.registry import CameraRegistry


def prepare_staff_coverage(venue_path, registry_path, camera_ids=()):
    venue = VenueLayout.load(venue_path)
    registry = CameraRegistry.load(registry_path, (venue.width, venue.height))
    selected = set(camera_ids or registry.camera_ids)
    unknown = selected.difference(registry.camera_ids)
    if unknown:
        raise ValueError(f"Unknown camera IDs: {', '.join(sorted(unknown))}")

    walkable = np.asarray(venue.grid()) != CellType.WALL.value
    masks = registry.walkable_masks(walkable)
    coverage = np.logical_or.reduce([mask for camera_id, mask in masks.items() if camera_id in selected]).tolist()
    covered_cells, fingerprint = summarize_coverage_mask(coverage)
    if not covered_cells:
        raise ValueError("Selected cameras cover no walkable floor cells")

    return {
        "format_version": 1,
        "venue_grid": {"width": venue.width, "height": venue.height, "origin_m": venue.origin_m, "cell_size_m": 1},
        "cameras": [
            {"camera_id": row["camera_id"], "calibration_revision": row["calibration_revision"]}
            for row in registry.status() if row["camera_id"] in selected
        ],
        "covered_cells": covered_cells,
        "coverage_sha256": fingerprint,
        "coverage": coverage,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venue", type=Path, required=True, help="measured venue layout JSON")
    parser.add_argument("--registry", type=Path, required=True, help="priority-ordered camera registry JSON")
    parser.add_argument("--camera", action="append", default=[], help="camera ID to include, repeat to choose a subset")
    parser.add_argument("--out", type=Path, help="new footprint JSON file, defaults to stdout")
    args = parser.parse_args()

    try:
        report = prepare_staff_coverage(args.venue, args.registry, args.camera)
        document = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(document, end="")
        else:
            with args.out.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(document)
    except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
        parser.exit(2, f"Staff coverage preparation failed. {exc}\n")


if __name__ == "__main__":
    main()
