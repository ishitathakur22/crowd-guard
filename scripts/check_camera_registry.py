"""Validate a camera registry and print its walkable coverage as JSON."""

import argparse
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venue", required=True, type=Path, help="measured venue layout JSON")
    parser.add_argument("--registry", required=True, type=Path, help="priority-ordered camera registry JSON")
    args = parser.parse_args()

    from backend.models import CellType
    from backend.venue import VenueLayout
    from backend.vision.registry import CameraRegistry

    try:
        venue = VenueLayout.load(args.venue)
        registry = CameraRegistry.load(args.registry, (venue.width, venue.height))
        walkable = [[cell != CellType.WALL.value for cell in row] for row in venue.grid()]
        summary = registry.coverage_summary(walkable, gates=venue.gates)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Invalid venue or camera registry: {exc}\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
