"""Convert the public Lyon pedestrian tracks to a scene-split fit manifest."""

import argparse
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
from hashlib import file_digest
import json
from math import ceil, floor, isfinite
from pathlib import Path


RECORD_URL = "https://doi.org/10.5281/zenodo.4527462"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
FPS = 10
# Reserve all of the selected transport locations before evaluating either model.
SITES = (
    ("Pont_Morand", "train", "d8c3dc9867f47c74d5e5ea69880292a0"),
    ("Passerelle_Bouchut", "train", "8a145a3287c95fb5d5d589fcd382dc89"),
    ("Saint_Jean", "train", "d8a015708dc43deb10d6937194ed459f"),
    ("Bellecour", "test", "cf44fddaeb239cf2de7a21bfcb3e3577"),
    ("Part_Dieu_Gare", "test", "3941b1d4750009188392bf9519e90960"),
    ("Perrache_Gare", "test", "9e14631200efb9920c19534247a52e3d"),
)


def read_tracks(path):
    """Keep site time on the recorded decisecond grid without filling gaps."""
    tracks = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        if not {"ped_no", "time", "x", "y"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path.name}: expected the semicolon-delimited Lyon track header")
        for row in reader:
            try:
                stamp = Decimal(row["time"]) * FPS
                if not stamp.is_finite() or stamp < 0 or stamp != stamp.to_integral_value():
                    raise ValueError("time needs to match the source's 0.1 s frame interval")
                frame, person = int(stamp), int(row["ped_no"])
                point = float(row["x"]), float(row["y"])
                if not all(isfinite(value) for value in point):
                    raise ValueError("positions must be finite")
                key = frame, person
                if key in tracks:
                    raise ValueError("duplicate frame and person ID")
                tracks[key] = point
            except (TypeError, ValueError, InvalidOperation) as exc:
                raise ValueError(f"{path.name}:{reader.line_num}: {exc}") from exc
    if not tracks:
        raise ValueError(f"{path.name}: no trajectory rows")
    return tracks


def prepare_manifest(input_dir, output_dir, *, excerpts=False):
    """Verify full archives or explicitly label an excerpt-only workflow."""
    manifest_path = output_dir / "manifest.json"
    sites = []
    seen_hashes = set()
    for site, split, expected_md5 in SITES:
        source = input_dir / f"{site}_trajs.txt"
        if excerpts and not source.is_file():
            continue
        with source.open("rb") as stream:
            actual_md5 = file_digest(stream, "md5").hexdigest()
        if not excerpts and actual_md5 != expected_md5:
            raise ValueError(f"{source.name}: original archive checksum does not match the record")
        with source.open("rb") as stream:
            source_hash = file_digest(stream, "sha256").hexdigest()
        if source_hash in seen_hashes:
            raise ValueError(f"{source.name}: duplicate source content across locations")
        seen_hashes.add(source_hash)
        tracks = read_tracks(source)
        x, y = zip(*tracks.values())
        people_per_frame = Counter(frame for frame, _ in tracks)
        # This is a numerical padding around tracked positions. Actual rooms,
        # walls, destinations and exits are not surveyed in these annotations.
        bounds = [floor(min(x)) - 3, floor(min(y)) - 3, ceil(max(x)) + 3, ceil(max(y)) + 3]
        suffix = "published excerpt" if excerpts else "complete published file"
        spec = {
            "id": site.lower(),
            "split": split,
            "source": f"Lyon/{site} ({suffix}), {RECORD_URL}",
            "capture_group": f"lyon/{site.lower()}",
            "source_sha256": source_hash,
            "source_rows": len(tracks),
            "observed_frames": len(people_per_frame),
            "observed_tracks": len({person for _, person in tracks}),
            "maximum_people_per_frame": max(people_per_frame.values()),
            "trajectories": f"{site.lower()}.csv",
            "fps": FPS,
            "bounds": bounds,
            "exits": [],
        }
        sites.append((spec, tracks))
    if {spec["split"] for spec, _ in sites} != {"train", "test"}:
        raise ValueError("Both training and held-out sites are required")
    output_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists() or any((output_dir / spec["trajectories"]).exists() for spec, _ in sites):
        raise ValueError("Use a new output directory for converted data")
    for spec, tracks in sites:
        with (output_dir / spec["trajectories"]).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("frame", "id", "x", "y"))
            writer.writerows((frame, person, *tracks[frame, person]) for frame, person in sorted(tracks))
    manifest = {
        "units": "metres",
        "dataset": {
            "source": RECORD_URL,
            "license": LICENSE_URL,
            "authors": ["Willy Garcia", "Baptiste Fray", "Alexandre Nicolas"],
            "subset": "published excerpts" if excerpts else "complete files for six selected sites",
            "coordinate_reference": "planar head-centre coordinates",
            "protocol": "location-level split",
        },
        "scenes": [spec for spec, _ in sites],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Directory containing official trajectory files")
    parser.add_argument("--output", type=Path, required=True, help="New directory for derived CSVs and manifest")
    parser.add_argument("--excerpts", action="store_true", help="Label partial public extracts for exploratory fits")
    args = parser.parse_args()
    try:
        print(prepare_manifest(args.input, args.output, excerpts=args.excerpts))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
