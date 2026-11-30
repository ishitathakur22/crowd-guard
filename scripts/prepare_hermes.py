"""Convert published Jülich HERMES bottleneck tracks for CrowdGuard evaluation."""

import argparse
import csv
from hashlib import file_digest
from io import BytesIO
import json
from math import ceil, floor, isfinite
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.venue import VenueLayout  # noqa: E402

ARCHIVE = "https://doi.org/10.34735/ped.2009.6"
EXPERIMENT = "https://doi.org/10.1016/j.trpro.2014.09.005"
ZENODO_RECORD = "https://doi.org/10.5281/zenodo.1054017"
ZENODO_ZIP_MD5 = "d77b85c3ea8addb8a6e6062948664f0a"
ZENODO_TRAIN_RUNS = ("uo-180-095.txt", "uo-180-120.txt")
ZENODO_TEST_RUNS = ("uo-180-070.txt", "uo-180-180.txt")
FPS = 16
UNITS = {"cm": 0.01, "m": 1.0}


def read_tracks(path, unit="cm"):
    """Read ID/frame/x/y/z text, preserving native frame numbers and gaps."""
    scale = UNITS[unit]
    samples = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                if match := re.match(r"#\s*(?:framerate|fps)\s*[:=]\s*([0-9.]+)", line, re.I):
                    if float(match[1]) != FPS:
                        raise ValueError(f"{path.name}:{line_number}: HERMES expects {FPS} fps")
                if match := re.match(r"#\s*unit\s*[:=]\s*(cm|m)\b", line, re.I):
                    if match[1].lower() != unit:
                        raise ValueError(f"{path.name}:{line_number}: coordinate unit differs from --unit")
                continue
            try:
                person, frame, x_coord, y_coord, height, *_ = line.split()
                ident, frame = int(person), int(frame)
                xy = (float(x_coord) * scale, float(y_coord) * scale)
                if frame < 0 or ident < 0 or not all(map(isfinite, (*xy, float(height)))):
                    raise ValueError("need nonnegative person/frame IDs and finite positions")
                observations = samples.setdefault(frame, {})
                if ident in observations:
                    raise ValueError("duplicate frame/person")
                observations[ident] = xy
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
    if not samples:
        raise ValueError(f"{path.name}: no trajectory rows")
    return {frame: dict(sorted(people.items())) for frame, people in sorted(samples.items())}


def source_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def dataset_info():
    return {
        "name": "HERMES wide-bottleneck experiment",
        "publisher": "Forschungszentrum Jülich Pedestrian Dynamics Data Archive",
        "source": ARCHIVE,
        "experiment": EXPERIMENT,
        "coordinate_reference": "overhead pedestrian trajectories",
        "fps": FPS,
    }


def track_summary(frames):
    return {
        "observed_frames": len(frames),
        "observed_tracks": len({person for points in frames.values() for person in points}),
        "maximum_people_per_frame": max(map(len, frames.values()), default=0),
    }


def geometry_for_fit(frames, layout):
    if layout is None:
        x, y = zip(*(xy for people in frames.values() for xy in people.values()))
        # Computational padding provides boundaries for the model, with no claim
        # about the positions of experimental walls or exits.
        return {
            "bounds": [floor(min(x)) - 2, floor(min(y)) - 2, ceil(max(x)) + 2, ceil(max(y)) + 2],
            "exits": [],
            "geometry_source": "padded_observation_extent",
        }
    x0, y0 = layout.origin_m
    bounds = (x0, y0, x0 + layout.width, y0 + layout.height)
    outside = any(not (bounds[0] <= x < bounds[2] and bounds[1] <= y < bounds[3])
                  for points in frames.values() for x, y in points.values())
    if outside:
        raise ValueError("a trajectory falls outside the mapped layout; verify origin and bounds")
    return {
        "bounds": list(bounds),
        "exits": [[x0 + x, y0 + y] for x, y in layout.exits],
        "wall_cells": [list(wall) for wall in layout.walls],
        "geometry_source": "provided_venue_layout",
    }


def read_layouts(path):
    if path is None:
        return {}
    entries = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, dict):
        raise ValueError("layouts must map a trajectory file stem to a venue JSON path")
    result = {}
    for trial, layout in entries.items():
        key = trial.lower()
        if key in result or not isinstance(layout, str) or not layout.strip():
            raise ValueError("layout keys must identify unique trials and local JSON paths")
        result[key] = VenueLayout.load(path.parent / layout)
    return result


def prepare_fit(train, test, output, *, unit="cm", layouts=None, dataset=None):
    """Write a whole-run split using native measurements directly; video is optional."""
    if not train or not test:
        raise ValueError("provide at least one complete recorded run for each split")
    if output.exists():
        raise FileExistsError(f"choose a new output directory: {output}")
    layouts = layouts or {}
    source_label = dataset["name"] if dataset else "Jülich HERMES"
    capture_namespace = dataset["source"] if dataset else "hermes"
    dataset = dataset or dataset_info()
    scenes, seen_trials, seen_sources = [], set(), set()
    for split, paths in (("train", train), ("test", test)):
        for path in paths:
            trial = path.stem.lower()
            digest = source_sha256(path)
            if trial in seen_trials or digest in seen_sources:
                raise ValueError("each trial and source must occur only once")
            seen_trials.add(trial)
            seen_sources.add(digest)
            frames = read_tracks(path, unit)
            spec = {
                "id": trial,
                "split": split,
                "source": f"{source_label} {trial} ({dataset['source']})",
                "capture_group": f"{capture_namespace}/{trial}",
                "source_sha256": digest,
                "trajectories": f"{trial}.csv",
                "fps": FPS,
                **track_summary(frames),
                **geometry_for_fit(frames, layouts.get(trial)),
            }
            scenes.append((spec, frames))
    if unknown := layouts.keys() - seen_trials:
        raise ValueError(f"layout provided for unknown trial: {', '.join(sorted(unknown))}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".hermes-", dir=output.parent) as scratch:
        bundle = Path(scratch) / "bundle"
        bundle.mkdir()
        for spec, frames in scenes:
            with (bundle / spec["trajectories"]).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("frame", "id", "x", "y"))
                writer.writerows((frame, person, x, y)
                                 for frame, people in frames.items() for person, (x, y) in people.items())
        manifest = {
            "units": "metres",
            "dataset": {
                **dataset,
                "protocol": "whole-run holdout within one apparatus and participant pool",
                "source_coordinate_unit": unit,
            },
            "scenes": [spec for spec, _ in scenes],
        }
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        bundle.rename(output)
    return output / "manifest.json"


def prepare_zenodo_fit(archive, output):
    """Convert the publisher's fixed four-run, 16 fps bottleneck archive."""
    with archive.open("rb") as stream:
        if file_digest(stream, "md5").hexdigest() != ZENODO_ZIP_MD5:
            raise ValueError("ZIP does not match the checksum published for Zenodo record 1054017")
    dataset = {
        "name": "Tordeux et al. measured bottleneck runs",
        "source": ZENODO_RECORD,
        "publisher": "Zenodo",
        "archive_sha256": source_sha256(archive),
        "coordinate_reference": "overhead pedestrian trajectories",
        "fps": FPS,
        "train_widths_m": [0.95, 1.20],
        "held_out_widths_m": [0.70, 1.80],
    }
    with TemporaryDirectory(prefix="crowdguard-zenodo-") as temporary, ZipFile(archive) as parent:
        with ZipFile(BytesIO(parent.read("Bottleneck_Data.zip"))) as runs:
            for name in (*ZENODO_TRAIN_RUNS, *ZENODO_TEST_RUNS):
                (Path(temporary) / name).write_bytes(runs.read(name))
        train = [Path(temporary) / name for name in ZENODO_TRAIN_RUNS]
        test = [Path(temporary) / name for name in ZENODO_TEST_RUNS]
        return prepare_fit(train, test, output, dataset=dataset)


def prepare_replay(source, layout_path, first_frame, last_frame, output, *, unit="cm"):
    """Export published labels to media-time JSONL after explicit clip alignment."""
    if not 0 <= first_frame < last_frame:
        raise ValueError("provide an increasing inclusive source frame range for the clip")
    if output.exists():
        raise FileExistsError(f"choose a new output directory: {output}")
    venue = VenueLayout.load(layout_path)
    samples = {}
    for frame, points in read_tracks(source, unit).items():
        if first_frame <= frame <= last_frame:
            people = []
            for person, world in points.items():
                x, y = venue.world_to_grid(world)
                if 0 <= x < venue.width and 0 <= y < venue.height:
                    people.append({"x": x, "y": y, "track_id": person})
            samples[frame] = people
    if not any(samples.values()):
        raise ValueError("no published positions intersect the specified clip and venue")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".hermes-", dir=output.parent) as scratch:
        bundle = Path(scratch) / "bundle"
        bundle.mkdir()
        with (bundle / "annotations.jsonl").open("w", encoding="utf-8") as stream:
            for frame, people in samples.items():
                row = {"timestamp_sec": (frame - first_frame) / FPS, "people": people}
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        report = {
            **dataset_info(),
            "reference_label": f"published HERMES trajectory labels ({source.stem})",
            "source_coordinate_unit": unit,
            "source_sha256": source_sha256(source),
            "venue_sha256": source_sha256(layout_path),
            "first_clip_source_frame": first_frame,
            "last_clip_source_frame": last_frame,
            "observed_frames": len(samples),
            "missing_source_frames": last_frame - first_frame + 1 - len(samples),
            "trajectory_samples_in_venue": sum(map(len, samples.values())),
        }
        (bundle / "reference.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        bundle.rename(output)
    return output / "annotations.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="prepare whole-run training and held-out data")
    fit.add_argument("--train", type=Path, nargs="+", required=True)
    fit.add_argument("--test", type=Path, nargs="+", required=True)
    fit.add_argument("--layouts", type=Path, help="JSON mapping run stems to venue layout files")
    zenodo = commands.add_parser("zenodo-fit", help="prepare the separate Zenodo 1054017 benchmark ZIP")
    zenodo.add_argument("archive", type=Path)
    zenodo.add_argument("--out", type=Path, required=True, help="new output directory")
    replay = commands.add_parser("replay", help="prepare independent labels for mapped footage")
    replay.add_argument("--trajectory", type=Path, required=True)
    replay.add_argument("--venue", type=Path, required=True)
    replay.add_argument("--first-video-frame", type=int, required=True)
    replay.add_argument("--last-video-frame", type=int, required=True)
    for command in (fit, replay):
        command.add_argument("--unit", choices=UNITS, default="cm", help="archive coordinate unit")
        command.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    try:
        if args.command == "fit":
            result = prepare_fit(args.train, args.test, args.out, unit=args.unit, layouts=read_layouts(args.layouts))
        elif args.command == "zenodo-fit":
            result = prepare_zenodo_fit(args.archive, args.out)
        else:
            result = prepare_replay(args.trajectory, args.venue, args.first_video_frame,
                                    args.last_video_frame, args.out, unit=args.unit)
    except (OSError, TypeError, ValueError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))
    print(result)


if __name__ == "__main__":
    main()
