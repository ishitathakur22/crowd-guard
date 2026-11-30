"""Score a camera replay against independently annotated venue observations."""

import argparse
import json
import sys
import time
from bisect import bisect_left, bisect_right
from hashlib import file_digest
from math import isfinite
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.density import local_density
from backend.ingress import MeasuredGateArrivals
from backend.models import CellType
from backend.observations import ObservationFrame, ObservationPerson, covered_people, rasterize_coverage
from backend.prediction import PILEUP_DENSITY
from backend.simulation import SimulationEngine
from backend.venue import VenueLayout


ADVISORY_MATCH_RADIUS_M = 4


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_frames(path, *, expected_camera=None, expected_calibration_sha256=None,
                expected_video_sha256=None, provenance=None):
    """Read increasing media timestamps and metre-grid positions from JSONL."""
    frames = {}
    source = None
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            entry = json.loads(line)
            if not isinstance(entry, dict) or not isinstance(entry.get("people"), list):
                raise ValueError(f"{path} needs a frame object with a people array")
            identifiers = entry.get("camera_id"), entry.get("calibration_sha256"), entry.get("video_sha256")
            if frames and source != identifiers:
                raise ValueError(f"{path} contains multiple cameras, calibrations or videos")
            source = identifiers
            try:
                timestamp = float(entry["timestamp_sec"])
                people = tuple(ObservationPerson(**person) for person in entry["people"])
                valid = all(isfinite(p.x) and isfinite(p.y)
                            and (p.track_id is None or type(p.track_id) in (str, int)) for p in people)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path} contains an invalid timestamp or person record") from exc
            if not isfinite(timestamp) or timestamp < 0 or (frames and timestamp <= next(reversed(frames))):
                raise ValueError(f"{path} needs finite, increasing timestamps in seconds")
            if not valid:
                raise ValueError(f"{path} has an invalid position or track ID at {timestamp}")
            frames[timestamp] = people
    if not frames:
        raise ValueError(f"{path} contains no frames")
    if expected_calibration_sha256 is not None and source[:2] != (None, None):
        if source[:2] != (expected_camera, expected_calibration_sha256):
            raise ValueError(f"{path} was exported with a different camera calibration")
    if expected_video_sha256 is not None and source[2] != expected_video_sha256:
        raise ValueError(f"{path} needs the matching video fingerprint for this clip")
    if provenance is not None:
        provenance.update(
            camera_id=source[0], calibration_sha256=source[1], video_sha256=source[2],
            calibration_verified=expected_calibration_sha256 is not None
            and source[:2] == (expected_camera, expected_calibration_sha256),
            video_verified=expected_video_sha256 is not None and source[2] == expected_video_sha256,
        )
    return frames


def nearest_timestamp(times, timestamp, tolerance):
    index = bisect_left(times, timestamp)
    nearby = times[max(0, index - 1):index + 1]
    if not nearby:
        return None
    closest = min(nearby, key=lambda sample: abs(sample - timestamp))
    return closest if abs(closest - timestamp) <= tolerance else None


def count_grid(people, coverage):
    counts = np.zeros(coverage.shape)
    for person in covered_people(people, coverage):
        counts[int(person.y), int(person.x)] += 1
    return counts


def load_manual_headcounts(path):
    """Load independent totals in the calibrated visible footprint."""
    entries = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("manual headcounts must be a nonempty JSON list")
    samples = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each manual headcount must contain timestamp_sec and people")
        timestamp = entry.get("timestamp_sec")
        count = entry.get("people")
        if (type(timestamp) not in (int, float) or not isfinite(timestamp) or timestamp < 0
                or type(count) is not int or count < 0):
            raise ValueError("manual headcounts require finite timestamps and nonnegative integer counts")
        if timestamp in samples:
            raise ValueError(f"duplicate manual headcount at {timestamp}s")
        samples[float(timestamp)] = count
    return tuple({"timestamp_sec": timestamp, "people": count} for timestamp, count in sorted(samples.items()))


def score_manual_headcounts(venue, camera_frames, polygon, headcounts, tolerance):
    """Pair timestamps for count validation without needing foot-point labels."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("headcount tolerance must be finite and nonnegative")
    coverage = rasterize_coverage(polygon, venue.width, venue.height)
    coverage &= np.asarray(venue.grid()) != CellType.WALL.value
    times = sorted(camera_frames)
    rows, unmatched = [], []
    counts_by_time = {}
    for entry in headcounts:
        timestamp = entry["timestamp_sec"]
        match = nearest_timestamp(times, timestamp, tolerance)
        if match is None:
            unmatched.append(timestamp)
            continue
        if match not in counts_by_time:
            counts_by_time[match] = sum(1 for _ in covered_people(camera_frames[match], coverage))
        detected = counts_by_time[match]
        error = detected - entry["people"]
        rows.append({
            "timestamp_sec": timestamp,
            "detector_timestamp_sec": match,
            "detected_people": detected,
            "manual_people": entry["people"],
            "error_people": error,
            "absolute_error_people": abs(error),
        })
    return {
        "requested_samples": len(rows) + len(unmatched),
        "paired_samples": len(rows),
        "distinct_detector_frames": len(counts_by_time),
        "mae_people": float(np.mean([row["absolute_error_people"] for row in rows])) if rows else None,
        "mean_bias_people": float(np.mean([row["error_people"] for row in rows])) if rows else None,
        "unmatched_timestamps_sec": unmatched,
        "samples": rows,
    }


def count_gate_crossings(frames, venue, start, end, max_gap_sec):
    if not 0 <= start < end or not 0 < max_gap_sec < float("inf"):
        raise ValueError("provide an ordered counting window and positive frame gap")
    counts = {gate.gate_id: 0 for gate in venue.gates}
    previous = {}
    for timestamp, people in frames.items():
        if timestamp >= end + max_gap_sec:
            break
        current = {p.track_id: (p.x, p.y) for p in people if p.track_id is not None}
        if timestamp >= start:
            for track_id, position in current.items():
                if track_id not in previous:
                    continue
                at, point = previous[track_id]
                gap = timestamp - at
                if 0 < gap <= max_gap_sec:
                    for gate in venue.gates:
                        crossing = gate.inward_crossing_fraction(point, position)
                        if crossing is not None and start <= at + crossing * gap < end:
                            counts[gate.gate_id] += 1
        previous.update({track_id: (timestamp, point) for track_id, point in current.items()})
    return counts


def score_gate_count_windows(frames, venue, windows, max_gap_sec, *,
                             arrivals=None, coverage_contains=None):
    """Compare independent gate tallies where the replay supports tracking."""
    if not isfinite(max_gap_sec) or max_gap_sec <= 0:
        raise ValueError("max gate track gap must be positive and finite")
    times = sorted(frames)
    gates = {gate.gate_id: gate for gate in venue.gates}
    visibility = {}
    rows = []
    for entry in windows:
        start, end = entry["start_sec"], entry["end_sec"]
        gate_id = entry["gate_id"]
        if not 0 <= start < end or not isfinite(end):
            raise ValueError("gate count windows require finite ordered times")
        if gate_id not in gates:
            raise ValueError(f"unknown gate in count window: {gate_id}")
        if coverage_contains is not None and gate_id not in visibility:
            left, right = gates[gate_id].line
            visible = coverage_contains(*left) and coverage_contains(*right)
            if visible:
                segments = max(1, int(np.ceil(2 * np.linalg.norm(np.subtract(right, left)))))
                visible = all(coverage_contains(*point)
                              for point in np.linspace(left, right, segments + 1)[1:-1])
            visibility[gate_id] = visible
        first = max(0, bisect_right(times, start) - 1)
        last = min(len(times) - 1, bisect_left(times, end))
        samples = times[first:last + 1]
        expected = None
        untracked = None
        if arrivals is not None:
            expected = arrivals.expected_by_gate(start, end - start).get(gate_id)
        if visibility.get(gate_id) is False:
            status, detected = "gate_outside_coverage", None
        elif (len(samples) < 2 or samples[0] - start > max_gap_sec
                or end - samples[-1] > max_gap_sec
                or any(b - a > max_gap_sec for a, b in zip(samples, samples[1:]))):
            status, detected = "missing_frame_coverage", None
        else:
            relevant = {stamp: frames[stamp] for stamp in samples}
            tracked = untracked = 0
            for people in relevant.values():
                for person in people:
                    if person.track_id is None:
                        untracked += 1
                    else:
                        tracked += 1
            if untracked and not tracked:
                status, detected = "missing_track_ids", None
            else:
                status = "partial_tracking" if untracked else "scored"
                detected = count_gate_crossings(relevant, venue, start, end, max_gap_sec)[gate_id]
        rows.append({
            **entry, "status": status, "matched_frames": len(samples),
            "untracked_person_samples": untracked,
            "detected": detected, "profile_expected": expected,
            "absolute_error_people": abs(detected - entry["count"]) if status == "scored" else None,
        })
    return rows


def _score(predicted, actual, current_truth, coverage, neighborhood):
    p, a = local_density(predicted)[neighborhood], local_density(actual)[neighborhood]
    score = {
        "density_mae_people_m2": float(np.mean(np.abs(p - a))),
        "occupancy_error_people": float(abs(predicted[coverage].sum() - actual[coverage].sum())),
    }
    if current_truth is None:
        return score
    initially_clear = local_density(current_truth)[neighborhood] < PILEUP_DENSITY
    forecast_breach = (p >= PILEUP_DENSITY) & initially_clear
    actual_breach = (a >= PILEUP_DENSITY) & initially_clear
    return {
        **score,
        "observed_breach_cells": int(actual_breach.sum()),
        "true_alert_cells": int((forecast_breach & actual_breach).sum()),
        "missed_alert_cells": int((~forecast_breach & actual_breach).sum()),
        "false_alert_cells": int((forecast_breach & ~actual_breach).sum()),
    }


def summarize_horizon(entries):
    summary = {"paired_samples": len(entries)}
    for metric in ("density_mae_people_m2", "occupancy_error_people"):
        if not entries:
            summary[metric] = None
            continue
        model = float(np.mean([row["model"][metric] for row in entries]))
        persistence = float(np.mean([row["persistence"][metric] for row in entries]))
        summary[metric] = {
            "model": model,
            "persistence": persistence,
            "skill_vs_persistence": 1 - model / persistence if persistence > 0 else None,
        }
    for estimator in ("model", "persistence"):
        summary[f"{estimator}_breaches"] = {
            "paired_samples": sum("observed_breach_cells" in row[estimator] for row in entries),
            **{metric: sum(row[estimator].get(metric, 0) for row in entries)
               for metric in ("observed_breach_cells", "true_alert_cells",
                              "missed_alert_cells", "false_alert_cells")},
        }
    return summary


def score_advisories(warnings, neighborhood, first_breach, fully_sampled, *, walkable=None):
    """Score the advisories actually shown to operators at a forecast cut."""
    y, x = np.indices(neighborhood.shape)
    entries = []
    for warning in warnings:
        wx, wy = warning["cell_x"], warning["cell_y"]
        if warning["eta_sec"] <= 0 or not neighborhood[wy, wx]:
            continue
        nearby = (x - wx) ** 2 + (y - wy) ** 2 <= ADVISORY_MATCH_RADIUS_M ** 2
        first = float(first_breach[nearby & neighborhood].min())
        observed_area = walkable is None or not np.any(nearby & walkable & ~neighborhood)
        entries.append({
            "warning_id": warning["warning_id"],
            "forecast_eta_sec": warning["eta_sec"],
            "outcome": ("matched" if isfinite(first) else
                        "false_alert" if fully_sampled and observed_area else "insufficient_reference"),
            "lead_time_sec": first if isfinite(first) else None,
            "eta_error_sec": warning["eta_sec"] - first if isfinite(first) else None,
        })
    return entries


def summarize_seconds(values):
    if not values:
        return None
    return {"min": min(values), "median": float(np.median(values)), "max": max(values)}


def summarize_warnings(entries, requested_cuts):
    with_future = [row for row in entries if row["native_future_samples"]]
    complete = [row for row in entries if row["false_alert_cells"] is not None]
    lead_times = [lead for row in entries for lead in row["lead_times_sec"]]
    advisories = [advisory for row in entries for advisory in row["operator_advisories"]]
    matched_advisories = [advisory for advisory in advisories if advisory["outcome"] == "matched"]
    return {
        "requested_cuts": requested_cuts,
        "cuts_with_initial_reference": len(entries),
        "cuts_with_future_reference": len(with_future),
        "fully_sampled_cuts": len(complete),
        "observed_breach_cells": sum(row["observed_breach_cells"] for row in with_future) if with_future else None,
        "true_alert_cells": len(lead_times) if with_future else None,
        "missed_alert_cells": sum(row["missed_cells"] for row in with_future) if with_future else None,
        "false_alert_cells": sum(row["false_alert_cells"] for row in complete) if complete else None,
        "unverified_alert_cells": sum(row["unverified_alert_cells"] for row in entries) if entries else None,
        "lead_time_sec": summarize_seconds(lead_times),
        "operator_advisories": {
            "issued": len(advisories),
            "matched": len(matched_advisories),
            "false_alerts": sum(row["outcome"] == "false_alert" for row in advisories),
            "unverified": sum(row["outcome"] == "insufficient_reference" for row in advisories),
            "lead_time_sec": summarize_seconds([row["lead_time_sec"] for row in matched_advisories]),
            "eta_error_sec": summarize_seconds([row["eta_error_sec"] for row in matched_advisories]),
        },
    }


def evaluate(venue, camera_frames, truth_frames, polygon, cuts, horizons, step,
             tolerance, seed, arrivals=None):
    coverage = rasterize_coverage(polygon, venue.width, venue.height)
    walkable = np.asarray(venue.grid()) != CellType.WALL.value
    neighborhood = coverage & walkable & (local_density(coverage | ~walkable) >= 1.0)
    coverage &= walkable
    if not neighborhood.any():
        raise ValueError("coverage needs a complete walkable scoring neighborhood")
    # In-bounds walls and the zero padding beyond the grid supply known density.
    # An uncovered walkable neighbor is the part that makes a warning unscorable.
    warning_neighborhood = coverage & (local_density(walkable & ~coverage) == 0)
    truth_times = sorted(truth_frames)
    longest_horizon = max(horizons)
    forecast_steps = range(step, longest_horizon + 1, step)
    results = {str(horizon): [] for horizon in horizons}
    warning_windows = {str(horizon): [] for horizon in horizons}
    warning_results = []
    headcounts = []
    forecast_protocol = None
    for idx, cut in enumerate(cuts):
        if cut not in camera_frames:
            raise ValueError(f"cut {cut} must identify an exact camera timestamp")
        current = camera_frames[cut]
        first_future = bisect_right(truth_times, cut)
        annotation_time = truth_times[first_future - 1] if first_future else None
        if annotation_time is not None and annotation_time < cut - tolerance:
            annotation_time = None
        engine = SimulationEngine(venue=venue, shadow_mode=True, measured_arrivals=arrivals, seed=seed)
        engine.auto_ingress = False
        engine.prediction_interval = 1
        engine.prediction_engine.snapshot_interval_sec = step
        engine.prediction_engine.horizon_minutes = (longest_horizon + 0.01) / 60
        engine.prediction_engine.max_snapshots = len(forecast_steps)
        if forecast_protocol is None:
            prediction = engine.prediction_engine
            forecast_protocol = {
                "model": prediction.spatial_model,
                "integration_step_sec": prediction.sim_dt,
                "snapshot_step_sec": prediction.snapshot_interval_sec,
                "snapshot_offsets_sec": list(forecast_steps),
                "ensemble_replicates": prediction.ensemble_replicates,
                "shadow_mode": engine.shadow_mode,
                "initial_density": "calibrated_detector_frame",
                "persistence_baseline": "same_detector_frame_at_every_horizon",
                "future_ingress": "measured_gate_profile" if arrivals is not None else "disabled",
            }
        accepted = engine.ingest_observation(ObservationFrame(
            "replay", "evaluation", f"cut-{idx}", 0, cut, time.monotonic(), current,
            calibration_revision="evaluation-v1", coverage=polygon,
        ))
        if not accepted:
            raise ValueError(f"the engine rejected replay cut {cut}")
        engine.update()
        forecast = dict(engine.prediction_engine.last_forecast_grids)
        if any(horizon not in forecast for horizon in forecast_steps):
            raise ValueError(f"incomplete forecast produced for calibrated replay cut {cut}")
        seed_grid = count_grid(current, coverage)
        current_truth = None if annotation_time is None else count_grid(truth_frames[annotation_time], coverage)
        headcount_error = (None if current_truth is None else
                           int(abs(current_truth.sum() - seed_grid.sum())))
        if current_truth is not None:
            headcounts.append({
                "cut_sec": cut, "annotation_sec": annotation_time,
                "camera_people": int(seed_grid.sum()), "annotated_people": int(current_truth.sum()),
                "absolute_error_people": headcount_error,
            })
        for horizon in horizons:
            at = nearest_timestamp(truth_times, cut + horizon, tolerance)
            if at is None:
                continue
            reference = count_grid(truth_frames[at], coverage)
            report = {
                "cut_sec": cut,
                "annotation_sec": at,
                "camera_count_error_people": headcount_error,
                "model": _score(forecast[horizon], reference, current_truth, coverage, neighborhood),
                "persistence": _score(seed_grid, reference, current_truth, coverage, neighborhood),
            }
            results[str(horizon)].append(report)

        if current_truth is None:
            continue
        initially_clear = warning_neighborhood & (local_density(current_truth) < PILEUP_DENSITY)
        first_breach = np.full(coverage.shape, np.inf)
        issued = np.zeros(coverage.shape, dtype=bool)
        next_reference = first_future
        matched = 0
        for requested, horizon in enumerate(forecast_steps, start=1):
            end = cut + horizon
            after_end = bisect_right(truth_times, end, lo=next_reference)
            for stamp in truth_times[next_reference:after_end]:
                reference = count_grid(truth_frames[stamp], coverage)
                newly = initially_clear & np.isinf(first_breach) & (local_density(reference) >= PILEUP_DENSITY)
                first_breach[newly] = stamp - cut
            matched += int(after_end > next_reference and truth_times[after_end - 1] >= end - tolerance)
            next_reference = after_end
            issued |= initially_clear & (local_density(forecast[horizon]) >= PILEUP_DENSITY)
            key = str(horizon)
            if key not in warning_windows:
                continue
            occurred = np.isfinite(first_breach)
            fully_sampled = matched == requested
            unmatched = int((issued & ~occurred).sum())
            window = {
                "cut_sec": cut,
                "matched_future_samples": matched,
                "requested_future_samples": requested,
                "native_future_samples": after_end - first_future,
                "observed_breach_cells": int(occurred.sum()),
                "missed_cells": int((occurred & ~issued).sum()),
                "false_alert_cells": unmatched if fully_sampled else None,
                "unverified_alert_cells": 0 if fully_sampled else unmatched,
                "lead_times_sec": first_breach[occurred & issued].tolist(),
                "operator_advisories": score_advisories(
                    (warning for warning in engine.forecast_warnings if warning["eta_sec"] <= horizon),
                    warning_neighborhood, first_breach, fully_sampled, walkable=walkable,
                ),
            }
            warning_windows[key].append(window)
        longest_window = warning_windows[str(longest_horizon)][-1]
        if longest_window["native_future_samples"]:
            warning_results.append(longest_window)
    return {
        "seed": seed,
        "forecast_protocol": forecast_protocol,
        "observed_cells": int(coverage.sum()),
        "scored_neighborhoods": int(neighborhood.sum()),
        "warning_scored_neighborhoods": int(warning_neighborhood.sum()),
        "threshold_people_m2": PILEUP_DENSITY,
        "requested_cuts": len(cuts),
        "headcounts_at_cuts": headcounts,
        "observations_per_horizon": {key: len(entries) for key, entries in results.items()},
        "summary_by_horizon_sec": {key: summarize_horizon(entries) for key, entries in results.items()},
        "by_horizon_sec": results,
        "warning_summary_by_horizon_sec": {
            key: summarize_warnings(entries, len(cuts)) for key, entries in warning_windows.items()
        },
        "forecast_cells_by_cut": warning_results,
        "lead_time_basis": "seconds from the cut to the first annotated breach within the horizon",
        "advisory_match_radius_m": ADVISORY_MATCH_RADIUS_M,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venue", type=Path, required=True)
    parser.add_argument("--camera", type=Path, required=True, help="detected people JSONL")
    parser.add_argument("--truth", type=Path, required=True, help="independently annotated people JSONL")
    parser.add_argument("--coverage", type=Path, required=True, help="camera calibration or measured coverage JSON")
    parser.add_argument("--reference-label", required=True, help="identifier for the held-out reference")
    parser.add_argument("--cuts", type=float, nargs="+", required=True)
    parser.add_argument("--horizons", type=int, nargs="+", default=[60, 180, 300])
    parser.add_argument("--step", type=int, default=60)
    parser.add_argument("--tolerance", type=float, default=0.25, help="timestamp tolerance in seconds")
    parser.add_argument("--arrival-profile", type=Path)
    parser.add_argument("--gate-counts", type=Path, help="manual directional gate count intervals JSON")
    parser.add_argument("--max-track-gap", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.camera.resolve() == args.truth.resolve():
        parser.error("provide a separate, independently annotated reference")
    if args.step <= 0 or any(h < args.step or h % args.step for h in args.horizons):
        parser.error("horizons must be positive multiples of step")
    if not 0 <= args.tolerance < args.step / 2 or not 0 < args.max_track_gap < float("inf"):
        parser.error("use a nonnegative tolerance below half the forecast step and a positive track gap")
    if not all(isfinite(cut) and cut >= 0 for cut in args.cuts):
        parser.error("cut times must be finite and nonnegative")
    if len(set(args.cuts)) != len(args.cuts) or len(set(args.horizons)) != len(args.horizons):
        parser.error("provide distinct cuts and forecast horizons")
    inputs = {
        "venue": args.venue, "camera": args.camera, "truth": args.truth, "coverage": args.coverage,
        "arrival_profile": args.arrival_profile, "gate_counts": args.gate_counts,
    }
    if args.out.resolve() in {path.resolve() for path in inputs.values() if path is not None}:
        parser.error("write the report to a separate path")
    venue = VenueLayout.load(args.venue)
    calibration = json.loads(args.coverage.read_text(encoding="utf-8"))
    camera_id = calibration.get("camera_id") if isinstance(calibration, dict) else None
    provenance = {}
    frames = load_frames(args.camera, expected_camera=camera_id,
                         expected_calibration_sha256=fingerprint(args.coverage) if camera_id else None,
                         provenance=provenance)
    if isinstance(calibration, dict):
        if (calibration.get("grid_width"), calibration.get("grid_height")) != (venue.width, venue.height):
            parser.error("calibration grid dimensions must match the venue")
        calibration = calibration["coverage_polygon_grid"]
    polygon = tuple(map(tuple, calibration))
    arrivals = MeasuredGateArrivals.load(args.arrival_profile) if args.arrival_profile else None
    report = evaluate(venue, frames, load_frames(args.truth), polygon, args.cuts,
                      args.horizons, args.step, args.tolerance, args.seed, arrivals)
    report["reference_label"] = args.reference_label
    report["detector_export"] = provenance
    report["inputs_sha256"] = {name: fingerprint(path) for name, path in inputs.items() if path}
    if args.gate_counts:
        windows = json.loads(args.gate_counts.read_text(encoding="utf-8"))
        report["gate_crossings"] = score_gate_count_windows(
            frames, venue, windows, args.max_track_gap, arrivals=arrivals
        )
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
