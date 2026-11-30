"""Fit the Social Force Model on scene-split trajectories and score on held-out scenes.

Example:
    python scripts/fit_sfm.py path/to/manifest.json --output benchmarks/sfm_fit.json

Export OpenTraj tracks to CSV with integer frame/id and metre x/y columns.
Each manifest scene declares an effective fps after any downsampling:

    {"units": "metres", "scenes": [
        {"id": "scene-a", "split": "train", "source": "dataset/scene-a",
         "trajectories": "scene-a.csv", "fps": 2.5, "bounds": [-5, 0, 25, 10],
         "exits": [[25, 5]]},
        {"id": "scene-b", "split": "test", "source": "dataset/scene-b",
         "trajectories": "scene-b.csv", "fps": 2.5, "bounds": [-5, 0, 25, 10],
         "exits": []}
    ]}

Use actual exit locations where known. Optional wall_cells are integer one-metre
indices from the lower bound. Supply an exit_events CSV (frame,id) when departures
are annotated throughout the scene. Tracking loss and clip end are missing data.
"""

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from backend.datasets import TrajectoryScene, load_trajectory_scenes  # noqa: E402
from backend.metrics import (  # noqa: E402
    displacement_errors,
    exit_time_curve,
    nearest_neighbor_distances,
    overlap_rate,
)
from backend.models import Agent, Point  # noqa: E402
from backend.physics import SocialForceModel  # noqa: E402
from backend.physics_parameters import DEFAULT_SFM, INTERACTION_CUTOFF, SFMParameters  # noqa: E402
from backend.rng import DEFAULT_SEED, Rng  # noqa: E402


FORMAT_VERSION = 3
BODY_RADIUS_M = 0.30
EXIT_RADIUS_M = 0.50
SEARCH_BOUNDS = {
    "A": (100.0, 1800.0),
    "B": (0.04, 0.24),
    "tau": (0.20, 1.0),
    "desired_speed_mean": (0.6, 2.0),
    "desired_speed_std": (0.0, 0.45),
}
CONTACT_BOUNDS = {"k": (1000.0, 8000.0), "kappa": (1000.0, 14000.0)}
ANGULAR_BOUNDS = {"rear_force_weight": (0.0, 1.0)}
# At this separation, the strongest candidate retains exp(-3) of its surface
# repulsion. The model's wider hard cutoff includes much weaker interactions.
REPULSION_EVIDENCE_M = min(INTERACTION_CUTOFF, 2 * BODY_RADIUS_M + 3 * SEARCH_BOUNDS["B"][1])
COINCIDENCE_LIMIT_M = 0.05


@dataclass(frozen=True)
class Window:
    cut_frame: int
    people: tuple[int, ...]
    pos: np.ndarray
    vel: np.ndarray
    goal: np.ndarray
    speed_draws: np.ndarray
    observations: tuple[dict, ...]
    confirmed_exit_times: list[float] | None


def _prepare_scene(scene: TrajectoryScene, horizon_seconds, window_limit, seed,
                   velocity_history_sec=0.0):
    """Seed tracks from the cut and its predecessor, using older contiguous samples if requested."""
    steps = math.floor(horizon_seconds * scene.fps + 1e-9)
    if steps < 1:
        raise ValueError(f"{scene.scene_id}: forecast horizon is shorter than a frame")
    last = max(scene.frames)
    cuts = []
    for frame in sorted(scene.frames):
        previous = scene.frames.get(frame - 1)
        if previous is None or frame + steps > last:
            continue
        people = scene.frames[frame].keys() & previous.keys()
        if people:
            cuts.append(frame)
    if not cuts:
        raise ValueError(f"{scene.scene_id}: no usable forecast cuts at this horizon")
    selected = np.linspace(0, len(cuts) - 1, min(window_limit, len(cuts)), dtype=int)
    origin = np.array(scene.bounds[:2])
    exits = np.asarray(scene.exits).reshape(-1, 2) - origin
    dt = 1 / scene.fps
    rng = Rng(seed).derive(scene.scene_id)
    draws = {}
    windows = []
    for index in selected:
        frame = cuts[index]
        cohort = scene.frames[frame].keys() & scene.frames[frame - 1].keys()
        people = tuple(sorted(cohort))
        for person in cohort - draws.keys():
            draws[person] = float(rng.derive(str(person)).gen.standard_normal())
        pos = np.asarray([scene.frames[frame][person] for person in people]) - origin
        prev = np.asarray([scene.frames[frame - 1][person] for person in people]) - origin
        vel = (pos - prev) / dt
        lookback = min(velocity_history_sec, frame / scene.fps)
        past_frames = math.floor(lookback * scene.fps + 1e-9)
        if past_frames >= 2:
            vel = _initialized_velocities(scene, people, frame, past_frames, vel)
        goal = _goals(pos, vel, exits, horizon_seconds)
        observations = tuple(
            {person: tuple(np.asarray(point) - origin)
             for person, point in scene.frames.get(frame + step, {}).items()
             if person in cohort}
            for step in range(1, steps + 1)
        )
        exits_times = None
        if scene.exit_frames is not None:
            exits_times = [(scene.exit_frames[person] - frame) * dt for person in people
                           if frame < scene.exit_frames.get(person, -1) <= frame + steps]
        windows.append(Window(frame, people, pos, vel, goal,
                              np.array([draws[person] for person in people]),
                              observations, exits_times))
    if not any(any(window.observations) for window in windows):
        raise ValueError(f"{scene.scene_id}: selected cuts have no matched future samples")
    return windows


def _initialized_velocities(scene, people, cut, past_frames, fallback):
    """Fit a slope to each person's contiguous observed history, ending at the cut."""
    velocities = fallback.copy()
    for index, person in enumerate(people):
        observed = []
        for frame in range(cut, cut - past_frames - 1, -1):
            point = scene.frames.get(frame, {}).get(person)
            if point is None:
                break
            observed.append(point)
        if len(observed) > 2:
            time = -np.arange(len(observed)) / scene.fps
            time -= time.mean()
            displacement = np.asarray(observed) - observed[0]
            velocities[index] = time @ displacement / (time @ time)
    return velocities


def _interaction_support(scene, windows):
    """Count measured interaction opportunities in the windows used by a split."""
    sampled_frames = set()
    close_pairs, side_or_rear_pairs, overlapping_pairs, wall_samples = set(), set(), set(), set()
    walls = set(scene.walls)
    for window in windows:
        goals = dict(zip(window.people, window.goal))
        for step, observations in enumerate((dict(zip(window.people, window.pos)), *window.observations)):
            if not observations:
                continue
            frame = window.cut_frame + step
            sampled_frames.add(frame)
            people = sorted(observations)
            positions = np.asarray([observations[person] for person in people])
            if walls:
                for person, (x, y) in zip(people, positions.astype(int)):
                    if any((x + dx, y + dy) in walls for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                        wall_samples.add((frame, person))
            src, dst = np.triu_indices(len(people), 1)
            delta = positions[dst] - positions[src]
            distances = np.linalg.norm(delta, axis=1)
            close = (distances >= COINCIDENCE_LIMIT_M) & (distances <= REPULSION_EVIDENCE_M)
            for left, right, offset, distance in zip(src[close], dst[close], delta[close], distances[close]):
                pair = (frame, people[left], people[right])
                close_pairs.add(pair)
                if distance < 2 * BODY_RADIUS_M:
                    overlapping_pairs.add(pair)
                toward_right = goals[people[left]] - positions[left]
                toward_left = goals[people[right]] - positions[right]
                if ((np.linalg.norm(toward_right) > 0.1 and toward_right @ offset <= 0)
                        or (np.linalg.norm(toward_left) > 0.1 and toward_left @ offset >= 0)):
                    side_or_rear_pairs.add(pair)
    return {
        "sampled_frames": len(sampled_frames),
        "close_pair_frames": len(close_pairs),
        "unique_close_pairs": len({(first, second) for _, first, second in close_pairs}),
        "side_or_rear_pair_frames": len(side_or_rear_pairs),
        "overlapping_pair_frames": len(overlapping_pairs),
        "verified_overlap_pair_frames": len(overlapping_pairs) if scene.contacts_measured else 0,
        "wall_person_frames": len(wall_samples),
    }


def _goals(pos, vel, exits, horizon_seconds):
    if not len(exits):
        return pos + vel * (horizon_seconds + 2.0)
    towards_exits = exits[None, :, :] - pos[:, None, :]
    distances = np.linalg.norm(towards_exits, axis=2)
    forward = np.einsum("ijk,ik->ij", towards_exits, vel) > 0
    distances[forward.any(axis=1)[:, None] & ~forward] = np.inf
    return exits[np.argmin(distances, axis=1)]


def _rollout(scene, window, parameters: SFMParameters | None):
    """Return metre positions at each observation frame and first mapped exits."""
    dt = 1 / scene.fps
    substeps = max(1, math.ceil(dt / 0.1 - 1e-9))
    pos = window.pos
    if parameters is not None:
        width, height = scene.grid_size
        sfm = SocialForceModel(dt=dt / substeps, grid_width=width, grid_height=height,
                               parameters=parameters)
        speeds = np.clip(parameters.desired_speed_mean +
                         parameters.desired_speed_std * window.speed_draws, 0.3, 3.5)
        agents = [
            Agent(id=person, pos=Point(x=x, y=y), vel=Point(x=vx, y=vy),
                  goal=Point(x=gx - 0.5, y=gy - 0.5), desired_speed=float(speed))
            for person, (x, y), (vx, vy), (gx, gy), speed in
            zip(window.people, window.pos, window.vel, window.goal, speeds)
        ]
    remaining = np.full(len(window.people), bool(scene.exits))
    exits = []
    positions = []
    for index in range(1, len(window.observations) + 1):
        if parameters is None:
            pos = window.pos + window.vel * (index * dt)
        else:
            for _ in range(substeps):
                sfm.update_positions(agents, scene.walls)
            pos = np.asarray([(a.pos.x, a.pos.y) for a in agents])
        positions.append(pos)
        reached = remaining & (np.linalg.norm(pos - window.goal, axis=1) <= EXIT_RADIUS_M)
        exits.extend([index * dt] * int(reached.sum()))
        remaining[reached] = False
        if parameters is not None:
            for idx in np.flatnonzero(reached):
                agents[idx].status = "arrived"
    return positions, exits


def _score_scene(scene, windows, parameters, *, crowd_metrics):
    totals = {"ade_m": 0.0, "fde_m": 0.0}
    counts = {"ade_m": 0, "fde_m": 0}
    nearest = []
    overlaps = []
    exit_errors = []
    for window in windows:
        positions, exits = _rollout(scene, window, parameters)
        observed = {}
        predicted = {}
        for frame, (actual, forecast) in enumerate(zip(window.observations, positions), 1):
            for idx, person in enumerate(window.people):
                if person in actual:
                    observed[frame, person] = actual[person]
                    predicted[frame, person] = forecast[idx]
            if crowd_metrics and len(actual) >= 2:
                forecast_row = np.array([predicted[frame, person] for person in actual])
                actual_row = np.array(list(actual.values()))
                radii = np.full(len(actual), BODY_RADIUS_M)
                nearest.append((float(nearest_neighbor_distances(forecast_row).mean()),
                                float(nearest_neighbor_distances(actual_row).mean())))
                overlaps.append((overlap_rate(forecast_row, radii),
                                 overlap_rate(actual_row, radii)))
        errors = displacement_errors(predicted, observed, final_time=len(positions))
        for name, count in (("ade_m", "matched_samples"), ("fde_m", "final_matched_tracks")):
            if errors[count]:
                totals[name] += errors[name] * errors[count]
                counts[name] += errors[count]
        if crowd_metrics and window.confirmed_exit_times is not None:
            sample_times = np.arange(1, len(positions) + 1) * (1 / scene.fps)
            predicted_curve = exit_time_curve(exits, sample_times)
            actual_curve = exit_time_curve(window.confirmed_exit_times, sample_times)
            exit_errors.append(float(np.abs(predicted_curve - actual_curve).mean()))

    result = {name: totals[name] / counts[name] if counts[name] else None for name in totals}
    result.update(matched_samples=counts["ade_m"], final_matched_tracks=counts["fde_m"])
    if crowd_metrics:
        for name, scores in (("nearest_neighbor_m", nearest), ("overlap_rate", overlaps)):
            result[name] = {"predicted": float(np.mean([pair[0] for pair in scores])),
                            "observed": float(np.mean([pair[1] for pair in scores])),
                            "frames": len(scores)} if scores else None
        result["exit_curve_mae_people"] = float(np.mean(exit_errors)) if exit_errors else None
    return result


def _training_error(scenes, parameters):
    totals = [_score_scene(scene, windows, parameters, crowd_metrics=False)
              for scene, windows in scenes]
    count = sum(row["matched_samples"] for row in totals)
    return sum(row["ade_m"] * row["matched_samples"] for row in totals) / count


def _fit(scenes, seed, iterations, requested, searched):
    cache = {DEFAULT_SFM: _training_error(scenes, DEFAULT_SFM)}
    order = list(requested)
    rng = Rng(seed).derive("fit")
    best = DEFAULT_SFM
    for iteration in range(iterations):
        for name in rng.gen.permutation(order):
            if name not in searched:
                continue
            lower, upper = searched[name]
            center = getattr(best, name)
            step = (upper - lower) * 0.25 * (0.68 ** iteration)
            candidates = (
                replace(best, **{name: max(lower, center - step)}),
                replace(best, **{name: min(upper, center + step)}),
            )
            for candidate in candidates:
                if candidate not in cache:
                    cache[candidate] = _training_error(scenes, candidate)
                if cache[candidate] < cache[best]:
                    best = candidate
    return best, cache[DEFAULT_SFM], cache[best], len(cache)


def _aggregate_held_out(reports):
    horizons = [report["horizon_sec"] for report in reports.values()]
    common_horizon = max(horizons) - min(horizons) <= 1e-9
    pooled = {}
    for model in ("default_sfm", "fitted_sfm", "constant_velocity"):
        rows = [report[model] for report in reports.values()]
        pooled[model] = {}
        for metric, sample_key in (("ade_m", "matched_samples"), ("fde_m", "final_matched_tracks")):
            count = sum(row[sample_key] for row in rows)
            error = sum(row[metric] * row[sample_key] for row in rows if row[sample_key])
            pooled[model].update({
                metric: error / count if count and (metric != "fde_m" or common_horizon) else None,
                sample_key: count,
            })
    return pooled


def fit_and_evaluate(scenes, *, seed, horizon_seconds, window_limit, iterations,
                     fit_contact=False, fit_angular=False, velocity_history_sec=0.0):
    if not math.isfinite(velocity_history_sec) or velocity_history_sec < 0:
        raise ValueError("velocity history must be nonnegative and finite")
    requested = SEARCH_BOUNDS
    if fit_angular:
        requested = requested | ANGULAR_BOUNDS
    if fit_contact:
        requested = requested | CONTACT_BOUNDS
    if not all(any(scene.split == split for scene in scenes) for split in ("train", "test")):
        raise ValueError("supply distinct training and held-out test scenes")
    train = [(scene, _prepare_scene(scene, horizon_seconds, window_limit, seed, velocity_history_sec))
             for scene in scenes if scene.split == "train"]
    train_support = {scene.scene_id: _interaction_support(scene, windows) for scene, windows in train}
    if fit_angular and not any(row["side_or_rear_pair_frames"] for row in train_support.values()):
        raise ValueError("angular fitting requires a close side or rear neighbor in training windows")
    if fit_contact and not any(row["verified_overlap_pair_frames"] for row in train_support.values()):
        raise ValueError("contact fitting requires marked training scenes with observed contact")
    searched = dict(requested)
    fixed = {}
    if not any(row["close_pair_frames"] or row["wall_person_frames"] for row in train_support.values()):
        for name in ("A", "B"):
            searched.pop(name)
            fixed[name] = "no close pedestrian or mapped wall interaction in training windows"
    parameters, train_default, train_fit, evaluations = _fit(train, seed, iterations, requested, searched)
    held_out = {}
    for scene in scenes:
        if scene.split != "test":
            continue
        windows = _prepare_scene(scene, horizon_seconds, window_limit, seed, velocity_history_sec)
        held_out[scene.scene_id] = {
            "source": scene.source,
            "horizon_sec": len(windows[0].observations) / scene.fps,
            "windows": len(windows),
            "interaction_support": _interaction_support(scene, windows),
            "default_sfm": _score_scene(scene, windows, DEFAULT_SFM, crowd_metrics=True),
            "fitted_sfm": _score_scene(scene, windows, parameters, crowd_metrics=True),
            "constant_velocity": _score_scene(scene, windows, None, crowd_metrics=True),
        }
    return {
        "parameters": asdict(parameters),
        "default_parameters": asdict(DEFAULT_SFM),
        "search_bounds": searched,
        "fixed_parameters": fixed,
        "training_interaction_support": train_support,
        "candidate_evaluations": evaluations,
        "train_ade_m": {"default": train_default, "fitted": train_fit},
        "held_out": held_out,
        "held_out_aggregate": _aggregate_held_out(held_out),
        "held_out_horizons_sec": sorted({report["horizon_sec"] for report in held_out.values()}),
        "metric_notes": {
            "body_radius_m": BODY_RADIUS_M,
            "exit_radius_m": EXIT_RADIUS_M,
            "protocol": "Open-loop forecasts seeded from tracks already visible at each cut",
            "velocity_history_sec": velocity_history_sec,
            "close_neighbor_evidence_m": REPULSION_EVIDENCE_M,
            "held_out_aggregate_fde": "reported only when held-out scenes share the same effective horizon",
            "contact_parameters": "estimated" if fit_contact else "held at default",
            "rear_force_weight": "estimated" if fit_angular else "held at default",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/sfm_fit.json"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--horizon-seconds", type=float, default=2.0)
    parser.add_argument("--window-limit", type=int, default=16, help="Maximum cuts per scene")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--velocity-history-sec", type=float, default=0.0,
                        help="Fit initial velocity to contiguous pre-cut samples within this lookback")
    parser.add_argument("--fit-contact", action="store_true")
    parser.add_argument("--fit-angular", action="store_true",
                        help="Estimate the rear social-force weight on the training scenes")
    parser.add_argument("--reuse", action="store_true", help="Reuse an exact matching report")
    args = parser.parse_args()
    if not math.isfinite(args.horizon_seconds) or args.horizon_seconds <= 0:
        parser.error("--horizon-seconds must be positive and finite")
    if args.window_limit < 1 or args.iterations < 1 or args.seed < 0:
        parser.error("window limit and iterations must be positive and seed nonnegative")
    try:
        scenes = load_trajectory_scenes(args.manifest)
        options = {
            "seed": args.seed,
            "horizon_seconds": args.horizon_seconds,
            "window_limit": args.window_limit,
            "iterations": args.iterations,
            "fit_contact": args.fit_contact,
            "fit_angular": args.fit_angular,
            "velocity_history_sec": args.velocity_history_sec,
        }
        provenance = {
            "version": FORMAT_VERSION,
            "options": options,
            "scenes": [{"id": s.scene_id, "split": s.split, "source": s.source, "capture_group": s.capture_group,
                        "fingerprint": s.fingerprint, "observed_frames": len(s.frames),
                        "maximum_people_per_frame": max(map(len, s.frames.values()))}
                       for s in scenes],
        }
        with args.manifest.open("rb") as source:
            provenance["manifest_sha256"] = file_digest(source, "sha256").hexdigest()
        if args.reuse and args.output.is_file():
            try:
                cached = json.loads(args.output.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeError):
                cached = None
            if isinstance(cached, dict) and cached.get("provenance") == provenance:
                print(f"Reused matching report: {args.output}")
                return

        result = fit_and_evaluate(scenes, **options)
        result["provenance"] = provenance
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                         dir=args.output.parent, suffix=".tmp") as stream:
            temp_path = Path(stream.name)
            try:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
            except (OSError, ValueError):
                stream.close()
                temp_path.unlink(missing_ok=True)
                raise
        try:
            temp_path.replace(args.output)
        finally:
            temp_path.unlink(missing_ok=True)
        print(f"Report: {args.output}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
