"""
Score the forecast against a recorded simulation.

At each cut, restore the recorded scene and crowd, run a fresh forecast, and
compare predicted density with the simulated reference at matching timestamps.

Two things are scored, and the second is the one that matters:

  * the forecast itself;
  * persistence - "density now, unchanged" - which is the baseline any forecast
    must beat to be worth anything. Without it, a low absolute error looks
    impressive purely because most cells are empty most of the time.

Metrics:

  MAE        mean absolute error over all cells. Easy to game: predicting nothing
             scores well, because most cells are near-empty.
  busy MAE   error restricted to cells that are genuinely occupied. This is where
             a warning is either right or wrong.
  corr       Pearson correlation of the fields. Scale-free, so it cannot be
             improved by predicting a flat zero.
  peak err   absolute difference in maximum density - whether the crush was
             called correctly.
  lead time  seconds of warning, measured only for cells that really did breach.

Usage:
    python scripts/eval_forecast.py
    python scripts/eval_forecast.py --scenario surge --model particles
"""

import argparse
from hashlib import file_digest
import json
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from backend.density import local_density  # noqa: E402
from backend.metrics import exit_time_curve, nearest_neighbor_distances, overlap_rate  # noqa: E402
from backend.models import CellType  # noqa: E402
from backend.prediction import PILEUP_DENSITY, TREND_WINDOW_SEC  # noqa: E402
from scripts.replay import (  # noqa: E402
    build_engine, geometry_source, recorded_cuts, restore_cut, sample_times, tick_at,
)


def compare(pred, truth, threshold, mask=None):
    """Field and breach metrics at walkable locations."""
    if mask is not None:
        pred, truth = (np.where(mask, field, 0.0) for field in (pred, truth))
    pred_local = local_density(pred, radius=1)
    truth_local = local_density(truth, radius=1)
    if mask is not None:
        pred, truth, pred_local, truth_local = (a[mask] for a in (pred, truth, pred_local, truth_local))
    diff = pred - truth
    pb = pred_local >= threshold
    tb = truth_local >= threshold
    tp = int(np.count_nonzero(pb & tb))
    fp = int(np.count_nonzero(pb & ~tb))
    fn = int(np.count_nonzero(~pb & tb))

    precision = tp / (tp + fp) if (tp + fp) else (1.0 if not tb.any() else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None

    busy = truth >= 0.5
    busy_mae = float(np.abs(diff[busy]).mean()) if busy.any() else None

    pf = pred.ravel()
    tf = truth.ravel()
    pf_c = pf - pf.mean()
    tf_c = tf - tf.mean()
    denom = float(np.sqrt((pf_c ** 2).sum() * (tf_c ** 2).sum()))
    corr = float((pf_c * tf_c).sum() / denom) if denom > 0 else None

    return {
        "mae": float(np.abs(diff).mean()),
        "busy_mae": busy_mae,
        "local_mae": float(np.abs(pred_local - truth_local).mean()),
        "corr": corr,
        "pop_pred": float(pred.sum()),
        "pop_truth": float(truth.sum()),
        "peak_error": float(abs(pred_local.max() - truth_local.max())),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def first_breach(masks):
    """First offset (seconds) at which each cell crosses the threshold."""
    first = {}
    for offset, mask in masks:
        for y, x in zip(*np.nonzero(mask)):
            key = (int(y), int(x))
            if key not in first:
                first[key] = offset
    return first


def breach_scores(model_breach, truth_breach, already_breached):
    """Match first predicted and reference crossings in cells clear at the cut."""
    leads, eta_errors, missed = [], [], 0
    for cell, t_truth in truth_breach.items():
        if already_breached[cell]:
            continue
        t_pred = model_breach.get(cell)
        if t_pred is None:
            missed += 1
        else:
            leads.append(t_truth)
            eta_errors.append(t_pred - t_truth)
    return {
        "mean_sec": round(statistics.fmean(leads), 1) if leads else None,
        "mean_eta_bias_sec": round(statistics.fmean(eta_errors), 1) if eta_errors else None,
        "matched_cells": len(leads),
        "missed_cells": missed,
        "truth_breach_cells": len(leads) + missed,
        "false_alarm_cells": sum(
            1 for c in model_breach if c not in truth_breach and not already_breached[c]
        ),
    }


def replay_breach_masks(density, times, walkable, cut_tick, last_tick):
    """Check native replay samples for brief crossings between forecast horizons."""
    for tick in range(cut_tick + 1, last_tick + 1):
        grid = np.where(walkable, density[tick], 0.0)
        yield float(times[tick] - times[cut_tick]), walkable & (
            local_density(grid, radius=1) >= PILEUP_DENSITY
        )


def crowd_metrics(npz, tick, cut_sec, sample_sec):
    """Descriptive reference-only metrics when the archive contains tracks."""
    if "track_offsets" not in npz:
        return None
    start, stop = npz["track_offsets"][tick:tick + 2]
    positions = npz["track_xy"][start:stop]
    radii = npz["track_radius"][start:stop]
    exits = npz["exit_times"]
    distances = nearest_neighbor_distances(positions)
    return {
        "reference_people": len(positions),
        "reference_mean_nearest_neighbor_m": float(distances.mean()) if distances.size else None,
        "reference_overlap_rate": overlap_rate(positions, radii),
        "reference_exits_since_cut": int(exit_time_curve(exits[exits > cut_sec], [sample_sec])[0]),
    }


def score_cut(engine, npz, meta, cut_tick, density=None, times=None, max_offset_sec=None):
    density = npz["density"] if density is None else density
    times = sample_times(npz, meta) if times is None else times
    restore_cut(engine, npz, meta, cut_tick, times)
    cut_sec = engine.sim_time
    walkable = np.asarray(engine.grid) != CellType.WALL.value
    cut_grid = np.where(walkable, density[cut_tick], 0.0)

    forecast_options = {"sim_time_sec": cut_sec}
    if engine.prediction_engine.spatial_model == "causal_trend":
        start = int(np.searchsorted(times[:cut_tick + 1], cut_sec - 2 * TREND_WINDOW_SEC))
        forecast_options["initial_density"] = cut_grid
        forecast_options["density_history"] = [
            (float(times[i]), np.where(walkable, density[i], 0.0))
            for i in range(start, cut_tick + 1)
        ]
    t0 = time.perf_counter()
    engine.prediction_engine.forecast(
        engine.agents, engine.grid, engine.walls_cache, engine.gates, engine.exits,
        **forecast_options,
    )
    forecast_ms = (time.perf_counter() - t0) * 1000.0

    pred_grids = engine.prediction_engine.last_forecast_grids or []

    rows = []
    prediction_masks, reference_masks = [], []
    tracks = None
    requested = 0
    last_scored_tick = cut_tick
    if "track_offsets" in npz:
        tracks = {key: npz[key] for key in ("track_offsets", "track_xy", "track_radius", "exit_times")}
    for offset, pgrid in pred_grids:
        if max_offset_sec is not None and offset > max_offset_sec:
            continue
        requested += 1
        truth_tick = tick_at(times, cut_sec + offset)
        if truth_tick is None:
            continue
        last_scored_tick = max(last_scored_tick, truth_tick)
        truth = np.where(walkable, density[truth_tick], 0.0)
        row = {
            "offset_sec": offset,
            "model": compare(pgrid.astype(np.float64), truth, PILEUP_DENSITY, walkable),
            "persistence": compare(cut_grid, truth, PILEUP_DENSITY, walkable),
        }
        if tracks is not None:
            row["crowd_metrics"] = crowd_metrics(tracks, truth_tick, cut_sec, times[truth_tick])
        rows.append(row)
        prediction_masks.append((offset, walkable & (
            local_density(np.where(walkable, pgrid, 0.0), radius=1) >= PILEUP_DENSITY
        )))
        reference_masks.append((offset, walkable & (local_density(truth, radius=1) >= PILEUP_DENSITY)))

    model_breach = first_breach(prediction_masks)
    truth_breach = first_breach(reference_masks)

    already_breached = local_density(cut_grid, radius=1) >= PILEUP_DENSITY
    replay_breach = first_breach(replay_breach_masks(density, times, walkable, cut_tick, last_scored_tick))

    return {
        "cut_sec": cut_sec,
        "cut_tick": cut_tick,
        "agents": len(engine.agents),
        "forecast_ms": round(forecast_ms, 1),
        "requested_snapshots": requested,
        "matched_snapshots": len(rows),
        "native_reference_samples": last_scored_tick - cut_tick,
        "rows": rows,
        "lead": breach_scores(model_breach, truth_breach, already_breached),
        "native_reference_lead": breach_scores(model_breach, replay_breach, already_breached),
    }


def _agg(values):
    vals = [v for v in values if v is not None]
    return statistics.fmean(vals) if vals else float("nan")


def paired_summary(rows):
    """Descriptive model and persistence means over the same cut-horizon rows."""
    scores = {}
    for name in ("mae", "busy_mae", "local_mae"):
        pairs = [(row["model"][name], row["persistence"][name]) for row in rows]
        pairs = [(model, baseline) for model, baseline in pairs
                 if model is not None and baseline is not None]
        if not pairs:
            scores[name] = {"pairs": 0, "model": None, "persistence": None, "delta": None}
            continue
        model_mean, baseline_mean = map(statistics.fmean, zip(*pairs))
        scores[name] = {
            "pairs": len(pairs), "model": model_mean, "persistence": baseline_mean,
            "delta": model_mean - baseline_mean,
        }
    return scores


def main():
    ap = argparse.ArgumentParser(description="Score the forecast against recorded truth.")
    ap.add_argument("--scenario", default="default")
    ap.add_argument("--out", default=str(ROOT / "benchmarks"))
    ap.add_argument("--replay-dir", help="read replay files from here instead of the output directory")
    ap.add_argument("--model", choices=["continuum", "particles", "causal_trend"], default=None)
    ap.add_argument("--partition", choices=["development", "holdout"], help="label the archive's declared role")
    ap.add_argument("--max-offset-sec", type=float, help="score only snapshot offsets up to this value")
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    replay_dir = pathlib.Path(args.replay_dir) if args.replay_dir else out_dir
    npz_path = replay_dir / f"trajectory_{args.scenario}.npz"
    meta_path = replay_dir / f"trajectory_{args.scenario}.json"
    if not (npz_path.is_file() and meta_path.is_file()):
        sys.exit(f"replay requires both {npz_path.name} and {meta_path.name}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if args.max_offset_sec is not None and not 0 < args.max_offset_sec < float("inf"):
        ap.error("maximum offset must be positive and finite")
    cuts = []
    with np.load(npz_path) as npz:
        density, times = npz["density"], sample_times(npz, meta)
        clock_source = "recorded" if "sim_times" in npz else "legacy_post_tick_inferred"
        for cut_tick in recorded_cuts(meta):
            engine = build_engine(meta)
            if args.model:
                engine.prediction_engine.spatial_model = args.model
            cuts.append(score_cut(engine, npz, meta, cut_tick, density, times, args.max_offset_sec))
    if not any(cut["rows"] for cut in cuts):
        sys.exit("No forecast snapshots match the recorded sample times")

    print(f"\n# Forecast accuracy - scenario '{meta['scenario']}', seed {meta['seed']}")
    print(f"model={engine.prediction_engine.spatial_model}, "
          f"horizon {meta['horizon_minutes']:.0f} min, "
          f"population {meta['population']['min']}-{meta['population']['max']}, "
          f"breach threshold {PILEUP_DENSITY}\n")

    print("| horizon | MAE | persist MAE | busy MAE | busy persist | corr | persist corr | peak err | pop err |")
    print("|---|---|---|---|---|---|---|---|---|")

    by_offset = {}
    for c in cuts:
        for r in c["rows"]:
            by_offset.setdefault(r["offset_sec"], []).append(r)

    for offset in sorted(by_offset):
        rs = by_offset[offset]
        pop_err = statistics.fmean(
            r["model"]["pop_pred"] - r["model"]["pop_truth"] for r in rs
        )
        print(
            f"| {offset / 60:.0f} min "
            f"| {_agg([r['model']['mae'] for r in rs]):.3f} "
            f"| {_agg([r['persistence']['mae'] for r in rs]):.3f} "
            f"| {_agg([r['model']['busy_mae'] for r in rs]):.3f} "
            f"| {_agg([r['persistence']['busy_mae'] for r in rs]):.3f} "
            f"| {_agg([r['model']['corr'] for r in rs]):.3f} "
            f"| {_agg([r['persistence']['corr'] for r in rs]):.3f} "
            f"| {_agg([r['model']['peak_error'] for r in rs]):.3f} "
            f"| {pop_err:+.0f} |"
        )

    print("\n| cut | agents | forecast ms | lead mean | matched | missed | false cells |")
    print("|---|---|---|---|---|---|---|")
    for c in cuts:
        lead = c["lead"]
        mean = "-" if lead["mean_sec"] is None else f"{lead['mean_sec']}s"
        print(f"| {c['cut_sec']:g}s | {c['agents']} | {c['forecast_ms']:.0f} "
              f"| {mean} | {lead['matched_cells']} | {lead['missed_cells']} "
              f"| {lead['false_alarm_cells']} |")

    mae = _agg([r["model"]["mae"] for c in cuts for r in c["rows"]])
    pmae = _agg([r["persistence"]["mae"] for c in cuts for r in c["rows"]])
    bmae = _agg([r["model"]["busy_mae"] for c in cuts for r in c["rows"]])
    pbmae = _agg([r["persistence"]["busy_mae"] for c in cuts for r in c["rows"]])
    corr = _agg([r["model"]["corr"] for c in cuts for r in c["rows"]])
    pcorr = _agg([r["persistence"]["corr"] for c in cuts for r in c["rows"]])

    print(f"\nOverall: MAE {mae:.3f} vs persistence {pmae:.3f}; "
          f"busy-cell MAE {bmae:.3f} vs {pbmae:.3f}; "
          f"correlation {corr:.3f} vs {pcorr:.3f}.")
    results = paired_summary([row for cut in cuts for row in cut["rows"]])
    print(f"Compared {results['mae']['pairs']} cut–horizon pairs in one replay. "
          f"Lower is better for both all-cell and busy-cell error. Mean cost "
          f"{_agg([c['forecast_ms'] for c in cuts]):.0f} ms per cut forecast.")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"forecast{'_' + args.label if args.label else ''}.json"
    fingerprints = {}
    for name, input_path in (("archive", npz_path), ("metadata", meta_path)):
        with input_path.open("rb") as stream:
            fingerprints[name] = file_digest(stream, "sha256").hexdigest()
    path.write_text(json.dumps({
        "scenario": meta["scenario"],
        "seed": meta["seed"],
        "partition": args.partition or "unspecified",
        "replay_sha256": fingerprints,
        "model": engine.prediction_engine.spatial_model,
        "reference_source": meta.get("reference_source", "simulation"),
        "geometry_source": geometry_source(meta),
        "density_units": "people_per_square_metre",
        "breach_metric": "radius_1_local_mean_at_forecast_snapshots",
        "native_reference_breach_metric": "radius_1_local_mean_at_every_replay_sample_through_last_match",
        "scored_cells": "all_walkable",
        "threshold": PILEUP_DENSITY,
        "replay_version": meta.get("version", 1),
        "clock_source": clock_source,
        "gate_state_source": "recorded_per_cut" if "cut_gates" in meta else "legacy_defaults",
        "matched_cut_horizon_summary": results,
        "by_offset_summary": {str(offset): paired_summary(rows) for offset, rows in by_offset.items()},
        "cuts": cuts,
    }, indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
