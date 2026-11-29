"""
Reliability check: is `p_exceed` an honest probability?

Measure whether the ensemble's exceedance scores match observed breach frequencies
in simulated replay.

Method
------
For each cut point in a recorded trajectory:

  1. forecast from that exact state, with the ensemble enabled;
  2. read the per-cell exceedance probability `p_exceed`;
  3. check the recorded truth: did that cell actually reach the threshold at any
     point inside the forecast horizon?

Then bin every (cell, cut) observation by predicted probability and compare with the
observed frequency. A well-calibrated map lies on the diagonal.

Metrics
-------
  Brier score   mean squared error of the probability forecast. Lower is better.
                0.25 is what always predicting 0.5 scores; 0.0 is perfect.
  ECE           expected calibration error - the bin-count-weighted gap between
                predicted and observed, in probability points. The headline number.
  resolution    how much the predictions vary. A model that always says 0.06 can be
                "calibrated" while being useless, so spread matters as much as bias.

Usage:
    python scripts/eval_reliability.py
    python scripts/eval_reliability.py --scenario hotspot --replicates 4
"""

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from backend.density import local_density  # noqa: E402
from backend.models import CellType  # noqa: E402
from backend.prediction import PILEUP_DENSITY  # noqa: E402
from scripts.replay import (  # noqa: E402
    build_engine, geometry_source, recorded_cuts, restore_cut, sample_times, tick_at,
)


def observed_breach(density, snapshot_ticks):
    """Did each cell reach the operational threshold at a scored snapshot?"""
    peak = np.zeros(density.shape[1:], dtype=np.float64)
    for tick in snapshot_ticks:
        np.maximum(peak, local_density(density[tick], radius=1), out=peak)
    return peak >= PILEUP_DENSITY


def reliability_report(predicted, observed, bins=10):
    """Bin predictions and compare with outcomes."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    ece = 0.0
    n_total = len(predicted)

    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (predicted >= lo) & (predicted < hi) if i < bins - 1 else (
            (predicted >= lo) & (predicted <= hi)
        )
        n = int(mask.sum())
        if n == 0:
            rows.append((lo, hi, 0, None, None))
            continue
        mean_pred = float(predicted[mask].mean())
        obs = float(observed[mask].mean())
        ece += (n / n_total) * abs(mean_pred - obs)
        rows.append((lo, hi, n, mean_pred, obs))

    brier = float(np.mean((predicted - observed.astype(float)) ** 2))
    base_rate = float(observed.mean())
    climatology_brier = base_rate * (1 - base_rate)

    return {
        "bins": rows,
        "brier": brier,
        "climatology_brier": climatology_brier,
        "brier_skill": 1 - brier / climatology_brier if climatology_brier else None,
        "ece": ece,
        "base_rate": base_rate,
        "n": n_total,
        "resolution": float(np.std(predicted)),
    }


def main():
    ap = argparse.ArgumentParser(description="Check whether p_exceed is calibrated.")
    ap.add_argument("--scenario", default="hotspot")
    ap.add_argument("--replicates", type=int, default=4)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default=str(ROOT / "benchmarks"))
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    npz_path = out_dir / f"trajectory_{args.scenario}.npz"
    meta_path = out_dir / f"trajectory_{args.scenario}.json"
    if not (npz_path.is_file() and meta_path.is_file()):
        sys.exit(f"replay requires both {npz_path.name} and {meta_path.name}")
    if args.replicates < 2:
        ap.error("reliability scoring requires at least two replicates")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    npz = np.load(npz_path)

    density = npz["density"].astype(np.float64)
    times = sample_times(npz, meta)

    print(
        f"\n# Reliability of p_exceed - scenario '{args.scenario}', "
        f"{args.replicates} replicates\n"
    )
    print(
        f"horizon {meta['horizon_minutes']:.0f} min "
        f"threshold {PILEUP_DENSITY} p/m2, "
        f"population {meta['population']['min']}-{meta['population']['max']}\n"
    )

    all_pred, all_obs = [], []

    for cut_tick in recorded_cuts(meta):
        engine = build_engine(meta)
        restore_cut(engine, npz, meta, cut_tick, times)
        cut_sec = engine.sim_time
        pe = engine.prediction_engine
        pe.ensemble_replicates = args.replicates

        pe.forecast(
            engine.agents,
            engine.grid, engine.walls_cache, engine.gates, engine.exits,
            sim_time_sec=float(cut_sec),
        )

        if pe.exceedance is None:
            print(f"  cut {cut_sec:.0f}s: no exceedance produced; skipping")
            continue

        snapshot_ticks = [tick_at(times, cut_sec + offset)
                          for offset, _ in pe.last_forecast_grids]
        if not snapshot_ticks or any(tick is None for tick in snapshot_ticks):
            print(f"  cut {cut_sec:g}s: incomplete snapshot references; skipping")
            continue
        obs = observed_breach(density, snapshot_ticks)
        walkable = np.asarray(engine.grid) != CellType.WALL.value
        predicted = pe.exceedance[walkable]
        observed = obs[walkable]

        all_pred.append(predicted)
        all_obs.append(observed)

        print(
            f"  cut {cut_sec:g}s: {int(walkable.sum())} walkable cells considered, "
            f"{int(observed.sum())} actually breached, "
            f"mean p {predicted.mean():.3f}, observed {observed.mean():.3f}"
        )

    if not all_pred:
        sys.exit("no exceedance data produced")

    predicted = np.concatenate(all_pred)
    observed = np.concatenate(all_obs)
    rep = reliability_report(predicted, observed)

    print(f"\n## Reliability diagram (all cuts, n={rep['n']})\n")
    print("| predicted range | cells | mean predicted | observed | gap |")
    print("|---|---|---|---|---|")
    for lo, hi, n, mp, obs in rep["bins"]:
        if n == 0:
            continue
        print(
            f"| {lo:.1f}-{hi:.1f} | {n} | {mp:.3f} | {obs:.3f} | {mp - obs:+.3f} |"
        )

    print(f"\n**Brier score:** {rep['brier']:.4f}  (always-0.5 scores 0.25)")
    print(f"**Expected calibration error:** {rep['ece']:.4f} "
          f"({rep['ece'] * 100:.1f} probability points)")
    print(f"**Base rate** (how often breach actually happened): {rep['base_rate']:.3f}")
    print(f"**Resolution** (sd of predictions): {rep['resolution']:.3f}")
    if rep["brier_skill"] is not None:
        print(f"**Brier skill vs observed base rate:** {rep['brier_skill']:+.4f}")

    # A verdict, because a table alone does not tell an operator what to do.
    if rep["brier_skill"] is None:
        verdict = "ONE OUTCOME on this replay. Both breach and no-breach samples are needed."
    elif rep["resolution"] <= 1e-12:
        verdict = "CONSTANT OUTPUT across the evaluated cells. No spatial discrimination."
    elif rep["ece"] <= 0.05 and rep["brier_skill"] > 0:
        verdict = (
            "LOW SIMULATION CALIBRATION ERROR on the evaluated replay."
        )
    elif rep["ece"] <= 0.15:
        verdict = (
            "MODERATE SIMULATION CALIBRATION ERROR on the evaluated replay."
        )
    else:
        verdict = (
            "HIGH SIMULATION CALIBRATION ERROR on the evaluated replay."
        )
    print(f"\n**Verdict:** {verdict}")

    suffix = f"_{args.label}" if args.label else ""
    path = out_dir / f"reliability_{args.scenario}{suffix}.json"
    path.write_text(json.dumps({
        "scenario": args.scenario,
        "reference_source": meta.get("reference_source", "simulation"),
        "geometry_source": geometry_source(meta),
        "replay_version": meta.get("version", 1),
        "clock_source": "recorded" if "sim_times" in npz else "legacy_post_tick_inferred",
        "breach_metric": "radius_1_local_mean_at_forecast_snapshots",
        "scored_cells": "all_walkable",
        "replicates": args.replicates,
        "threshold": PILEUP_DENSITY,
        "brier": rep["brier"],
        "climatology_brier": rep["climatology_brier"],
        "brier_skill": rep["brier_skill"],
        "ece": rep["ece"],
        "base_rate": rep["base_rate"],
        "resolution": rep["resolution"],
        "n": rep["n"],
        "verdict": verdict,
        "bins": [
            {"lo": lo, "hi": hi, "n": n, "predicted": mp, "observed": obs}
            for lo, hi, n, mp, obs in rep["bins"]
        ],
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
