"""
Record a high-density simulation replay for forecast breach and lead-time scoring.

The hotspot combines a high arrival rate with a narrowed central passage.
The archive records the resulting density and exact forecast cuts.

Usage:
    python scripts/record_hotspot.py
    python scripts/record_hotspot.py --attendance 90000 --cuts 60 150
"""

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from backend.density import local_density  # noqa: E402
from backend.prediction import PILEUP_DENSITY  # noqa: E402
from backend.rng import seed_from_env  # noqa: E402
from backend.simulation import SimulationEngine, TICK_DURATION_SEC  # noqa: E402

from scripts.replay import (  # noqa: E402
    ReplayTracks, cut_schedule, pack_agents, replay_metadata, tighten_venue,
)


def main():
    ap = argparse.ArgumentParser(description="Record a high-density trajectory.")
    ap.add_argument("--attendance", type=int, default=90_000)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--cuts", type=float, nargs="+", default=[60.0, 120.0, 180.0])
    ap.add_argument("--horizon-minutes", type=float, default=10.0)
    ap.add_argument("--minutes", type=float, default=14.0)
    ap.add_argument("--prefill", type=int, default=400)
    ap.add_argument("--no-tighten", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "benchmarks"))
    ap.add_argument("--tracks", action="store_true", help="record stable IDs and confirmed exits")
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else seed_from_env()
    cuts = sorted(float(c) for c in args.cuts)
    try:
        cut_ticks, total_ticks = cut_schedule(
            cuts, args.horizon_minutes * 60.0, args.minutes * 60.0,
        )
    except ValueError as exc:
        ap.error(str(exc))
    total_sec = total_ticks * TICK_DURATION_SEC

    engine = SimulationEngine(seed=seed)
    engine.prediction_interval = 10**9
    engine.prediction_engine.horizon_minutes = args.horizon_minutes
    engine.arrival_model.attendance = args.attendance
    engine.arrival_model.scale = args.scale
    engine.arrival_model.start_hour = 17.0

    if not args.no_tighten:
        tighten_venue(engine)
    meta = replay_metadata(engine)

    print(
        f"recording {total_ticks} ticks ({total_sec / 60:.1f} sim-min), "
        f"attendance {args.attendance}, tightened={not args.no_tighten}, seed={seed}",
        flush=True,
    )
    if args.prefill:
        engine.spawn_agents(args.prefill)

    da = engine.density_analyzer
    density = np.zeros((total_ticks, engine.height, engine.width), dtype=np.float32)
    counts = np.zeros(total_ticks, dtype=np.int32)
    sim_times = np.zeros(total_ticks, dtype=np.float64)
    peak_series = np.zeros(total_ticks, dtype=np.float32)
    cuts_out = {}
    cut_gates = {}
    tracks = ReplayTracks(engine) if args.tracks else None

    wall_start = time.perf_counter()
    for tick in range(total_ticks):
        previous = tuple(engine.agents) if tracks is not None else ()
        engine.update()
        raw = da.compute_raw_density(engine.agents)
        density[tick] = raw
        counts[tick] = len(engine.agents)
        sim_times[tick] = engine.sim_time
        # Track peak *local* density, the quantity the pile-up threshold is defined on.
        peak_series[tick] = float(local_density(raw, radius=1).max())
        if tracks is not None:
            tracks.record(engine, previous)

        if tick in cut_ticks:
            for key, arr in pack_agents(engine.agents).items():
                cuts_out[f"cut_{tick}_{key}"] = arr
            cut_gates[str(tick)] = [gate.model_dump(mode="json") for gate in engine.gate_objects]
            print(
                f"  cut at {engine.sim_time:g}s: {len(engine.agents)} agents, "
                f"peak local density {peak_series[tick]:.2f}",
                flush=True,
            )

        if (tick + 1) % max(1, total_ticks // 8) == 0:
            print(
                f"  {tick + 1}/{total_ticks}, {len(engine.agents)} agents, "
                f"peak {peak_series[tick]:.2f}, {time.perf_counter() - wall_start:.0f}s",
                flush=True,
            )

    wall_sec = time.perf_counter() - wall_start
    over = int((peak_series >= PILEUP_DENSITY).sum())

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "trajectory_hotspot"
    if tracks is not None:
        cuts_out.update(tracks.arrays())
    np.savez_compressed(
        out_dir / f"{stem}.npz",
        density=density, agent_counts=counts, peak_local=peak_series, sim_times=sim_times,
        **cuts_out,
    )

    meta.update({
        "scenario": "hotspot",
        "total_ticks": total_ticks,
        "cuts_sec": sim_times[cut_ticks].tolist(),
        "cut_ticks": cut_ticks,
        "cut_gates": cut_gates,
        "tightened": not args.no_tighten,
        "population": {
            "min": int(counts.min()), "max": int(counts.max()),
            "final": int(counts[-1]),
        },
        "pileup": {
            "threshold": PILEUP_DENSITY,
            "peak_local_density": round(float(peak_series.max()), 3),
            "ticks_at_or_above_threshold": over,
            "fraction_of_run": round(over / max(total_ticks, 1), 3),
        },
        "wall_sec": round(wall_sec, 1),
    })
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"\nrecorded {total_ticks} ticks in {wall_sec:.0f}s "
        f"(population {meta['population']['min']}-{meta['population']['max']})"
    )
    print(
        f"peak local density {meta['pileup']['peak_local_density']:.2f} p/m2; "
        f"{over} ticks ({100 * meta['pileup']['fraction_of_run']:.1f}%) at or above "
        f"the LoS E threshold of {PILEUP_DENSITY}"
    )
    if over == 0:
        print("  WARNING: threshold never reached - lead time will still be undefined.")
    print(f"wrote {out_dir / f'{stem}.npz'}")


if __name__ == "__main__":
    main()
