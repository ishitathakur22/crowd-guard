"""Compare simulated walking speed with the repository's Weidmann reference.

The legacy diagnostic samples a dispersing crowd injected in a short patch.
The controlled corridor measures occupancy and axial speed in a fixed interior
region during a through-flow with a staggered starting arrangement.

Examples:
    python scripts/eval_fundamental.py --protocol legacy --strict
    python scripts/eval_fundamental.py --protocol corridor --profile candidate --strict
    python scripts/eval_fundamental.py --fit-corridor
"""

import argparse
from dataclasses import asdict, replace
from itertools import product
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from backend.density import local_density  # noqa: E402
from backend.models import Agent, CellType, Point  # noqa: E402
from backend.physics import SocialForceModel  # noqa: E402
from backend.physics_parameters import DEFAULT_SFM  # noqa: E402
from backend.simulation import SimulationEngine  # noqa: E402

# Weidmann (1993), as used in the SFPE handbook.
V_FREE = 1.34      # m/s, free walking speed
GAMMA = 1.913      # dimensionless shape parameter
BENCHMARK_POINTS = (60, 200, 450, 800)
RHO_JAM = 5.4      # p/m², density at which movement stops
MIN_REFERENCE_SPEED_DROP = 0.3   # m/s
MIN_SIMULATED_DROP_FRACTION = 0.25
CORRIDOR_DENSITIES = (0.35, 0.75, 1.25, 1.75, 2.25)
CORRIDOR_HOLDOUT_DENSITIES = (0.45, 1.0, 1.5, 2.0)
CORRIDOR_HOLDOUTS = ((4, 2027), (6, 721))
CORRIDOR_CANDIDATE = replace(DEFAULT_SFM, B=0.18, rear_force_weight=0.75)
CORRIDOR_FIT_GRID = {
    "B": (0.10, 0.14, 0.18, 0.22),
    "rear_force_weight": (0.55, 0.65, 0.75, 0.85, 0.95),
}


def weidmann(rho):
    """Empirical walking speed (m/s) at density `rho` (p/m²)."""
    rho = np.maximum(np.asarray(rho, dtype=float), 1e-6)
    # Below ~0.05 p/m² the 1/rho term is enormous and the curve saturates at v_free.
    return V_FREE * (1.0 - np.exp(-GAMMA * (1.0 / rho - 1.0 / RHO_JAM)))


def measure_at_density(spawn_count, seed=1337, ticks=60, warmup=20, *, parameters=DEFAULT_SFM):
    """
    Free-walking speed and local density for a fixed crowd size.

    Ingress is disabled and walls are removed so this measures walking, not queueing
    at a chokepoint. Agents cross a 40 m venue in roughly 28 s (~57 ticks), so the
    sampling window has to sit *inside* the crossing: a warmup longer than that
    leaves an empty venue and no measurement at all, which is what a 130-tick warmup
    produced before this was diagnosed.

    Warmup is needed only because the SFM relaxes an agent's velocity towards its
    desired value over roughly `tau`; the first ~10 ticks read low.
    """
    engine = SimulationEngine(seed=seed, sfm_parameters=parameters)
    engine.auto_ingress = False
    engine.prediction_interval = 10**9

    # Clear the venue: this measures the fundamental diagram, not the floor plan.
    engine.grid = [[CellType.EMPTY.value for _ in range(engine.width)]
                   for _ in range(engine.height)]
    engine.walls_cache = []
    engine.sfm._wall_set_initialized = False
    engine.sfm._wall_set = set()

    # Spawn across the left edge, send everyone to the right edge. Agents are placed
    # directly rather than through a gate, because a gate imposes a throughput limit
    # and this measurement is of free walking, not admission.
    rng = engine.rng
    for _ in range(spawn_count):
        x = rng.uniform(1.0, 6.0)
        y = rng.uniform(1.0, engine.height - 1.0)
        goal = Point(x=engine.width - 2.0, y=y)
        engine.agents.append(Agent(
            id=engine.agent_id_counter,
            pos=Point(x=x, y=y),
            goal=goal,
            path=[],
            desired_speed=V_FREE,
            radius=0.3,
            mass=80.0,
        ))
        engine.agent_id_counter += 1

    speeds, densities = [], []
    for tick in range(ticks):
        engine.update()
        if tick < warmup or not engine.agents:
            continue
        speeds.append(statistics.fmean(
            (a.vel.x ** 2 + a.vel.y ** 2) ** 0.5 for a in engine.agents))
        raw = engine.density_analyzer.compute_raw_density(engine.agents)
        ld = local_density(raw, 1)
        occupied = raw > 0
        if occupied.any():
            # This occupied-cell average reproduces the legacy diagnostic.
            densities.append(float(ld[occupied].mean()))

    if not speeds or not densities:
        return None
    return {
        "spawn": spawn_count,
        "speed": statistics.fmean(speeds),
        "density": statistics.fmean(densities),
    }


def measure_corridor(target_density, seed=1337, *, corridor_width=5,
                     parameters=DEFAULT_SFM):
    """Count occupants and measure signed axial displacement in a fixed region."""
    length = 44
    height = corridor_width + 2
    populated_length = 30
    section_start, section_end = 12, 21
    dt = 0.1
    warmup, sample_steps = 30, 35
    sfm = SocialForceModel(dt=dt, grid_width=length, grid_height=height,
                           parameters=parameters)
    walls = [(x, y) for x in range(length) for y in (0, height - 1)]
    # A jittered staggered lattice avoids starting with heavily overlapping
    # bodies. The target only sets initial placement; scores use measured density.
    lanes = max(1, round(corridor_width * np.sqrt(target_density)))
    columns = max(1, round(target_density * populated_length * corridor_width / lanes))
    dx, dy = populated_length / columns, corridor_width / lanes
    rng = np.random.default_rng(seed)
    agents = []
    for lane in range(lanes):
        for column in range(columns):
            x = 2 + (column + 0.25 + 0.5 * (lane % 2)) * dx + rng.uniform(-0.08, 0.08) * dx
            y = 1 + (lane + 0.5) * dy + rng.uniform(-0.08, 0.08) * dy
            agents.append(Agent(id=len(agents), pos=Point(x=x, y=y),
                                goal=Point(x=length - 1, y=y - 0.5),
                                desired_speed=V_FREE))
    visits = 0
    travel = 0.0
    previous_x = np.array([agent.pos.x for agent in agents])
    for step in range(warmup + sample_steps):
        sfm.update_positions(agents, walls)
        x = np.array([agent.pos.x for agent in agents])
        if step >= warmup:
            midpoint = (previous_x + x) * 0.5
            y = np.array([agent.pos.y for agent in agents])
            inside = (section_start <= midpoint) & (midpoint < section_end)
            inside &= (1 <= y) & (y < height - 1)
            visits += int(inside.sum())
            travel += float((x - previous_x)[inside].sum())
        previous_x = x
    if visits == 0:
        raise ValueError("no passages in the corridor measurement window")
    return {
        "target_density": target_density,
        "spawn": len(agents),
        "speed": travel / (visits * dt),
        "density": visits / (sample_steps * (section_end - section_start) * corridor_width),
        "person_samples": visits,
    }


def summarize(samples):
    rows = []
    for sample in sorted(samples, key=lambda row: row["density"]):
        expected = float(weidmann(sample["density"]))
        rows.append({**sample, "weidmann": expected, "error": sample["speed"] - expected})
    if not rows:
        raise ValueError("no density measurements")
    errors = np.array([row["error"] for row in rows])
    dense = [abs(row["error"]) for row in rows if row["density"] >= 1.0]
    sim_drop = rows[0]["speed"] - rows[-1]["speed"]
    reference_drop = rows[0]["weidmann"] - rows[-1]["weidmann"]
    return {
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mae": float(np.abs(errors).mean()),
        "bias": float(errors.mean()),
        "dense_error": float(np.mean(dense)) if dense else None,
        "speed_drop_m_s": sim_drop,
        "reference_speed_drop_m_s": reference_drop,
        "density_sensitivity_passed": (
            len(rows) >= 3 and reference_drop > MIN_REFERENCE_SPEED_DROP
            and sim_drop > MIN_SIMULATED_DROP_FRACTION * reference_drop
        ),
        "points": rows,
    }


def measure_legacy(points=BENCHMARK_POINTS, seed=1337, *, parameters=DEFAULT_SFM):
    samples = []
    for count in sorted(points):
        row = measure_at_density(count, seed=seed, parameters=parameters)
        if row is not None:
            samples.append(row)
    return summarize(samples)


def corridor_report(parameters=DEFAULT_SFM, *, seed=1337, width=5, densities=CORRIDOR_DENSITIES):
    return summarize([
        measure_corridor(density, seed, corridor_width=width, parameters=parameters)
        for density in densities
    ])


def assert_density_sensitivity(report):
    assert len(report["points"]) >= 3, "not enough density measurements"
    reference_drop = report["reference_speed_drop_m_s"]
    sim_drop = report["speed_drop_m_s"]
    assert reference_drop > MIN_REFERENCE_SPEED_DROP, "sampled reference speeds span too narrow a range"
    assert sim_drop > MIN_SIMULATED_DROP_FRACTION * reference_drop, (
        f"the simulated crowd slows by {sim_drop:.3f} m/s across the density range "
        f"where the reference drops by {reference_drop:.3f} m/s"
    )


def check_density_sensitivity():
    """Check the original transient benchmark with the default SFM."""
    report = measure_legacy()
    print_summary(report)
    assert_density_sensitivity(report)


def fit_corridor():
    """Select on the training corridor, then compare with the untouched defaults."""
    candidates = []
    for b, rear in product(CORRIDOR_FIT_GRID["B"], CORRIDOR_FIT_GRID["rear_force_weight"]):
        parameters = replace(DEFAULT_SFM, B=b, rear_force_weight=rear)
        candidates.append((parameters, corridor_report(parameters)))
    parameters, score = min(candidates, key=lambda pair: pair[1]["rmse"])
    return {
        "profile_scope": "controlled synthetic corridors",
        "parameters": asdict(parameters),
        "search_grid": CORRIDOR_FIT_GRID,
        "train": {
            "width": 5, "seed": 1337, "densities": CORRIDOR_DENSITIES,
            "default": corridor_report(), "candidate": score,
        },
        "held_out": [
            {
                "width": width, "seed": seed, "densities": CORRIDOR_HOLDOUT_DENSITIES,
                "default": corridor_report(
                    seed=seed, width=width, densities=CORRIDOR_HOLDOUT_DENSITIES
                ),
                "candidate": corridor_report(
                    parameters, seed=seed, width=width, densities=CORRIDOR_HOLDOUT_DENSITIES
                ),
            }
            for width, seed in CORRIDOR_HOLDOUTS
        ],
    }


def print_summary(report):
    print("| density (p/m2) | simulated | Weidmann | error |")
    print("|---|---|---|---|")
    for row in report["points"]:
        print(f"| {row['density']:.3f} | {row['speed']:.3f} | "
              f"{row['weidmann']:.3f} | {row['error']:+.3f} |")
    print(f"RMSE {report['rmse']:.3f} m/s")
    passed = "passed" if report["density_sensitivity_passed"] else "failed"
    print(f"Density sensitivity gate {passed}, with speed drops "
          f"{report['speed_drop_m_s']:.3f} simulated and "
          f"{report['reference_speed_drop_m_s']:.3f} reference m/s")
    if report["reference_speed_drop_m_s"] <= MIN_REFERENCE_SPEED_DROP:
        print(f"The gate requires a reference speed drop above {MIN_REFERENCE_SPEED_DROP:g} m/s.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("legacy", "corridor"), default="legacy")
    parser.add_argument("--profile", choices=("default", "candidate"), default="default")
    parser.add_argument("--points", type=int, nargs="+", default=BENCHMARK_POINTS)
    parser.add_argument("--densities", type=float, nargs="+", default=CORRIDOR_DENSITIES)
    parser.add_argument("--width", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--fit-corridor", action="store_true",
                        help="fit the predefined grid, then evaluate held-out corridors")
    parser.add_argument("--strict", action="store_true",
                        help="return nonzero if the density-sensitivity gate fails")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "benchmarks")
    args = parser.parse_args()
    if args.width < 2 or any(not 0 < d <= RHO_JAM for d in args.densities):
        parser.error("corridors need a width of at least 2 m and positive densities up to jam density")
    metadata = {
        "reference": "Weidmann 1993", "v_free": V_FREE, "gamma": GAMMA, "rho_jam": RHO_JAM,
        "gate": {
            "min_reference_speed_drop_m_s": MIN_REFERENCE_SPEED_DROP,
            "min_simulated_drop_fraction": MIN_SIMULATED_DROP_FRACTION,
        },
    }
    if args.fit_corridor:
        report = fit_corridor()
        name = "fundamental_corridor_fit.json"
        print(f"Selected parameters {report['parameters']}")
        for subset in (report["train"], *report["held_out"]):
            print(f"Width {subset['width']} m, seed {subset['seed']}")
            print(f"Default RMSE {subset['default']['rmse']:.3f} m/s")
            print_summary(subset["candidate"])
        passed = all(
            case["candidate"]["density_sensitivity_passed"]
            and case["candidate"]["rmse"] < case["default"]["rmse"]
            for case in report["held_out"]
        )
    else:
        params = CORRIDOR_CANDIDATE if args.profile == "candidate" else DEFAULT_SFM
        suffix = "_candidate" if args.profile == "candidate" else ""
        if args.protocol == "legacy":
            name = f"fundamental_diagram{suffix}.json"
            report = measure_legacy(args.points, args.seed, parameters=params)
        else:
            name = f"fundamental_corridor{suffix}.json"
            report = corridor_report(params, seed=args.seed, width=args.width, densities=args.densities)
            report["width"] = args.width
        report.update(seed=args.seed, protocol=args.protocol, parameters=asdict(params))
        print_summary(report)
        passed = report["density_sensitivity_passed"]

    path = args.out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**metadata, **report}, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    print(f"Wrote {path}")
    return 0 if passed or not args.strict else 1


if __name__ == "__main__":
    sys.exit(main())
