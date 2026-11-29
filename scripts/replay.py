"""Shared geometry, cut state and time indexing for simulation benchmarks."""

import math

import numpy as np

from backend.models import Agent, CellType, GateState, Point
from backend.ingress import ArrivalModel
from backend.simulation import SimulationEngine, TICK_DURATION_SEC


REPLAY_VERSION = 2
PREDICTION_SETTINGS = (
    "snapshot_interval_sec", "sim_dt", "max_snapshots", "jam_density",
    "pressure_strength", "max_pressure", "cell_capacity", "spatial_model",
    "weidmann_gamma", "min_speed_factor", "congestion_scale",
    "turnover_scale", "detour_fraction", "dwell_sec",
    "ensemble_replicates", "estimated_ingress_rate",
)


def refresh_geometry(engine):
    engine.walls_cache = engine._get_walls()
    engine.sfm._wall_set_initialized = False
    engine.sfm._wall_set = set()
    engine.prediction_engine._potential_cache.clear()
    engine._flow_cache = None


def tighten_venue(engine):
    """Reconstruct the original hotspot's single-cell passage."""
    for y in (13, 14, 16):
        engine.grid[y][15] = CellType.WALL.value
    refresh_geometry(engine)
    return engine


def recorded_layout(engine):
    return {
        "position_unit": "metre",
        "cell_area_m2": 1.0,
        "grid": [list(row) for row in engine.grid],
        "gates": [gate.model_dump(mode="json") for gate in engine.gate_objects],
        "exits": [point.model_dump() for point in engine.exits],
        "concessions": [point.model_dump() for point in engine.concessions],
    }


def replay_metadata(engine):
    model = engine.arrival_model
    return {
        "version": REPLAY_VERSION,
        "reference_source": "simulation",
        "seed": engine.seed,
        "tick_duration_sec": TICK_DURATION_SEC,
        "horizon_minutes": engine.prediction_engine.horizon_minutes,
        "width": engine.width,
        "height": engine.height,
        "layout": recorded_layout(engine),
        "arrival_model": {
            name: getattr(model, name)
            for name in ("archetype", "attendance", "scale", "start_hour", "weekend")
        },
        "prediction": {
            name: getattr(engine.prediction_engine, name)
            for name in PREDICTION_SETTINGS
        },
    }


def cut_schedule(requested, horizon_sec, duration_sec=0.0):
    """Convert requested times to indices in an array of post-tick samples."""
    if any(not math.isfinite(cut) or cut < 0 for cut in requested):
        raise ValueError("Cut times must be finite and non-negative")
    if not math.isfinite(horizon_sec) or horizon_sec <= 0:
        raise ValueError("Horizon must be positive and finite")
    ticks = sorted({max(0, round(cut / TICK_DURATION_SEC) - 1) for cut in requested})
    end_sec = (ticks[-1] + 1) * TICK_DURATION_SEC + horizon_sec
    return ticks, math.ceil(max(end_sec, duration_sec) / TICK_DURATION_SEC)


def sample_times(npz, meta):
    if "sim_times" in npz:
        return npz["sim_times"]
    # Original hotspot/surge recorders stored each grid after engine.update().
    return (np.arange(len(npz["density"])) + 1) * meta["tick_duration_sec"]


def recorded_cuts(meta):
    return meta.get("cut_ticks") or [
        round(cut / meta["tick_duration_sec"]) for cut in meta["cuts_sec"]
    ]


def tick_at(times, timestamp):
    """Index a recorded sample at the requested time, or return None."""
    idx = int(np.searchsorted(times, timestamp - 1e-8))
    if idx < len(times) and math.isclose(times[idx], timestamp, rel_tol=0, abs_tol=1e-8):
        return idx
    return None


def geometry_source(meta):
    if "layout" in meta:
        return "recorded_layout"
    if meta.get("scenario") == "hotspot" and meta.get("tightened"):
        return "legacy_hotspot_reconstructed"
    return "legacy_default_assumed"


def build_engine(meta):
    """Restore recorded geometry and settings on an offline engine."""
    engine = SimulationEngine(seed=meta["seed"])
    layout = meta.get("layout")
    if layout:
        if layout["cell_area_m2"] != 1.0:
            raise ValueError("Replay requires one-square-metre cells")
        if (engine.width, engine.height) != (meta["width"], meta["height"]):
            raise ValueError("Replay dimensions must match the current engine")
        engine.grid = [list(row) for row in layout["grid"]]
        engine.gate_objects = [GateState.model_validate(gate) for gate in layout["gates"]]
        engine.gates = [gate.position for gate in engine.gate_objects]
        engine.exits = [Point.model_validate(point) for point in layout["exits"]]
        engine.concessions = [Point.model_validate(point) for point in layout["concessions"]]
        engine._gate_credit = {gate.gate_id: 0.0 for gate in engine.gate_objects}
        refresh_geometry(engine)
    elif geometry_source(meta) == "legacy_hotspot_reconstructed":
        tighten_venue(engine)

    engine.prediction_interval = 10**9
    engine.prediction_engine.horizon_minutes = meta["horizon_minutes"]
    engine.arrival_model = ArrivalModel(**meta["arrival_model"], rng=engine.rng.derive("ingress"))
    engine.prediction_engine.set_arrival_model(engine.arrival_model, engine.gates)
    engine.prediction_engine.gate_ids = tuple(gate.gate_id for gate in engine.gate_objects)
    for name, value in meta["prediction"].items():
        if name in PREDICTION_SETTINGS:
            setattr(engine.prediction_engine, name, value)
    return engine


def restore_cut(engine, npz, meta, cut_tick, times):
    """Restore the cut's clock, crowd and gate configuration."""
    engine.sim_time = float(times[cut_tick])
    engine.tick_count = cut_tick + 1
    engine.agents = agents_from_cut(npz, cut_tick)
    gates = meta.get("cut_gates", {}).get(str(cut_tick))
    if gates is not None:
        engine.gate_objects = [GateState.model_validate(gate) for gate in gates]
        engine.gates = [gate.position for gate in engine.gate_objects]
        engine.prediction_engine.set_arrival_model(engine.arrival_model, engine.gates)
        engine.prediction_engine.gate_ids = tuple(gate.gate_id for gate in engine.gate_objects)


def pack_agents(agents):
    """Cut snapshots preserve precision at cell boundaries and stable track IDs."""
    pos = np.array([(a.pos.x, a.pos.y) for a in agents], dtype=float).reshape(-1, 2)
    vel = np.array([(a.vel.x, a.vel.y) for a in agents], dtype=float).reshape(-1, 2)
    goal = np.array([(a.goal.x, a.goal.y) for a in agents], dtype=float).reshape(-1, 2)
    path_len = np.array([len(a.path) for a in agents], dtype=np.int32)
    path_xy = np.zeros((len(agents), max(path_len, default=0), 2), dtype=float)
    for i, agent in enumerate(agents):
        for j, point in enumerate(agent.path):
            path_xy[i, j] = (point.x, point.y)
    return {
        "id": np.array([a.id for a in agents], dtype=np.int64),
        "pos": pos, "vel": vel, "goal": goal,
        "speed": np.array([a.desired_speed for a in agents]),
        "radius": np.array([a.radius for a in agents]),
        "path_xy": path_xy, "path_len": path_len,
    }


def agents_from_cut(npz, tick):
    prefix = f"cut_{tick}_"
    pos = npz[prefix + "pos"]
    vel = npz[prefix + "vel"]
    goal = npz[prefix + "goal"]
    speed = npz[prefix + "speed"]
    radius = npz[prefix + "radius"]
    path_xy = npz[prefix + "path_xy"]
    path_len = npz[prefix + "path_len"]
    ids = npz[prefix + "id"] if prefix + "id" in npz else np.arange(len(pos))

    def point(row):
        return Point(x=float(row[0]), y=float(row[1]))

    return [
        Agent(
            id=int(ids[i]), pos=point(pos[i]), vel=point(vel[i]), goal=point(goal[i]),
            path=[point(row) for row in path_xy[i, :path_len[i]]],
            desired_speed=float(speed[i]), radius=float(radius[i]),
        )
        for i in range(len(pos))
    ]


class ReplayTracks:
    """Optional ragged per-tick tracks and simulation-confirmed exits."""

    def __init__(self, engine):
        self.exit_cells = {(int(p.x), int(p.y)) for p in engine.exits}
        self.ids = []
        self.position = []
        self.radius = []
        self.offsets = [0]
        self.exit_events = []

    def record(self, engine, previous):
        ids = np.array([a.id for a in engine.agents], dtype=np.int64)
        self.ids.append(ids)
        self.position.append(np.array(
            [(a.pos.x, a.pos.y) for a in engine.agents], dtype=float
        ).reshape(-1, 2))
        self.radius.append(np.array([a.radius for a in engine.agents], dtype=float))
        self.offsets.append(self.offsets[-1] + len(ids))
        self.exit_events.extend(
            (a.id, engine.sim_time) for a in previous
            if a.status == "arrived" and (int(a.goal.x), int(a.goal.y)) in self.exit_cells
        )

    def arrays(self):
        return {
            "track_offsets": np.array(self.offsets, dtype=np.int64),
            "track_ids": np.concatenate(self.ids),
            "track_xy": np.concatenate(self.position),
            "track_radius": np.concatenate(self.radius),
            "exit_ids": np.array([e[0] for e in self.exit_events], dtype=np.int64),
            "exit_times": np.array([e[1] for e in self.exit_events], dtype=float),
        }
