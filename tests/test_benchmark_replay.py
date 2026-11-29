"""Benchmark replay uses the recorded scene, sample clock and density metric."""

import numpy as np

from backend.models import Agent, CellType, Point
from backend.prediction import PILEUP_DENSITY
from backend.simulation import SimulationEngine
from scripts.eval_forecast import compare, score_cut
from scripts.eval_reliability import observed_breach, reliability_report
from scripts.replay import (
    ReplayTracks, build_engine, cut_schedule, geometry_source, pack_agents,
    recorded_cuts, replay_metadata, restore_cut, sample_times, tighten_venue,
)


def test_rebuild_recorded_hotspot_at_exact_cut():
    original = tighten_venue(SimulationEngine(seed=23))
    original.auto_ingress = False
    original.spawn_agents(8)
    original.update()
    meta = replay_metadata(original)
    original.gate_objects[0].target_rate_per_sec = 1.25
    meta["cut_gates"] = {"0": [gate.model_dump(mode="json") for gate in original.gate_objects]}
    meta["cut_ticks"] = [0]
    initial = original.density_analyzer.compute_raw_density(original.agents)
    data = {"density": np.array([initial]), "sim_times": np.array([original.sim_time])}
    data.update({f"cut_0_{key}": value for key, value in pack_agents(original.agents).items()})

    replay = build_engine(meta)
    restore_cut(replay, data, meta, recorded_cuts(meta)[0], sample_times(data, meta))

    assert geometry_source(meta) == "recorded_layout"
    assert replay.grid == original.grid
    assert replay.walls_cache == original.walls_cache
    assert replay.gates == original.gates
    assert replay.gate_objects == original.gate_objects
    assert replay.exits == original.exits
    assert replay.sim_time == original.sim_time
    assert [a.id for a in replay.agents] == [a.id for a in original.agents]
    np.testing.assert_array_equal(replay.density_analyzer.compute_raw_density(replay.agents), initial)


def test_legacy_hotspot_layout_and_post_tick_clock():
    meta = replay_metadata(SimulationEngine(seed=23))
    del meta["layout"]
    meta.update({"scenario": "hotspot", "tightened": True, "cuts_sec": [60.0], "cut_ticks": [120]})
    replay = build_engine(meta)
    data = {"density": np.zeros((121, 30, 40))}
    assert geometry_source(meta) == "legacy_hotspot_reconstructed"
    assert replay.grid[13][15] == CellType.WALL.value
    assert replay.grid[15][15] == CellType.EMPTY.value
    assert sample_times(data, meta)[recorded_cuts(meta)[0]] == 60.5


def test_breach_scores_use_neighborhood_average():
    sparse = np.zeros((5, 5))
    sparse[2, 2] = 3.0
    crowded = np.full((5, 5), 3.0)
    assert compare(sparse, crowded, PILEUP_DENSITY)["fn"] == 9
    assert not observed_breach(np.array([sparse, crowded]), [0]).any()
    assert observed_breach(np.array([sparse, crowded]), [1])[1:-1, 1:-1].all()


def test_wall_cells_and_undefined_metrics():
    sparse = np.zeros((5, 5))
    crowded = np.full_like(sparse, 3)
    mask = np.ones_like(sparse, dtype=bool)
    mask[2, 2] = False
    assert compare(sparse, crowded, PILEUP_DENSITY, mask)["fn"] == 8
    assert compare(sparse, sparse, PILEUP_DENSITY)["f1"] is None
    assert compare(sparse, sparse, PILEUP_DENSITY)["corr"] is None


def test_constant_zero_exceedance_has_no_skill():
    report = reliability_report(np.zeros(4), np.array([True, False, False, False]))
    assert report["resolution"] == 0
    assert report["climatology_brier"] == 0.1875
    assert report["brier_skill"] < 0


def test_forecast_scoring_matches_actual_recorded_time():
    engine = SimulationEngine()
    meta = replay_metadata(engine)
    density = np.zeros((3, engine.height, engine.width))
    density[2] = 3.0
    data = {"density": density, "sim_times": np.array([12.0, 12.5, 13.0])}
    data.update({f"cut_0_{key}": value for key, value in pack_agents([]).items()})

    def forecast(*args, sim_time_sec):
        assert sim_time_sec == 12.0
        engine.prediction_engine.last_forecast_grids = [(1.0, density[2]), (1.5, density[2])]

    engine.prediction_engine.forecast = forecast
    result = score_cut(engine, data, meta, 0)

    assert len(result["rows"]) == 1
    assert result["rows"][0]["model"]["mae"] == 0.0
    assert result["lead"]["mean_sec"] == 1.0
    assert result["lead"]["false_alarm_cells"] == 0
    assert cut_schedule([0.5, 2.0], 1.0) == ([0, 3], 6)


def test_tracks_include_only_explicit_simulated_exit_events():
    engine = SimulationEngine()
    exit_point = engine.exits[0]
    departed = Agent(id=7, pos=exit_point, goal=exit_point, status="arrived")
    remaining = Agent(id=9, pos=Point(x=2.0, y=2.0), goal=exit_point)
    unknown = Agent(id=2, pos=Point(x=5.0, y=5.0), goal=Point(x=5.0, y=5.0))
    engine.agents = [remaining]
    engine.sim_time = 0.5
    tracks = ReplayTracks(engine)
    tracks.record(engine, [departed, remaining, unknown])
    data = tracks.arrays()
    assert data["track_offsets"].tolist() == [0, 1]
    assert data["track_ids"].tolist() == [9]
    assert data["exit_ids"].tolist() == [7]
    assert data["exit_times"].tolist() == [0.5]
