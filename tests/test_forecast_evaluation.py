import numpy as np

from backend.simulation import SimulationEngine
from scripts.eval_forecast import breach_scores, compare, first_breach, paired_summary, replay_breach_masks, score_cut
from scripts.replay import pack_agents, replay_metadata


def test_causal_benchmark_forecasts_only_from_the_last_minute_available_at_the_cut():
    engine = SimulationEngine(seed=7)
    engine.prediction_engine.spatial_model = "causal_trend"
    metadata = replay_metadata(engine)
    times = np.array([0.5, 39.5, 40.0, 90.0, 100.0, 160.0, 220.0])
    density = np.array([np.full((engine.height, engine.width), t) for t in times])
    replay = {"density": density, "sim_times": times}
    replay.update({f"cut_4_{key}": data for key, data in pack_agents([]).items()})

    def forecast(*_, sim_time_sec, density_history, initial_density):
        assert sim_time_sec == 100.0
        assert initial_density[0, 0] == 100
        assert initial_density[6, 15] == 0
        assert [time for time, _ in density_history] == [40.0, 90.0, 100.0]
        assert [float(grid[0, 0]) for _, grid in density_history] == [40.0, 90.0, 100.0]
        assert [float(grid[6, 15]) for _, grid in density_history] == [0.0, 0.0, 0.0]
        engine.prediction_engine.last_forecast_grids = [(60.0, density[5]), (120.0, density[6])]

    engine.prediction_engine.forecast = forecast
    result = score_cut(engine, replay, metadata, 4, max_offset_sec=60)
    assert result["requested_snapshots"] == result["matched_snapshots"] == 1
    assert result["rows"][0]["model"]["local_mae"] == 0


def test_paired_summary_excludes_undefined_busy_rows_from_both_sides():
    rows = [
        {"model": {"mae": 1, "local_mae": 0.5, "busy_mae": None},
         "persistence": {"mae": 2, "local_mae": 0.75, "busy_mae": 10}},
        {"model": {"mae": 3, "local_mae": 0.5, "busy_mae": 2},
         "persistence": {"mae": 4, "local_mae": 1.0, "busy_mae": 4}},
    ]
    assert paired_summary(rows)["mae"] == {
        "pairs": 2, "model": 2.0, "persistence": 3.0, "delta": -1.0,
    }
    assert paired_summary(rows)["busy_mae"] == {
        "pairs": 1, "model": 2.0, "persistence": 4.0, "delta": -2.0,
    }


def test_wall_occupancy_does_not_create_neighborhood_breaches():
    truth = np.zeros((5, 5))
    invalid = truth.copy()
    invalid[2, 2] = 27
    mask = np.ones((5, 5), dtype=bool)
    mask[2, 2] = False
    score = compare(invalid, truth, threshold=2.17, mask=mask)
    assert score["mae"] == score["local_mae"] == 0
    assert score["fp"] == 0


def test_native_replay_scoring_preserves_brief_crossing_between_snapshots():
    fields = np.zeros((4, 3, 3))
    fields[1, 1, 1] = 20
    times = np.array([60., 60.5, 120., 180.])
    walkable = np.ones((3, 3), dtype=bool)
    walkable[0, 0] = False
    native = first_breach(replay_breach_masks(fields, times, walkable, 0, 3))
    assert len(native) == 8
    assert set(native.values()) == {0.5}
    assert breach_scores({(1, 1): 60.}, native, np.zeros_like(walkable)) == {
        "mean_sec": 0.5,
        "mean_eta_bias_sec": 59.5,
        "matched_cells": 1,
        "missed_cells": 7,
        "truth_breach_cells": 8,
        "false_alarm_cells": 0,
    }
