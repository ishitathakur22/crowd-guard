import numpy as np
import pytest

from backend.models import CellType
from backend.prediction import PredictionEngine


def predict(history, seed, *, replicates=0):
    height, width = seed.shape
    engine = PredictionEngine(width, height)
    engine.spatial_model = "causal_trend"
    engine.horizon_minutes = 3
    engine.ensemble_replicates = replicates
    grid = [[CellType.EMPTY.value] * width for _ in range(height)]
    grid[0][0] = CellType.WALL.value
    engine.forecast([], grid, [(0, 0)], [], [], 60.0,
                    initial_density=seed, density_history=history)
    return engine


def test_growing_history_produces_bounded_forecast_and_shared_breach_density():
    seed = np.full((4, 5), 2.0)
    small = np.ones_like(seed)
    trend = predict([(1.0, small), (21.0, small), (31.0, seed), (60.0, seed)],
                    seed, replicates=4)
    assert trend.exceedance is None
    assert len(trend.last_forecast_grids) == 3
    for _, density in trend.last_forecast_grids:
        assert density[0, 0] == 0.0
        assert (density[1:] > 2.0).all()
        assert density.max() <= 4.0
    warnings = trend.early_warnings(seed, 60.0)
    assert warnings
    assert all(item["eta_sec"] >= 60.0 for item in warnings)


def test_sparse_or_stale_history_falls_back_to_cut_with_walls_masked():
    seed = np.full((4, 5), 3.0)
    stale = np.full_like(seed, 10.0)
    trend = predict([(1.0, stale), (21.0, stale), (31.0, stale), (50.0, stale)], seed)
    expected = seed.copy()
    expected[0, 0] = 0
    for _, density in trend.last_forecast_grids:
        np.testing.assert_array_equal(density, expected)


def test_declining_history_cannot_project_negative_or_zero_occupancy():
    seed = np.ones((4, 5))
    large = np.full_like(seed, 100.0)
    trend = predict([(1.0, large), (21.0, large), (31.0, seed), (60.0, seed)], seed)
    for _, density in trend.last_forecast_grids:
        assert density[2, 2] == 0.5


@pytest.mark.parametrize("timestamps", [(61.0,), (30.0, 29.0), (25.0, 25.0), (float("nan"),)])
def test_future_unsorted_duplicate_and_nonfinite_history_is_rejected(timestamps):
    seed = np.ones((4, 5))
    with pytest.raises(ValueError, match="ordered timestamps"):
        predict([(stamp, seed) for stamp in timestamps], seed)


def test_wrong_shape_history_is_rejected():
    with pytest.raises(ValueError, match="nonnegative venue grids"):
        predict([(58.0, np.zeros((5, 4)))], np.ones((4, 5)))
