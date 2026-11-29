"""Crowd metrics that require individual positions or confirmed exit events."""

from collections.abc import Mapping

import numpy as np


def _separations(positions) -> np.ndarray:
    points = np.asarray(positions, dtype=float)
    if points.size == 0:
        points = points.reshape(0, 2)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("positions must be finite (x, y) pairs")
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    return distances


def nearest_neighbor_distances(positions) -> np.ndarray:
    """Metres to the nearest other person; an empty result for fewer than two."""
    distances = _separations(positions)
    return distances.min(axis=1) if len(distances) >= 2 else np.empty(0)


def overlap_rate(positions, radii) -> float | None:
    """Fraction of people whose radius overlaps another person's radius."""
    distances = _separations(positions)
    radii = np.asarray(radii, dtype=float)
    if radii.shape != (len(distances),) or not np.isfinite(radii).all() or (radii < 0).any():
        raise ValueError("provide one finite nonnegative radius per position")
    if len(distances) < 2:
        return None
    return float((distances < radii[:, None] + radii[None, :]).any(axis=1).mean())


def exit_time_curve(exit_times, sample_times) -> np.ndarray:
    """Count confirmed exits by each sample time, inclusive of that time."""
    return np.searchsorted(np.sort(exit_times), sample_times, side="right")


def displacement_errors(predicted: Mapping, observed: Mapping, final_time=None) -> dict:
    """Score positions indexed by (time, track ID) on matching samples.

    FDE matches tracks at the requested horizon. When omitted, the latest
    prediction time defines that horizon, even if observations end earlier.
    """
    if final_time is None:
        final_time = max((time for time, _ in predicted), default=None)
    errors = []
    final = []
    for key, position in predicted.items():
        if key in observed and key[0] <= final_time:
            distance = float(np.linalg.norm(np.asarray(position) - observed[key]))
            errors.append(distance)
            if key[0] == final_time:
                final.append(distance)
    return {
        "ade_m": float(np.mean(errors)) if errors else None,
        "fde_m": float(np.mean(final)) if final else None,
        "matched_samples": len(errors),
        "final_matched_tracks": len(final),
    }
