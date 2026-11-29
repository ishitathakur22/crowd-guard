"""Shared parameter profile for the two Social Force Model implementations."""

import math
from dataclasses import dataclass


INTERACTION_CUTOFF = 3.0  # metres


@dataclass(frozen=True)
class SFMParameters:
    A: float = 800.0
    B: float = 0.10
    tau: float = 0.5
    k: float = 5000.0
    kappa: float = 10000.0
    desired_speed_mean: float = 1.3
    desired_speed_std: float = 0.0
    rear_force_weight: float = 1.0

    def __post_init__(self):
        for name in ("A", "B", "tau", "desired_speed_mean"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("k", "kappa", "desired_speed_std"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not 0 <= self.rear_force_weight <= 1:
            raise ValueError("rear_force_weight must be in [0, 1]")


def angular_repulsion_weight(cosine, rear_weight):
    """Weight social repulsion by goal heading using Johansson et al.'s cosine term."""
    return rear_weight + (1 - rear_weight) * (1 + cosine) / 2


DEFAULT_SFM = SFMParameters()
