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

    def __post_init__(self):
        for name in ("A", "B", "tau", "desired_speed_mean"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("k", "kappa", "desired_speed_std"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")


DEFAULT_SFM = SFMParameters()
