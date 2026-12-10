"""Load the optional native simulation kernels from an explicit local path."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import numpy as np


LIBRARY_ENV = "CROWDGUARD_RUST_SIM_LIBRARY"
ABI_VERSION = 1


class NativeSimulation:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path))
        version = self.library.crowdguard_sim_abi_version
        version.argtypes = []
        version.restype = ctypes.c_uint32
        actual = version()
        if actual != ABI_VERSION:
            raise RuntimeError(f"Expected CrowdGuard simulation ABI {ABI_VERSION}, got {actual}")

        size = ctypes.c_size_t
        flags = ("C_CONTIGUOUS", "ALIGNED")
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=flags)
        bytes_ = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags=flags)
        cells = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2, flags=flags)
        steps = np.ctypeslib.ndpointer(dtype=np.int32, ndim=3, flags=flags)
        self._density = self.library.crowdguard_sim_local_density
        self._density.argtypes = [size, size, size, doubles, doubles]
        self._density.restype = ctypes.c_int32
        self._flow = self.library.crowdguard_sim_flow_field
        self._flow.argtypes = [size, size, bytes_, doubles, cells, size, doubles, steps]
        self._flow.restype = ctypes.c_int32

    def local_density(self, field, radius):
        height, width = field.shape
        if radius > ctypes.c_size_t(-1).value // 2:
            raise ValueError("Local-density radius is too large for the native worker")
        field = np.require(field, dtype=np.float64, requirements=("C", "A"))
        output = np.empty_like(field)
        code = self._density(width, height, radius, field, output)
        if code != 0:
            raise RuntimeError(f"CrowdGuard native density rejected the grid layout ({code})")
        return output

    def flow_field(self, grid, density, goals):
        height = len(grid)
        width = len(grid[0]) if height else 0
        distances = np.empty((height, width), dtype=np.float64)
        steps = np.empty((height, width, 2), dtype=np.int32)
        if not height or not width:
            return distances, steps
        if any(len(row) != width for row in grid):
            raise ValueError("The flow field requires a rectangular venue grid")
        walls = np.fromiter((cell == "wall" for row in grid for cell in row), np.uint8, count=width * height)
        if density is None:
            density = np.zeros((height, width), dtype=np.float64)
        else:
            density = np.require(density, dtype=np.float64, requirements=("C", "A"))
            if density.shape != (height, width):
                raise ValueError("The density field must match the venue grid")
        eligible = [(int(goal.x), int(goal.y)) for goal in goals]
        coordinates = np.asarray([(x, y) for x, y in eligible if 0 <= x < width and 0 <= y < height],
                                 dtype=np.int32).reshape(-1, 2)
        code = self._flow(width, height, walls, density, coordinates, len(coordinates), distances, steps)
        if code != 0:
            raise RuntimeError(f"CrowdGuard native flow field rejected the grid layout ({code})")
        return distances, steps


@lru_cache(maxsize=1)
def _load(path):
    try:
        return NativeSimulation(Path(path).expanduser().resolve(strict=True))
    except (OSError, AttributeError, RuntimeError) as error:
        raise RuntimeError(f"Could not load CrowdGuard simulation library configured by {LIBRARY_ENV}: {error}") from error


def native_simulation():
    path = os.environ.get(LIBRARY_ENV)
    return _load(path) if path else None
