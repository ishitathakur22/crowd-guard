"""Tests for CUDA simulation device resolution, numerical parity, determinism, and telemetry."""

from __future__ import annotations

import copy
import pathlib
import sys

_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import backend.sim_device as sim_device  # noqa: E402
from backend.density import DensityAnalyzer, local_density, local_density_batch  # noqa: E402
from backend.main import app  # noqa: E402
from backend.models import Agent, Point  # noqa: E402
from backend.physics import SocialForceModel  # noqa: E402
from backend.physics_parameters import SFMParameters  # noqa: E402
from backend.rng import Rng  # noqa: E402
from backend.simulation import SimulationEngine  # noqa: E402


def _make_dense_crowd(n: int = 80, seed: int = 123):
    rng = Rng(seed)
    walls = [(18, y) for y in range(4, 16)] + [(x, 10) for x in range(12, 18)]
    agents = []
    for i in range(n):
        if i in (0, 1):
            # Intentionally coincident pair to verify deterministic separation on GPU
            x, y = 8.0, 8.0
        elif i in (2, 3):
            # Overlapping touching pair
            x = 12.0 + (0.15 if i == 3 else 0.0)
            y = 14.0
        else:
            x = 0.25 + rng.uniform(0.0, 38.5)
            y = 0.25 + rng.uniform(0.0, 29.0)
        agents.append(
            Agent(
                id=i,
                pos=Point(x=x, y=y),
                vel=Point(x=rng.uniform(-0.8, 0.8), y=rng.uniform(-0.8, 0.8)),
                goal=Point(x=39.0, y=5.0 + (i % 4) * 6.0),
                path=[Point(x=min(38.0, x + 2.0), y=y)],
                desired_speed=1.1 + (i % 3) * 0.15,
                radius=0.3,
                mass=80.0,
                status="arrived" if i == n - 1 else "walking",
            )
        )
    real_agents = [{"x": 8.01, "y": 8.0}, {"x": 22.4, "y": 15.2}]
    return agents, walls, real_agents


def _snapshot(agents):
    return np.array([[a.pos.x, a.pos.y, a.vel.x, a.vel.y] for a in agents], dtype=np.float64)


def test_resolve_sim_device_variants(monkeypatch):
    monkeypatch.setenv("CROWD_SIM_DEVICE", "cpu")
    assert sim_device.resolve_sim_device() == "cpu"

    monkeypatch.setenv("CROWD_SIM_DEVICE", "auto")
    monkeypatch.setattr(sim_device, "cuda_is_available", lambda: False)
    assert sim_device.resolve_sim_device() == "cpu"
    with pytest.raises(RuntimeError):
        sim_device.resolve_sim_device("cuda")

    monkeypatch.setattr(sim_device, "_torch", None)
    monkeypatch.setattr(sim_device, "cuda_is_available", lambda: False)
    assert sim_device.resolve_sim_device("auto") == "cpu"
    with pytest.raises(RuntimeError):
        sim_device.resolve_sim_device("cuda:0")

    monkeypatch.setattr(sim_device, "cuda_is_available", lambda: True)
    assert sim_device.resolve_sim_device() == "cuda:0"

    with pytest.raises(ValueError):
        sim_device.resolve_sim_device("mps")


@pytest.mark.skipif(not sim_device.cuda_is_available(), reason="CUDA GPU not available")
@pytest.mark.parametrize("rear_weight", [1.0, 0.4])
def test_sfm_force_and_substep_gpu_cpu_parity(rear_weight: float):
    params = SFMParameters(rear_force_weight=rear_weight)
    agents_cpu, walls, real_agents = _make_dense_crowd(80, seed=77)
    agents_gpu = copy.deepcopy(agents_cpu)

    sfm_cpu = SocialForceModel(dt=0.1, grid_width=40, grid_height=30, parameters=params, device="cpu")
    sfm_gpu = SocialForceModel(dt=0.1, grid_width=40, grid_height=30, parameters=params, device="cuda:0")

    f_cpu = sfm_cpu.calculate_forces(agents_cpu, walls, real_agents)
    f_gpu = sfm_gpu.calculate_forces(agents_gpu, walls, real_agents)
    assert np.allclose(f_gpu, f_cpu, rtol=1e-9, atol=1e-9)

    for _ in range(5):
        sfm_cpu.step_substeps(agents_cpu, walls, real_agents, substeps=5)
        sfm_gpu.step_substeps(agents_gpu, walls, real_agents, substeps=5)

    assert np.allclose(_snapshot(agents_gpu), _snapshot(agents_cpu), rtol=1e-8, atol=1e-8)


@pytest.mark.skipif(not sim_device.cuda_is_available(), reason="CUDA GPU not available")
def test_sfm_gpu_is_bit_deterministic():
    agents, walls, real_agents = _make_dense_crowd(120, seed=314)
    sfm = SocialForceModel(dt=0.1, grid_width=40, grid_height=30, device="cuda:0")

    f1 = sfm.calculate_forces(agents, walls, real_agents)
    f2 = sfm.calculate_forces(agents, walls, real_agents)
    assert np.array_equal(f1, f2)

    e1 = SimulationEngine(seed=1337, device="cuda:0")
    e2 = SimulationEngine(seed=1337, device="cuda:0")
    e1.spawn_agents(80)
    e2.spawn_agents(80)
    for _ in range(12):
        e1.update()
        e2.update()

    assert np.array_equal(_snapshot(e1.agents), _snapshot(e2.agents))
    assert e1.density_heatmap == e2.density_heatmap


@pytest.mark.skipif(not sim_device.cuda_is_available(), reason="CUDA GPU not available")
def test_density_and_batch_gpu_cpu_parity():
    agents, _, _ = _make_dense_crowd(150, seed=55)
    den_cpu = DensityAnalyzer(40, 30, kernel_radius=2, local_radius=1, device="cpu")
    den_gpu = DensityAnalyzer(40, 30, kernel_radius=2, local_radius=1, device="cuda:0")

    raw_cpu = den_cpu.compute_raw_density(agents)
    raw_gpu = den_gpu.compute_raw_density(agents)
    assert np.array_equal(raw_gpu, raw_cpu)

    smooth_cpu = den_cpu.compute_smoothed_density(raw_cpu)
    smooth_gpu = den_gpu.compute_smoothed_density(raw_gpu)
    assert np.allclose(smooth_gpu, smooth_cpu, rtol=1e-12, atol=1e-12)

    loc_gpu, heat_gpu = den_gpu.compute_local_and_heatmap(raw_gpu)
    assert np.allclose(loc_gpu, local_density(raw_cpu, 1), rtol=1e-12, atol=1e-12)
    assert heat_gpu == den_cpu.heatmap_from_density(raw_cpu)

    flow_cpu = den_cpu.compute_flow_vectors(agents)
    flow_gpu = den_gpu.compute_flow_vectors(agents)
    assert np.allclose(flow_gpu, flow_cpu, rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(42)
    stack = rng.poisson(1.8, size=(15, 30, 40)).astype(np.float64)
    batch_cpu = local_density_batch(stack, radius=1, device="cpu")
    batch_gpu = local_density_batch(stack, radius=1, device="cuda:0")
    assert np.allclose(batch_gpu, batch_cpu, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not sim_device.cuda_is_available(), reason="CUDA GPU not available")
def test_gpu_simulation_allocates_cuda_vram():
    engine = SimulationEngine(seed=1337, device="cuda:0")
    engine.spawn_agents(300)
    engine.update()

    status = engine.device_status()
    assert status["backend"] == "pytorch_cuda"
    assert status["device"] == "cuda:0"
    assert status["gpu_name"]
    assert status["vram_allocated_mb"] > 0
    assert status["vram_reserved_mb"] > 0
    assert "sfm_substeps" in status["active_kernels"]
    assert status["active_agents"] == len(engine.agents)


def test_api_simulation_device_endpoint():
    with TestClient(app, base_url="http://localhost:8001", client=("127.0.0.1", 50000)) as client:
        res = client.get("/api/simulation/device")
    assert res.status_code == 200
    payload = res.json()
    expected_keys = {
        "device",
        "requested",
        "backend",
        "cuda_available",
        "gpu_name",
        "vram_allocated_mb",
        "vram_reserved_mb",
        "vram_total_mb",
        "active_kernels",
        "last_physics_ms",
        "last_density_ms",
        "gpu_agent_capacity",
        "active_agents",
    }
    assert expected_keys.issubset(payload.keys())
