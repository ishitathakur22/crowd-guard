from threading import Event
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from starlette.datastructures import State

from backend import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main.app, "state", State())
    monkeypatch.setattr(main, "PILOT_MODE", True)
    return TestClient(main.app, client=("192.0.2.20", 5000))


def test_readiness_exposes_startup_without_opening_pilot_access(client):
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json() == {"status": "not_ready", "simulation": "starting"}
    assert client.get("/api/config").status_code == 403
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("simulation_done,broadcast_done,age,phase", [
    (True, False, 0, "stopped"),
    (False, True, 0, "broadcast_stopped"),
    (False, False, main.SIMULATION_READINESS_MAX_AGE_SEC + 1, "stalled"),
])
def test_readiness_rejects_stopped_and_stale_workers(client, simulation_done, broadcast_done, age, phase):
    state = main.app.state
    state.simulation_task = SimpleNamespace(done=lambda: simulation_done)
    state.broadcast_task = SimpleNamespace(done=lambda: broadcast_done)
    state.simulation_phase = "running"
    state.simulation_progress_at = time.monotonic() - age

    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json() == {"status": "not_ready", "simulation": phase}


def test_readiness_tracks_tick_failure_recovery_and_pause(client, monkeypatch):
    recovered = Event()

    def update():
        if not recovered.is_set():
            raise RuntimeError("synthetic tick failure")

    engine = SimpleNamespace(running=False, shadow_mode=False, sim_speed=1.0, update=update)
    monkeypatch.setattr(main, "sim_engine", engine)
    monkeypatch.setattr(main, "vision_pipeline", None)
    monkeypatch.setattr(main, "manager", main.ConnectionManager())

    def wait_for_phase(phase):
        deadline = time.monotonic() + 3
        while True:
            response = client.get("/ready")
            if response.json()["simulation"] == phase or time.monotonic() >= deadline:
                return response
            time.sleep(0.05)

    with client:
        failed = wait_for_phase("tick_failed")
        assert failed.status_code == 503
        assert failed.json() == {"status": "not_ready", "simulation": "tick_failed"}

        recovered.set()
        running = wait_for_phase("running")
        assert running.status_code == 200
        assert running.json() == {"status": "ready", "simulation": "running"}

        engine.sim_speed = 0.0
        paused = wait_for_phase("paused")
        assert paused.status_code == 200
        assert paused.json() == {"status": "ready", "simulation": "paused"}
