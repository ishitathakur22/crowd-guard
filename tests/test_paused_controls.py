import time

from fastapi.testclient import TestClient

from backend import main
from backend.autopilot import Autopilot
from backend.simulation import SimulationEngine


def test_paused_controls_publish_without_advancing_clock(monkeypatch, tmp_path):
    engine = SimulationEngine(device="cpu")
    engine.autopilot = Autopilot(log_path=tmp_path / "activity.jsonl")
    monkeypatch.setattr(main, "sim_engine", engine)
    monkeypatch.setattr(main, "vision_pipeline", None)
    monkeypatch.setattr(main, "manager", main.ConnectionManager())

    with TestClient(main.app, base_url="http://127.0.0.1", client=("127.0.0.1", 5100)) as client:
        deadline = time.monotonic() + 5
        while client.get("/simulation/state").json()["tick_count"] == 0:
            assert time.monotonic() < deadline
            time.sleep(0.01)

        assert client.post("/simulation/speed", json={"speed": 0}).json()["speed"] == 0
        paused = client.get("/api/state").json()
        assert paused["sim_speed"] == 0

        assert client.post("/simulation/clear").json()["total_agents"] == 0
        assert client.get("/api/state").json()["total_agents"] == 0
        assert client.post("/simulation/spawn", json={"count": 10}).json()["spawned"] == 10

        gate_id = paused["gates"][0]["gate_id"]
        gate_response = client.post("/gates/control", json={"gate_id": gate_id, "action": "CLOSE"})
        assert gate_response.json()["status"] == "success"
        assert client.post("/api/autopilot", json={"enabled": True}).json()["enabled"]

        current = client.get("/api/state").json()
        assert current["total_agents"] == 10
        assert current["gates"][0]["action"] == "CLOSE"
        assert current["autopilot"]["enabled"]
        assert current["tick_count"] == paused["tick_count"]
        assert current["sim_time_sec"] == paused["sim_time_sec"]
