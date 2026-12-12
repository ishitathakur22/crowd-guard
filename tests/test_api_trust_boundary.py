import asyncio
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from backend import main


@pytest.fixture
def local():
    return TestClient(main.app, base_url="http://localhost:8001", client=("127.0.0.1", 5000))


def test_edge_access_requires_a_direct_loopback_origin(monkeypatch, local):
    monkeypatch.setattr(main, "PILOT_MODE", True)
    assert local.get("/api/config", headers={"Origin": "http://localhost:8001"}).status_code == 200
    for headers in (
        {"Host": "dashboard.example.invalid"},
        {"Origin": "https://localhost:8001"},
        {"Origin": "http://localhost:8000"},
        {"X-Forwarded-For": "127.0.0.1"},
        {"Sec-Fetch-Site": "cross-site"},
    ):
        assert local.get("/api/config", headers=headers).status_code == 403
    assert local.get("/health", headers={"Host": "monitor.example.invalid"}).status_code == 200
    with pytest.raises(WebSocketDisconnect):
        with local.websocket_connect("/ws", headers={"Origin": "https://localhost:8001"}):
            pass


def test_publisher_is_authenticated_before_frame_parsing(monkeypatch):
    monkeypatch.setattr(main, "ENABLE_VISION", True)
    monkeypatch.setattr(main, "vision_pipeline", object())
    monkeypatch.setattr(main, "VISION_TOKEN", "test-camera-token")
    publisher = TestClient(main.app, client=("192.0.2.4", 5000))
    assert publisher.post("/ingest/vision", json=[]).status_code == 401
    assert publisher.post("/ingest/vision", json=[],
                          headers={"Authorization": "Bearer test-camera-token"}).status_code == 422


@pytest.fixture
def demo(monkeypatch, local):
    monkeypatch.setattr(main, "ENABLE_VISION", False)
    monkeypatch.setattr(main, "PILOT_MODE", False)
    monkeypatch.setattr(main, "vision_pipeline", None)
    monkeypatch.setattr(main, "camera_registry", None)
    state = SimpleNamespace(agents=[object()], shadow_mode=False, sim_speed=1.0, width=1, height=1, grid=[[0]],
                            gate_objects=[], exits=[], concessions=[], signs=[], suggested_routes={})

    def spawn(count):
        state.agents.extend(object() for _ in range(count))
        return count

    state.spawn_agents = spawn
    state.actuate_gate = lambda gate_id, action, rate: (gate_id, action, rate) == ("entry", "OPEN_FULL", 3.5)
    monkeypatch.setattr(main, "sim_engine", state)
    monkeypatch.setattr(main, "manager", main.ConnectionManager())
    return local, state


def test_demo_controls_bound_spawn_and_request_body_sizes(demo):
    client, engine = demo
    engine.agents *= main.MAX_AGENTS_FOR_MANUAL_SPAWN - 1
    assert client.post("/simulation/spawn", json={"count": 10}).json()["spawned"] == 1
    assert client.post("/simulation/spawn", json={"count": 10}).json()["spawned"] == 0
    assert client.post("/simulation/spawn", json={"count": main.MAX_MANUAL_SPAWN_BATCH + 1}).status_code == 422
    assert client.post("/api/ingress", json={"scale": 4}).status_code == 422
    assert client.post("/simulation/speed", json={"speed": -1}).status_code == 422
    assert client.post("/gates/control", json={"gate_id": "entry", "rate": 31}).status_code == 422

    large = b" " * (main.CONTROL_BODY_LIMIT // 2)
    response = client.post("/simulation/spawn", content=iter([large, large, b"{}"]),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 413


def test_invalid_websocket_commands_leave_valid_demo_controls_available(demo):
    client, engine = demo
    with client.websocket_connect("/ws") as socket:
        assert socket.receive_json()["type"] == "grid_config"
        socket.send_json([])
        socket.send_json({"action": "spawn", "count": False})
        socket.send_json({"action": "spawn", "count": 1})
        socket.send_json({"action": "gate_control", "request_id": "invalid", "gate_id": "entry", "rate": -1})
        assert socket.receive_json()["status"] == "error"
        socket.send_json({"action": "gate_control", "request_id": "normal", "gate_id": "entry"})
        assert socket.receive_json()["status"] == "applied"
    assert len(engine.agents) == 2
    assert not main.manager.active_connections


def test_websocket_broadcast_prunes_an_unresponsive_client(monkeypatch):
    calls = []

    async def blocked(_):
        await asyncio.Event().wait()

    async def close(code):
        calls.append(code)

    async def receive(payload):
        calls.append(payload)

    manager = main.ConnectionManager()
    unresponsive = SimpleNamespace(send_json=blocked, close=close)
    responsive = SimpleNamespace(send_json=receive)
    manager.active_connections = [unresponsive, responsive]
    monkeypatch.setattr(main, "WS_SEND_TIMEOUT_SEC", 0.01)
    asyncio.run(manager.broadcast({"type": "heartbeat"}))
    assert manager.active_connections == [responsive]
    assert calls == [{"type": "heartbeat"}, 1011]


def test_native_picker_requires_post_and_only_one_dialog(monkeypatch, local):
    monkeypatch.setattr(main, "ENABLE_VISION", True)
    monkeypatch.setattr(main, "vision_pipeline", object())
    monkeypatch.setattr(main, "file_picker_thread", SimpleNamespace(is_alive=lambda: True))
    assert local.get("/api/vision/pick-files").status_code == 405
    assert local.post("/api/vision/pick-files").status_code == 409
    assert local.post("/api/vision/pick-folder").status_code == 409


def test_video_and_calibration_requests_reject_conflicting_inputs(monkeypatch, local):
    monkeypatch.setattr(main, "ENABLE_VISION", True)
    monkeypatch.setattr(main, "camera_registry", None)
    monkeypatch.setattr(main, "vision_pipeline", object())
    monkeypatch.setattr(main, "vision_task", SimpleNamespace(done=lambda: False))
    assert local.post("/api/vision/scan-video", json={"paths": [" "]}).status_code == 422
    points = [[0, 0], [1, 0], [1, 1], [0, 1]]
    response = local.post("/api/vision/calibration", json={"reference_points_img": points,
                                                           "reference_points_grid": points})
    assert response.status_code == 409
