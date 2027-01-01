from hashlib import sha256

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import main
from backend.cloud_session import CloudSession


def test_cloud_session_authentication_and_scope(monkeypatch):
    origin = "https://temporary.modal.host"
    monkeypatch.setenv("CROWDGUARD_MODAL", "1")
    monkeypatch.setattr(main, "ENABLE_VISION", True)
    monkeypatch.setattr(main, "camera_registry", None)
    app = CloudSession(main.app, origin, sha256(b"test").digest())
    client = TestClient(app, base_url=origin, client=("192.0.2.10", 443))
    headers = {"Origin": origin}
    assert client.get("/api/config").status_code == 403
    assert client.post("/", headers=headers, content="key=wrong").status_code == 403
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(origin.replace("https", "wss") + "/ws", headers=headers):
            pass
    response = client.post("/", headers=headers, content="key=test\r\n", follow_redirects=False)
    assert response.status_code == 303
    assert "HttpOnly" in response.headers["set-cookie"]
    assert client.get("/api/config").json()["vision_mode"] == "upload"
    assert client.get("/api/config", headers={"Origin": "https://other.example"}).status_code == 403
    assert client.get("/api/config", headers={"Host": "other.example"}).status_code == 403
    for route in ("start", "scan-video", "pick-files", "pick-folder"):
        assert client.post("/api/vision/" + route, headers=headers).status_code == 403
    assert client.post("/api/vision/upload?extension=.mp4").status_code == 403
    with client.websocket_connect(origin.replace("https", "wss") + "/ws", headers=headers) as ws:
        assert ws.receive_json()["type"] == "grid_config"
