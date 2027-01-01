"""Exercise the simulation server on a temporary loopback port."""

import argparse
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import uvicorn
from websockets.asyncio.client import connect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def get_json(port: int, route: str, body: dict | None = None) -> dict:
    request = Request(f"http://127.0.0.1:{port}{route}")
    if body is not None:
        request.data = json.dumps(body).encode("utf-8")
        request.add_header("Content-Type", "application/json")
    with urlopen(request, timeout=5) as response:
        return json.load(response)


async def verify_server(port: int, *, capture_contract=False) -> dict | None:
    async with asyncio.timeout(10):
        while True:
            try:
                readiness = await asyncio.to_thread(get_json, port, "/ready")
            except HTTPError as exc:
                if exc.code != 503:
                    raise
                exc.close()
                await asyncio.sleep(0.05)
            else:
                break
    if readiness != {"status": "ready", "simulation": "running"}:
        raise RuntimeError(f"Expected a running simulation: {readiness}")

    health = await asyncio.to_thread(get_json, port, "/health")
    config = await asyncio.to_thread(get_json, port, "/api/config")
    state = await asyncio.to_thread(get_json, port, "/simulation/state")
    if health.get("status") != "ok" or config.get("vision_enabled") is not False:
        raise RuntimeError(f"Expected a healthy simulation-only service: {health}, {config}")
    if "backend.vision.pipeline" in sys.modules:
        raise RuntimeError("Simulation-only startup loaded the camera pipeline")
    if "sim_time_sec" not in state:
        raise RuntimeError("The HTTP state payload is missing simulation time")

    grid = tick = None
    async with connect(f"ws://127.0.0.1:{port}/ws", open_timeout=5, close_timeout=2) as ws:
        async with asyncio.timeout(10):
            received_grid = received_tick = False
            while not (received_grid and received_tick):
                message = json.loads(await ws.recv())
                if message.get("type") == "grid_config":
                    received_grid = bool(message.get("grid"))
                    grid = message
                elif message.get("type") == "state_update":
                    received_tick |= message["state"]["sim_time_sec"] > state["sim_time_sec"]
                    tick = message

    if capture_contract:
        heatmap = await asyncio.to_thread(get_json, port, "/simulation/heatmap")
        predictions = await asyncio.to_thread(get_json, port, "/simulation/predictions")
        gate = grid["gates"][0]["gate_id"]
        command = await asyncio.to_thread(get_json, port, "/gates/control", {"gate_id": gate, "action": "CLOSE"})
        if command != {"status": "success", "action": "CLOSE", "gate_id": gate}:
            raise RuntimeError(f"Expected the fixture gate to close: {command}")
        alert = await asyncio.to_thread(get_json, port, "/alerts/resolve", {"alert_id": "parity-fixture"})
        return {
            "schema_version": 1, "health_fields": sorted(health), "readiness": readiness, "config": config,
            "state_fields": sorted(state), "heatmap_fields": sorted(heatmap), "predictions_fields": sorted(predictions),
            "grid_fields": sorted(grid), "dimensions": [grid["width"], grid["height"]],
            "grid_sha256": sha256(json.dumps(grid["grid"], separators=(",", ":")).encode()).hexdigest(),
            "gate_ids": [item["gate_id"] for item in grid["gates"]],
            "tick_fields": sorted(tick), "tick_state_fields": sorted(tick["state"]),
            "gate_control": command, "alert_response": alert,
        }
    return None


async def local_server(*, capture_contract=False) -> dict | None:
    os.environ["ENABLE_VISION"] = "0"
    os.environ["CROWDGUARD_PILOT"] = "0"
    for name in ("CROWD_VENUE_LAYOUT", "CROWD_GATE_ARRIVALS", "CROWD_SFM_PROFILE",
                 "CROWDGUARD_VISION_TOKEN", "CROWDGUARD_PRIVATE_GPU"):
        os.environ.pop(name, None)
    config = uvicorn.Config(
        "backend.main:app",
        log_level="warning",
        access_log=False,
        timeout_graceful_shutdown=5,
    )
    server = uvicorn.Server(config)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("The simulation server did not start")
                    await asyncio.sleep(0.05)
            return await verify_server(port, capture_contract=capture_contract)
        finally:
            server.should_exit = True
            await task


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    fixture = parser.add_mutually_exclusive_group()
    fixture.add_argument("--write-reference", type=Path, help="Record the Python transport contract on an isolated server.")
    fixture.add_argument("--check-reference", type=Path, help="Compare a disposable simulation server against this fixture.")
    parser.add_argument("--fixture-port", type=int, help="Use an existing disposable loopback server. This sends gate and alert commands.")
    args = parser.parse_args()
    if args.fixture_port and not args.check_reference:
        parser.error("--fixture-port requires --check-reference")
    capture = bool(args.write_reference or args.check_reference)
    actual = (await verify_server(args.fixture_port, capture_contract=True) if args.fixture_port
              else await local_server(capture_contract=capture))
    if args.write_reference:
        args.write_reference.write_text(json.dumps(actual, indent=2) + "\n", encoding="utf-8")
    if args.check_reference:
        expected = json.loads(args.check_reference.read_text(encoding="utf-8"))
        differences = sorted(key for key in set(expected) | set(actual) if actual.get(key) != expected.get(key))
        if differences:
            raise RuntimeError(f"Simulation transport contract changed: {', '.join(differences)}")
    print("Simulation startup smoke passed (readiness, health, HTTP state, WebSocket tick).")


if __name__ == "__main__":
    asyncio.run(main())
