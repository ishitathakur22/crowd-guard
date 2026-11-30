"""Exercise a simulation-only deployment on a temporary loopback port."""

import asyncio
import json
import os
from pathlib import Path
import socket
import sys
from urllib.error import HTTPError
from urllib.request import urlopen

import uvicorn
from websockets.asyncio.client import connect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def get_json(port: int, route: str) -> dict:
    with urlopen(f"http://127.0.0.1:{port}{route}", timeout=5) as response:
        return json.load(response)


async def verify_server(port: int) -> None:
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

    async with connect(f"ws://127.0.0.1:{port}/ws", open_timeout=5, close_timeout=2) as ws:
        async with asyncio.timeout(10):
            received_grid = received_tick = False
            while not (received_grid and received_tick):
                message = json.loads(await ws.recv())
                if message.get("type") == "grid_config":
                    received_grid = bool(message.get("grid"))
                elif message.get("type") == "state_update":
                    received_tick |= message["state"]["sim_time_sec"] > state["sim_time_sec"]


async def main() -> None:
    os.environ["ENABLE_VISION"] = "0"
    os.environ["CROWDGUARD_PILOT"] = "0"
    for name in ("CROWD_VENUE_LAYOUT", "CROWD_GATE_ARRIVALS", "CROWD_SFM_PROFILE",
                 "CROWDGUARD_VISION_TOKEN"):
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
            await verify_server(port)
        finally:
            server.should_exit = True
            await task

    print("Simulation-only deployment smoke passed (readiness, health, HTTP state, WebSocket tick).")


if __name__ == "__main__":
    asyncio.run(main())
