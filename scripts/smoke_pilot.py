"""Rehearse CrowdGuard's local shadow pilot with synthetic camera observations."""

import argparse
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
from secrets import token_urlsafe
from shutil import copyfile
import socket
import sys
from tempfile import TemporaryDirectory
from time import monotonic, time
from urllib.request import Request

import uvicorn
from websockets.exceptions import WebSocketException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.publish_camera import ObservationPublisher
from scripts.record_handoffs import open_dashboard_websocket


GRID_SIZE = (10, 6)
FRAME_SIZE = (100, 60)
WAIT_SEC = 6


def write_fixture(folder):
    # The actual backend uses its bundled data directory for the activity log.
    # Isolate that directory even when a rehearsal exposes an actuation regression.
    backend = ROOT / "backend"
    for source in [*backend.rglob("*.py"), backend / "data" / "arrival_profiles.json"]:
        target = folder / "backend" / source.relative_to(backend)
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, target)

    width, height = GRID_SIZE
    venue = {
        "width": width, "height": height, "walls": [], "exits": [[9, 3]],
        "gates": [
            {"id": "entry-west", "position": [1, 2], "line": [[1, 1], [1, 3]], "inward": [1, 0]},
            {"id": "entry-east", "position": [8, 2], "line": [[8, 1], [8, 3]], "inward": [-1, 0]},
        ],
    }
    (folder / "venue.json").write_text(json.dumps(venue), encoding="utf-8")
    names = []
    for camera_id, left, right in (("north", 0, 6), ("south", 4, width)):
        frame_width, frame_height = FRAME_SIZE
        data = {
            "camera_id": camera_id, "frame_size": FRAME_SIZE, "grid_width": width, "grid_height": height,
            "reference_points_img": [[0, 0], [frame_width, 0], [frame_width, frame_height], [0, frame_height]],
            "reference_points_grid": [[0, 0], [width, 0], [width, height], [0, height]],
            "coverage_polygon_grid": [[left, 0], [right, 0], [right, height], [left, height]],
        }
        name = f"{camera_id}.json"
        (folder / name).write_text(json.dumps(data), encoding="utf-8")
        names.append(name)
    (folder / "cameras.json").write_text(json.dumps({"cameras": names}), encoding="utf-8")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def receive_until(ws, matches, description):
    deadline = monotonic() + WAIT_SEC
    while (remaining := deadline - monotonic()) > 0:
        try:
            item = json.loads(ws.recv(timeout=remaining))
        except TimeoutError:
            break
        if matches(item):
            return item
    raise RuntimeError(f"Timed out waiting for {description}")


def observation_matches(message, active, status):
    if message.get("type") != "state_update":
        return False
    observation = message["state"]["observation"]
    return observation["active_camera_count"] == active and observation["status"] == status


def read_state(ws, active, status):
    message = receive_until(ws, lambda item: observation_matches(item, active, status),
                            f"{status} observation with {active} active sources")
    state, heatmap = message["state"], message["heatmap"]
    require(state["observation"] == heatmap["observation"], "State and heatmap disagree about camera coverage")
    require(state["observation"]["shadow_mode"] is True, "The pilot left shadow mode")
    return state


def check_controls(ws, api, initial):
    gate = {"gate_id": "entry-west", "action": "CLOSE", "rate": 0}
    require(api("/gates/control", gate)["status"] == "shadow", "A manual gate action was accepted")
    response = api("/api/autopilot", {"enabled": True, "wait_sec": 0})
    require(response["status"] == "shadow" and response["enabled"] is False, "Autopilot was enabled")
    ws.send(json.dumps({"action": "divert_gate", "request_id": "rehearsal-divert",
                        "origin_gate_id": "entry-west", "target_gate_id": "entry-east", "pct": 25}))
    result = receive_until(ws, lambda item: item.get("type") == "gate_command_result"
                           and item.get("request_id") == "rehearsal-divert", "the diversion command response")
    require(result["status"] == "shadow", "A WebSocket diversion was accepted")
    completed_at = api("/api/state")["sim_time_sec"]
    response = receive_until(ws, lambda item: item.get("type") == "state_update"
                             and item["state"]["sim_time_sec"] > completed_at, "a tick after control attempts")
    state = response["state"]
    before = [(gate["gate_id"], gate["action"], gate["target_rate_per_sec"]) for gate in initial["gates"]]
    after = [(gate["gate_id"], gate["action"], gate["target_rate_per_sec"]) for gate in state["gates"]]
    require(before == after and not state["active_diverts"] and state["autopilot"]["enabled"] is False,
            "Shadow control attempts changed gate or Autopilot state")


def exercise(port, token, registry):
    from backend.observations import ObservationFrame, ObservationPerson

    server = f"http://127.0.0.1:{port}"
    north, south = (ObservationPublisher(server, token, registry.matching_calibration(camera_id, FRAME_SIZE))
                    for camera_id in registry.camera_ids)

    def api(route, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(f"{server}{route}", data=data, headers={"Content-Type": "application/json"})
        with north.opener.open(request, timeout=WAIT_SEC) as response:
            return json.load(response)

    def publish(publisher, session, sequence, captured_at, *people, metric_depth=None):
        camera = publisher.calibration
        publisher.publish(ObservationFrame(
            "camera", camera.camera_id, session, sequence, captured_at, monotonic(), people,
            calibration_revision=camera.revision, coverage=camera.coverage,
        ), metric_depth=metric_depth)

    with ExitStack() as stack:
        stack.callback(north.close)
        stack.callback(south.close)
        ws = stack.enter_context(open_dashboard_websocket(port))
        require(api("/health")["vision"] == "external", "Expected a registry-mode backend")
        grid = receive_until(ws, lambda item: item.get("type") == "grid_config", "the configured venue grid")
        require((grid["width"], grid["height"]) == GRID_SIZE, "The backend loaded the wrong venue grid")
        initial = read_state(ws, 0, "unavailable")
        require(not initial["real_agents"], "The isolated pilot started with observed people")
        check_controls(ws, api, initial)

        captured_at = time()
        depth = {"mode": "compare", "status": "ready", "device": "cuda:0", "frames_sampled": 4,
                 "frames_timed_out": 0, "worker_restarts": 1, "worker_recoveries": 1, "worker_timeouts": 1,
                 "worker_failures": 1, "worker_retry_in_sec": 0.0}
        publish(north, "north-first", 0, captured_at, ObservationPerson(5.1, 2.5, 7, 0.99), metric_depth=depth)
        publish(south, "south-first", 0, captured_at, ObservationPerson(5.3, 2.5, 88, 0.99))
        overlap = read_state(ws, 2, "fresh")
        require(overlap["observation"]["observed_count"] == 1 and len(overlap["real_agents"]) == 1,
                "The same person was counted more than once in overlapping views")
        original = overlap["real_agents"][0]
        require(original["camera_id"] == "north" and original["camera_track_id"] == 7 and original["track_id"],
                "The highest-priority view did not supply a venue track")
        live_cameras = {item["camera_id"]: item for item in overlap["observation"]["cameras"]}
        require(live_cameras["north"].get("metric_depth") == depth and live_cameras["south"].get("metric_depth") is None,
                "Publisher depth health was missing or attached to the wrong dashboard camera")
        http_cameras = {item["camera_id"]: item["observation"] for item in api("/api/vision/status")["cameras"]}
        require(http_cameras["north"].get("metric_depth") == depth, "HTTP status disagrees with publisher depth health")

        north.close()
        publish(south, "south-first", 1, time(), ObservationPerson(5.3, 2.5, 88, 0.99))
        handoff = read_state(ws, 1, "fresh")
        require(handoff["observation"]["coverage"][2] == [False] * 4 + [True] * 6
                and len(handoff["real_agents"]) == 1, "The south view did not take over its coverage")
        tracked = handoff["real_agents"][0]
        require(tracked["camera_id"] == "south" and tracked["camera_track_id"] == 88
                and tracked["track_id"] == original["track_id"], "The handoff changed the venue track ID")
        require(all(item.get("metric_depth") is None for item in handoff["observation"]["cameras"]),
                "Publisher depth health persisted after disconnect")

        stale = read_state(ws, 0, "stale")
        require(stale["observation"]["coverage"] is None and not stale["real_agents"]
                and not stale["predictions"], "Expired observations still appear in the forecast or map")

        captured_at = time()
        publish(north, "north-recovered", 0, captured_at)
        publish(south, "south-recovered", 0, captured_at)
        recovered = read_state(ws, 2, "fresh")
        require(recovered["observation"]["coverage"][2] == [True] * 10
                and recovered["observation"]["observed_count"] == 0 and not recovered["real_agents"],
                "Fresh empty frames did not restore coverage")


async def rehearse(folder):
    write_fixture(folder)
    token = token_urlsafe(24)
    os.environ.update(
        ENABLE_VISION="1", CROWDGUARD_PILOT="1", CROWD_SEED="42", CROWDGUARD_VISION_TOKEN=token,
        CROWD_VENUE_LAYOUT=str(folder / "venue.json"), CROWDGUARD_CAMERA_REGISTRY=str(folder / "cameras.json"),
    )
    for name in ("CROWD_GATE_ARRIVALS", "CROWD_SFM_PROFILE", "CROWDGUARD_CALIBRATION_PATH"):
        os.environ.pop(name, None)
    sys.path.insert(0, str(folder))
    from backend.main import app, camera_registry

    config = uvicorn.Config(app, log_level="warning", access_log=False, timeout_graceful_shutdown=3)
    server = uvicorn.Server(config)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(WAIT_SEC):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("The rehearsal server did not start")
                    await asyncio.sleep(0.05)
            await asyncio.to_thread(exercise, port, token, camera_registry)
        finally:
            server.should_exit = True
            await task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new JSON report path (optional)")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error("choose a new report path")
    try:
        with TemporaryDirectory(prefix="crowdguard-pilot-rehearsal-") as folder:
            asyncio.run(rehearse(Path(folder)))
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as report:
                json.dump({"format_version": 1, "source": "synthetic", "status": "passed", "checks": [
                    "shadow_actuation_blocked", "overlap_deduplicated", "venue_track_retained",
                    "stale_observation_cleared", "fresh_coverage_restored", "publisher_depth_health_session_bound",
                ]}, report, indent=2)
                report.write("\n")
    except (ImportError, KeyError, OSError, RuntimeError, ValueError, WebSocketException) as exc:
        parser.exit(1, f"Shadow-pilot rehearsal failed. {exc}\n")
    print("Synthetic shadow-pilot rehearsal passed (handoff, expiry, recovery, and disabled actuation).")


if __name__ == "__main__":
    main()
