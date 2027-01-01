from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field, FiniteFloat, ValidationError
from typing import Annotated, List, Literal, Optional
import asyncio
from contextlib import asynccontextmanager
import hmac
from hashlib import file_digest
from ipaddress import ip_address
import time
import tempfile
import os
import json
import logging
from pathlib import Path, PureWindowsPath
from threading import Thread
from urllib.parse import urlsplit
from .models import CellType, GateAction
from .observations import ObservationFrame, ObservationPerson
from .pilot_models import MODEL_FAMILIES, PilotModels
from .publisher_health import PublisherDepthHealth

logger = logging.getLogger("CFO")
from .simulation import SimulationEngine, TICK_DURATION_SEC

# Smallest gap between ticks, so a high speed multiplier cannot spin the loop
# with no opportunity to serve websockets.
MIN_TICK_PERIOD_SEC = 0.002
CAPTURE_STOP_TIMEOUT_SEC = 3.0
SIMULATION_READINESS_MAX_AGE_SEC = 15.0
CONTROL_BODY_LIMIT = 256 * 1024
INGEST_BODY_LIMIT = 4 * 1024 * 1024
VIDEO_UPLOAD_LIMIT = 512 * 1024 * 1024
WS_COMMAND_LIMIT = 4096
WS_SEND_TIMEOUT_SEC = 2.0
FILE_PICKER_TIMEOUT_SEC = 120.0
MAX_MANUAL_SPAWN_BATCH = 500
MAX_AGENTS_FOR_MANUAL_SPAWN = 2_000
MAX_GATE_RATE_PER_SEC = 30.0
MAX_SCAN_FILES = 1_000

ENABLE_VISION_ENV = os.environ.get("ENABLE_VISION", "1").strip().lower()
ENABLE_VISION = ENABLE_VISION_ENV not in ("0", "false", "no")
CROWD_MODEL_MODE = os.environ.get("CROWDGUARD_CROWD_MODEL", "default").strip().lower() or "default"
CAMERA_REGISTRY_PATH = os.environ.get("CROWDGUARD_CAMERA_REGISTRY") if ENABLE_VISION else None
PILOT_MODELS_PATH = os.environ.get("CROWDGUARD_PILOT_MODELS") if ENABLE_VISION else None
PILOT_ZONES_PATH = os.environ.get("CROWDGUARD_PILOT_ZONES") if PILOT_MODELS_PATH else None
PILOT_MODE = (
    os.environ.get("CROWDGUARD_PILOT", "").strip().lower() in ("1", "true", "yes")
    or bool(os.environ.get("CROWD_VENUE_LAYOUT"))
    or bool(CAMERA_REGISTRY_PATH)
    or bool(PILOT_MODELS_PATH)
)
VISION_TOKEN = os.environ.get("CROWDGUARD_VISION_TOKEN")
LOG_SCENE_NOTES = os.environ.get("CROWDGUARD_LOG_SCENE_NOTES", "").strip().lower() in ("1", "true", "yes")


@asynccontextmanager
async def lifespan(application):
    if os.environ.get("CROWDGUARD_PRIVATE_GPU") == "1":
        if vision_pipeline is None:
            raise RuntimeError("Private startup requires local vision. Check setup and unset CROWDGUARD_CAMERA_REGISTRY.")
        result = await asyncio.to_thread(vision_pipeline.initialize)
        if (not result["device"].startswith("cuda:") or result["unavailable"]
                or not {"crowd", "traffic"}.issubset(result["models"])):
            raise RuntimeError(f"CUDA detectors required. Run setup.bat --private. Got {result}")
        await asyncio.to_thread(vision_pipeline.warm_cuda_scene_model)
    elif vision_pipeline is not None:
        crowd_worker = getattr(vision_pipeline, "workers", {}).get("crowd")
        if crowd_worker is not None and crowd_worker.device.startswith("cuda:"):
            result = await asyncio.to_thread(vision_pipeline.initialize)
            if result["unavailable"]:
                logger.warning("Vision models unavailable at startup: %s", result["unavailable"])
    runtime = application.state
    runtime.simulation_update_lock = asyncio.Lock()
    runtime.simulation_phase = "starting"
    runtime.simulation_progress_at = time.monotonic()
    runtime.simulation_task = asyncio.create_task(simulation_loop(runtime))
    runtime.broadcast_task = asyncio.create_task(broadcast_state())
    tasks = [runtime.simulation_task, runtime.broadcast_task]
    if vision_pipeline is not None:
        tasks.append(asyncio.create_task(broadcast_vision_state()))
    try:
        yield
    finally:
        sim_engine.running = False
        for task in tasks:
            task.cancel()
        async with vision_lock:
            await _stop_capture()
        await asyncio.gather(*tasks, return_exceptions=True)

app = FastAPI(
    title="Crowd Guard",
    description="Real-time crowd simulation, bottleneck forecasting, and automated rerouting engine.",
    version="2.0.0",
    lifespan=lifespan,
    max_body_size=CONTROL_BODY_LIMIT,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[] if PILOT_MODE else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure frontend directory exists
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'frontend')
if not os.path.exists(frontend_dir):
    os.makedirs(frontend_dir, exist_ok=True)

app.mount("/static", StaticFiles(directory=frontend_dir, html=True), name="static")

def _build_engine():
    from .ingress import MeasuredGateArrivals
    from .physics_parameters import SFMParameters
    from .venue import VenueLayout

    layout_path = os.environ.get("CROWD_VENUE_LAYOUT")
    arrivals_path = os.environ.get("CROWD_GATE_ARRIVALS")
    profile_path = os.environ.get("CROWD_SFM_PROFILE")
    physics = {}
    if profile_path:
        fit = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        physics["sfm_parameters"] = SFMParameters(**fit["parameters"])
    return SimulationEngine(
        venue=VenueLayout.load(layout_path) if layout_path else None,
        measured_arrivals=MeasuredGateArrivals.load(arrivals_path) if arrivals_path else None,
        shadow_mode=PILOT_MODE,
        **physics,
    )


sim_engine = _build_engine()


async def _record_scene_description(scene):
    if not LOG_SCENE_NOTES or not isinstance(scene, dict):
        return
    camera_id, captured_at, summary = (scene.get(key) for key in ("camera_id", "captured_at", "summary"))
    if (not isinstance(camera_id, str) or not 1 <= len(camera_id) <= 200
            or not camera_id.strip() or not camera_id.isprintable() or "://" in camera_id
            or type(captured_at) not in (int, float) or not 0 <= captured_at < float("inf")
            or not isinstance(summary, str) or not summary.strip()):
        return
    summary = " ".join(summary.split())[:400]
    await asyncio.to_thread(
        sim_engine.autopilot.record, "scene_description", "system",
        f"Machine-generated scene note for {camera_id}. {summary}", sim_engine.sim_time,
        details={"camera_id": camera_id, "captured_at_unix_sec": captured_at, "machine_generated": True},
    )


# Initialize Vision Pipeline conditionally
vision_pipeline = None
camera_registry = None
latest_vision_update = {}
vision_lock = asyncio.Lock()
upload_lock = asyncio.Lock()
vision_task = None
pilot_models = PilotModels(PILOT_MODELS_PATH) if PILOT_MODELS_PATH else None
_pilot_active_loaded = False
file_picker_thread: Thread | None = None

if CAMERA_REGISTRY_PATH:
    from .vision.registry import CameraRegistry

    camera_registry = CameraRegistry.load(CAMERA_REGISTRY_PATH, (sim_engine.width, sim_engine.height))
    sim_engine.configure_camera_priority(camera_registry.camera_ids)
    logger.info("External vision enabled for %d calibrated cameras", len(camera_registry.camera_ids))
elif ENABLE_VISION:
    try:
        from .model_checkpoints import SURVEILLANCE_WEIGHTS
        from .vision.pipeline import VisionPipeline
        vision_pipeline = VisionPipeline(
            grid_width=sim_engine.width,
            grid_height=sim_engine.height,
            calibration_path=os.environ.get("CROWDGUARD_CALIBRATION_PATH"),
            crowd_model=CROWD_MODEL_MODE,
            surveillance_weights=SURVEILLANCE_WEIGHTS if SURVEILLANCE_WEIGHTS.is_file() else None,
            metric_depth_config=os.environ.get("CROWDGUARD_METRIC_DEPTH_CONFIG") or None,
            metric_depth_mode=os.environ.get("CROWDGUARD_METRIC_DEPTH_MODE", "compare"),
            metric_depth_timeout=os.environ.get("CROWDGUARD_METRIC_DEPTH_TIMEOUT_SEC", "0.15"),
            metric_depth_device=os.environ.get("CROWDGUARD_METRIC_DEPTH_DEVICE", "auto"),
            metric_depth_allowed=sim_engine.shadow_mode,
            metric_depth_walls=sim_engine.walls_cache,
        )
        vision_pipeline.on_observation = sim_engine.ingest_observation
        vision_pipeline.on_observation_lost = sim_engine.clear_observation
        vision_pipeline.on_scene_description = _record_scene_description

        def _handle_vision_update(data: dict):
            global latest_vision_update
            latest_vision_update = data

        vision_pipeline.on_vision_update = _handle_vision_update
        logger.info("Vision pipeline initialized")
    except Exception as _vision_err:
        logger.warning("Vision pipeline unavailable, running simulation-only: %s", _vision_err)
        vision_pipeline = None
else:
    logger.info("Vision pipeline disabled via ENABLE_VISION=%s", ENABLE_VISION_ENV)

DISABLED_VISION_MSG = {"status": "disabled", "message": "Vision pipeline disabled in this deployment"}


def _vision_authorized(authorization):
    if not VISION_TOKEN or not authorization:
        return False
    return hmac.compare_digest(
        authorization.encode("utf-8"), f"Bearer {VISION_TOKEN}".encode("utf-8")
    )


def _loopback_address(host):
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _origin_address(url):
    if not url or any(char.isspace() or char in "?#\\" or ord(char) < 32 for char in url):
        return None
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if (parsed.scheme not in ("http", "https") or not host or parsed.username is not None
            or parsed.path or parsed.query or parsed.fragment or port == 0):
        return None
    return parsed.scheme, host, port if port is not None else (443 if parsed.scheme == "https" else 80)


def _local_origin_allowed(connection):
    if connection.scope.get("crowdguard_authenticated_session") is True:
        return True
    if connection.client is None or not _loopback_address(connection.client.host):
        return False
    headers = connection.headers
    if any(name in headers for name in ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto")):
        return False
    hosts, origins = headers.getlist("host"), headers.getlist("origin")
    if len(hosts) != 1 or len(origins) > 1 or headers.get("sec-fetch-site") == "cross-site":
        return False
    scheme = {"ws": "http", "wss": "https"}.get(connection.scope.get("scheme"), connection.scope.get("scheme"))
    address = _origin_address(f"{scheme}://{hosts[0]}")
    if address is None or not (address[1] == "localhost" or _loopback_address(address[1])):
        return False
    return not origins or _origin_address(origins[0]) == address


@app.middleware("http")
async def restrict_pilot_access(request: Request, call_next):
    path = request.url.path
    # External publishers authenticate at their ingest endpoints. Operator and
    # file controls, as well as observation dashboards, use local access.
    is_publisher = (
        path == "/ingest/vision" and request.method == "POST"
    ) or (path.startswith("/ingest/vision/") and request.method == "DELETE")
    if is_publisher:
        if request.method == "POST":
            if not ENABLE_VISION or (vision_pipeline is None and camera_registry is None):
                return JSONResponse(DISABLED_VISION_MSG)
            if not VISION_TOKEN:
                return JSONResponse({"detail": "External observation ingest is disabled"}, status_code=503)
        credentials = request.headers.getlist("authorization")
        if len(credentials) != 1 or not _vision_authorized(credentials[0]):
            return JSONResponse({"detail": "Valid bearer token required"}, status_code=401)
    if (
        _edge_access_required() and path not in ("/health", "/ready") and not is_publisher
        and not _local_origin_allowed(request)
    ):
        return JSONResponse({"detail": "Edge dashboard requires a local, same-origin connection"}, status_code=403)
    return await call_next(request)


def _edge_access_required():
    return PILOT_MODE or ENABLE_VISION or vision_pipeline is not None or camera_registry is not None or sim_engine.shadow_mode


@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")

@app.get("/health")
async def health():
    vision = vision_pipeline.stream_status if vision_pipeline else "disabled"
    if camera_registry is not None:
        vision = "external"
    return {
        "status": "ok",
        "vision": vision,
    }


@app.get("/ready")
async def readiness(request: Request):
    runtime = request.app.state
    simulation_task = getattr(runtime, "simulation_task", None)
    if simulation_task is None:
        phase = "starting"
    elif runtime.broadcast_task.done():
        phase = "broadcast_stopped"
    elif simulation_task.done():
        phase = "stopped"
    elif time.monotonic() - runtime.simulation_progress_at > SIMULATION_READINESS_MAX_AGE_SEC:
        phase = "stalled"
    else:
        phase = runtime.simulation_phase
    ready = phase in ("running", "paused")
    return JSONResponse({"status": "ready" if ready else "not_ready", "simulation": phase},
                        status_code=200 if ready else 503)


@app.get("/api/config")
async def get_config():
    config = {"vision_enabled": bool(ENABLE_VISION and (vision_pipeline is not None or camera_registry is not None))}
    if os.environ.get("CROWDGUARD_MODAL") == "1":
        config["vision_mode"] = "upload"
    if camera_registry is not None:
        config["vision_mode"] = "external"
    return config

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SIMULATION LOOP
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

async def simulation_loop(runtime):
    """
    Drive the simulation on a monotonic deadline.

    The old loop slept `TICK_DURATION_SEC / speed` *after* doing the tick, so the
    real period was `tick_work + sleep`. At 1x with a 17 ms tick that ran ~3% fast;
    at 10x with the same work the intended 50 ms period became 67 ms, so "10x" was
    really 7.5x - and the slower the machine, the less the speed control meant. The
    measured headroom reported by scripts/bench.py is the honest figure; this keeps
    the simulation clock agreeing with it.

    Scheduling against an absolute deadline makes the period independent of how long
    the tick took. When a tick overruns its slot the deadline is re-based rather than
    firing a burst of catch-up ticks, which would simulate a crowd faster than real
    time and distort every forecast made from it.
    """
    sim_engine.running = True
    loop = asyncio.get_running_loop()
    next_deadline = time.monotonic()

    while sim_engine.running:
        speed = 1.0 if sim_engine.shadow_mode else sim_engine.sim_speed
        if speed <= 0:
            runtime.simulation_phase = "paused"
            runtime.simulation_progress_at = time.monotonic()
            await asyncio.sleep(0.5)
            next_deadline = time.monotonic()  # resuming must not replay the pause
            continue

        period = max(MIN_TICK_PERIOD_SEC, TICK_DURATION_SEC / max(speed, 0.1))
        try:
            async with runtime.simulation_update_lock:
                await loop.run_in_executor(None, sim_engine.update)
        except Exception:
            runtime.simulation_phase = "tick_failed"
            runtime.simulation_progress_at = time.monotonic()
            logger.exception("Simulation tick failed")
            await asyncio.sleep(0.5)
            next_deadline = time.monotonic()
            continue

        next_deadline += period
        now = time.monotonic()
        runtime.simulation_phase = "running"
        runtime.simulation_progress_at = now
        if next_deadline < now:
            # The tick overran its slot. Re-base instead of catching up.
            next_deadline = now
        else:
            await asyncio.sleep(next_deadline - now)


async def _refresh_paused_snapshot(*, was_paused=False):
    if not sim_engine.shadow_mode and (was_paused or sim_engine.sim_speed == 0):
        # An in-flight tick can finish after a pause request. Publish after it
        # has finished so an older snapshot cannot replace the operator state.
        lock = getattr(app.state, "simulation_update_lock", None)
        if lock is None:
            sim_engine._publish_snapshot()
        else:
            async with lock:
                sim_engine._publish_snapshot()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# WEBSOCKET CONNECTION MANAGER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()

        # Seed the venue with an initial crowd so it isn't empty on first
        # paint — the arrival curve alone takes a minute or two to build
        # this up naturally.
        if not sim_engine.agents and not sim_engine.shadow_mode:
            sim_engine.spawn_agents(220)
            await _refresh_paused_snapshot()

        # Send initial grid config + venue metadata
        await websocket.send_json({
            "type": "grid_config",
            "width": sim_engine.width,
            "height": sim_engine.height,
            "grid": sim_engine.grid,
            "gates": [
                {
                    "gate_id": g.gate_id,
                    "x": g.position.x,
                    "y": g.position.y,
                    "status": g.status,
                    "target_rate": g.target_rate_per_sec,
                }
                for g in sim_engine.gate_objects
            ],
            "exits": [{"x": e.x, "y": e.y} for e in sim_engine.exits],
            "concessions": [{"x": c.x, "y": c.y} for c in sim_engine.concessions],
            "signs": [
                {
                    "sign_id": s.sign_id,
                    "x": s.position.x,
                    "y": s.position.y,
                    "message": s.message,
                    "direction": s.direction,
                    "active": s.active,
                }
                for s in sim_engine.signs
            ],
        })
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def _deliver(self, connection, message):
        try:
            async with asyncio.timeout(WS_SEND_TIMEOUT_SEC):
                await connection.send_json(message)
        except (TimeoutError, WebSocketDisconnect, OSError, RuntimeError):
            self.disconnect(connection)
            try:
                async with asyncio.timeout(WS_SEND_TIMEOUT_SEC):
                    await connection.close(code=1011)
            except (TimeoutError, WebSocketDisconnect, OSError, RuntimeError):
                pass

    async def broadcast(self, message: dict):
        await asyncio.gather(*(self._deliver(connection, message) for connection in tuple(self.active_connections)))

manager = ConnectionManager()


def _gate_status(applied):
    return "shadow" if sim_engine.shadow_mode else ("applied" if applied else "error")


def _spawn_manual(count):
    return sim_engine.spawn_agents(min(count, max(0, MAX_AGENTS_FOR_MANUAL_SPAWN - len(sim_engine.agents))))


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    if _edge_access_required() and not _local_origin_allowed(websocket):
        await websocket.close(code=1008)
        return
    try:
        await manager.connect(websocket)
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("text")
            if data is None:
                await websocket.close(code=1003)
                return
            if len(data.encode("utf-8")) > WS_COMMAND_LIMIT:
                await websocket.close(code=1009)
                return
            try:
                command = json.loads(data)
                if not isinstance(command, dict):
                    continue
                action = command.get("action")
            except (ValueError, RecursionError):
                continue
            if action == "spawn" and not sim_engine.shadow_mode:
                try:
                    spawn = SpawnRequest.model_validate(command)
                except ValidationError:
                    continue
                _spawn_manual(spawn.count)
                await _refresh_paused_snapshot()
            elif action == "clear" and not sim_engine.shadow_mode:
                sim_engine.agents.clear()
                sim_engine.suggested_routes.clear()
                await _refresh_paused_snapshot()
            elif action in ("gate_control", "divert_gate"):
                request_id = command.get("request_id")
                if not isinstance(request_id, str) or len(request_id) > 200:
                    request_id = None
                result = {"type": "gate_command_result", "action": action, "request_id": request_id}
                try:
                    if action == "gate_control":
                        gate = GateControlRequest(gate_id=command.get("gate_id"),
                                                  action=command.get("gate_action", "OPEN_FULL"),
                                                  rate=command.get("rate", 3.5))
                        applied = sim_engine.actuate_gate(gate.gate_id, gate.action, gate.rate)
                        result.update(status=_gate_status(applied), gate_id=gate.gate_id)
                    else:
                        divert = DivertRequest.model_validate(command)
                        applied = sim_engine.divert_gate(divert.origin_gate_id, divert.target_gate_id, divert.pct)
                        result.update(status=_gate_status(applied), **divert.model_dump())
                except ValidationError:
                    result.update(status="error")
                await _refresh_paused_snapshot()
                await websocket.send_json(result)
    except (WebSocketDisconnect, OSError):
        pass
    finally:
        manager.disconnect(websocket)

async def broadcast_state():
    while True:
        if manager.active_connections:
            state, heatmap_data = sim_engine.get_snapshot_pair()
            
            await manager.broadcast({
                "type": "state_update",
                "state": state,
                "heatmap": heatmap_data,
            })
        speed = 1.0 if sim_engine.shadow_mode else sim_engine.sim_speed
        sleep_time = max(0.1, 0.5 / max(speed, 0.1)) if speed > 0 else 0.5
        await asyncio.sleep(sleep_time)

async def broadcast_vision_state():
    """Broadcast vision pipeline metrics to all connected clients."""
    if not ENABLE_VISION or vision_pipeline is None:
        return
    from .vision.model_manager import model_manager

    while True:
        if manager.active_connections:
            await manager.broadcast({
                "type": "vision_update",
                "data": {
                    **latest_vision_update,
                    "model_manager": model_manager.get_status(),
                    "capture_health": vision_pipeline.capture_health(),
                },
            })
        await asyncio.sleep(0.5)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# REST API ENDPOINTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class VisionBoundingBox(BaseModel):
    track_id: int | Annotated[str, Field(max_length=200)] | None = None
    x: FiniteFloat
    y: FiniteFloat
    confidence: FiniteFloat = Field(ge=0, le=1)

class VisionIngestionPayload(BaseModel):
    camera_id: str = Field(min_length=1, max_length=200)
    session_id: str = Field(min_length=1, max_length=200)
    sequence: int = Field(ge=0)
    timestamp: FiniteFloat
    frame_size: tuple[int, int]
    calibration_revision: str = Field(min_length=1, max_length=200)
    detections: List[VisionBoundingBox] = Field(max_length=10000)
    metric_depth: PublisherDepthHealth | None = None

@app.post("/ingest/vision", max_body_size=INGEST_BODY_LIMIT)
async def ingest_vision_data(payload: VisionIngestionPayload):
    """Accept calibrated pedestrian foot positions in local grid coordinates."""
    async with vision_lock:
        if vision_task is not None and not vision_task.done():
            raise HTTPException(status_code=409, detail="Stop local capture before posting observations")
        source = camera_registry if camera_registry is not None else vision_pipeline
        calibration = source.matching_calibration(payload.camera_id, payload.frame_size)
        if calibration is None or calibration.revision != payload.calibration_revision:
            raise HTTPException(status_code=409, detail="Camera, resolution and calibration revision must match")
        if any(not calibration.contains(det.x, det.y) for det in payload.detections):
            raise HTTPException(status_code=422, detail="Detection lies outside calibrated coverage")
        received = time.monotonic()
        age = time.time() - payload.timestamp
        if not -0.5 <= age <= 10:
            raise HTTPException(status_code=422, detail="Timestamp must be a recent capture in Unix seconds")
        frame = ObservationFrame(
            source="camera", camera_id=payload.camera_id, session_id=f"http:{payload.session_id}",
            sequence=payload.sequence, captured_at=payload.timestamp, received_at=received,
            capture_monotonic=received - max(age, 0),
            people=tuple(ObservationPerson(det.x, det.y, det.track_id, det.confidence)
                         for det in payload.detections),
            calibration_revision=calibration.revision, coverage=calibration.coverage,
            metric_depth=payload.metric_depth,
        )
        ingest = sim_engine.ingest_multi_observation if camera_registry is not None else sim_engine.ingest_observation
        if not ingest(frame):
            raise HTTPException(status_code=409, detail="Frame was rejected as invalid or out of order")
    return {"status": "success", "processed": len(frame.people)}


@app.delete("/ingest/vision/{session_id:path}")
async def disconnect_external_vision(session_id: str, camera_id: str | None = None):
    if not 1 <= len(session_id) <= 200:
        raise HTTPException(status_code=422, detail="Invalid session ID length")
    async with vision_lock:
        if camera_registry is not None:
            if camera_id is None:
                raise HTTPException(status_code=422, detail="camera_id is required with an external camera registry")
            if camera_id not in camera_registry.camera_ids:
                raise HTTPException(status_code=404, detail="Camera is not registered")
            sim_engine.clear_multi_observation(camera_id, f"http:{session_id}")
        else:
            sim_engine.clear_observation(f"http:{session_id}")
    return {"status": "stopped"}


class CameraStartRequest(BaseModel):
    camera_id: str = Field(default="webcam:0", min_length=1, max_length=200)


def _require_local_vision():
    if camera_registry is not None:
        raise HTTPException(status_code=409, detail="This server receives camera streams from external publishers")


async def _stop_capture():
    global vision_task, latest_vision_update
    if vision_pipeline is None:
        return True
    vision_pipeline.stop()
    sim_engine.clear_observation()
    if vision_task is not None:
        done, _ = await asyncio.wait({vision_task}, timeout=CAPTURE_STOP_TIMEOUT_SEC)
        if not done:
            vision_pipeline.stream_status = "stopping"
            latest_vision_update = {"stream_status": "stopping", "fps": 0}
            return False
        await asyncio.gather(*done, return_exceptions=True)
        vision_task = None
    latest_vision_update = {"stream_status": "stopped", "fps": 0}
    return True


def _require_pilot_models():
    _require_local_vision()
    if pilot_models is None or vision_pipeline is None or not ENABLE_VISION:
        raise HTTPException(status_code=404, detail="The local pilot model registry is disabled")


def _pilot_runtime(exports):
    if not exports:
        return None
    from .vision.pilot import PilotRuntime, read_zones

    return PilotRuntime(exports, read_zones(PILOT_ZONES_PATH))


async def _load_active_pilot():
    global _pilot_active_loaded
    if pilot_models is None or _pilot_active_loaded:
        return
    try:
        state = await asyncio.to_thread(pilot_models.state)
        exports = await asyncio.to_thread(pilot_models.load_selection, state["active"])
        vision_pipeline.pilot_runtime = await asyncio.to_thread(_pilot_runtime, exports)
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        logger.warning("Active pilot models unavailable: %s", exc)
        raise HTTPException(status_code=409, detail="Check the active pilot bundle or restore the previous version") from exc
    _pilot_active_loaded = True


@app.get("/api/vision/pilot-models")
async def list_pilot_models():
    _require_pilot_models()
    try:
        state = await asyncio.to_thread(pilot_models.state)
        versions = await asyncio.to_thread(pilot_models.list_versions, state)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=409, detail="The pilot registry state could not be read") from exc
    return {"active": state["active"], "previous": state["previous"], "versions": versions}


class PilotModelSelection(BaseModel):
    task: Literal["detection", "forecast", "condition"]
    version: str = Field(min_length=1, max_length=80)
    digest: str = Field(pattern=r"^[a-f0-9]{64}$")


class PilotModelRollback(BaseModel):
    task: Literal["detection", "forecast", "condition"]


async def _change_pilot_model(task, reference=None):
    global _pilot_active_loaded, latest_vision_update
    _require_pilot_models()
    async with vision_lock:
        if vision_task is not None and not vision_task.done():
            raise HTTPException(status_code=409, detail="Stop the capture or replay before changing models")
        runtime = None
        try:
            state = await asyncio.to_thread(pilot_models.state)
            if reference is None:
                if task not in state["previous"]:
                    raise ValueError("No previous working version for that task")
                reference = state["previous"][task]
            elif reference["digest"] not in state["replayed"]:
                raise ValueError("Replay the exact model version before activating it")
            current = state["active"].get(task)
            if current == reference:
                await _load_active_pilot()
                return {"status": "selected", "active": state["active"], "previous": state["previous"]}
            state["previous"][task] = current
            if reference is not None:
                state["active"][task] = reference
            else:
                state["active"].pop(task, None)
            exports = await asyncio.to_thread(pilot_models.load_selection, state["active"])
            runtime = await asyncio.to_thread(_pilot_runtime, exports)
            await asyncio.to_thread(pilot_models.write_state, state)
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            if runtime is not None:
                runtime.close()
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        previous = vision_pipeline.pilot_runtime
        vision_pipeline.pilot_runtime = runtime
        _pilot_active_loaded = True
        latest_vision_update = {"stream_status": "idle", "fps": 0}
        if previous is not None:
            previous.close()
    return {"status": "selected", "active": state["active"], "previous": state["previous"]}


@app.post("/api/vision/pilot-models/activate")
async def activate_pilot_model(request: PilotModelSelection):
    return await _change_pilot_model(request.task, {"version": request.version, "digest": request.digest})


@app.post("/api/vision/pilot-models/rollback")
async def rollback_pilot_model(request: PilotModelRollback):
    return await _change_pilot_model(request.task)


class CrowdModelSelection(BaseModel):
    mode: Literal["default", "crowdhuman"]


@app.get("/api/vision/crowd-model")
async def get_crowd_model():
    """Return the active primary crowd detector mode and available built-in checkpoints."""
    _require_local_vision()
    if not ENABLE_VISION or vision_pipeline is None:
        return DISABLED_VISION_MSG
    return vision_pipeline.crowd_model_status()


@app.post("/api/vision/crowd-model")
async def set_crowd_model(request: CrowdModelSelection):
    """Switch the primary crowd detector mode while local capture is stopped."""
    global latest_vision_update
    _require_local_vision()
    if not ENABLE_VISION or vision_pipeline is None:
        return DISABLED_VISION_MSG
    async with vision_lock:
        if vision_task is not None and not vision_task.done():
            raise HTTPException(status_code=409, detail="Stop the capture or replay before changing the crowd detector")
        try:
            status = await asyncio.to_thread(vision_pipeline.set_crowd_model, request.mode)
            from .vision.model_manager import model_manager

            if model_manager.device.startswith("cuda:"):
                result = await asyncio.to_thread(vision_pipeline.initialize)
                if not result["loaded"]:
                    raise RuntimeError(result["unavailable"]["crowd"])
                status = vision_pipeline.crowd_model_status()
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        latest_vision_update = {"stream_status": "idle", "fps": 0, "crowd_model": status["mode"]}
        return {"status": "selected", **status, "model_manager": model_manager.get_status()}


@app.post("/api/vision/start")
async def start_vision_pipeline(request: CameraStartRequest | None = None):
    """Start the real-time AI vision pipeline (webcam)."""
    global vision_task
    _require_local_vision()
    if not ENABLE_VISION or vision_pipeline is None:
        return DISABLED_VISION_MSG
    async with vision_lock:
        if vision_task is not None and not vision_task.done():
            return {"status": "already_running", "mode": vision_pipeline.mode}
        await _load_active_pilot()
        vision_pipeline.set_source(0)
        vision_pipeline.prepare()
        camera_id = request.camera_id if request else "webcam:0"
        started = False
        try:
            runtime = getattr(vision_pipeline, "pilot_runtime", None)
            if runtime is not None and runtime.forecast is not None:
                calibration = vision_pipeline.calibration
                if calibration is None or calibration.camera_id != camera_id:
                    raise HTTPException(status_code=409, detail="The selected trajectory model needs the camera's floor calibration")
            if not await asyncio.to_thread(vision_pipeline.prepare_metric_depth, camera_id):
                depth = vision_pipeline.metric_depth_status()
                return {"status": "error", "detail": depth["detail"], "metric_depth": depth}
            result = await asyncio.to_thread(vision_pipeline.initialize)
            if not result["loaded"]:
                return {"status": "error", "detail": result["unavailable"]["crowd"], **result}
            cap = await vision_pipeline.open_capture(0)
            if cap is None:
                return {"status": "error", "detail": "Camera could not be opened", **result}
            sim_engine.clear_observation()
            vision_task = asyncio.create_task(vision_pipeline.run_capture(cap, "camera", camera_id))
            started = True
            return {"status": "started", "mode": "live", **result}
        finally:
            if not started:
                await vision_pipeline.close_metric_depth()

@app.post("/api/vision/stop")
async def stop_vision_pipeline():
    """Stop the real-time AI vision pipeline."""
    _require_local_vision()
    if not ENABLE_VISION or vision_pipeline is None:
        return DISABLED_VISION_MSG
    async with vision_lock:
        if not await _stop_capture():
            return {"status": "error", "detail": "Capture is still stopping"}
    return {"status": "stopped"}

class VideoScanRequest(BaseModel):
    paths: list[Annotated[str, Field(min_length=1, max_length=4096)]] = Field(max_length=64)
    camera_id: str | None = Field(default=None, min_length=1, max_length=200)
    pilot_versions: dict[Literal["detection", "forecast", "condition"],
                         Annotated[str, Field(min_length=1, max_length=80)]] = Field(default_factory=dict)


def _hash_video(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


async def _replay_candidate(path, camera_id, candidate, active):
    global latest_vision_update
    try:
        video_digest = await asyncio.to_thread(_hash_video, path)
        await vision_pipeline.scan_videos([path], camera_id)
        if vision_pipeline.stream_status != "ended":
            detail = vision_pipeline.capture_health().get("replay_error")
            latest_vision_update = {**latest_vision_update, "pilot_replay": {
                "status": "error",
                "detail": detail or "Replay did not finish. Check the recording, camera binding, and model configuration.",
            }}
            return
        if not all(candidate.calls.values()):
            latest_vision_update = {**latest_vision_update, "pilot_replay": {
                "status": "incomplete", "calls": candidate.calls,
                "detail": "Use a clip long enough to produce output from each selected model",
            }}
            return
        if video_digest != await asyncio.to_thread(_hash_video, path):
            raise ValueError("The recording changed during replay")
        await asyncio.to_thread(pilot_models.record_replay, candidate.exports, video_digest,
                                camera_id, vision_pipeline.frame_count)
        latest_vision_update = {**latest_vision_update, "pilot_replay": {
            "status": "completed", "calls": candidate.calls, "video_sha256": video_digest,
        }}
    except (OSError, ValueError, RuntimeError, TypeError):
        logger.exception("Pilot model replay failed")
        latest_vision_update = {**latest_vision_update, "pilot_replay": {
            "status": "error", "detail": "Replay could not be recorded",
        }}
    finally:
        vision_pipeline.pilot_runtime = active
        candidate.close()

@app.post("/api/vision/scan-video")
async def scan_video(request: VideoScanRequest):
    return await _start_video_scan(request)


def _remove_upload(path: Path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove temporary replay %s", path)


@app.post("/api/vision/upload", max_body_size=VIDEO_UPLOAD_LIMIT)
async def upload_video(request: Request, extension: str, camera_id: str | None = Query(None, min_length=1, max_length=200)):
    """Receive a single recording from an authorized dashboard browser."""
    _require_local_vision()
    if not ENABLE_VISION or vision_pipeline is None:
        return DISABLED_VISION_MSG
    from .vision.pipeline import VIDEO_EXTENSIONS

    extension = extension.lower()
    if extension not in VIDEO_EXTENSIONS or request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "Select a supported video file")
    if upload_lock.locked():
        raise HTTPException(409, "Another recording is uploading")
    async with upload_lock:
        path = None
        try:
            with tempfile.NamedTemporaryFile(prefix="crowdguard-", suffix=extension, delete=False) as stream:
                path = Path(stream.name)
                size = 0
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > VIDEO_UPLOAD_LIMIT:
                        raise HTTPException(413, "Upload exceeds 512 MiB")
                    if chunk:
                        await run_in_threadpool(stream.write, chunk)
                if not size:
                    raise HTTPException(422, "The recording is empty")
            scan = VideoScanRequest(paths=[str(path)], camera_id=camera_id)
            result = await _start_video_scan(scan, upload=path)
            if result["status"] == "scanning":
                path = None  # The replay task now owns the file.
                result.pop("paths", None)
            return result
        except OSError as exc:
            raise HTTPException(507, "Could not save the upload. Check free space on the host.") from exc
        finally:
            if path is not None:
                _remove_upload(path)


async def _start_video_scan(request: VideoScanRequest, *, upload: Path | None = None):
    global vision_task
    _require_local_vision()
    if not ENABLE_VISION or vision_pipeline is None:
        return DISABLED_VISION_MSG
    if request.pilot_versions:
        _require_pilot_models()
    if any(not path.strip() or "://" in path or "\x00" in path
           or PureWindowsPath(path).drive.startswith("\\\\") or path.startswith("//")
           for path in request.paths):
        raise HTTPException(status_code=422, detail="Select local video files or directories")
    async with vision_lock:
        try:
            paths = await asyncio.to_thread(vision_pipeline.video_paths, request.paths)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Could not read the selected video files") from exc
        if not paths:
            return {"status": "error", "detail": "No supported video files found"}
        if len(paths) > MAX_SCAN_FILES:
            raise HTTPException(status_code=422, detail=f"Select at most {MAX_SCAN_FILES} video files")
        if request.pilot_versions and len(paths) != 1:
            raise HTTPException(status_code=422, detail="Select one local recording to verify pilot models")
        if not await _stop_capture():
            return {"status": "error", "detail": "Capture is still stopping"}
        candidate = None
        active = getattr(vision_pipeline, "pilot_runtime", None)
        started = False
        try:
            if request.pilot_versions:
                exports = {}
                for task, version in request.pilot_versions.items():
                    if task not in MODEL_FAMILIES:
                        raise ValueError("Unknown pilot task")
                    export = await asyncio.to_thread(pilot_models.read, version, verify=True)
                    if export.task != task:
                        raise ValueError(f"The selected bundle does not match the {task} task")
                    exports[task] = export
                candidate = await asyncio.to_thread(_pilot_runtime, exports)
                if candidate.forecast is not None:
                    calibration = vision_pipeline.calibration
                    if calibration is None or calibration.camera_id != request.camera_id:
                        raise ValueError("Trajectory replay needs the recording's floor calibration and camera ID")
                vision_pipeline.pilot_runtime = candidate
            else:
                await _load_active_pilot()
            result = await asyncio.to_thread(vision_pipeline.initialize)
            if not result["loaded"]:
                return {"status": "error", "detail": result["unavailable"]["crowd"], **result}
            sim_engine.clear_observation()
            vision_pipeline.prepare()
            if candidate is None:
                vision_task = asyncio.create_task(vision_pipeline.scan_videos(paths, request.camera_id))
                if upload is not None:
                    vision_task.add_done_callback(lambda _: _remove_upload(upload))
            else:
                vision_task = asyncio.create_task(_replay_candidate(
                    paths[0], request.camera_id or "unbound-replay", candidate, active))
            started = True
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        finally:
            if candidate is not None and not started:
                vision_pipeline.pilot_runtime = active
                candidate.close()
    return {"status": "scanning", "mode": "video", "paths": [str(path) for path in paths]}

class CalibrationRequest(BaseModel):
    reference_points_img: List[tuple[FiniteFloat, FiniteFloat]] = Field(max_length=256)
    reference_points_grid: List[tuple[FiniteFloat, FiniteFloat]] = Field(max_length=256)
    camera_id: str | None = Field(default=None, min_length=1, max_length=200)
    frame_size: tuple[int, int] | None = None
    coverage_polygon_grid: List[tuple[FiniteFloat, FiniteFloat]] | None = Field(default=None, max_length=256)
    check_points_img: List[tuple[FiniteFloat, FiniteFloat]] | None = Field(default=None, max_length=256)
    check_points_grid: List[tuple[FiniteFloat, FiniteFloat]] | None = Field(default=None, max_length=256)


@app.get("/api/vision/calibration")
async def get_calibration():
    """Report whether the vision pipeline has a real ground-plane calibration."""
    if camera_registry is not None:
        walkable = [[cell != CellType.WALL.value for cell in row] for row in sim_engine.grid]
        gates = sim_engine.venue.gates if sim_engine.venue is not None else ()
        return {"mode": "external", "fusion_ready": True, **camera_registry.coverage_summary(walkable, gates=gates)}
    if not ENABLE_VISION or vision_pipeline is None:
        return DISABLED_VISION_MSG
    return vision_pipeline.calibration_status()


@app.post("/api/vision/calibration")
async def set_calibration(request: CalibrationRequest):
    """
    Supply four point pairs measured on the floor, in image and venue coordinates.

    Validated before it is applied: if the homography cannot be solved the previous
    calibration is left untouched rather than silently degraded.
    """
    _require_local_vision()
    if not ENABLE_VISION or vision_pipeline is None:
        return DISABLED_VISION_MSG
    if len(request.reference_points_img) != len(request.reference_points_grid):
        return {"status": "error", "detail": "point lists must be the same length"}
    if len(request.reference_points_img) < 4:
        return {"status": "error", "detail": "four point pairs are required"}

    async with vision_lock:
        if vision_task is not None and not vision_task.done():
            raise HTTPException(status_code=409, detail="Stop local capture before changing calibration")
        ok = await asyncio.to_thread(vision_pipeline.save_calibration, **request.model_dump())
        if not ok:
            return {"status": "error", "detail": "Invalid or unwritable calibration and coverage"}
        sim_engine.clear_observation()
    return {"status": "calibrated", **vision_pipeline.calibration_status()}


@app.get("/api/vision/status")
async def vision_status():
    """Return current vision pipeline status."""
    if camera_registry is not None:
        observation = sim_engine.get_state()["observation"]
        sources = {camera["camera_id"]: camera for camera in observation["cameras"]}
        return {
            "mode": "external",
            "running": observation["active_camera_count"] > 0,
            "stream_status": observation["status"],
            "camera_count": observation["camera_count"],
            "active_camera_count": observation["active_camera_count"],
            "cameras": [{**camera, "observation": sources[camera["camera_id"]]}
                        for camera in camera_registry.status()],
        }
    if not ENABLE_VISION or vision_pipeline is None:
        return DISABLED_VISION_MSG
    try:
        from .vision.model_manager import model_manager
        mm_status = model_manager.get_status()
    except Exception:
        mm_status = {"gpu_available": False, "models": {}}
    return {
        "running": vision_pipeline.running,
        "mode": vision_pipeline.mode,
        "stream_status": vision_pipeline.stream_status,
        "fps": vision_pipeline.fps,
        "frame": vision_pipeline.frame_count,
        "total_frames": vision_pipeline.total_frames,
        "capture_health": vision_pipeline.capture_health(),
        "vlm_analysis": vision_pipeline.last_vlm_analysis,
        "crowd_model": vision_pipeline.crowd_model_status() if hasattr(vision_pipeline, "crowd_model_status") else None,
        "pilot_models": latest_vision_update.get("pilot_models"),
        "pilot_replay": latest_vision_update.get("pilot_replay"),
        "model_manager": mm_status,
    }

async def _pick_video_path(folder):
    global file_picker_thread
    if not ENABLE_VISION or vision_pipeline is None:
        return DISABLED_VISION_MSG
    if file_picker_thread is not None and file_picker_thread.is_alive():
        raise HTTPException(status_code=409, detail="A video picker is already open")
    result = {"path": ""} if folder else {"paths": []}

    def _pick():
        root = None
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            if folder:
                result["path"] = filedialog.askdirectory(title="Select Video Folder") or ""
            else:
                files = filedialog.askopenfilenames(
                    title="Select Video Files",
                    filetypes=[("Video files", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.webm"),
                               ("All files", "*.*")],
                )
                result["paths"] = list(files)
        except Exception as e:
            logger.warning("File picker error: %s", e)
        finally:
            if root is not None:
                root.destroy()

    thread = Thread(target=_pick, daemon=True)
    file_picker_thread = thread
    thread.start()
    await asyncio.to_thread(thread.join, FILE_PICKER_TIMEOUT_SEC)
    if thread.is_alive():
        raise HTTPException(status_code=408, detail="The video picker is still open")
    return result


@app.post("/api/vision/pick-files")
async def pick_files():
    """Open a native file picker dialog and return selected video file paths."""
    return await _pick_video_path(folder=False)


@app.post("/api/vision/pick-folder")
async def pick_folder():
    """Open a native folder picker dialog and return the selected folder path."""
    return await _pick_video_path(folder=True)

class SpawnRequest(BaseModel):
    count: int = Field(default=10, ge=0, le=MAX_MANUAL_SPAWN_BATCH, strict=True)

@app.post("/simulation/spawn")
async def spawn_agents_endpoint(request: SpawnRequest):
    if sim_engine.shadow_mode:
        raise HTTPException(status_code=409, detail="Simulation controls are disabled in shadow mode")
    spawned = _spawn_manual(request.count)
    await _refresh_paused_snapshot()
    return {"status": "success", "spawned": spawned, "total_agents": len(sim_engine.agents)}

@app.post("/simulation/clear")
async def clear_agents():
    if sim_engine.shadow_mode:
        raise HTTPException(status_code=409, detail="Simulation controls are disabled in shadow mode")
    sim_engine.agents.clear()
    sim_engine.suggested_routes.clear()
    await _refresh_paused_snapshot()
    return {"status": "success", "total_agents": 0}

@app.get("/simulation/state")
@app.get("/api/state")
async def get_state_endpoint():
    return sim_engine.get_state()

@app.get("/simulation/heatmap")
async def get_heatmap_endpoint():
    return sim_engine.get_heatmap_data()

@app.get("/simulation/predictions")
async def get_predictions_endpoint():
    state = sim_engine.get_state()
    return {
        "predictions": state.get("predictions", []),
        "observation": state.get("observation"),
        "forecast_source": state.get("forecast_source"),
        "forecast_observation": state.get("forecast_observation"),
    }


@app.get("/api/simulation/device")
async def get_simulation_device_endpoint():
    return sim_engine.device_status()

class GateControlRequest(BaseModel):
    gate_id: str = Field(min_length=1, max_length=200)
    action: GateAction = GateAction.OPEN_FULL
    rate: FiniteFloat = Field(default=3.5, ge=0, le=MAX_GATE_RATE_PER_SEC, strict=True)


class DivertRequest(BaseModel):
    origin_gate_id: str = Field(min_length=1, max_length=200)
    target_gate_id: str = Field(min_length=1, max_length=200)
    pct: FiniteFloat = Field(ge=1, le=100, strict=True)

@app.post("/gates/control")
async def control_gate(request: GateControlRequest):
    applied = sim_engine.actuate_gate(request.gate_id, request.action, request.rate)
    await _refresh_paused_snapshot()
    return {"status": "success" if applied else _gate_status(applied),
            "gate_id": request.gate_id, "action": request.action}

class ResolveAlertRequest(BaseModel):
    alert_id: str = Field(min_length=1, max_length=200)

@app.post("/alerts/resolve")
async def resolve_alert(request: ResolveAlertRequest):
    for alert in sim_engine.alerts:
        if alert.alert_id == request.alert_id:
            alert.resolved = True
            await _refresh_paused_snapshot()
            break
    return {"status": "success", "alert_id": request.alert_id}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EVENT SETUP / INGRESS CURVES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class IngressConfigRequest(BaseModel):
    archetype: Literal["gate", "concourse", "food"] | None = None
    attendance: int | None = Field(default=None, ge=0, le=80_000, strict=True)
    start_hour: FiniteFloat | None = Field(default=None, ge=0, lt=24, strict=True)
    scale: FiniteFloat | None = Field(default=None, ge=0, le=3, strict=True)
    weekend: Optional[bool] = None
    enabled: Optional[bool] = None

@app.get("/api/ingress")
async def get_ingress():
    """Current arrival model configuration + live admission rate."""
    model = sim_engine.arrival_model
    measured = sim_engine.measured_arrivals
    if measured is not None:
        rates = measured.expected_by_gate(sim_engine.sim_time, 1.0)
        current_rate = sum(rates.values()) if sim_engine.auto_ingress else 0.0
        return {
            "enabled": sim_engine.auto_ingress,
            "config": measured.describe(),
            "current_rate_per_sec": round(current_rate, 3),
            "current_rate_per_hour": round(current_rate * 3600, 1),
            "measured_by_gate": rates,
            "curve": [],
        }
    if sim_engine.shadow_mode:
        return {"enabled": False, "config": {"profile_type": "unavailable"},
                "current_rate_per_sec": 0, "current_rate_per_hour": 0, "curve": []}
    hour = model.hour_at(sim_engine.sim_time)
    current_rate = model.rate_at(sim_engine.sim_time) if sim_engine.auto_ingress else 0.0
    return {
        "enabled": sim_engine.auto_ingress,
        "config": {"profile_type": "simulation_demo", **model.describe()},
        "clock_hour": round(hour, 2),
        "current_rate_per_sec": round(current_rate, 3),
        "current_rate_per_hour": round(current_rate * 3600, 1),
        "curve": model.curve,
    }

@app.post("/api/ingress")
async def set_ingress(request: IngressConfigRequest):
    """Reconfigure the arrival model. Rebuilds it when the profile changes."""
    from .ingress import ArrivalModel

    if sim_engine.shadow_mode or sim_engine.measured_arrivals is not None:
        raise HTTPException(status_code=409, detail="Demo ingress settings are unavailable in this mode")
    if request.enabled is not None:
        sim_engine.auto_ingress = request.enabled

    model = sim_engine.arrival_model
    needs_rebuild = any(
        v is not None for v in (request.archetype, request.weekend)
    )

    if needs_rebuild:
        model = ArrivalModel(
            archetype=request.archetype or model.archetype,
            attendance=model.attendance if request.attendance is None else request.attendance,
            start_hour=model.start_hour if request.start_hour is None else request.start_hour,
            weekend=model.weekend if request.weekend is None else request.weekend,
            scale=model.scale if request.scale is None else request.scale,
        )
        sim_engine.arrival_model = model
        sim_engine.prediction_engine.set_arrival_model(model, sim_engine.gates)
    else:
        if request.attendance is not None:
            model.attendance = request.attendance
        if request.start_hour is not None:
            model.start_hour = request.start_hour
        if request.scale is not None:
            model.scale = request.scale

    return {"status": "success", "enabled": sim_engine.auto_ingress, **model.describe()}

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# AUTOPILOT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class AutopilotConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    wait_sec: Optional[int] = None

@app.get("/api/autopilot")
async def get_autopilot(limit: int = 100):
    """Autopilot status plus its activity log (newest first)."""
    ap = sim_engine.autopilot
    return {**ap.status(), "log": ap.recent(max(1, min(limit, 200)))}

@app.post("/api/autopilot")
async def set_autopilot(request: AutopilotConfigRequest):
    """Turn Autopilot on/off and set how long it waits for an operator before acting."""
    ap = sim_engine.autopilot
    if sim_engine.shadow_mode:
        return {"status": "shadow", **ap.status(), "log": ap.recent(100)}
    ap.set_config(enabled=request.enabled, wait_sec=request.wait_sec, sim_time=sim_engine.sim_time)
    await _refresh_paused_snapshot()
    return {**ap.status(), "log": ap.recent(100)}

@app.post("/api/autopilot/ack")
async def ack_autopilot():
    """Mark everything in the activity log as read."""
    ap = sim_engine.autopilot
    ap.acknowledge()
    await _refresh_paused_snapshot()
    return {**ap.status(), "log": ap.recent(100)}

class SpeedControlRequest(BaseModel):
    speed: FiniteFloat = Field(ge=0, le=10, strict=True)

@app.post("/simulation/speed")
async def set_speed(request: SpeedControlRequest):
    """Set simulation speed multiplier."""
    if sim_engine.shadow_mode:
        return {"status": "shadow", "speed": 1.0}
    was_paused = sim_engine.sim_speed == 0
    sim_engine.set_sim_speed(request.speed)
    await _refresh_paused_snapshot(was_paused=was_paused)
    return {"status": "success", "speed": sim_engine.sim_speed}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8001))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    uvicorn.run("backend.main:app", host=host, port=port, reload=False)
