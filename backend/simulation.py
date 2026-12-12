"""
Simulation Engine — Core crowd simulation with integrated density analysis,
prediction forecasting, dynamic rerouting, and gate actuation.
"""

import os
import json
import threading
import time
from time import perf_counter
from collections import deque
from dataclasses import dataclass, replace
from math import isfinite
import numpy as np
from typing import List, Dict, Tuple, Optional
from .models import (
    Point, Agent, CellType, SimulationState, FruinLoS,
    ZoneDensity, HazardZone, AlertEvent, GateState, GateAction,
    SignageState, PredictionSnapshot, RerouteRecommendation,
    AGENT_PROFILES, AlertSeverity
)
from .pathfinding import (
    a_star_search, compute_alternative_routes, build_flow_field, flow_path
)
from .physics import SocialForceModel
from .physics_parameters import DEFAULT_SFM, SFMParameters
from .density import DensityAnalyzer, local_density
from .prediction import PredictionEngine
from .ingress import ArrivalModel
from .autopilot import Autopilot
from .rng import Rng, seed_from_env
from .observations import ObservationFrame, covered_people, namespaced_track_id, rasterize_coverage
from .camera_tracks import CameraTrackAssociator, TrackSample
from .sim_device import resolve_sim_device, sim_device_status


# Simulated seconds advanced by one engine tick. The physics integrator runs at
# a finer dt, so a tick executes several substeps to cover this span — keeping
# the displayed clock honest about how much movement actually happened.
TICK_DURATION_SEC = 0.5

# Rerouting runs an A* per exit per agent, which dominates the tick cost once a
# crowd is dense. Each agent is re-routed at most once per cooldown window, and
# at most MAX_REROUTES_PER_TICK agents are processed per tick, so a crowd of
# several hundred stays simulable in real time.
REROUTE_COOLDOWN_TICKS = 10      # 10 ticks = 5 simulated seconds
MAX_REROUTES_PER_TICK = 40

# Operator gate diverts ("send N% of Gate A's new arrivals to Gate B") last this long
# in simulated seconds unless re-issued.
DIVERT_DURATION_SEC = 120.0
OBSERVATION_MAX_AGE_SEC = 2.0


@dataclass(frozen=True)
class CameraObservation:
    frame: ObservationFrame
    coverage: np.ndarray
    available: bool = True


class SimulationEngine:
    def __init__(self, width: int = 40, height: int = 30, seed: Optional[int] = None,
                 *, venue=None, measured_arrivals=None, shadow_mode: bool = False,
                 observation_max_age_sec: float = OBSERVATION_MAX_AGE_SEC,
                 sfm_parameters: Optional[SFMParameters] = None,
                 device: Optional[str] = None):
        if not isfinite(observation_max_age_sec) or observation_max_age_sec <= 0:
            raise ValueError("Observation age limit must be finite and positive")
        if venue is not None:
            width, height = venue.width, venue.height
        self.width = width
        self.height = height
        self.venue = venue
        self.measured_arrivals = measured_arrivals
        self.device = resolve_sim_device(device)
        self._last_density_ms: float = 0.0
        # One seed decides the whole run: arrivals, spawn jitter, demographic
        # draws, gate selection and the physics separation all come from
        # substreams derived from it. Without this two runs are incomparable and
        # no accuracy claim about the forecast can be checked against anything.
        self.rng = Rng(seed if seed is not None else seed_from_env())
        self.seed = self.rng.seed

        self.grid = venue.grid() if venue is not None else self._generate_default_grid()
        # Published snapshots. `update()` runs on an executor thread while the
        # websocket broadcaster reads state on the event loop, so the reader must
        # never touch `self.agents` - it would iterate a list that is being mutated
        # underneath it. Instead the tick builds a plain dict of primitives at its
        # end, under this lock, and readers only ever see a finished snapshot.
        self._state_lock = threading.Lock()
        self._state_snapshot: Optional[dict] = None
        self._heatmap_snapshot: Optional[dict] = None
        self._published_frame: ObservationFrame | tuple[ObservationFrame, ...] | None = None
        self._observation_lock = threading.Lock()
        self._observation: Optional[ObservationFrame] = None
        self._observation_coverage = None
        self._observation_start = None
        self._last_observed_arrival_time = None
        self._observation_available = False
        self._retired_sessions = deque(maxlen=64)
        self._camera_priority: tuple[str, ...] = ()
        self._camera_frames: dict[str, CameraObservation] = {}
        self._retired_camera_sessions: dict[str, deque] = {}
        self._multi_camera_start = None
        self._multi_camera_elapsed = 0.0
        self._multi_camera_sequence = 0
        self._venue_tracks = CameraTrackAssociator()
        self._observation_max_age = observation_max_age_sec
        self._coverage = None
        self._applied_frame: ObservationFrame | tuple[ObservationFrame, ...] | None = None
        self._applied_source = None
        self._shadow_mode = shadow_mode or venue is not None
        self._observation_metadata = self._observation_status(None, None, False, time.monotonic())

        self.agents: List[Agent] = []
        self.real_agents: List[Dict] = []  # Added for Vision Pipeline
        self.bottlenecks: List[Point] = []
        self.suggested_routes: Dict[int, List[Point]] = {}
        self.agent_id_counter = 0
        
        self.running = False
        self.sim_time = 0.0        # Simulation clock (seconds)
        self.sim_speed = 1.0       # Speed multiplier
        self.tick_count = 0
        
        # Physics engine. One tick covers TICK_DURATION_SEC of simulated time,
        # which takes several integrator substeps at dt=0.1s.
        self.sfm_parameters = sfm_parameters
        self.sfm = SocialForceModel(dt=0.1, rng=self.rng.derive("sfm"),
                                    grid_width=width, grid_height=height,
                                    parameters=sfm_parameters or DEFAULT_SFM,
                                    device=self.device)
        self.physics_substeps = max(1, int(round(TICK_DURATION_SEC / self.sfm.dt)))
        self.walls_cache = self._get_walls()
        
        # Density analyzer
        self.density_analyzer = DensityAnalyzer(width, height, local_radius=1, device=self.device)
        self.zone_densities: List[ZoneDensity] = []
        self.hazard_zones: List[HazardZone] = []
        self.density_heatmap: List[List[float]] = []
        self.flow_vectors: List[Dict] = []
        
        # Prediction engine
        self.prediction_engine = PredictionEngine(
            width, height, rng=self.rng.derive("predict"), device=self.device
        )
        self.predictions: List[PredictionSnapshot] = []
        self.forecast_source = None
        self.forecast_observation = None
        self.prediction_interval = 10  # Run forecast every N ticks
        # Replicates per forecast, for the exceedance probability. OFF by default.
        #
        # The mechanism works and costs real latency (4 replicates took the forecast
        # from 181 ms to 1579 ms at 200 agents). What it does not do is produce a
        # *calibrated* probability. Measured by scripts/eval_reliability.py against
        # recorded truth:
        #
        #   hotspot scenario (base rate 0.97): ECE 0.917, mean predicted 0.09
        #     against 0.97 observed - 1859 of 2078 cells were called 'unlikely'
        #     and then breached every time.
        #   default scenario (base rate 0.24): ECE 0.589, cells predicted at 1.0
        #     breached 0% of the time.
        #
        # Erring in opposite directions across scenarios means `p_exceed` is not a
        # probability but a rescaled replicate count, and a safety number that
        # claims confidence it has not earned is worse than no number at all:
        # an operator who trusts it decides worse than one given nothing.
        #
        # The ensemble stays available and tested. Enable it only after a reliability
        # check passes (ECE <= 0.05) on the scenario of interest, and until then treat
        # any p_exceed value as a ranking, never a probability.
        self.prediction_engine.ensemble_replicates = 0
        
        # Alert system
        self.alerts: List[AlertEvent] = []
        self.alert_history: List[AlertEvent] = []
        self.max_alerts = 50
        
        # Gates
        self.gate_objects: List[GateState] = []
        # Spread evenly down the left edge (grid height=30) instead of
        # clustering at y=10-16, so each gate has its own zone to serve.
        self.gates: List[Point] = [
            Point(x=0.0, y=2.0),
            Point(x=0.0, y=8.0),
            Point(x=0.0, y=14.0),
            Point(x=0.0, y=20.0),
            Point(x=0.0, y=26.0),
        ]
        # Same idea for exits on the right edge — was y=10,11 stacked
        # together plus y=20,25. Now evenly spaced across the height.
        self.exits: List[Point] = [
            Point(x=39.0, y=5.0),
            Point(x=39.0, y=13.0),
            Point(x=39.0, y=21.0),
            Point(x=39.0, y=27.0),
        ]
        self.concessions: List[Point] = [
            Point(x=20.0, y=5.0), Point(x=20.0, y=25.0)
        ]
        if venue is not None:
            self.gates = [Point(x=x, y=y) for x, y in (g.position for g in venue.gates)]
            self.exits = [Point(x=x, y=y) for x, y in venue.exits]
            self.concessions = [Point(x=x, y=y) for x, y in venue.concessions]
        
        # Digital signage
        self.signs: List[SignageState] = [
            SignageState(sign_id="sign_corridor_a", position=Point(x=10.0, y=14.0), message="→ Main Concourse", direction="RIGHT"),
            SignageState(sign_id="sign_fork_b", position=Point(x=22.0, y=10.0), message="→ Exit A", direction="RIGHT"),
            SignageState(sign_id="sign_fork_c", position=Point(x=22.0, y=20.0), message="↓ Exit B", direction="DOWN"),
        ]
        if venue is not None:
            self.signs = []
        
        # Initialize gates on grid
        self._setup_venue_elements()
        self.gate_advisories: List[dict] = []
        if measured_arrivals is not None:
            unknown = set(measured_arrivals.gate_ids) - {g.gate_id for g in self.gate_objects}
            if unknown:
                raise ValueError(f"Measured arrivals name unknown gates: {', '.join(sorted(unknown))}")

        # Arrival model — real hourly ingress curve measured from pedestrian
        # sensors, used both to drive live spawning and to tell the forecaster
        # how many people are still on their way in.
        self.arrival_model = ArrivalModel(
            archetype="gate",
            attendance=55_000,
            start_hour=17.0,   # matches the default slider values in index.html
            scale=2.0,
            rng=self.rng.derive("ingress"),
        )
        self.auto_ingress = venue is None or measured_arrivals is not None
        self._forecast_ingress_enabled = self.auto_ingress
        self.prediction_engine.set_arrival_model(self.arrival_model if venue is None else None, self.gates)
        self.prediction_engine.measured_arrivals = measured_arrivals
        self.prediction_engine.gate_ids = tuple(g.gate_id for g in self.gate_objects)

        # Fractional admit capacity carried between ticks, per gate, so rates
        # below one person per tick (e.g. a throttled 0.5/s gate) still admit.
        self._gate_credit: Dict[str, float] = {g.gate_id: 0.0 for g in self.gate_objects}
        self._last_reroute: Dict[int, int] = {}   # agent id -> tick of last reroute
        # Flow field cache: (tick bucket, id(density array)) -> (dist, next_step).
        # Rerouting asks one question per cell, not per agent, so the field is
        # rebuilt a few times a second and shared by everyone. See build_flow_field.
        self._flow_cache = None
        self._diverts: Dict[str, dict] = {}       # origin gate id -> {target, pct, until}
        self.forecast_warnings: List[dict] = []   # early pile-up warnings (see PredictionEngine.early_warnings)
        self._landmarks = None                    # cached (x, y, label) for named zones
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        os.makedirs(data_dir, exist_ok=True)
        self.autopilot = Autopilot(
            log_path=os.path.join(data_dir, "autopilot_log.jsonl")
        )

        # Active reroute tracking
        self.active_reroutes: List[RerouteRecommendation] = []
        
    def _generate_default_grid(self) -> List[List[str]]:
        grid = [[CellType.EMPTY.value for _ in range(self.width)] for _ in range(self.height)]
        
        # Wall layout: creates a venue with corridors, chokepoints, and multiple paths
        # Central wall with gap (main chokepoint)
        for y in range(6, min(24, self.height)):
            if self.width > 15 and y not in (13, 14, 15, 16):  # Gap in the middle
                grid[y][15] = CellType.WALL.value
        
        # Upper barrier (forces traffic through specific corridors)
        if self.width > 25:
            for y in range(min(8, self.height)):
                grid[y][25] = CellType.WALL.value
            
        # Lower barrier
            for y in range(22, min(30, self.height)):
                grid[y][25] = CellType.WALL.value
            
        # Small obstacles creating secondary chokepoints
        if self.height > 15:
            for x in range(30, min(34, self.width)):
                grid[14][x] = CellType.WALL.value
                grid[15][x] = CellType.WALL.value
        
        # Corridor walls (upper passage)
        if self.height > 8:
            for x in range(8, min(14, self.width)):
                grid[5][x] = CellType.WALL.value
                grid[8][x] = CellType.WALL.value
        
        return grid
        
    def _get_walls(self) -> List[Tuple[int, int]]:
        walls = []
        for y in range(self.height):
            for x in range(self.width):
                if self.grid[y][x] == CellType.WALL.value:
                    walls.append((x, y))
        return walls
    
    def _setup_venue_elements(self):
        """Place gates, exits, concessions on the grid."""
        for i, g in enumerate(self.gates):
            gy, gx = int(g.y), int(g.x)
            if 0 <= gy < self.height and 0 <= gx < self.width:
                self.grid[gy][gx] = CellType.GATE.value
            self.gate_objects.append(GateState(
                gate_id=self.venue.gates[i].gate_id if self.venue is not None else f"gate_{i}",
                position=g,
                throughput_per_sec=3.5,
                target_rate_per_sec=3.5,
            ))
            
        for e in self.exits:
            ey, ex = int(e.y), int(e.x)
            if 0 <= ey < self.height and 0 <= ex < self.width:
                self.grid[ey][ex] = CellType.EXIT.value
                
        for c in self.concessions:
            cy, cx = int(c.y), int(c.x)
            if 0 <= cy < self.height and 0 <= cx < self.width:
                self.grid[cy][cx] = CellType.CONCESSION.value

    def spawn_agents(self, count: int, gate_idx: int = None, record_estimate: bool = True):
        """
        Spawn agents at gate positions with demographic variance.

        gate_idx pins every agent to one gate (used by the queue admit step).
        When None, a random gate is chosen per agent (manual spawn button).
        """
        profiles = list(AGENT_PROFILES.keys())
        profile_weights = [0.6, 0.15, 0.1, 0.15]  # adult, elderly, child, luggage
        
        spawned = 0
        for _ in range(count):
            # Check gate throttling
            g_idx = gate_idx if gate_idx is not None else self.rng.randint(0, len(self.gates) - 1)
            gate_state = self.gate_objects[g_idx]
            
            if gate_state.action == GateAction.CLOSE:
                continue  # Gate is closed
            
            start = self.gates[g_idx]
            
            # Jitter to prevent stacking
            jitter_x = self.rng.uniform(0.1, 0.9)
            jitter_y = self.rng.uniform(-0.4, 0.4)
            if self.venue is None:
                actual_start = Point(x=start.x + jitter_x, y=start.y + jitter_y)
            else:
                inward_x, inward_y = self.venue.gates[g_idx].inward
                centre_x, centre_y = int(start.x) + 0.5, int(start.y) + 0.5
                forward = min(jitter_x, 0.4)
                actual_start = Point(x=centre_x + inward_x * forward - inward_y * jitter_y,
                                     y=centre_y + inward_y * forward + inward_x * jitter_y)
                if (not 0 <= actual_start.x < self.width or not 0 <= actual_start.y < self.height
                        or self.grid[int(actual_start.y)][int(actual_start.x)] == CellType.WALL.value):
                    actual_start = Point(x=centre_x, y=centre_y)
            
            # Choose destination
            if self.concessions and self.rng.random() > 0.6:
                goal = self.rng.choice(self.concessions)
            else:
                goal = self.rng.choice(self.exits)
            
            # Choose demographic profile
            profile_name = self.rng.choices(profiles, weights=profile_weights, k=1)[0]
            profile = AGENT_PROFILES[profile_name]
            if self.sfm_parameters is None:
                desired_speed = profile.desired_speed + self.rng.uniform(-0.15, 0.15)
            else:
                desired_speed = self.rng.gen.normal(
                    self.sfm_parameters.desired_speed_mean, self.sfm_parameters.desired_speed_std
                )
                desired_speed = float(np.clip(desired_speed, 0.3, 3.5))
                
            agent = Agent(
                id=self.agent_id_counter,
                pos=actual_start,
                goal=goal,
                path=[],
                desired_speed=desired_speed,
                radius=profile.radius,
                mass=profile.mass,
                profile=profile_name,
            )
            self.agent_id_counter += 1
            
            # Initial path calculation
            start_int = Point(x=float(int(actual_start.x)), y=float(int(actual_start.y)))
            goal_int = Point(x=float(int(goal.x)), y=float(int(goal.y)))
            
            path = a_star_search(self.grid, start_int, goal_int)
            if path:
                agent.path = path[1:] if len(path) > 1 else path
            
            self.agents.append(agent)
            gate_state.agents_passed += 1
            spawned += 1

        # Record actual admissions (may be below `count` when gates are closed)
        # so the fallback ingress estimate reflects reality.
        if record_estimate:
            self.prediction_engine.update_ingress_estimate(spawned)
        return spawned

    def _admit_arrivals(self, arrivals: int, measured_counts=None):
        """
        Queue new arrivals at gates, then admit as many as each gate's current
        target rate allows this tick. Everyone else keeps waiting outside, so
        throttling a gate builds a real queue instead of making people vanish.
        """
        n_gates = len(self.gate_objects)

        # Drop expired diverts, then route each new arrival. An arrival headed for a
        # diverted gate is sent to the target gate with probability pct/100 (never to a
        # closed gate), so the split is real queue movement, not a display trick.
        for k in [k for k, d in self._diverts.items() if d["until"] <= self.sim_time]:
            d = self._diverts.pop(k)
            self.autopilot.record(
                "divert_end", "system",
                f"Divert ended: {self._gate_name(k)} -> {self._gate_name(d['target'])} ({int(d['pct'])}%) "
                f"after {int(DIVERT_DURATION_SEC)}s",
                self.sim_time,
                {"origin": k, "target": d["target"], "pct": d["pct"], "started_by": d.get("source", "operator")},
            )
        by_id = {g.gate_id: g for g in self.gate_objects}
        if measured_counts is not None:
            for gate_id, count in measured_counts.items():
                by_id[gate_id].queue_length += count

        # People already queued at a gate that has since closed walk to an open one.
        # Without this they wait forever: a closed gate admits at rate 0, so its
        # queue never drains and its reported wait_time_sec grows without bound.
        open_gates = [g for g in self.gate_objects if g.action != GateAction.CLOSE]
        if open_gates:
            stranded = 0
            for g in self.gate_objects:
                if g.action == GateAction.CLOSE and g.queue_length:
                    stranded += g.queue_length
                    g.queue_length = 0
                    g.wait_time_sec = 0.0
            for _ in range(stranded):
                # Weighted by each open gate's arrival share; defaults are equal.
                target = self.rng.choices(
                    open_gates, weights=[max(0.0, g.arrival_weight) for g in open_gates], k=1
                )[0]
                target.queue_length += 1

        for _ in range(arrivals):
            # New arrivals cannot enter through a closed gate, so they must be
            # assigned to one that is open. Choosing uniformly across all gates and
            # queuing regardless - which is what this used to do - put people behind
            # a door that never opens, and they were never seen again.
            gate = (
                self.rng.choices(
                    open_gates, weights=[max(0.0, g.arrival_weight) for g in open_gates], k=1
                )[0]
                if open_gates
                else self.gate_objects[0]
            )
            # A divert redirects a share of this gate's arrivals to its target.
            d = self._diverts.get(gate.gate_id)
            if d and self.rng.random() < d["pct"] / 100.0:
                tgt = by_id.get(d["target"])
                if tgt is not None and tgt.action != GateAction.CLOSE:
                    tgt.queue_length += 1
                    continue
            gate.queue_length += 1

        total_admitted = 0
        for idx, gate in enumerate(self.gate_objects):
            if gate.action == GateAction.CLOSE:
                rate = 0.0
            else:
                rate = max(0.0, gate.target_rate_per_sec)

            credit = self._gate_credit[gate.gate_id] + rate * TICK_DURATION_SEC
            admit = min(int(credit), gate.queue_length)
            credit -= admit
            # Don't bank unused capacity while the queue is empty.
            if gate.queue_length - admit <= 0:
                credit = min(credit, 1.0)
            self._gate_credit[gate.gate_id] = credit

            if admit > 0:
                gate.queue_length -= self.spawn_agents(admit, gate_idx=idx, record_estimate=False)
                total_admitted += admit

            gate.wait_time_sec = round(gate.queue_length / rate, 1) if rate > 0 else 0.0

        self.prediction_engine.update_ingress_estimate(total_admitted)


    @property
    def shadow_mode(self) -> bool:
        return self._shadow_mode

    def ingest_observation(self, frame: ObservationFrame) -> bool:
        """Publish one immutable producer frame. A session has increasing sequence numbers."""
        with self._observation_lock:
            if self._camera_priority:
                return False
            previous = self._observation
            if frame.session_id in self._retired_sessions:
                return False
            if previous is not None and frame.session_id == previous.session_id:
                if (frame.sequence <= previous.sequence or frame.captured_at < previous.captured_at
                        or frame.camera_id != previous.camera_id or frame.source != previous.source):
                    return False
            else:
                if previous is not None:
                    self._retired_sessions.append(previous.session_id)
                self._observation_start = frame.captured_at
            if self._frame_source(previous) != self._frame_source(frame) or (
                previous is not None and previous.coverage != frame.coverage
            ):
                self._observation_coverage = (
                    rasterize_coverage(frame.coverage, self.width, self.height)
                    if frame.coverage and frame.calibration_revision is not None else None
                )
            self._observation = frame
            self._observation_available = True
            self._shadow_mode = True
            self.sim_speed = 1.0
        return True

    def clear_observation(self, session_id: Optional[str] = None):
        """Invalidate a stopped stream while keeping its metadata for the operator."""
        with self._observation_lock:
            current = self._observation
            if current is not None and session_id in (None, current.session_id):
                self._retired_sessions.append(current.session_id)
                self._observation_available = False

    def configure_camera_priority(self, camera_ids: tuple[str, ...]):
        """Enable the fixed multi-camera registry before ingesting observations."""
        priority = tuple(camera_ids)
        if (any(not isinstance(camera_id, str) or not camera_id.strip() for camera_id in priority)
                or len(set(priority)) != len(priority)):
            raise ValueError("Camera priority requires distinct nonempty camera IDs")
        with self._observation_lock:
            if priority == self._camera_priority:
                return
            if self._camera_priority or self._observation is not None:
                raise RuntimeError("Configure the camera registry before starting observation ingest")
            self._camera_priority = priority
            self._retired_camera_sessions = {camera_id: deque(maxlen=64) for camera_id in priority}
            self._shadow_mode = True
            self.sim_speed = 1.0

    def ingest_multi_observation(self, frame: ObservationFrame) -> bool:
        """Accept a calibrated frame independently of the other camera streams."""
        if frame.source != "camera" or frame.calibration_revision is None or frame.coverage is None:
            return False
        with self._observation_lock:
            retired = self._retired_camera_sessions.get(frame.camera_id)
            if retired is None or frame.session_id in retired:
                return False
            latest = self._camera_frames.get(frame.camera_id)
            if latest is not None:
                previous = latest.frame
                if frame.captured_at < previous.captured_at:
                    return False
                if frame.session_id == previous.session_id and (
                    frame.sequence <= previous.sequence or frame.calibration_revision != previous.calibration_revision
                    or frame.coverage != previous.coverage
                ):
                    return False
            if latest is not None and latest.frame.coverage == frame.coverage:
                coverage = latest.coverage
            else:
                coverage = rasterize_coverage(frame.coverage, self.width, self.height)
                for x, y in self.walls_cache:
                    coverage[y, x] = False
                coverage.setflags(write=False)
            if latest is not None and latest.available and latest.frame.session_id != frame.session_id:
                retired.append(latest.frame.session_id)
            if self._multi_camera_start is None:
                self._multi_camera_start = frame.captured_at
            self._multi_camera_sequence += 1
            self._camera_frames[frame.camera_id] = CameraObservation(frame, coverage)
        return True

    def clear_multi_observation(self, camera_id: str, session_id: str) -> bool:
        """Invalidate only the current session of the specified camera."""
        with self._observation_lock:
            latest = self._camera_frames.get(camera_id)
            if latest is None or latest.frame.session_id != session_id:
                return False
            if latest.available:
                self._retired_camera_sessions[camera_id].append(session_id)
                self._camera_frames[camera_id] = replace(latest, available=False)
                self._multi_camera_sequence += 1
            return True

    @staticmethod
    def _frame_source(frame):
        if frame is not None:
            return (frame.source, frame.camera_id, frame.session_id, frame.calibration_revision)
        return None

    def _observation_status(self, frame, coverage, available, now):
        status = "simulation"
        reason = None
        age = None
        if frame is None:
            if self.shadow_mode:
                status, reason = "unavailable", "awaiting_observation"
        else:
            age = frame.age(now)
            status = "fresh"
            if not available:
                status, reason = "unavailable", "stream_unavailable"
            elif age > self._observation_max_age:
                status, reason = "stale", "frame_stale"
            elif coverage is None:
                status, reason = "uncalibrated", "calibration_required"
            elif not coverage.any():
                status, reason = "uncalibrated", "coverage_empty"
        return {
            "status": status,
            "source": frame.source if frame else None,
            "source_id": frame.camera_id if frame else None,
            "session_id": frame.session_id if frame else None,
            "sequence": frame.sequence if frame else None,
            "captured_at": frame.captured_at if frame else None,
            "calibration_revision": frame.calibration_revision if frame else None,
            "age_sec": round(age, 3) if age is not None else None,
            "max_age_sec": self._observation_max_age,
            "coverage": None,
            "observed_count": None,
            "fallback_reason": reason,
            "shadow_mode": self.shadow_mode,
        }

    def _select_observation(self):
        """Take one frame and calibration snapshot for every consumer in this tick."""
        if self._camera_priority:
            return self._select_multi_observation()
        with self._observation_lock:
            frame = self._observation
            coverage = self._observation_coverage
            available = self._observation_available
            start = self._observation_start
        if coverage is not None:
            coverage = coverage.copy()
            for x, y in self.walls_cache:
                coverage[y, x] = False
        metadata = self._observation_status(frame, coverage, available, time.monotonic())
        observed = metadata["status"] == "fresh"
        self._applied_frame = frame if observed else None
        switched = (
            self._applied_source != self._frame_source(self._applied_frame)
            or self._observation_metadata["shadow_mode"] != self.shadow_mode
            or not np.array_equal(self._coverage, coverage if observed else None)
        )
        self._applied_source = self._frame_source(self._applied_frame)
        self._coverage = coverage if observed else None
        self._observation_metadata = metadata
        self.real_agents = []
        if observed:
            for p in covered_people(frame.people, coverage):
                self.real_agents.append({"x": p.x, "y": p.y, "track_id": p.track_id,
                                         "id": f"observed_{p.track_id}" if p.track_id is not None
                                         else f"observed_{len(self.real_agents)}",
                                         "confidence": p.confidence, "class_id": 0})
            metadata["coverage"] = coverage.tolist()
            metadata["observed_count"] = len(self.real_agents)
        arrival_time = None
        if observed:
            arrival_time = frame.captured_at if frame.source == "replay" else frame.captured_at - start
        return switched, arrival_time

    def _camera_snapshot(self, now):
        with self._observation_lock:
            observations = tuple((camera_id, self._camera_frames.get(camera_id))
                                 for camera_id in self._camera_priority)
            sequence, started_at = self._multi_camera_sequence, self._multi_camera_start
        cameras, active = [], []
        for camera_id, observation in observations:
            frame = observation.frame if observation else None
            state = self._observation_status(frame, observation.coverage if observation else None,
                                             bool(observation and observation.available), now)
            camera = {
                "camera_id": camera_id, "owned_cells": None,
                **{field: state[field] for field in (
                    "status", "session_id", "sequence", "captured_at", "calibration_revision",
                    "age_sec", "observed_count", "fallback_reason",
                )},
            }
            if state["status"] == "fresh":
                if frame.metric_depth is not None:
                    camera["metric_depth"] = frame.metric_depth.model_dump()
                active.append(observation)
            cameras.append(camera)
        aggregate = self._observation_status(None, None, False, now)
        aggregate.update(
            source="camera", source_id="multi-camera", sequence=sequence, cameras=cameras,
            camera_count=len(cameras), active_camera_count=len(active),
        )
        if active:
            session_id = json.dumps(tuple(self._frame_source(obs.frame) for obs in active), separators=(",", ":"))
            aggregate.update(status="fresh", fallback_reason=None, session_id=session_id,
                             captured_at=min(obs.frame.captured_at for obs in active),
                             age_sec=round(max(obs.frame.age(now) for obs in active), 3))
        else:
            for status in ("stale", "uncalibrated", "unavailable"):
                unavailable = next((row for row in cameras if row["status"] == status
                                    and row["session_id"] is not None), None)
                if unavailable is not None:
                    aggregate.update(status=status, fallback_reason=unavailable["fallback_reason"],
                                     age_sec=unavailable["age_sec"])
                    break
        return aggregate, active, started_at

    def _clear_handoff_segment(self, first, second):
        """Check the walkable cells traversed between two calibrated positions."""
        if not self.walls_cache:
            return True
        fractions = {0.0, 1.0}
        for start, end in ((first.x, second.x), (first.y, second.y)):
            if start != end:
                for edge in range(int(min(start, end)) + 1, int(max(start, end)) + 1):
                    fraction = (edge - start) / (end - start)
                    if 0 < fraction < 1:
                        fractions.add(fraction)
        cuts = sorted(fractions)
        for begin, end in zip(cuts, cuts[1:]):
            middle = (begin + end) / 2
            x = int(first.x + (second.x - first.x) * middle)
            y = int(first.y + (second.y - first.y) * middle)
            if self.grid[y][x] == CellType.WALL.value:
                return False
        return True

    def _select_multi_observation(self):
        now = time.monotonic()
        metadata, active, started_at = self._camera_snapshot(now)
        frames = tuple(observation.frame for observation in active)
        sources = tuple(self._frame_source(frame) for frame in frames)
        coverage = np.zeros((self.height, self.width), dtype=bool) if active else None
        masks = {observation.frame.camera_id: observation.coverage for observation in active}
        detections, samples = {}, []
        for frame in frames:
            people = list(covered_people(frame.people, masks[frame.camera_id]))
            detections[frame.camera_id] = people
            stamp = frame.received_at if frame.capture_monotonic is None else min(frame.received_at, frame.capture_monotonic)
            samples.extend(
                TrackSample(frame.camera_id, namespaced_track_id(frame, person.track_id), person.x, person.y, stamp)
                for person in people if person.track_id is not None
            )

        def can_link(first, second, simultaneous):
            if simultaneous:
                first_mask, second_mask = masks.get(first.camera_id), masks.get(second.camera_id)
                if first_mask is None or second_mask is None:
                    return False
                if not (first_mask[int(second.y), int(second.x)] or second_mask[int(first.y), int(first.x)]):
                    return False
            return self._clear_handoff_segment(first, second)

        track_ids = self._venue_tracks.associate(samples, now, can_link=can_link)
        published_ids = set()
        self.real_agents = []
        rows = {row["camera_id"]: row for row in metadata["cameras"]}
        for observation in active:
            frame = observation.frame
            owned = observation.coverage & ~coverage
            coverage |= owned
            counted = 0
            for index, person in enumerate(covered_people(detections[frame.camera_id], owned)):
                track_id = (track_ids[namespaced_track_id(frame, person.track_id)]
                            if person.track_id is not None else None)
                if track_id is not None:
                    if track_id in published_ids:
                        continue
                    published_ids.add(track_id)
                counted += 1
                self.real_agents.append({
                    "x": person.x, "y": person.y, "track_id": track_id, "camera_id": frame.camera_id,
                    "camera_track_id": person.track_id,
                    "id": f"observed_{track_id}" if track_id is not None else
                    f"observed_untracked_{namespaced_track_id(frame, index)}",
                    "confidence": person.confidence, "class_id": 0,
                })
            rows[frame.camera_id].update(owned_cells=int(owned.sum()), observed_count=counted)
        arrival_time = None
        if frames:
            self._multi_camera_elapsed = max(self._multi_camera_elapsed,
                                             max(frame.captured_at for frame in frames) - started_at)
            arrival_time = self._multi_camera_elapsed
            metadata.update(coverage=coverage.tolist(), observed_count=len(self.real_agents))
        switched = (self._applied_source != sources or not np.array_equal(self._coverage, coverage)
                    or not self._observation_metadata["shadow_mode"])
        self._applied_source = sources
        self._applied_frame = frames
        self._coverage = coverage
        self._observation_metadata = metadata
        return switched, arrival_time

    def _reset_forecast(self):
        self.prediction_engine.reset_forecast()
        self.predictions = []
        self.forecast_source = None
        self.forecast_observation = None
            
    def update(self):
        """Main simulation tick."""
        if self._state_snapshot is None:
            self._read_snapshot()
        self.tick_count += 1
        # The clock advances by the world time this tick actually simulates.
        # sim_speed controls how often ticks run in wall-clock time, not how
        # much simulated time each one represents.
        self.sim_time += TICK_DURATION_SEC
        switched, observed_time = self._select_observation()
        if switched:
            if not self._camera_priority:
                self._last_observed_arrival_time = None
            self._reset_forecast()
            self.density_analyzer.density_history.clear()
            self.density_analyzer.active_alerts.clear()
            self.density_analyzer.alert_cooldown.clear()
            self._flow_cache = None
            if self.shadow_mode:
                self._diverts.clear()
                for gate in self.gate_objects:
                    self.autopilot.clear_pending(gate.gate_id)

        # 0. Ingress - queue and admit arrivals at each gate
        arrivals = 0
        measured = None
        if self.auto_ingress:
            if self.measured_arrivals is not None:
                measured = self._sample_measured_arrivals(observed_time)
            elif not self.shadow_mode:
                arrivals = self.arrival_model.draw_arrivals(self.sim_time, TICK_DURATION_SEC)
        # Always run the admit step: queued people keep entering even if new
        # arrivals are paused.
        self._admit_arrivals(arrivals, measured)

        # 1. Update positions using Social Force Model (resident across substeps on CUDA)
        self.sfm.step_substeps(
            self.agents, self.walls_cache, self.real_agents, substeps=self.physics_substeps
        )
        
        # 2. Check path progress and goals
        for agent in self.agents:
            if agent.status == "arrived":
                continue
                
            # Reached next path node?
            if agent.path:
                next_node = agent.path[0]
                dist_sq = (agent.pos.x - (next_node.x + 0.5))**2 + (agent.pos.y - (next_node.y + 0.5))**2
                if dist_sq < 0.5:
                    agent.path.pop(0)
                    
            # Reached ultimate goal?
            dist_to_goal = (agent.pos.x - (agent.goal.x + 0.5))**2 + (agent.pos.y - (agent.goal.y + 0.5))**2
            if dist_to_goal < 1.0:
                gx, gy = int(agent.goal.x), int(agent.goal.y)
                if 0 <= gy < self.height and 0 <= gx < self.width:
                    if self.grid[gy][gx] == CellType.CONCESSION.value:
                        # Visit concession then head to exit
                        agent.goal = self.rng.choice(self.exits)
                        start_int = Point(x=float(int(agent.pos.x)), y=float(int(agent.pos.y)))
                        goal_int = Point(x=float(int(agent.goal.x)), y=float(int(agent.goal.y)))
                        agent.path = a_star_search(self.grid, start_int, goal_int)
                        agent.rerouted = False
                    else:
                        agent.status = "arrived"
                else:
                    agent.status = "arrived"
                    
        # Remove arrived agents
        self.agents = [a for a in self.agents if a.status != "arrived"]
        
        # 3. Density analysis
        t_den0 = perf_counter()
        walkable = np.asarray(self.grid) != CellType.WALL.value
        raw_density = self.combined_density(walkable)
        local_density_grid, self.density_heatmap = self.density_analyzer.compute_local_and_heatmap(
            raw_density
        )
        self.flow_vectors = [
            {**vector, "source": "simulation"}
            for vector in self.density_analyzer.get_flow_vectors_for_viz(self.agents)
            if self._coverage is None or not self._coverage[vector["y"], vector["x"]]
        ]
        self.zone_densities = self.density_analyzer.classify_zones(
            raw_density, local_smoothed=local_density_grid
        )
        self.density_analyzer.update_history(
            raw_density, local_smoothed=local_density_grid
        )
        self._last_density_ms = (perf_counter() - t_den0) * 1000.0

        # 4. Detect bottlenecks & hazards
        self.hazard_zones = self.density_analyzer.detect_hazards(
            raw_density, local_smoothed=local_density_grid
        )
        self.bottlenecks = [
            Point(x=float(hz.cell_x), y=float(hz.cell_y)) 
            for hz in self.hazard_zones 
            if hz.severity in (AlertSeverity.CRITICAL, AlertSeverity.EMERGENCY)
        ]
        
        # 5. Generate alerts
        new_alerts = self.density_analyzer.generate_alerts(self.hazard_zones)
        self.alerts = new_alerts[:self.max_alerts]
        self.alert_history.extend(new_alerts)
        if len(self.alert_history) > 200:
            self.alert_history = self.alert_history[-200:]
        
        # 6. Dynamic rerouting
        self._handle_rerouting(raw_density)
        
        # 7. Auto gate actuation
        self.gate_advisories = self._auto_gate_control(raw_density)
        
        # 8. Update digital signage
        self._update_signage()
        
        # 9. Run prediction forecast periodically
        seeded = self._coverage is not None
        forecast_clock = observed_time if seeded else self.sim_time
        ingress_enabled = self.auto_ingress
        forecast_due = (switched or self.tick_count % self.prediction_interval == 0
                        or ingress_enabled != self._forecast_ingress_enabled)
        if seeded and forecast_clock - self.prediction_engine.forecast_made_at >= (
            self.prediction_interval * TICK_DURATION_SEC
        ):
            forecast_due = True
        allow_measured = seeded or not self.shadow_mode
        can_forecast = seeded or len(self.agents) > 5 or (
            self.measured_arrivals is not None and allow_measured
        )
        if forecast_due and can_forecast:
            self.predictions = self.prediction_engine.forecast(
                self.agents, self.grid, self.walls_cache,
                self.gates, self.exits,
                sim_time_sec=forecast_clock,
                initial_density=raw_density if seeded else None,
                arrival_start_sec=observed_time,
                allow_demo_arrivals=ingress_enabled and not self.shadow_mode,
                allow_measured_arrivals=allow_measured,
            )
            self.forecast_source = "simulation"
            self.forecast_observation = None
            if seeded:
                self.forecast_source = "observed" if self._coverage[walkable].all() else "mixed"
                self.forecast_observation = {
                    **{k: v for k, v in self._observation_metadata.items() if k != "coverage"},
                    "refresh_interval_sec": self.prediction_interval * TICK_DURATION_SEC,
                }
            if not self.predictions:
                self.forecast_source = None
                self.forecast_observation = None
        elif not can_forecast:
            self._reset_forecast()
        self._forecast_ingress_enabled = ingress_enabled

        # 10. Early warnings: zones the forecast expects to pile up in the next 15 minutes
        self.forecast_warnings = self._enrich_warnings(
            self.prediction_engine.early_warnings(
                raw_density, forecast_clock, walkable=walkable,
                local_smoothed=local_density_grid,
            )
        )

        # 11. Autopilot: apply recommendations nobody has acted on within the response window
        if not self.shadow_mode:
            self.autopilot.evaluate(self)

        # 12. Publish an immutable snapshot for the event loop to broadcast. Built
        # here, on the thread that owns the data, so no reader can observe a partly
        # updated crowd.
        self._publish_snapshot()

    def _sample_measured_arrivals(self, observed_time):
        """Advance measured ingress once per capture interval during an observed session."""
        if self.shadow_mode:
            start = self._last_observed_arrival_time
            self._last_observed_arrival_time = observed_time
            if start is None or observed_time is None or observed_time <= start:
                return {}
            duration = observed_time - start
        else:
            start = self.sim_time - TICK_DURATION_SEC
            duration = TICK_DURATION_SEC
        expected = self.measured_arrivals.expected_by_gate(start, duration)
        return {gate: int(self.arrival_model.rng.gen.poisson(count))
                for gate, count in expected.items() if count > 0}
    
    def _handle_rerouting(self, raw_density: np.ndarray):
        """Reroute agents whose paths intersect critical zones."""
        # Rebuild at most every REROUTE_COOLDOWN_TICKS. Between rebuilds every
        # agent reuses the same field, which is what removes the per-agent search.
        if self._flow_cache is None or self.tick_count % REROUTE_COOLDOWN_TICKS == 0:
            self._flow_cache = build_flow_field(self.grid, raw_density, self.exits)
        flow_next_step = self._flow_cache[1]
        if not self.bottlenecks:
            self.suggested_routes.clear()
            self.active_reroutes.clear()
            for agent in self.agents:
                agent.color = "#3b82f6"
                agent.rerouted = False
            return
        
        bottleneck_set = set()
        for p in self.bottlenecks:
            bottleneck_set.add((int(p.x), int(p.y)))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    bottleneck_set.add((int(p.x) + dx, int(p.y) + dy))
        
        reroute_count = 0
        self.active_reroutes.clear()
        if self.tick_count % 50 == 0:
            live = {a.id for a in self.agents}
            self._last_reroute = {i: t for i, t in self._last_reroute.items() if i in live}
        
        for agent in self.agents:
            if agent.status == "arrived":
                continue
            
            # Check if path goes through bottleneck
            path_through_bottleneck = False
            for p in agent.path[:15]:
                if (int(p.x), int(p.y)) in bottleneck_set:
                    path_through_bottleneck = True
                    break
            
            if path_through_bottleneck:
                # Skip agents re-routed recently, and cap the work done per tick
                if self.tick_count - self._last_reroute.get(agent.id, -10**9) < REROUTE_COOLDOWN_TICKS:
                    continue
                if reroute_count >= MAX_REROUTES_PER_TICK:
                    continue
                start_int = Point(x=float(int(agent.pos.x)), y=float(int(agent.pos.y)))
                
                # Use density-weighted pathfinding to find best alternative
                # Read the precomputed field: one shared computation for the whole venue
                # instead of up to four full A* searches per agent per tick.
                best_path = flow_path(flow_next_step, start_int, max_len=20)
                if best_path:
                        agent.path = best_path
                        agent.goal = best_path[-1]
                        self.suggested_routes[agent.id] = best_path
                        agent.color = "#f59e0b"  # Amber for rerouted
                        agent.rerouted = True
                        reroute_count += 1
                        self._last_reroute[agent.id] = self.tick_count
                        
                        # Record active reroute
                        if len(self.active_reroutes) < 10:
                            self.active_reroutes.append(RerouteRecommendation(
                                reroute_id=f"reroute_{agent.id}",
                                origin_zone=f"cell_{int(agent.pos.x)}_{int(agent.pos.y)}",
                                congested_zone=f"bottleneck_zone",
                                target_zone=f"cell_{int(agent.goal.x)}_{int(agent.goal.y)}",
                                path_polyline=best_path[:10],
                            ))
            elif not agent.rerouted:
                agent.color = "#3b82f6"
    
    def _auto_gate_control(self, raw_density: np.ndarray) -> List[dict]:
        """Assess downstream congestion. Apply changes only in the simulation."""
        density = local_density(raw_density)
        advisories = []
        for index, gate_state in enumerate(self.gate_objects):
            # Operator override wins: don't let auto-control undo a manual
            # Throttle/Close on the next tick. Manual "Open" hands control back.
            if str(gate_state.status).startswith("MANUAL_"):
                continue
            gx, gy = gate_state.position.x, gate_state.position.y
            i_x, i_y = self.venue.gates[index].inward if self.venue is not None else (1.0, 0.0)
            
            # Check density in downstream area (5-cell radius ahead of gate)
            max_downstream_density = 0.0
            peak_cell = None
            for dx in range(1, 8):
                for dy in range(-2, 3):
                    nx = round(gx + dx * i_x - dy * i_y)
                    ny = round(gy + dx * i_y + dy * i_x)
                    if (0 <= nx < self.width and 0 <= ny < self.height
                            and self.grid[ny][nx] != CellType.WALL.value
                            and density[ny, nx] > max_downstream_density):
                        max_downstream_density = density[ny, nx]
                        peak_cell = (nx, ny)
            
            # Auto-throttle logic
            if max_downstream_density > 3.5:
                action, rate, status = GateAction.THROTTLE_FLOW, 0.5, "THROTTLED"
            elif max_downstream_density > 2.0:
                action, rate, status = GateAction.THROTTLE_FLOW, 2.0, "RESTRICTED"
            else:
                action, rate, status = GateAction.OPEN_FULL, gate_state.throughput_per_sec, "OPEN"
            with self._observation_lock:
                if not self.shadow_mode:
                    gate_state.action = action
                    gate_state.target_rate_per_sec = rate
                    gate_state.status = status
                elif action != GateAction.OPEN_FULL:
                    advisories.append({
                        "gate_id": gate_state.gate_id, "action": action.value, "rate": rate,
                        "downstream_density": round(float(max_downstream_density), 2),
                        "source": self._source_for_cell(*peak_cell),
                        "shadow": True,
                    })
        return advisories
    
    def _update_signage(self):
        """Update digital signage based on current congestion state."""
        has_bottleneck = len(self.bottlenecks) > 0
        
        for sign in self.signs:
            if has_bottleneck:
                # Check if any bottleneck is near this sign's default direction
                sign.active = True
                # Simple logic: redirect traffic away from bottlenecks
                closest_bottleneck = None
                min_dist = float('inf')
                for bp in self.bottlenecks:
                    d = (sign.position.x - bp.x)**2 + (sign.position.y - bp.y)**2
                    if d < min_dist:
                        min_dist = d
                        closest_bottleneck = bp
                
                if closest_bottleneck and min_dist < 100:
                    # Redirect: if bottleneck is to the right, suggest going up/down
                    if closest_bottleneck.x > sign.position.x:
                        if closest_bottleneck.y > sign.position.y:
                            sign.direction = "UP"
                            sign.message = "↑ Divert: Use Upper Corridor"
                        else:
                            sign.direction = "DOWN"
                            sign.message = "↓ Divert: Use Lower Corridor"
                    else:
                        sign.direction = "RIGHT"
                        sign.message = "→ Continue: Path Clear"
            else:
                sign.active = False
                sign.message = "→ Normal Flow"
                
    def set_sim_speed(self, speed: float):
        """Set simulation speed multiplier."""
        with self._observation_lock:
            self.sim_speed = 1.0 if self.shadow_mode else max(0.0, min(10.0, speed))
    
    def actuate_gate(self, gate_id: str, action: str, rate: float = 3.5) -> bool:
        """Manually control a gate."""
        try:
            action = GateAction(action)
        except ValueError:
            return False
        with self._observation_lock:
            if self.shadow_mode or not isfinite(rate) or rate < 0:
                return False
            for gate in self.gate_objects:
                if gate.gate_id == gate_id:
                    gate.action = action
                    gate.target_rate_per_sec = rate
                    # Opening a gate hands control back to the simulation.
                    gate.status = "OPEN" if action == GateAction.OPEN_FULL else "MANUAL_" + action.value
                    return True
        return False
                
    # ─────────────────────────────────────────────
    # Recommendations, zone names and diverts
    # ─────────────────────────────────────────────

    @staticmethod
    def _gate_name(gate_id: str) -> str:
        return str(gate_id).replace("gate_", "Gate ")

    def zone_label(self, cell_x: int, cell_y: int) -> str:
        """Same naming the dashboard uses: nearest concession cell within 6 cells is 'Food Court N'."""
        if self._landmarks is None:
            self._landmarks, n = [], 0
            for y, row in enumerate(self.grid):
                for x, cell in enumerate(row):
                    if cell == "concession":
                        n += 1
                        self._landmarks.append((x, y, f"Food Court {n}"))
        best, best_d = None, float("inf")
        for x, y, label in self._landmarks:
            d = ((x - cell_x) ** 2 + (y - cell_y) ** 2) ** 0.5
            if d < best_d:
                best, best_d = label, d
        return best if best is not None and best_d <= 6 else f"Zone ({cell_x}, {cell_y})"

    def _enrich_warnings(self, warnings: List[dict]) -> List[dict]:
        """
        Attach the recommended divert to each early warning: the gate feeding the zone
        (nearest by position), the least-loaded open gate to send arrivals to instead,
        and how much inflow has to drop for the forecast peak to fall under the LoS-C
        ceiling. The dashboard button and Autopilot both use these exact values.
        """
        def open_gate(g):
            status = str(g.status)
            return g.action != GateAction.CLOSE and "THROTTL" not in status and "RESTRICT" not in status

        for w in warnings:
            origin = min(
                self.gate_objects,
                key=lambda g: (g.position.x - w["cell_x"]) ** 2 + (g.position.y - w["cell_y"]) ** 2,
                default=None,
            )
            if origin is not None and origin.action == GateAction.CLOSE:
                # Arrivals already bypass this gate. Selecting a different origin
                # would divert arrivals feeding a different part of the venue.
                origin = None
            candidates = [g for g in self.gate_objects
                          if origin is not None and g.gate_id != origin.gate_id and open_gate(g)]
            target = min(candidates, key=lambda g: (g.queue_length, -g.target_rate_per_sec), default=None)

            peak = w["peak_density"]
            pct = 0
            if peak > 1.08:
                pct = int((peak - 1.08) / peak * 100 + 0.5)
                pct = max(5, min(95, pct))

            # Exceedance probability: the share of forecast replicates in which this
            # cell reached the pile-up threshold within the horizon. The ensemble
            # computes it on every forecast, and until now nothing consumed it, so a
            # graded probability was being thrown away in favour of a single sample.
            p_exceed = 1.0
            pe = self.prediction_engine
            if pe.exceedance is not None:
                try:
                    p_exceed = float(pe.exceedance[int(w["cell_y"]), int(w["cell_x"])])
                except (IndexError, KeyError, TypeError, ValueError):
                    p_exceed = 1.0

            # Scale the recommended divert by how likely the breach actually is. A
            # 30%-likely pile-up should not attract the same intervention as a 90%
            # one; the previous formula came from a single deterministic sample and
            # treated every warning as equally certain.
            pct = int(round(pct * float(p_exceed)))
            pct = max(0, min(95, pct))

            w["p_exceed"] = None if self.shadow_mode else round(p_exceed, 3)
            w["warning_id"] = f"pileup_{w['cell_x']}_{w['cell_y']}"
            w["source"] = self._source_for_cell(w["cell_x"], w["cell_y"])
            w["forecast_source"] = self.forecast_source
            w["zone_label"] = self.zone_label(w["cell_x"], w["cell_y"])
            w["origin_gate"] = origin.gate_id if origin else None
            w["target_gate"] = target.gate_id if target else None
            w["divert_pct"] = pct if origin and target else 0
        return warnings

    def divert_gate(self, origin_id: str, target_id: str, pct, source: str = "operator",
                    context: dict = None) -> bool:
        """Send pct% of new arrivals bound for origin_id to target_id for DIVERT_DURATION_SEC."""
        try:
            pct = float(pct)
        except (TypeError, ValueError):
            return False
        if not isfinite(pct):
            return False
        pct = max(1.0, min(100.0, pct))
        with self._observation_lock:
            gates = {g.gate_id: g for g in self.gate_objects}
            origin, target = gates.get(origin_id), gates.get(target_id)
            if (self.shadow_mode or origin is None or target is None or origin is target
                    or origin.action == GateAction.CLOSE or target.action == GateAction.CLOSE):
                return False
            self._diverts[origin_id] = {
                "target": target_id,
                "pct": pct,
                "until": self.sim_time + DIVERT_DURATION_SEC,
                "source": source,
            }
        self.autopilot.clear_pending(origin_id)

        head = f"diverted {int(pct)}% of {self._gate_name(origin_id)} arrivals to {self._gate_name(target_id)}"
        if source == "autopilot" and context:
            eta = context.get("eta_sec", 0)
            when = "now" if eta <= 0 else (f"in {int(round(eta / 60))} min" if eta >= 60 else "in <1 min")
            message = (f"Autopilot {head}. {context.get('zone')} forecast LoS "
                       f"{'CRITICAL' if context.get('peak_density', 0) >= 3.5 else 'F'} "
                       f"({context.get('peak_density', 0):.1f} p/m²) {when}; "
                       f"no operator response for {context.get('waited_sec', 0)}s.")
        else:
            message = f"Operator {head}."
        self.autopilot.record(
            "divert", source, message, self.sim_time,
            {
                "origin": origin_id, "target": target_id, "pct": int(pct),
                "origin_queue": origin.queue_length, "target_queue": target.queue_length,
                **(context or {}),
            },
        )
        return True

    def _publish_snapshot(self):
        """Build the state and heatmap payloads once, then swap them in."""
        state = self._build_state()
        heatmap = self._build_heatmap()
        with self._state_lock:
            self._state_snapshot = state
            self._heatmap_snapshot = heatmap
            self._published_frame = self._applied_frame

    def _build_heatmap(self):
        return {
            "heatmap": self.density_heatmap,
            "flow_vectors": self.flow_vectors,
            "width": self.width,
            "height": self.height,
            "observation": self._observation_metadata,
        }

    def _read_snapshot(self):
        with self._state_lock:
            if self._state_snapshot is None:
                self._state_snapshot = self._build_state()
                self._heatmap_snapshot = self._build_heatmap()
            return self._state_snapshot, self._heatmap_snapshot, self._published_frame

    def get_snapshot_pair(self) -> tuple[dict, dict]:
        """Read state and heatmap from the same tick and apply one freshness check."""
        state, heatmap, frame = self._read_snapshot()
        metadata, invalid = self._snapshot_observation(state["observation"], frame)
        if not invalid and metadata is state["observation"]:
            return state, heatmap
        if not invalid:
            return {**state, "observation": metadata}, {**heatmap, "observation": metadata}
        unavailable_state = {
            **state, "observation": metadata, "real_agents": [], "zone_densities": [],
            "hazard_zones": [], "bottlenecks": [], "alerts": [], "predictions": [],
            "avg_density": None, "max_density": None, "forecast_warnings": [],
            "forecast_uncertainty": {"available": False}, "forecast_source": None,
            "forecast_observation": None, "gate_advisories": [], "active_diverts": [],
            "autopilot": {**state["autopilot"], "enabled": False, "pending": []},
        }
        unavailable_heatmap = {**heatmap, "heatmap": [], "flow_vectors": [], "observation": metadata}
        return unavailable_state, unavailable_heatmap

    def get_state(self) -> dict:
        return self.get_snapshot_pair()[0]

    def _build_state(self) -> dict:
        total_rerouted = sum(1 for a in self.agents if a.rerouted)
        densities = [zd.density for zd in self.zone_densities] if self.zone_densities else [0.0]
        
        state = SimulationState(
            agents=self.agents,
            real_agents=self.real_agents,
            bottlenecks=self.bottlenecks,
            suggested_routes=self.suggested_routes,
            zone_densities=self.zone_densities[:100],  # Cap payload
            hazard_zones=self.hazard_zones[:30],
            alerts=self.alerts[:20],
            gates=self.gate_objects,
            signs=self.signs,
            predictions=self.predictions[:10],
            total_agents=len(self.agents),
            total_rerouted=total_rerouted,
            avg_density=round(sum(densities) / max(len(densities), 1), 2),
            max_density=round(max(densities), 2) if densities else 0.0,
            sim_time_sec=round(self.sim_time, 1),
            sim_speed=self.sim_speed,
            clock_hour=round(self.arrival_model.hour_at(self.sim_time), 2),
            forecast_warnings=self.forecast_warnings,
            # Summary of the uncertainty map, so the dashboard can show how
            # confident the forecast is rather than implying certainty.
            forecast_uncertainty=self._uncertainty_summary(),
            autopilot=self.autopilot.status(),
            active_diverts=[
                {"origin": o, "target": d["target"], "pct": d["pct"],
                 "remaining_sec": round(max(0.0, d["until"] - self.sim_time), 1)}
                for o, d in self._diverts.items() if d["until"] > self.sim_time
            ],
        ).model_dump()
        if self.shadow_mode:
            state["autopilot"] = {**state["autopilot"], "enabled": False, "pending": []}
        for category in ("zone_densities", "hazard_zones"):
            for zone in state[category]:
                zone["source"] = self._source_for_cell(zone["cell_x"], zone["cell_y"])
        for alert in state["alerts"]:
            x, y = (int(n) for n in alert["zone_id"].split("_")[1:])
            alert["source"] = self._source_for_cell(x, y)
            if self.shadow_mode:
                alert["message"] = alert["message"].replace(" - rerouting active", "")
        return {
            **state,
            "tick_count": self.tick_count,
            "observation": self._observation_metadata,
            "forecast_source": self.forecast_source,
            "forecast_observation": self.forecast_observation,
            "gate_advisories": self.gate_advisories,
        }

    def _source_for_cell(self, x, y):
        if self._coverage is None:
            return "simulated"
        neighborhood = self._coverage[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
        if not neighborhood.any():
            return "simulated"
        cells = ((nx, ny) for ny in range(max(0, y - 1), min(self.height, y + 2))
                 for nx in range(max(0, x - 1), min(self.width, x + 2)))
        if all(self._coverage[ny, nx] or self.grid[ny][nx] == CellType.WALL.value
               for nx, ny in cells):
            return "observed"
        return "mixed"

    def _snapshot_observation(self, metadata, frame):
        """Expire published observations even when the simulation worker is busy."""
        if self._camera_priority:
            return self._snapshot_multi_observation(metadata, frame)
        if not self.shadow_mode:
            return metadata, False
        with self._observation_lock:
            current = self._observation
            coverage = self._observation_coverage
            available = self._observation_available
        now = time.monotonic()
        if frame is not None and self._frame_source(frame) == self._frame_source(current) and frame.coverage == current.coverage:
            age = frame.age(now)
            if available and age <= self._observation_max_age:
                return {**metadata, "age_sec": round(age, 3)}, False
        current_status = self._observation_status(current, coverage, available, now)
        if current_status["status"] == "fresh":
            if (metadata["status"] == "uncalibrated" and metadata["fallback_reason"] == "coverage_empty"
                    and frame is None and metadata["session_id"] == current.session_id
                    and metadata["sequence"] == current.sequence):
                return {**metadata, "age_sec": current_status["age_sec"]}, False
            current_status["status"] = "unavailable"
            current_status["fallback_reason"] = "awaiting_observation"
        return current_status, frame is not None or not metadata["shadow_mode"]

    def _snapshot_multi_observation(self, metadata, frames):
        now = time.monotonic()
        current, active, _ = self._camera_snapshot(now)
        if isinstance(frames, tuple) and frames and (
            tuple(self._frame_source(frame) for frame in frames) ==
            tuple(self._frame_source(observation.frame) for observation in active)
        ):
            ages = {frame.camera_id: frame.age(now) for frame in frames}
            if max(ages.values()) <= self._observation_max_age:
                published = {row["camera_id"]: row for row in metadata["cameras"]}
                cameras = [
                    {**published[row["camera_id"]], "age_sec": round(ages[row["camera_id"]], 3)}
                    if row["camera_id"] in ages else row for row in current["cameras"]
                ]
                return {**metadata, "age_sec": round(max(ages.values()), 3), "cameras": cameras}, False
        if current["status"] == "fresh":
            current.update(status="unavailable", fallback_reason="awaiting_observation")
        return current, bool(frames) or not metadata["shadow_mode"]

    def combined_density(self, walkable=None) -> np.ndarray:
        """Replace simulated occupancy inside the fresh, calibrated footprint."""
        field = self.density_analyzer.compute_raw_density(self.agents)
        if self._coverage is not None:
            field[self._coverage] = 0.0
            for det in self.real_agents:
                field[int(det["y"]), int(det["x"])] += 1.0
        if walkable is None:
            walkable = np.asarray(self.grid) != CellType.WALL.value
        field[~walkable] = 0.0
        return field

    def _uncertainty_summary(self) -> dict:
        """Headline numbers from the exceedance map, without shipping the full grid."""
        pe = self.prediction_engine
        if pe.exceedance is None:
            return {"available": False}
        exc = pe.exceedance
        sigma = pe.final_sigma
        return {
            "available": True,
            "replicates": int(pe.ensemble_replicates),
            "max_p_exceed": round(float(exc.max()), 3),
            "cells_above_50pct": int((exc >= 0.5).sum()),
            "cells_above_80pct": int((exc >= 0.8).sum()),
            "max_sigma": round(float(sigma.max()), 3) if sigma is not None else None,
        }

    def get_heatmap_data(self) -> dict:
        return self.get_snapshot_pair()[1]

    def device_status(self) -> dict:
        """Return simulation compute device, VRAM allocation, and step timings."""
        return sim_device_status(
            self.device,
            active_kernels=(
                "sfm_substeps",
                "density_grid",
                "flow_vectors",
                "local_density_batch",
            ),
            extra={
                "last_physics_ms": round(self.sfm.last_step_ms, 2),
                "last_density_ms": round(self._last_density_ms, 2),
                "gpu_agent_capacity": self.sfm._gpu_capacity,
                "active_agents": len(self.agents),
            },
        )
