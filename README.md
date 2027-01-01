# Crowd Guard

CrowdGuard simulates pedestrian movement and forecasts crowd density. A local shadow pilot can seed that forecast from one calibrated camera or replay and show where the dashboard has observation coverage.

**[Try Guest Mode](https://ishitathakur22.github.io/crowd-guard/)** · No sign-in required. Explore all 1,800 frames of the two-minute Shibuya Crossing analysis, jump between eight AI scene notes and try a separate Autopilot queue simulation. The replay shows anonymous positions and detection counts. It runs in your browser without the video file, live inference or Modal requests.

**[Open Admin Mode](https://aniketsidhu425--crowdguard-web.us-east.modal.run)** · Password required. Authorized operators can upload videos, run CPU inference and use the full simulation controls. Keep the tab open during analysis. Close all tabs afterward so Modal can scale down after 60 seconds of inactivity.

---

## Table of Contents

- [Architecture & Simulation Pipeline](#architecture--simulation-pipeline)
- [Features & Engine Highlights](#features--engine-highlights)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation & Setup](#installation--setup)
  - [Running the Server](#running-the-server)
  - [Environment Variables](#environment-variables)
- [Usage](#usage)
- [Testing & Benchmarks](#testing--benchmarks)
  - [Test Suite](#test-suite)
  - [Per-Stage Latency & CUDA GPU Benchmarks](#per-stage-latency--cuda-gpu-benchmarks)
  - [Trajectory Recording & Forecast Accuracy](#trajectory-recording--forecast-accuracy)
- [Private Windows deployment](#private-windows-deployment)
- [Modal deployment and access](docs/modal.md)
- [Guest Mode on GitHub Pages](#guest-mode-on-github-pages)
- [Project Structure](#project-structure)

---

## Architecture & Simulation Pipeline

Each engine tick (`TICK_DURATION_SEC = 0.5` s) is driven by a monotonic wall-clock deadline loop in `backend/main.py` and executed on a worker thread, publishing an immutable state and heatmap snapshot for WebSocket clients. When a CUDA GPU is available (`CROWD_SIM_DEVICE=auto`), Social Force physics substeps and spatial density convolutions execute resident in GPU VRAM, falling back transparently to NumPy CPU on headless hosts.

```mermaid
flowchart LR
    V["Calibrated camera or replay"] --> F["Current density field"]
    S["Simulated movement and arrivals"] --> F
    F --> P["Continuum forecast"]
    F --> U["Dashboard density and coverage"]
    P --> A["Forecast advisories"]
    P --> C["Demo Autopilot"]
```

---

## Features & Engine Highlights

### Vision & AI (Local)

- **Detection and tracking.** Switchable primary crowd detector (`POST /api/vision/crowd-model` or `CROWDGUARD_CROWD_MODEL`): YOLOv8n (`default`) or dense-crowd full-body YOLO26n-P2 (`crowdhuman`, `640×640`, `max_det=700`, non-commercial `CC BY-NC 4.0`) paired with ByteTrack produce pedestrian foot positions. The traffic worker (`yolov8s.pt`) contributes to the camera preview, and checkpoints are SHA-256 verified before load (`backend/model_checkpoints.py`). Calibrated observations carry capture time, camera ID, measured coverage, and calibration revision.
- **Optional metric depth.** A locally verified ONNX model compares depth-derived positions with homography for a calibrated camera. Shadow pilots can explicitly enable floor screening or position fusion. [Metric depth](docs/pilot-metric-depth.md)
- **Observed density.** Fresh camera counts replace simulated counts in covered cells. The dashboard identifies camera and replay data, partial coverage and fallback when observations expire.
- **Shadow pilot.** CrowdGuard publishes warnings and gate proposals for review. Camera-backed forecasts need independent venue measurements before operational use.

### Real-Time Physics, Density & Routing
- **GPU-Accelerated & Vectorised Social Force Model (`backend/physics.py`, `backend/sim_device.py`):** Evaluates Helbing & Molnar forces over agent states and obstacles within `INTERACTION_CUTOFF = 3.0` m (calibrated with `B = 0.10`, lifting mean crowd walking speed from `0.423 m/s` to `0.995 m/s`) and verified to `1e-5` relative tolerance against `backend/physics_scalar.py`. On CUDA (`CROWD_SIM_DEVICE=auto`), `step_substeps()` transfers once per tick, executes all integration substeps GPU-resident in `float64` with deterministic tiled reductions (`2.57×` physics speedup at `500` agents, `7.71×` at `2,000` agents on RTX 4050, bit-identical across runs), and falls back seamlessly to vectorised NumPy CPU when PyTorch/CUDA is absent.
- **Unified Local Density, CUDA Kernels & Telemetry (`backend/density.py`, `backend/main.py`):** Cell headcount scatter, average flow vectors, separable Gaussian heatmap smoothing, `local_density(field, radius=1)`, and batched forecast pooling `local_density_batch()` run deterministically on CUDA (`F.conv2d`) when enabled, keeping zone classification, hazard detection, and early warnings aligned in Fruin LoS A–F + Critical. Live device, kernel, and VRAM telemetry are served via `GET /api/simulation/device` and rendered in the **Crowd Metrics** panel.
- **Density-Weighted A\* & Cached Flow Fields (`backend/pathfinding.py`):** Routes agents around congestion using $W_e = L_e \cdot [1 + \alpha (\rho_e / \rho_{\text{critical}})^\beta]$ ($\alpha = 2.0$, $\beta = 4.0$, $\rho_{\text{critical}} = 3.5$ p/m²) plus cached multi-source exit potential flow fields (`591 ms` → `1.15 ms` cached per tick at 200 agents; `6.84 ms` rebuild once per `REROUTE_COOLDOWN_TICKS = 10`, capped at `MAX_REROUTES_PER_TICK = 40`).

### Forecasting, Reproducibility & Automation
- **15-Minute Continuum Forecasting (`backend/prediction.py`):** Uses a flux-conserving `continuum` advection model along an 8-connected exit potential with Weidmann speed-density scaling (`jam_density = 5.0` p/m², `PILEUP_DENSITY = 2.17` p/m²), cutting 15-min forecast cost from `~1,133 ms` to `181 ms` while eliminating particle deadlock; ETA maps and ensemble runs batch spatial pooling through `local_density_batch()` on CUDA when available. The legacy `particles` clone model remains selectable for benchmark comparisons.
- **Stochastic Poisson Arrivals (`backend/ingress.py`):** Injects future arrivals from measured pedestrian sensor curves (City of Melbourne CC BY 4.0 profiles for `gate`, `concourse`, and `food`) using a seeded Poisson process (measured variance/mean = `1.006`), enabling realistic arrival surges rather than zero-variance deterministic counts.
- **Autopilot & Gate Diverts (`backend/autopilot.py`):** Automatically diverts gate arrivals if an operator does not respond within a configurable real-time window, backed by strict guard rails—acts only on imminent pile-ups (`<= 300s` ETA) that are already busy (`>= 1.08` p/m², LoS D+), caps diverts at `70%` (`DIVERT_DURATION_SEC = 120s`), never stacks diverts or closes/throttles gates, resets to OFF on restart, and persists an activity log (`backend/data/autopilot_log.jsonl`, up to 200 entries).
- **Deterministic Seeded Engine (`backend/rng.py`):** Derives independent SHA-256 substreams (`sfm`, `predict`, `ingress`) from a single seed (`DEFAULT_SEED = 1337`, overridable via `CROWD_SEED`), making simulation runs and forecast accuracy checks reproducible.
- **Thread-Safe Snapshots & Monotonic Tick Clock (`backend/main.py`, `backend/simulation.py`):** Schedules ticks against an absolute `time.monotonic()` deadline (re-basing on overrun instead of firing catch-up bursts, bounded by `MIN_TICK_PERIOD_SEC = 0.002` s) and swaps immutable state/heatmap snapshots under `_state_lock` so WebSocket broadcasts never race with the simulation thread.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python 3.12+, FastAPI (`0.165.0`), Uvicorn (`0.54.0`), WebSockets (`17.4`), NumPy (`2.5.5`), Pydantic (`2.14.4`), optional native Rust kernels (`rust/crowdguard-sim`) |
| **Compute & AI / Vision** | PyTorch (`2.13.0`, CUDA 12.6 / CPU / MPS) for CUDA physics/density simulation and vision inference (`torchvision`, `ultralytics` `8.4.219`, YOLOv8n/s, optional YOLO26n-P2 CrowdHuman, `opencv-python`, `huggingface-hub`). The private Windows setup installs the CUDA build of `llama-cpp-python` for SmolVLM2. |
| **Vision Tracking** | ByteTrack (via Ultralytics `model.track()` with `lap==0.5.14`) |
| **Frontend** | Vanilla HTML/CSS/JS with Canvas API |
| **Testing & Benchmarks** | `pytest`, simulation replay fixtures, venue replay scoring, a per-stage latency profiler, and an ensemble evaluator |

---

## Getting Started

### Prerequisites

- **Python 3.12+**.
- **Edge vision**. Use CPU or an available accelerator. The Windows and Linux CUDA profiles require a driver compatible with CUDA 12.6.

### Installation & Setup

Run one setup profile from the repository root. The edge vision profiles also download the two detector checkpoints. Start with a fresh virtual environment if you switch profiles.

| Profile | Windows | macOS / Linux |
| --- | --- | --- |
| Simulation only | `.\setup.bat --simulation-only` | `./setup.sh` |
| Edge vision (CPU or Apple MPS) | `.\setup.bat --cpu` | `./setup.sh --vision` |
| Edge vision (CUDA 12.6) | `.\setup.bat --cuda` | `./setup.sh --cuda` on Linux |
| [Private GPU PC with scene descriptions](docs/windows-private.md) | `.\setup.bat --private` | Windows only |

The simulation profile uses `requirements-core.txt`. The edge profile adds `requirements.txt`. See the [deployment and edge pilot runbook](docs/edge-pilot.md) for the smoke test and pilot startup commands.

### Running the Server

The startup scripts serve the backend and dashboard together. The local dashboard loads YOLO models at startup when the selected vision device is CUDA. The Vision panel shows model VRAM separately from process allocation. Set `ENABLE_VISION=0` for the simulation-only profile. Use the loopback commands in the [runbook](docs/edge-pilot.md) for venue footage.

Setup verifies the published SHA-256 digests of the default YOLO checkpoints before use. Supply custom model checkpoints only from a trusted source. [Ultralytics release assets](https://github.com/ultralytics/assets/releases/expanded_assets/v8.4.0)

| Mode | Command | Host / Port | Notes |
| :--- | :--- | :--- | :--- |
| **Private Windows GPU** | `.\start-private.bat` | `127.0.0.1:8001` | Requires FFmpeg, CUDA detectors and CUDA SmolVLM2 |
| **Windows development** | `.\start.bat` | `127.0.0.1:8001` | Reloads on edits; auto-selects CUDA GPU when available |
| **Windows CPU mode** | `.\start-cpu.bat` | `127.0.0.1:8001` | Sets `CROWD_VISION_DEVICE=cpu` and `CROWD_SIM_DEVICE=cpu` |
| **macOS / Linux development** | `./start.sh` | `127.0.0.1:8001` | Reloads on edits |

Open the dashboard in your browser at:
```text
http://localhost:8001/static/index.html
```
`http://localhost:8001/` also opens the dashboard. (On hybrid-graphics Windows laptops, simulation physics and vision models run on the discrete NVIDIA GPU via CUDA automatically; to also move browser `<canvas>` rendering off the integrated GPU, assign your browser to *High performance* in **Windows Settings → System → Display → Graphics**.)

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ENABLE_VISION` | `1` | Set to `0`, `false`, or `no` to disable the YOLO vision stack (simulation-only mode). |
| `CROWDGUARD_CROWD_MODEL` | `default` | Primary crowd detector mode (`default` for `yolov8n.pt`, or `crowdhuman` for optional non-commercial YOLO26n-P2 CrowdHuman full-body weights downloaded via `python download_models.py --with-crowdhuman`). |
| `CROWD_VISION_DEVICE` | `auto` | Choose the first visible CUDA device when available, or CPU otherwise. Set `cpu` or a CUDA ordinal such as `cuda:1` to override YOLO placement. |
| `CROWD_SIM_DEVICE` | `auto` | Run Social Force physics, spatial density grids, and batch forecast smoothing on CUDA when available (`pytorch_cuda`), or fall back to CPU (`cpu`). |
| `CROWDGUARD_RUST_SIM_LIBRARY` | Unset | Optional path to the compiled native `crowdguard-sim` shared library for CPU local-density / flow-field acceleration (`docs/rust-simulation.md`). |
| `CROWD_SEED` | `1337` | Integer RNG seed controlling all derived simulation, physics, and ingress substreams. |
| `CROWDGUARD_PILOT` | `0` | Set to `1` for the observation-only venue pilot. |
| `CROWDGUARD_VISION_TOKEN` | Unset | Bearer token for external observation ingestion. Keep the value outside the repository. |
| `CROWDGUARD_ADVISORY_WEBHOOK_URL` | Unset | Approved destination for live or recorded shadow advisories when the relay is started with `--send`. [Advisory delivery](docs/pilot-alert-delivery.md) |
| `CROWDGUARD_LOG_SCENE_NOTES` | `0` | Set to `1` to save live SmolVLM2 notes in the local dashboard Activity log. [Scene notes](docs/pilot-scene-notes.md) |
| `CROWDGUARD_METRIC_DEPTH_CONFIG` | Unset | Path to the optional local, calibration-bound ONNX configuration for a shadow-pilot camera. [Metric depth](docs/pilot-metric-depth.md) |
| `CROWDGUARD_METRIC_DEPTH_MODE` | `compare` | Compare positions, screen off-floor detections, or fuse eligible depth positions. |
| `CROWDGUARD_METRIC_DEPTH_DEVICE` | `auto` | Select the fastest working depth provider for the configured model, or require `cpu` or `cuda:N`. |
| `CROWDGUARD_METRIC_DEPTH_TIMEOUT_SEC` | `0.15` | Inference deadline for screen or fuse, from 0.01 to 1 second. |
| `CROWDGUARD_CALIBRATION_PATH` | `backend/data/vision_calibration.json` | Location of the local calibration file. Set an approved path outside the checkout for a venue pilot. |
| `CROWDGUARD_CAMERA_REGISTRY` | Unset | Path to the priority-ordered calibrations for external multi-camera shadow mode. |
| `CROWD_VENUE_LAYOUT` | Unset | Path to the venue layout JSON. |
| `CROWD_GATE_ARRIVALS` | Unset | Path to the measured per-gate arrival profile JSON. |
| `CROWD_SFM_PROFILE` | Unset | Path to an explicitly selected physics fit report. |
| `PORT` | `8001` | HTTP/WebSocket port when running `python -m backend.main` (binds `0.0.0.0` if `PORT` is set, else `127.0.0.1`). |

---

## Usage

### 1. AI Vision Pipeline (Local Only)

Follow the [edge pilot runbook](docs/edge-pilot.md) to calibrate the camera. Use **Upload & scan from this device** for a browser recording up to 512 MiB or **PC Files** for clips on the server. Enter the calibrated camera ID to fuse observations from that camera. The status shows source, observation age and calibration coverage.

### 2. Simulation & Digital Twin
- Click **Spawn** to manually add synthetic agents to the simulation.
- Use the **speed controls** (`1×`, `2×`, `5×`, `10×`) to adjust simulation time.
- Toggle visualization layers (**Heatmap**, **Flow**, **Paths**, **Agents**, **Labels**).
- Configure **Expected crowd size**, **Doors open**, and **Surge intensity** in **Event Setup**—or pick a **Day type** preset (*Weekday commute* / *Match day* / *Sell-out surge*)—to control how heavily the venue fills up.
- Monitor density metrics, alerts, and 15-minute predictions in the sidebars.

### 3. Recommended Actions & Autopilot
- **Recommended Actions:** Lists zones the 15-minute forecast expects to hit critical density (soonest first), each with a one-click **Divert** button that reroutes a share of a congested gate's new arrivals to a less-loaded gate.
- **Autopilot:** Turn on **Autopilot** to apply that same divert automatically if nobody responds within a configurable window (`Now` / `15s` / `30s` / `60s` / `90s` / `2m`). It only acts on pile-ups that are both imminent and already busy right now, never closes or throttles a gate, and writes all actions to the **Activity Log** for review.

---

## Testing & Benchmarks

See the [benchmark history](benchmarks/README.md) for measurement methods, earlier results and corrected replay baselines.

### Test Suite

```cmd
.\.venv\Scripts\python.exe -m pytest tests -q
```

The suite covers engine behavior, snapshot concurrency, physics parity, observation coverage and forecast scoring. Selected checks are listed below.

| File | Guards |
| :--- | :--- |
| `test_reproducibility.py` | Same seed → bit-identical state; different seeds diverge |
| `test_physics_parity.py` | Vectorised SFM is a pure function and matches scalar reference to `1e-5` |
| `test_models.py` | No shared mutable default (e.g., per-instance `Agent.vel`) |
| `test_forecast.py` | Mass conservation, jam-density cap, snapshot counts, finiteness |
| `test_density.py` | Fruin boundaries, unified `local_density` measure, per-second rise-rate units |
| `test_pathfinding.py` | A\* wall avoidance, density weighting, strictly descending flow field |
| `test_ingress.py` | Poisson dispersion (`variance/mean`), rate integration, curve normalisation |
| `test_gates.py` | Admission budget, queue accounting, diverts, open-gate assignment |
| `test_snapshot_and_clock.py` | Concurrent snapshot reads are safe; tick period is independent of tick work |
| `test_vision_aggregator.py` | Detection IoU de-duplication, 4-point homography, out-of-plan handling |
| `test_exceedance.py` | Ensemble variance (`sigma > 0`), probability bounds, divert scaling, autopilot gating, and that the ensemble stays **off** until calibrated |
| `test_sim_gpu.py` | CUDA device resolution (`auto`/`cpu`/`cuda:N`), GPU-vs-CPU SFM & density parity (`float64`), same-seed CUDA determinism, VRAM allocation, and `/api/simulation/device` |
| `test_crowd_model_mode.py` | Primary crowd detector switching (`default` vs `crowdhuman`), SHA-256 verification, worker options, and UI mode lock during active capture |

### Per-Stage Latency & CUDA GPU Benchmarks

Profiles `density`, `physics`, `reroute`, `forecast`, `serialise`, `spawn`, and end-to-end `update()` across crowd sizes (writing `benchmarks/bench_baseline.json`):

```cmd
.\.venv\Scripts\python.exe scripts/bench.py --agents 50 200 500 1000
```

A tick represents `0.5` simulated seconds, so holding `1×` speed means finishing a tick within **500 ms** (`Headroom = 500 ms / tick`). Baseline CPU vectorised vs. original scalar reference:

| Agents | Tick (Before) | Tick (After) | Headroom |
| :--- | :--- | :--- | :--- |
| `50` | 65 ms | **8.3 ms** | 60.4× |
| `200` | 609 ms | **17.0 ms** | 29.4× |
| `500` | 2,051 ms | **57.0 ms** | 8.8× |
| `1,000` | 6,633 ms | **199.6 ms** | 2.5× |

Measured full `SimulationEngine.update()` ticks (`CPU` NumPy vs. `NVIDIA GeForce RTX 4050 Laptop GPU` CUDA):

| Agents | CPU Physics | GPU Physics | GPU Density | GPU Tick | VRAM Reserved | Physics Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `50` | 9.19 ms | 41.36 ms | 7.03 ms | 64.33 ms | 22.00 MB | 0.22× *(WDDM launch floor)* |
| `220` | 32.20 ms | 38.15 ms | 6.91 ms | 94.24 ms | 34.00 MB | 0.84× |
| `500` | 111.86 ms | **43.56 ms** | 9.58 ms | **95.29 ms** | 82.00 MB | **2.57×** |
| `1,000` | 357.97 ms | **110.88 ms** | 11.55 ms | **202.31 ms** | 144.00 MB | **3.23×** |
| `2,000` | 1,451.00 ms | **188.31 ms** | 15.61 ms | **389.29 ms** | 276.00 MB | **7.71×** |

### Trajectory Recording & Forecast Accuracy

Records a deterministic live trajectory (`default` or `surge` scenario) to `benchmarks/trajectory_<scenario>.npz` and evaluates `continuum` vs. `particles` across `MAE`, `busy MAE`, `corr`, `peak err`, and `lead time` against a **persistence baseline** ("density now, unchanged"):

```cmd
.\.venv\Scripts\python.exe scripts/record_trajectory.py --cuts 60 120 180 --horizon-minutes 15
.\.venv\Scripts\python.exe scripts/eval_forecast.py --scenario default --model continuum
```

The replay evaluator restores recorded geometry and cut times and compares each score with persistence. In the corrected synthetic hotspot replay, persistence scored lower busy-cell error than the continuum forecast. The [benchmark history](benchmarks/README.md) records the results and reproduction commands. Exceedance probabilities remain disabled by default pending calibration.

Use `scripts/fit_sfm.py` with measured pedestrian trajectories to test fitted movement on held-out scenes. The venue validation guide shows how to export calibrated tracks, compare headcounts and gate arrivals, and score camera-seeded forecasts against independent annotations. [Venue validation](docs/venue-validation.md)

---

## Guest Mode on GitHub Pages

In the repository, open **Settings → Pages → Build and deployment** and choose **GitHub Actions** as the source. Push to `main` or run **Actions → Publish guest demo → Run workflow** on `main`. The guest link becomes available after the first successful deployment. The workflow publishes only the five static files in `guest/`. It never deploys the admin application.

To preview locally, run `python -m http.server 8080 --bind 127.0.0.1 --directory guest` and open [the local guest page](http://127.0.0.1:8080/). Run `node --test tests/guest.test.cjs` for offline checks.

The source clip is identified by SHA-256 in `guest/replay.json`. Each frame contains a vehicle count and pedestrian foot positions scaled to 0–1000 along each image axis. Counts represent detections per frame, not unique visitors. `guest/scenes.json` contains the precomputed SmolVLM2 notes at 15-second intervals. The gate example illustrates queue balancing using synthetic arrivals and cannot operate the admin dashboard. To rebuild just the position data from the same clip, run `python scripts/build_guest.py path/to/clip.mp4` in the project vision environment with the default detector weights installed.

## Private Windows deployment

Run CrowdGuard on a Windows NVIDIA PC with `setup.bat --private` and `start-private.bat`. The [private deployment guide](docs/windows-private.md) covers installation, GPU checks, browser uploads and sharing results without remote access. Keep port 8001 on loopback.

[Automated checks](docs/ci.md) · [Simulation smoke test](docs/edge-pilot.md#simulation-only-release-check)

---

## Project Structure

```text
crowd-guard/
├── backend/
│   ├── autopilot.py          # Guard-railed auto-divert engine & JSONL activity log
│   ├── data/                 # Arrival profiles, autopilot log, vision calibration
│   ├── density.py            # Unified local_density() & GPU/CPU Fruin LoS classification
│   ├── ingress.py            # Measured arrival curves (Melbourne CC BY 4.0) + Poisson draws
│   ├── main.py               # FastAPI app, WebSocket hub, monotonic loop & device API
│   ├── model_checkpoints.py  # SHA-256 verification & detector mode specs (YOLOv8 / YOLO26n)
│   ├── models.py             # Pydantic schemas, agent profiles & gate state models
│   ├── pathfinding.py        # Density-weighted A* & cached exit flow fields
│   ├── physics.py            # GPU-resident CUDA & vectorised NumPy Social Force Model
│   ├── physics_scalar.py     # Scalar SFM reference implementation for parity tests
│   ├── prediction.py         # 15-min continuum advection & particle forecast models
│   ├── rng.py                # SHA-256 derived deterministic RNG substreams
│   ├── rust_sim.py           # Optional native crowdguard-sim shared library loader
│   ├── sim_device.py         # CROWD_SIM_DEVICE CUDA/CPU resolver & VRAM telemetry
│   ├── simulation.py         # Core simulation engine & thread-safe snapshot publisher
│   └── vision/               # YOLOv8/YOLO26n + ByteTrack, aggregator, model manager
├── frontend/                 # Dashboard UI (HTML/CSS/JS, Canvas + GPU/VRAM telemetry)
├── rust/crowdguard-sim/      # Optional native Rust density & flow-field crate
├── benchmarks/
│   ├── README.md             # Tracked: measured baselines, reverted experiments, method
│   └── *.json, *.npz         # Baselines and generated benchmark/trajectory outputs
├── scripts/
│   ├── bench.py              # Per-stage latency profiler across crowd sizes
│   ├── build_arrival_profiles.py  # Arrival curve builder from sensor data
│   ├── checks.py             # Engine verification checks
│   ├── eval_forecast.py      # Forecast accuracy scorer vs. persistence baseline
│   ├── eval_reliability.py   # Is p_exceed a calibrated probability? (ECE, Brier)
│   ├── record_trajectory.py  # Deterministic simulation trajectory recorder
│   ├── record_hotspot.py     # High-density recorder that reaches LoS E
│   ├── rust_sim_parity.py    # Native Rust kernel parity verification against Python
│   └── smoke_simulation.py   # Simulation smoke check (HTTP + WebSocket)
├── tests/                    # Python regression & CUDA GPU parity tests
├── weights/                  # Downloaded AI model weights (populated by download_models.py)
├── download_models.py        # Downloads YOLOv8n/s (+ optional YOLO26n CrowdHuman & SmolVLM2)
├── requirements.txt          # Pinned local dependencies (including vision/GPU stack)
├── requirements-core.txt     # Shared simulation dependencies
├── setup.bat / setup.sh      # Automated environment & model setup scripts
├── start-private.bat         # Private Windows GPU server
└── start.bat / start-cpu.bat / start.sh  # Server launchers (GPU / CPU / macOS-Linux)
```
