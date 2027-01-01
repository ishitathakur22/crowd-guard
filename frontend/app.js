/* ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
   CROWD FLOW OPTIMISER — Multi-Layer Canvas Rendering Engine
   Features: Heatmap, Flow Vectors, Path Animations, Interpolation,
             Minimap, Tooltips, Zoom/Pan, Event Setup, Recommended Actions
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ */

// ═══════════════════════════════════════════════════════════════════
// STATE
// ═══════════════════════════════════════════════════════════════════

let ws;
let gridConfig = null;
let simulationState = null;
let heatmapData = null;
let prevAgentPositions = {};
let animationFrame = 0;
let observationClock = null;
let displayedObservationStatus = null;
let simulationControlsEnabled = null;

const CELL_SIZE = 20;
const INTERP_FACTOR = 0.18;

// Layer visibility
const layers = {
    heatmap: true,
    flow: true,
    paths: true,
    agents: true,
    labels: false,
};

// Zoom / Pan state
let zoomLevel = 1.0;
let panX = 0;
let panY = 0;
let isDragging = false;
let dragStartX = 0;
let dragStartY = 0;

// ═══════════════════════════════════════════════════════════════════
// DOM REFS
// ═══════════════════════════════════════════════════════════════════

const canvas = document.getElementById('venue-canvas');
const ctx = canvas.getContext('2d');
const minimapCanvas = document.getElementById('minimap-canvas');
const minimapCtx = minimapCanvas.getContext('2d');
const tooltip = document.getElementById('tooltip');

// Manual spawn controls (may be absent -> guarded below)
const btnSpawn = document.getElementById('btn-spawn');
const btnClear = document.getElementById('btn-clear');
const crowdSizeInput = document.getElementById('crowd-size');
const crowdSizeVal = document.getElementById('crowd-size-val');

const btnVisionStart = document.getElementById('btn-vision-start');
const btnVisionStop = document.getElementById('btn-vision-stop');
const visionStatus = document.getElementById('vision-status');
const cameraIdInput = document.getElementById('vision-camera-id');

const statAgents = document.getElementById('stat-agents');
const statRerouted = document.getElementById('stat-rerouted');
const statMaxDensity = document.getElementById('stat-max-density');
const statHazards = document.getElementById('stat-hazards');
const alertList = document.getElementById('alert-list');
const simClock = document.getElementById('sim-clock');       // top bar clock (T + hh:mm:ss)
const tickCounter = document.getElementById('tick-counter');
const avgDensityBadge = document.getElementById('avg-density');
const connectionDot = document.getElementById('connection-dot');
const connectionText = document.getElementById('connection-text');
const observationDetails = document.getElementById('observation-details');
const observationCameras = document.getElementById('observation-cameras');

const sourceLabels = Object.assign(Object.create(null), {
    camera: 'Camera',
    replay: 'Replay',
    http: 'External observations',
    observed: 'Observed',
    mixed: 'Mixed',
    simulated: 'Simulated',
    simulation: 'Simulated',
});

function updateObservationClock(observation) {
    if (observation?.status !== 'fresh' || !Number.isFinite(observation.age_sec)) {
        observationClock = null;
        return;
    }
    const frame = JSON.stringify([observation.source_id, observation.session_id, observation.sequence, observation.captured_at]);
    const now = performance.now();
    // Repeated snapshots can arrive over a healthy WebSocket after capture has stopped.
    const previousAge = observationClock?.frame === frame
        ? observationClock.age + (now - observationClock.received) / 1000
        : 0;
    observationClock = { frame, age: Math.max(observation.age_sec, previousAge), received: now };
}

function currentObservation() {
    if (!simulationState) return { status: 'unavailable', fallback_reason: 'awaiting_dashboard' };
    const observation = simulationState.observation || { status: 'simulation' };
    if (!observationClock || observation.status !== 'fresh') return observation;

    const age = observationClock.age + (performance.now() - observationClock.received) / 1000;
    const displayed = { ...observation, age_sec: age };
    if (Array.isArray(observation.cameras)) {
        const elapsed = Math.max(0, age - observation.age_sec);
        displayed.cameras = observation.cameras.map(camera => {
            if (camera.status !== 'fresh' || !Number.isFinite(camera.age_sec)) return camera;
            const cameraAge = camera.age_sec + elapsed;
            return { ...camera, age_sec: cameraAge, status: cameraAge > observation.max_age_sec ? 'stale' : 'fresh' };
        });
    }
    if (Number.isFinite(observation.max_age_sec) && age > observation.max_age_sec) {
        return { ...displayed, status: 'stale', coverage: null, observed_count: null, fallback_reason: 'frame_stale' };
    }
    return displayed;
}

function observationHasExpired(observation) {
    return simulationState?.observation?.status === 'fresh' && observation.status !== 'fresh';
}

function updateObservationUI(observation) {
    const status = observation.status;
    const cameras = observation.cameras || [];
    const source = sourceLabels[observation.source] || 'Observation';
    const fallback = {
        awaiting_dashboard: 'Waiting for dashboard data.',
        stream_unavailable: 'Observation stream unavailable. Map shows simulation.',
        awaiting_observation: 'Waiting for a calibrated frame. Map shows simulation.',
    };
    let details = fallback[observation.fallback_reason] || 'Map shows simulation.';

    if (status === 'fresh') {
        const age = Number.isFinite(observation.age_sec) ? ` · ${observation.age_sec.toFixed(1)}s old` : '';
        const count = observation.observed_count;
        const countText = Number.isFinite(count) ? `${count} people detected` : 'Occupancy pending';
        details = `${countText} in outlined coverage${age}. Other areas are simulated.`;
    } else if (status === 'uncalibrated') {
        details = observation.fallback_reason === 'coverage_empty'
            ? 'No measured floor coverage. Map shows simulation.'
            : 'Measured calibration and coverage are required. Map shows simulation.';
    } else if (status === 'stale') {
        const age = Number.isFinite(observation.age_sec) ? ` · ${observation.age_sec.toFixed(1)}s old` : '';
        details = `${source} data expired${age}. Map shows simulation.`;
    } else if (status === 'simulation') {
        details = 'Showing simulation. Camera occupancy is unknown.';
    }

    const labels = {
        fresh: cameras.length ? `${observation.active_camera_count}/${cameras.length} cameras live`
            : observation.source === 'camera' ? 'Camera live' : source,
        stale: 'Stale',
        unavailable: 'Unavailable',
        uncalibrated: 'Uncalibrated',
        simulation: 'Simulation',
    };
    if (displayedObservationStatus !== status || visionStatus.textContent !== labels[status]) {
        visionStatus.textContent = labels[status] || 'Unavailable';
        visionStatus.dataset.observationStatus = status;
    }
    observationDetails.textContent = details;
    observationCameras.hidden = !cameras.length;
    observationCameras.replaceChildren(...cameras.map(camera => {
        const row = document.createElement('li');
        row.dataset.status = camera.status;
        const name = document.createElement('span');
        const state = document.createElement('span');
        name.textContent = camera.camera_id;
        const stateLabel = {
            fresh: 'Live', stale: 'Stale', unavailable: camera.session_id ? 'Unavailable' : 'Waiting',
            uncalibrated: 'Uncalibrated',
        }[camera.status] || 'Unavailable';
        state.textContent = Number.isFinite(camera.age_sec) && ['fresh', 'stale'].includes(camera.status)
            ? `${stateLabel} · ${camera.age_sec.toFixed(1)} s` : stateLabel;
        row.append(name, state);
        if (camera.status === 'fresh' && camera.metric_depth) {
            const depth = document.createElement('small');
            depth.className = 'camera-depth-status';
            depth.textContent = publisherDepthSummary(camera.metric_depth);
            row.append(depth);
        }
        return row;
    }));
    displayedObservationStatus = status;
}

function metricDepthDeviceLabel(device) {
    if (device === 'cpu') return 'CPU';
    return typeof device === 'string' && /^cuda:\d+$/.test(device) ? `GPU ${device.split(':')[1]}` : '';
}

function publisherDepthSummary(depth) {
    const modes = { compare: 'Compare', screen: 'Screen', fuse: 'Fuse' };
    const states = { pending: 'Starting', ready: 'Ready', degraded: 'Using homography', unavailable: 'Unavailable' };
    const device = metricDepthDeviceLabel(depth.device);
    const summary = ['Depth'];
    if (Object.hasOwn(modes, depth.mode)) summary.push(modes[depth.mode]);
    if (device) summary.push(device);
    if (Object.hasOwn(states, depth.status)) summary.push(states[depth.status]);
    if (Number.isSafeInteger(depth.worker_restarts) && depth.worker_restarts > 0) {
        summary.push(`${depth.worker_restarts} ${depth.worker_restarts === 1 ? 'restart' : 'restarts'}`);
    }
    if (Number.isFinite(depth.worker_retry_in_sec) && depth.worker_retry_in_sec > 0) {
        summary.push(`retry in ${depth.worker_retry_in_sec.toFixed(1)} s`);
    }
    return summary.join(' · ');
}

// ═══════════════════════════════════════════════════════════════════
// COLOR UTILITIES
// ═══════════════════════════════════════════════════════════════════

function densityToColor(d, alpha = 1.0) {
    const lerp = (a, b, t) => Math.floor(a + (b - a) * t);

    if (d < 0.3) return `rgba(18, 51, 58, ${alpha * 0.35})`;

    if (d < 1.0) {
        const t = (d - 0.3) / 0.7;
        return `rgba(${lerp(18, 111, t)}, ${lerp(51, 154, t)}, ${lerp(58, 126, t)}, ${alpha * (0.35 + t * 0.15)})`;
    }
    if (d < 2.0) {
        const t = (d - 1.0) / 1.0;
        return `rgba(${lerp(111, 244, t)}, ${lerp(154, 213, t)}, ${lerp(126, 141, t)}, ${alpha * (0.50 + t * 0.15)})`;
    }
    if (d < 3.5) {
        const t = (d - 2.0) / 1.5;
        return `rgba(${lerp(244, 191, t)}, ${lerp(213, 35, t)}, ${lerp(141, 4, t)}, ${alpha * (0.65 + t * 0.20)})`;
    }
    return `rgba(141, 8, 1, ${alpha * 0.92})`;
}

function losToColor(los) {
    const map = {
        'A': '#22c55e', 'B': '#4ade80', 'C': '#facc15',
        'D': '#f97316', 'E': '#ef4444', 'F': '#dc2626', 'CRITICAL': '#991b1b'
    };
    return map[los] || '#64748b';
}

function getCellColor(type) {
    switch (type) {
        case 'wall': return '#334155';
        case 'gate': return '#10b981';
        case 'exit': return '#f59e0b';
        case 'concession': return '#8b5cf6';
        default: return '#0b1120';
    }
}

// ═══════════════════════════════════════════════════════════════════
// WEBSOCKET
// ═══════════════════════════════════════════════════════════════════

function initWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host || 'localhost:8001';
    const wsUrl = `${protocol}//${host}/ws`;

    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
        connectionDot.classList.remove('disconnected');
        connectionDot.parentElement.classList.add('live');
        connectionText.textContent = 'Connected';
        setGateFeedback('');
    };

    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);

        if (data.type === 'grid_config') {
            gridConfig = data;
            canvas.width = gridConfig.width * CELL_SIZE;
            canvas.height = gridConfig.height * CELL_SIZE;
            minimapCanvas.width = gridConfig.width * 4;
            minimapCanvas.height = gridConfig.height * 4;
            drawBaseLayer();
        } else if (data.type === 'state_update') {
            if (simulationState && simulationState.agents) {
                for (const a of simulationState.agents) {
                    prevAgentPositions[a.id] = { x: a.pos.x, y: a.pos.y };
                }
            }
            simulationState = data.state;
            heatmapData = data.heatmap;
            updateObservationClock(simulationState.observation);
            updateAllUI();
        } else if (data.type === 'vision_update') {
            updateVisionDashboard(data.data);
        } else if (data.type === 'gate_command_result') {
            handleGateCommandResult(data);
        }
    };

    ws.onclose = () => {
        connectionDot.classList.add('disconnected');
        connectionDot.parentElement.classList.remove('live');
        connectionText.textContent = 'Reconnecting…';
        clearDisconnectedState();
        setTimeout(initWebSocket, 2000);
    };

    ws.onerror = () => {
        connectionDot.classList.add('disconnected');
        connectionDot.parentElement.classList.remove('live');
        connectionText.textContent = 'Connection error';
        clearDisconnectedState();
    };
}

function sendCommand(cmd) {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(cmd));
        return true;
    }
    return false;
}

function clearDisconnectedState() {
    simulationState = null;
    heatmapData = null;
    observationClock = null;
    prevAgentPositions = {};
    tooltip.classList.remove('visible');
    pendingGateCommands.clear();
    setGateFeedback('Dashboard disconnected. Command confirmation is unavailable.');
    updateVisionDashboard({ mode: 'idle', detections: {} });
    updateAllUI();
}

setInterval(() => {
    const observation = currentObservation();
    if (observation.status !== displayedObservationStatus) {
        updateAllUI();
    } else if (observation.status === 'fresh' || observation.status === 'stale') {
        updateObservationUI(observation);
    }
}, 250);

// ═══════════════════════════════════════════════════════════════════
// RENDERING — Base Layer (Static: walls, gates, exits)
// ═══════════════════════════════════════════════════════════════════

let baseCanvas = null;

function drawBaseLayer() {
    if (!gridConfig) return;

    baseCanvas = document.createElement('canvas');
    baseCanvas.width = gridConfig.width * CELL_SIZE;
    baseCanvas.height = gridConfig.height * CELL_SIZE;
    const bCtx = baseCanvas.getContext('2d');

    for (let y = 0; y < gridConfig.height; y++) {
        for (let x = 0; x < gridConfig.width; x++) {
            const cell = gridConfig.grid[y][x];
            bCtx.fillStyle = getCellColor(cell);
            bCtx.fillRect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE);

            bCtx.strokeStyle = 'rgba(148, 163, 184, 0.04)';
            bCtx.lineWidth = 0.5;
            bCtx.strokeRect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE);
        }
    }

    for (let y = 0; y < gridConfig.height; y++) {
        for (let x = 0; x < gridConfig.width; x++) {
            const cell = gridConfig.grid[y][x];
            if (cell === 'gate' || cell === 'exit' || cell === 'concession') {
                bCtx.font = '600 7px Inter, sans-serif';
                bCtx.textAlign = 'center';
                bCtx.textBaseline = 'middle';
                const labels = { gate: 'G', exit: 'E', concession: 'C' };
                bCtx.fillStyle = 'rgba(255,255,255,0.8)';
                bCtx.fillText(labels[cell], x * CELL_SIZE + CELL_SIZE / 2, y * CELL_SIZE + CELL_SIZE / 2);
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// RENDERING — Heatmap Layer
// ═══════════════════════════════════════════════════════════════════

function drawHeatmapLayer() {
    if (!heatmapData || !heatmapData.heatmap) return;

    const hm = heatmapData.heatmap;
    for (let y = 0; y < hm.length; y++) {
        for (let x = 0; x < hm[y].length; x++) {
            const d = hm[y][x];
            if (d > 0.1) {
                ctx.fillStyle = densityToColor(d, 0.9);
                ctx.fillRect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE);
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// RENDERING — Flow Vector Layer
// ═══════════════════════════════════════════════════════════════════

function drawFlowVectors(coverage) {
    if (!heatmapData || !heatmapData.flow_vectors) return;

    const vectors = heatmapData.flow_vectors;
    ctx.lineWidth = 1.5;

    for (const v of vectors) {
        if (coverage?.[v.y]?.[v.x]) continue;
        const cx = v.x * CELL_SIZE + CELL_SIZE / 2;
        const cy = v.y * CELL_SIZE + CELL_SIZE / 2;
        const angle = Math.atan2(v.vy, v.vx);
        const len = Math.min(v.mag * 8, CELL_SIZE * 0.7);

        const ex = cx + Math.cos(angle) * len;
        const ey = cy + Math.sin(angle) * len;

        const alpha = Math.min(0.7, 0.2 + v.mag * 0.4);
        ctx.strokeStyle = `rgba(96, 165, 250, ${alpha})`;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(ex, ey);
        ctx.stroke();

        const headLen = 4;
        ctx.fillStyle = `rgba(96, 165, 250, ${alpha})`;
        ctx.beginPath();
        ctx.moveTo(ex, ey);
        ctx.lineTo(
            ex - headLen * Math.cos(angle - 0.5),
            ey - headLen * Math.sin(angle - 0.5)
        );
        ctx.lineTo(
            ex - headLen * Math.cos(angle + 0.5),
            ey - headLen * Math.sin(angle + 0.5)
        );
        ctx.closePath();
        ctx.fill();
    }
}

// ═══════════════════════════════════════════════════════════════════
// RENDERING — Path Layer (animated reroute polylines)
// ═══════════════════════════════════════════════════════════════════

function drawPathLayer() {
    if (!simulationState || !simulationState.suggested_routes) return;

    const routes = simulationState.suggested_routes;
    const dashOffset = -(animationFrame * 0.5) % 20;

    ctx.setLineDash([6, 4]);
    ctx.lineDashOffset = dashOffset;
    ctx.lineWidth = 2;
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.45)';

    const drawnPaths = new Set();

    for (const agentId in routes) {
        const path = routes[agentId];
        if (!path || path.length < 2) continue;

        const key = path.slice(0, 3).map(p => `${Math.round(p.x)},${Math.round(p.y)}`).join('|');
        if (drawnPaths.has(key)) continue;
        drawnPaths.add(key);

        ctx.beginPath();
        ctx.moveTo(path[0].x * CELL_SIZE + CELL_SIZE / 2, path[0].y * CELL_SIZE + CELL_SIZE / 2);
        for (let i = 1; i < path.length; i++) {
            ctx.lineTo(path[i].x * CELL_SIZE + CELL_SIZE / 2, path[i].y * CELL_SIZE + CELL_SIZE / 2);
        }
        ctx.stroke();
    }

    ctx.setLineDash([]);
}

// ═══════════════════════════════════════════════════════════════════
// RENDERING — Agent Layer (circles with velocity trails)
// ═══════════════════════════════════════════════════════════════════

function drawAgents(coverage) {
    if (!simulationState || !simulationState.agents) return;

    for (const agent of simulationState.agents) {
        if (coverage?.[Math.floor(agent.pos.y)]?.[Math.floor(agent.pos.x)]) continue;
        let renderX = agent.pos.x;
        let renderY = agent.pos.y;

        const prev = prevAgentPositions[agent.id];
        if (prev) {
            renderX = prev.x + (agent.pos.x - prev.x) * INTERP_FACTOR;
            renderY = prev.y + (agent.pos.y - prev.y) * INTERP_FACTOR;
            prevAgentPositions[agent.id] = { x: renderX, y: renderY };
        }

        if (coverage?.[Math.floor(renderY)]?.[Math.floor(renderX)]) continue;
        const px = renderX * CELL_SIZE;
        const py = renderY * CELL_SIZE;
        const radius = CELL_SIZE / 2.8;

        const speed = Math.sqrt(agent.vel.x ** 2 + agent.vel.y ** 2);
        if (speed > 0.2) {
            const trailLen = Math.min(speed * 4, 8);
            const angle = Math.atan2(-agent.vel.y, -agent.vel.x);
            ctx.beginPath();
            ctx.moveTo(px, py);
            ctx.lineTo(px + Math.cos(angle) * trailLen, py + Math.sin(angle) * trailLen);
            ctx.strokeStyle = agent.rerouted
                ? 'rgba(245, 158, 11, 0.3)'
                : 'rgba(59, 130, 246, 0.25)';
            ctx.lineWidth = 2;
            ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(px, py, radius, 0, Math.PI * 2);
        ctx.fillStyle = agent.color || '#3b82f6';
        ctx.fill();

        if (agent.rerouted) {
            ctx.beginPath();
            ctx.arc(px, py, radius + 2, 0, Math.PI * 2);
            ctx.strokeStyle = 'rgba(245, 158, 11, 0.4)';
            ctx.lineWidth = 1;
            ctx.stroke();
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// RENDERING — Labels Layer
// ═══════════════════════════════════════════════════════════════════

function drawObservationLayer(context, coverage, size, showPeople) {
    if (!coverage) return;

    context.fillStyle = 'rgba(45, 212, 191, 0.13)';
    context.strokeStyle = '#5eead4';
    context.lineWidth = size > 4 ? 1.5 : 0.8;
    context.beginPath();
    for (let y = 0; y < coverage.length; y++) {
        const row = coverage[y];
        for (let x = 0; x < row.length; x++) {
            if (!row[x]) continue;
            const left = x * size;
            const top = y * size;
            const right = left + size;
            const bottom = top + size;
            context.fillRect(left, top, size, size);
            if (!coverage[y - 1]?.[x]) {
                context.moveTo(left, top);
                context.lineTo(right, top);
            }
            if (!coverage[y + 1]?.[x]) {
                context.moveTo(left, bottom);
                context.lineTo(right, bottom);
            }
            if (!row[x - 1]) {
                context.moveTo(left, top);
                context.lineTo(left, bottom);
            }
            if (!row[x + 1]) {
                context.moveTo(right, top);
                context.lineTo(right, bottom);
            }
        }
    }
    context.stroke();

    if (!showPeople) return;
    context.fillStyle = '#f0abfc';
    for (const person of simulationState.real_agents || []) {
        if (!coverage[Math.floor(person.y)]?.[Math.floor(person.x)]) continue;
        context.beginPath();
        context.arc(person.x * size, person.y * size, size > 4 ? 4.5 : 1.5, 0, Math.PI * 2);
        context.fill();
        if (size > 4 && layers.labels && person.camera_id && person.track_id != null) {
            context.save();
            context.font = '600 9px Inter, sans-serif';
            context.textAlign = 'center';
            context.textBaseline = 'bottom';
            context.strokeStyle = '#0b1120';
            context.lineWidth = 2;
            const maxWidth = context.canvas.width - 4;
            const halfWidth = Math.min(context.measureText(person.track_id).width, maxWidth) / 2;
            const x = Math.max(halfWidth + 2, Math.min(person.x * size, context.canvas.width - halfWidth - 2));
            const markerY = person.y * size;
            const y = markerY < 18 ? Math.min(markerY + 16, context.canvas.height - 2) : markerY - 6;
            context.strokeText(person.track_id, x, y, maxWidth);
            context.fillText(person.track_id, x, y, maxWidth);
            context.restore();
        }
    }
}

function drawLabelsLayer() {
    if (!simulationState) return;

    ctx.font = '600 8px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    if (simulationState.hazard_zones) {
        for (const hz of simulationState.hazard_zones) {
            if (hz.severity === 'CRITICAL' || hz.severity === 'EMERGENCY') {
                const px = hz.cell_x * CELL_SIZE + CELL_SIZE / 2;
                const py = hz.cell_y * CELL_SIZE + CELL_SIZE / 2;
                ctx.fillStyle = 'rgba(220, 38, 38, 0.7)';
                ctx.font = '12px sans-serif';
                ctx.fillText('⚠', px, py - 2);
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// RENDERING — Minimap
// ═══════════════════════════════════════════════════════════════════

function drawMinimap(coverage, expiredObservation) {
    if (!gridConfig) return;

    const mCtx = minimapCtx;
    const scale = 4;

    mCtx.clearRect(0, 0, minimapCanvas.width, minimapCanvas.height);

    for (let y = 0; y < gridConfig.height; y++) {
        for (let x = 0; x < gridConfig.width; x++) {
            mCtx.fillStyle = getCellColor(gridConfig.grid[y][x]);
            mCtx.fillRect(x * scale, y * scale, scale, scale);
        }
    }

    if (!expiredObservation && heatmapData?.heatmap && layers.heatmap) {
        const hm = heatmapData.heatmap;
        for (let y = 0; y < hm.length; y++) {
            for (let x = 0; x < hm[y].length; x++) {
                if (hm[y][x] > 0.3) {
                    mCtx.fillStyle = densityToColor(hm[y][x], 0.7);
                    mCtx.fillRect(x * scale, y * scale, scale, scale);
                }
            }
        }
    }

    if (simulationState && simulationState.agents) {
        for (const agent of simulationState.agents) {
            if (coverage?.[Math.floor(agent.pos.y)]?.[Math.floor(agent.pos.x)]) continue;
            mCtx.fillStyle = agent.rerouted ? '#f59e0b' : '#60a5fa';
            mCtx.fillRect(
                Math.floor(agent.pos.x) * scale + 1,
                Math.floor(agent.pos.y) * scale + 1,
                2, 2
            );
        }
    }

    drawObservationLayer(mCtx, coverage, scale, true);
}

// ═══════════════════════════════════════════════════════════════════
// MAIN RENDER LOOP
// ═══════════════════════════════════════════════════════════════════

function draw() {
    if (!gridConfig) {
        requestAnimationFrame(draw);
        return;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    ctx.save();
    ctx.translate(panX, panY);
    ctx.scale(zoomLevel, zoomLevel);

    const observation = currentObservation();
    const coverage = observation.status === 'fresh' ? observation.coverage : null;
    const expiredObservation = observationHasExpired(observation);
    if (baseCanvas) ctx.drawImage(baseCanvas, 0, 0);
    if (layers.heatmap && !expiredObservation) drawHeatmapLayer();
    if (layers.flow && !expiredObservation) drawFlowVectors(coverage);
    if (layers.paths && !observation.shadow_mode) drawPathLayer();
    if (layers.agents) drawAgents(coverage);
    drawObservationLayer(ctx, coverage, CELL_SIZE, layers.agents);
    if (layers.paths || layers.agents) drawPilotModelLayer();
    if (layers.labels && !expiredObservation) drawLabelsLayer();
    if (!observation.shadow_mode) drawSignageOverlay();

    ctx.restore();

    drawMinimap(coverage, expiredObservation);

    const hasCritical = !expiredObservation && (simulationState?.hazard_zones || []).some(
        hz => hz.severity === 'CRITICAL' || hz.severity === 'EMERGENCY'
    );
    canvas.classList.toggle('critical-alert', hasCritical);

    animationFrame++;
    requestAnimationFrame(draw);
}

function drawSignageOverlay() {
    if (!simulationState || !simulationState.signs) return;
    const arrowMap = { RIGHT: '→', LEFT: '←', UP: '↑', DOWN: '↓', STRAIGHT: '→' };
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    for (const sign of simulationState.signs) {
        if (sign.active) {
            const px = sign.position.x * CELL_SIZE + CELL_SIZE / 2;
            const py = sign.position.y * CELL_SIZE + CELL_SIZE / 2;
            const pulse = 0.15 + 0.1 * Math.sin(animationFrame * 0.08);
            ctx.fillStyle = `rgba(245, 158, 11, ${pulse})`;
            const pad = 4;
            ctx.beginPath();
            ctx.roundRect(
                sign.position.x * CELL_SIZE - pad,
                sign.position.y * CELL_SIZE - pad,
                CELL_SIZE + pad * 2, CELL_SIZE + pad * 2, 4
            );
            ctx.fill();
            ctx.fillStyle = '#fbbf24';
            ctx.font = 'bold 14px sans-serif';
            ctx.fillText(arrowMap[sign.direction] || '◆', px, py);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// UI UPDATES
// ═══════════════════════════════════════════════════════════════════

function updateAllUI() {
    const s = simulationState || {};
    const observation = currentObservation();
    const expiredObservation = observationHasExpired(observation);
    const canShowDensity = Number.isFinite(s.max_density) && !expiredObservation;
    const hazards = canShowDensity ? (s.hazard_zones || []) : [];
    const forecast = !expiredObservation ? (s.predictions || []) : [];
    const forecastWarnings = forecast.length ? (s.forecast_warnings || []) : [];
    updateObservationUI(observation);

    // Stats
    const simulatedCount = observation.status === 'fresh' && Array.isArray(s.agents)
        ? s.agents.filter(({ pos }) => !observation.coverage?.[Math.floor(pos.y)]?.[Math.floor(pos.x)]).length
        : s.total_agents;
    statAgents.textContent = simulatedCount ?? '—';
    statRerouted.textContent = s.total_rerouted ?? '—';
    statMaxDensity.textContent = canShowDensity ? (s.max_density || 0).toFixed(1) : '—';
    statHazards.textContent = canShowDensity ? hazards.length : '—';

    const hasHazards = hazards.length > 0;
    document.getElementById('stat-card-bottleneck').classList.toggle('highlight', hasHazards);
    document.getElementById('stat-card-rerouted').classList.toggle('highlight', (s.total_rerouted || 0) > 0);

    // Sim clock (top bar)
    const totalSec = Math.floor(s.sim_time_sec || 0);
    const hrs = String(Math.floor(totalSec / 3600)).padStart(2, '0');
    const mins = String(Math.floor((totalSec % 3600) / 60)).padStart(2, '0');
    const secs = String(totalSec % 60).padStart(2, '0');
    simClock.textContent = `T + ${hrs}:${mins}:${secs}`;
    tickCounter.textContent = Number.isInteger(s.tick_count) ? `Tick ${s.tick_count}` : 'Tick —';

    // Average density badge
    avgDensityBadge.textContent = canShowDensity ? `Avg ${(s.avg_density || 0).toFixed(1)}` : 'Avg —';

    // Bottom bar
    document.getElementById('bottom-agents').textContent = simulatedCount ?? '—';
    document.getElementById('bottom-sim-time').textContent = `${totalSec}s`;
    document.getElementById('bottom-speed').textContent = `${s.sim_speed ?? 1}×`;

    updateDensityTable(canShowDensity ? (s.zone_densities || []) : []);
    const allowSimulationControls = Boolean(simulationState && !observation.shadow_mode);
    updateSimulationControls(allowSimulationControls, s.sim_speed);
    updateGateList(s.gates || [], !allowSimulationControls);
    updateAlerts(hazards, observation, canShowDensity);
    updatePredictionTimeline(forecast, s.forecast_source, s.forecast_observation);
    updateSignageList(observation.shadow_mode ? [] : (s.signs || []));
    updateRerouteList(observation.shadow_mode ? {} : (s.suggested_routes || {}), s.total_rerouted || 0);

    renderRecommendedActions(forecastWarnings, canShowDensity ? s.gate_advisories || [] : [], observation, forecast.length > 0);
    renderAutopilot(s);

    const esClock = document.getElementById('es-clock');
    if (esClock) esClock.textContent = hourLabel(s.clock_hour ?? 0);
}

function updateSimulationControls(enabled, speed) {
    const buttons = document.querySelectorAll('.speed-btn');
    if (simulationControlsEnabled !== enabled) {
        document.querySelectorAll('#panel-manual-spawn button, #panel-manual-spawn input, #event-setup-panel button, #event-setup-panel input')
            .forEach(control => { control.disabled = !enabled; });
        buttons.forEach(button => { button.disabled = !enabled; });
        simulationControlsEnabled = enabled;
        refreshIngressReadout();
    }
    buttons.forEach(button => {
        button.classList.toggle('active', speed === Number(button.dataset.speed));
    });
}

function updateDensityTable(zones) {
    const tbody = document.getElementById('density-tbody');
    if (!zones.length) {
        tbody.innerHTML = '<tr><td colspan="5" style="color: var(--text-dim); text-align: center; padding: 12px;">No density data</td></tr>';
        return;
    }

    const sorted = [...zones].sort((a, b) => b.density - a.density).slice(0, 15);

    tbody.innerHTML = sorted.map(z => {
        const trendIcon = z.trend === 'rising' ? '▲' : z.trend === 'falling' ? '▼' : '—';
        const trendClass = escapeHtml(z.trend);
        const los = escapeHtml(z.los_level);
        return `<tr>
            <td>(${Number(z.cell_x)},${Number(z.cell_y)})</td>
            <td>${Number(z.density).toFixed(1)}</td>
            <td><span class="los-badge ${los}">${los}</span></td>
            <td><span class="trend-indicator ${trendClass}">${trendIcon}</span></td>
            <td>${sourceLabels[z.source] || 'Simulated'}</td>
        </tr>`;
    }).join('');
}

let gateListHtml = '';

function updateGateList(gates, disabledControls) {
    const container = document.getElementById('gate-list');
    const disabled = disabledControls ? 'disabled' : '';
    const html = gates.map(g => {
        const status = String(g.status || '');
        const dotClass = status.includes('THROTTL') || status.includes('RESTRICT')
            ? 'throttled'
            : g.action === 'CLOSE' ? 'closed' : 'open';
        const q = Number(g.queue_length ?? 0);
        const wait = g.wait_time_sec ?? 0;
        const waitLabel = q === 0 ? '' : (g.action === 'CLOSE' ? 'closed' : formatWait(wait));
        return `<div class="gate-item">
            <div class="gate-info">
                <span class="gate-dot ${dotClass}"></span>
                <span>${escapeHtml(g.gate_id)}</span>
            </div>
            <span class="gate-queue ${q > 0 ? 'has-queue' : ''}" title="People waiting outside / estimated wait">${q} q${waitLabel ? ' · ' + waitLabel : ''}</span>
            <span class="gate-rate">${(g.action === 'CLOSE' ? 0 : Number(g.target_rate_per_sec ?? 0)).toFixed(1)}/s</span>
            <div class="gate-controls" data-gate="${escapeHtml(g.gate_id)}">
                <button class="gate-btn open-btn" data-gate-action="OPEN_FULL" title="Simulate opening gate" ${disabled}>●</button>
                <button class="gate-btn throttle-btn" data-gate-action="THROTTLE_FLOW" title="Simulate throttling gate" ${disabled}>◐</button>
                <button class="gate-btn close-btn" data-gate-action="CLOSE" title="Simulate closing gate" ${disabled}>○</button>
            </div>
        </div>`;
    }).join('');
    if (html !== gateListHtml) {
        container.innerHTML = html;
        gateListHtml = html;
    }
}

function formatWait(sec) {
    const rounded = Math.round(sec);
    if (rounded < 60) return `${rounded}s`;
    return `${Math.floor(rounded / 60)}m ${String(rounded % 60).padStart(2, '0')}s`;
}

function updateAlerts(hazards, observation, available) {
    const current = hazards.slice(0, 15);
    const count = document.getElementById('alert-count');
    const severities = ['WARNING', 'CRITICAL', 'EMERGENCY'];
    if (current.length) {
        alertList.innerHTML = current.map(h => {
            const severity = severities.includes(h.severity) ? h.severity : '';
            const source = sourceLabels[h.source] || 'Simulated';
            return `<li class="alert-item ${severity}">
                <span>${escapeHtml(h.zone_label || `Zone (${h.cell_x}, ${h.cell_y})`)} · LoS ${escapeHtml(h.fruin_los)}</span>
                <span class="alert-time">${source} · ${Number(h.current_density).toFixed(1)} p/m²</span>
            </li>`;
        }).join('');
        count.textContent = hazards.length;
        return;
    }

    const scope = observation.status === 'fresh' ? 'in the current snapshot' : 'in the simulation';
    const message = available ? `No hazard alerts ${scope}.` : 'Current hazard data unavailable.';
    alertList.innerHTML = `<li class="alert-item empty-alert">${message}</li>`;
    count.textContent = available ? '0' : '—';
}

function updatePredictionTimeline(predictions, source, seed) {
    const container = document.getElementById('prediction-timeline');
    const statusBadge = document.getElementById('prediction-status');
    const details = document.getElementById('forecast-details');

    if (!predictions.length) {
        container.innerHTML = '';
        details.textContent = 'Waiting for a forecast.';
        statusBadge.textContent = 'Unavailable';
        return;
    }

    const seedTime = seed?.captured_at;
    let seedLabel = '';
    if (Number.isFinite(seedTime)) {
        seedLabel = seed.source === 'replay'
            ? ` · Replay frame at ${formatWait(seedTime)}`
            : ` · Captured at ${new Date(seedTime * 1000).toLocaleTimeString()}`;
    }
    const lastOffset = predictions[predictions.length - 1].timestamp_offset_sec;
    statusBadge.textContent = sourceLabels[source] || 'Simulated';
    details.textContent = source === 'observed' || source === 'mixed'
        ? `Pilot model through +${formatWait(lastOffset)}${seedLabel}. Venue validation pending.`
        : `Simulation through +${formatWait(lastOffset)}.`;
    const maxPossibleDensity = 5.0;

    container.innerHTML = predictions.map(p => {
        const mins = Math.floor(p.timestamp_offset_sec / 60);
        const secs = Math.floor(p.timestamp_offset_sec % 60);
        const timeStr = `+${mins}:${String(secs).padStart(2, '0')}`;
        const fillPct = Math.min(100, (p.max_density / maxPossibleDensity) * 100);
        const color = densityToColor(p.max_density, 1.0);
        const densityColor = losToColor(
            p.max_density > 3.5 ? 'CRITICAL' :
            p.max_density > 2.17 ? 'F' :
            p.max_density > 1.54 ? 'E' :
            p.max_density > 1.08 ? 'D' : 'C'
        );

        return `<div class="prediction-item">
            <span class="prediction-time">${timeStr}</span>
            <div class="prediction-bar">
                <div class="prediction-fill" style="width: ${fillPct}%; background: ${color};"></div>
            </div>
            <span class="prediction-density" style="color: ${densityColor}">${p.max_density.toFixed(1)}</span>
        </div>`;
    }).join('');
}

function updateSignageList(signs) {
    const container = document.getElementById('sign-list');
    const arrowMap = { RIGHT: '→', LEFT: '←', UP: '↑', DOWN: '↓', STRAIGHT: '→' };
    container.innerHTML = signs.map(s => {
        return `<div class="sign-item ${s.active ? 'active' : ''}">
            <span class="sign-direction">${arrowMap[s.direction] || '◆'}</span>
            <span class="sign-message">${escapeHtml(s.message || 'Normal flow')}</span>
        </div>`;
    }).join('');
}

function updateRerouteList(routes, count) {
    const container = document.getElementById('reroute-list');
    document.getElementById('reroute-count').textContent = String(count);

    const routeKeys = Object.keys(routes).slice(0, 8);
    if (!routeKeys.length) {
        container.innerHTML = '<div style="font-size: 0.72rem; color: var(--text-dim); text-align: center; padding: 12px;">No active reroutes</div>';
        return;
    }

    container.innerHTML = routeKeys.map(id => {
        const path = routes[id];
        const len = path ? path.length : 0;
        const start = path && path[0] ? `(${Math.round(path[0].x)},${Math.round(path[0].y)})` : '?';
        const end = path && path[len - 1] ? `(${Math.round(path[len - 1].x)},${Math.round(path[len - 1].y)})` : '?';
        return `<div style="font-size: 0.72rem; padding: 5px 8px; background: var(--bg-card); border-radius: 4px; margin-bottom: 4px; display: flex; justify-content: space-between;">
            <span style="color: var(--severity-warning);">Agent #${escapeHtml(id)}</span>
            <span style="color: var(--text-tertiary);">${start} → ${end}</span>
        </div>`;
    }).join('');
}

// ═══════════════════════════════════════════════════════════════════
// FORECAST ADVISORIES
// ═══════════════════════════════════════════════════════════════════

let advisoriesHtml = '';

function gateLabel(id) {
    return String(id).replace('gate_', 'Gate ');
}

function renderRecommendedActions(warnings, gateAdvisories, observation, forecastAvailable) {
    const list = document.getElementById('ra-list');
    const count = document.getElementById('ra-count');
    const total = warnings.length + gateAdvisories.length;
    count.textContent = forecastAvailable || total > 0 ? total : '—';
    count.classList.toggle('zero', total === 0);

    const forecastCards = warnings.map(w => {
        const name = escapeHtml(w.zone_label || `Zone (${w.cell_x}, ${w.cell_y})`);
        const eta = w.current_breach ? 'Current pile-up' : `Forecast · ${formatWait(w.eta_sec)}`;
        const source = sourceLabels[w.source] || 'Simulated';
        const id = escapeHtml(w.warning_id || '');
        const peak = Number(w.peak_density).toFixed(1);
        const pct = Number(w.divert_pct);
        let action = '';
        if (w.origin_gate && w.target_gate && pct > 0) {
            const origin = escapeHtml(gateLabel(w.origin_gate));
            const target = escapeHtml(gateLabel(w.target_gate));
            action = `<div class="ra-body">Suggested diversion of ${pct}% from ${origin} to ${target}.</div>`;
            if (id && !observation.shadow_mode) {
                action += `<button class="ra-divert-btn" data-warning-id="${id}">Simulate diversion</button>`;
            }
        }
        return `<div class="ra-card warn">
            <div class="ra-top"><span class="ra-title">${name}</span><span class="ra-eta">${eta}</span></div>
            <div class="ra-meta">${source} · Peak ${peak} p/m²${id ? ` · ${id}` : ''}</div>
            ${action}
        </div>`;
    }).join('');
    const gateCards = gateAdvisories.map(advisory => {
        const gate = escapeHtml(gateLabel(advisory.gate_id));
        const action = advisory.action === 'CLOSE' ? 'Suggested closure' : 'Suggested throttle';
        const source = sourceLabels[advisory.source] || 'Simulated';
        return `<div class="ra-card warn">
            <div class="ra-top"><span class="ra-title">${gate}</span><span class="ra-eta">${action}</span></div>
            <div class="ra-meta">${source} · Downstream density ${Number(advisory.downstream_density).toFixed(1)} p/m²</div>
        </div>`;
    }).join('');
    const mode = observation.shadow_mode
        ? '<p class="panel-detail">Shadow mode. Review advisories with venue staff.</p>'
        : '';
    const emptyMessage = forecastAvailable ? 'No forecast advisories in the current model output.' : 'Forecast advisories unavailable.';
    const empty = warnings.length ? '' : `<div class="ra-empty">${emptyMessage}</div>`;
    const html = mode + gateCards + forecastCards + empty;
    if (html !== advisoriesHtml) {
        list.innerHTML = html;
        advisoriesHtml = html;
    }
}

const pendingGateCommands = new Map();
let gateRequestSequence = 0;

function setGateFeedback(message) {
    document.querySelectorAll('[data-gate-feedback]').forEach(el => {
        el.textContent = message;
    });
}

function requestGateCommand(command) {
    const requestId = String(++gateRequestSequence);
    if (!sendCommand({ ...command, request_id: requestId })) {
        setGateFeedback('Dashboard disconnected. Command could not be sent.');
        return;
    }

    pendingGateCommands.set(requestId, command);
    setGateFeedback('Waiting for server confirmation…');
    setTimeout(() => {
        if (pendingGateCommands.delete(requestId) && gateRequestSequence === Number(requestId)) {
            setGateFeedback('Server confirmation timed out.');
        }
    }, 5000);
}

function handleGateCommandResult(result) {
    const command = pendingGateCommands.get(result.request_id);
    if (!command || command.action !== result.action) return;
    pendingGateCommands.delete(result.request_id);
    if (gateRequestSequence !== Number(result.request_id)) return;

    if (result.status === 'applied') {
        setGateFeedback(command.action === 'divert_gate'
            ? `Simulation confirmed: ${result.pct ?? command.pct}% diversion to ${gateLabel(command.target_gate_id)}.`
            : `Simulation confirmed a gate change for ${gateLabel(command.gate_id)}.`);
    } else if (result.status === 'shadow') {
        setGateFeedback('Shadow mode blocked the gate change.');
    } else {
        setGateFeedback(typeof result.detail === 'string' ? result.detail : 'The server rejected the gate command.');
    }
}

document.getElementById('ra-list').addEventListener('click', event => {
    const button = event.target.closest('[data-warning-id]');
    if (!button) return;
    const warning = simulationState?.forecast_warnings?.find(w => w.warning_id === button.dataset.warningId);
    const observation = currentObservation();
    if (!warning || observationHasExpired(observation) || observation.shadow_mode) {
        setGateFeedback('This advisory is no longer available for simulation.');
        return;
    }
    requestGateCommand({
        action: 'divert_gate',
        warning_id: warning.warning_id,
        origin_gate_id: warning.origin_gate,
        target_gate_id: warning.target_gate,
        pct: warning.divert_pct,
    });
});

// ═══════════════════════════════════════════════════════════════════
// AUTOPILOT: status comes with every state update; the activity log is
// fetched only when the backend says it changed (log_seq).
// ═══════════════════════════════════════════════════════════════════

let _apLogSeq = null;
let _apLogHtml = null;

function escapeHtml(t) {
    return String(t).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function apPost(path, body) {
    return fetch(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body || {}),
    })
        .then(r => r.json())
        .then(d => { _apLogSeq = d.log_seq; renderApLog(d.log || [], d.ack_seq); })
        .catch(err => console.error('[Autopilot]', err));
}

function fetchApLog() {
    fetch('/api/autopilot')
        .then(r => r.json())
        .then(d => { _apLogSeq = d.log_seq; renderApLog(d.log || [], d.ack_seq); })
        .catch(() => {});
}

function renderApStatus(ap) {
    const toggle = document.getElementById('ap-toggle');
    const status = document.getElementById('ap-status');
    const wait = document.getElementById('ap-wait');
    const pendingEl = document.getElementById('ap-pending');
    const unseen = document.getElementById('ap-unseen');
    if (!toggle || !status) return;

    const shadow = currentObservation().shadow_mode;
    const active = ap?.enabled && !shadow;
    toggle.checked = Boolean(active);
    toggle.disabled = !ap || shadow;
    status.classList.toggle('on', Boolean(active));
    if (shadow) {
        status.textContent = 'Shadow mode. Automatic gate changes paused.';
    } else if (!ap) {
        status.textContent = 'Unavailable';
    } else if (active) {
        status.textContent = `Simulates diversions ${ap.wait_sec === 0 ? 'immediately' : `after ${ap.wait_sec}s without a response`}. `
            + `Acts within ${Math.round(ap.max_eta_sec / 60)} min of a predicted pile-up, up to ${ap.max_pct}%.`;
    } else {
        status.textContent = 'Off';
    }

    wait?.querySelectorAll('.ap-wait-btn').forEach(button => {
        button.classList.toggle('on', Number(button.dataset.wait) === ap?.wait_sec);
        button.disabled = !ap || shadow;
    });

    if (pendingEl) {
        const items = active ? (ap.pending || []) : [];
        pendingEl.innerHTML = items.map(p =>
            `<div class="ap-pending-item">🤖 ${escapeHtml(gateLabel(p.origin))} → ` +
            `${escapeHtml(gateLabel(p.target))} ` +
            `${Number(p.pct)}% (${escapeHtml(p.zone)}) in ${Number(p.seconds_left ?? 0)}s unless you act</div>`).join('');
    }

    if (unseen) {
        unseen.textContent = ap?.unseen || 0;
        unseen.classList.toggle('zero', !ap?.unseen);
    }
}

function renderApLog(log, ackSeq) {
    const el = document.getElementById('ap-log');
    if (!el) return;
    const html = !log.length
        ? '<div class="ap-empty">No activity yet.</div>'
        : log.map(e => {
            const cls = e.source === 'autopilot' ? 'auto' : e.source === 'operator' ? 'you' : '';
            const tag = e.source === 'autopilot' ? 'AUTO' : e.source === 'operator' ? 'YOU' : 'SYSTEM';
            const t = new Date(e.ts * 1000).toLocaleTimeString();
            const sim = Math.floor(e.sim_time_sec || 0);
            const simLabel = `T+${String(Math.floor(sim / 60)).padStart(2, '0')}:${String(sim % 60).padStart(2, '0')}`;
            return `<div class="ap-entry ${cls} ${e.id > ackSeq ? 'unseen' : ''}">
                <div class="ap-entry-meta"><span class="ap-tag">${tag}</span><span>${t} · ${simLabel}</span></div>
                ${escapeHtml(e.message)}
            </div>`;
        }).join('');
    if (html !== _apLogHtml) {          // don't reset the scroll position for nothing
        el.innerHTML = html;
        _apLogHtml = html;
    }
}

function renderAutopilot(s) {
    const ap = s.autopilot;
    renderApStatus(ap);
    if (!ap) return;
    if (ap.log_seq !== _apLogSeq) {     // something new was logged (or first load)
        _apLogSeq = ap.log_seq;
        fetchApLog();
    }
}

document.getElementById('ap-toggle')?.addEventListener('change', e => apPost('/api/autopilot', { enabled: e.target.checked }));
document.getElementById('ap-wait')?.addEventListener('click', e => {
    const btn = e.target.closest('.ap-wait-btn');
    if (btn) apPost('/api/autopilot', { wait_sec: Number(btn.dataset.wait) });
});
document.getElementById('ap-ack')?.addEventListener('click', () => apPost('/api/autopilot/ack'));

// ═══════════════════════════════════════════════════════════════════
// GATE CONTROL
// ═══════════════════════════════════════════════════════════════════

document.getElementById('gate-list').addEventListener('click', event => {
    const button = event.target.closest('[data-gate-action]');
    if (!button) return;
    const action = button.dataset.gateAction;
    requestGateCommand({
        action: 'gate_control',
        gate_id: button.closest('[data-gate]').dataset.gate,
        gate_action: action,
        rate: action === 'THROTTLE_FLOW' ? 1.0 : 3.5,
    });
});

// ═══════════════════════════════════════════════════════════════════
// CONTROLS (guarded: panel missing ho to crash nahi hoga)
// ═══════════════════════════════════════════════════════════════════

if (crowdSizeInput && crowdSizeVal) {
    crowdSizeInput.addEventListener('input', (e) => {
        crowdSizeVal.textContent = e.target.value;
    });
}

if (btnSpawn && crowdSizeInput) {
    btnSpawn.addEventListener('click', () => {
        sendCommand({ action: 'spawn', count: parseInt(crowdSizeInput.value, 10) });
    });
}

if (btnClear) {
    btnClear.addEventListener('click', () => {
        sendCommand({ action: 'clear' });
        prevAgentPositions = {};
    });
}

// Speed controls
document.querySelectorAll('.speed-btn').forEach(btn => {
    btn.addEventListener('click', async () => {
        const speed = Number(btn.dataset.speed);
        try {
            const response = await fetch('/simulation/speed', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ speed }),
            });
            const result = await response.json();
            if (response.ok && result.status === 'success' && simulationControlsEnabled) {
                updateSimulationControls(true, result.speed);
            }
        } catch (error) {
            console.error('Simulation speed could not be confirmed.', error);
        }
    });
});

// Layer toggles
document.querySelectorAll('.overlay-toggle').forEach(btn => {
    btn.addEventListener('click', () => {
        const layer = btn.dataset.layer;
        layers[layer] = !layers[layer];
        btn.classList.toggle('active', layers[layer]);
    });
});

// ═══════════════════════════════════════════════════════════════════
// ZOOM & PAN
// ═══════════════════════════════════════════════════════════════════

canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const zoomDelta = e.deltaY > 0 ? 0.9 : 1.1;
    const newZoom = Math.max(0.5, Math.min(3.0, zoomLevel * zoomDelta));

    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    panX = mx - (mx - panX) * (newZoom / zoomLevel);
    panY = my - (my - panY) * (newZoom / zoomLevel);
    zoomLevel = newZoom;
}, { passive: false });

canvas.addEventListener('mousedown', (e) => {
    if (e.button === 0) {
        isDragging = true;
        dragStartX = e.clientX - panX;
        dragStartY = e.clientY - panY;
        canvas.style.cursor = 'grabbing';
    }
});

canvas.addEventListener('mousemove', (e) => {
    if (isDragging) {
        panX = e.clientX - dragStartX;
        panY = e.clientY - dragStartY;
    }

    const observation = currentObservation();
    if (!heatmapData?.heatmap?.length || observationHasExpired(observation)) tooltip.classList.remove('visible');
    if (!observationHasExpired(observation) && gridConfig && heatmapData?.heatmap?.length) {
        const rect = canvas.getBoundingClientRect();
        const mx = ((e.clientX - rect.left) * canvas.width / rect.width - panX) / zoomLevel;
        const my = ((e.clientY - rect.top) * canvas.height / rect.height - panY) / zoomLevel;
        const cellX = Math.floor(mx / CELL_SIZE);
        const cellY = Math.floor(my / CELL_SIZE);

        if (cellX >= 0 && cellX < gridConfig.width && cellY >= 0 && cellY < gridConfig.height) {
            const density = heatmapData.heatmap[cellY] ? heatmapData.heatmap[cellY][cellX] || 0 : 0;
            const cellType = gridConfig.grid[cellY][cellX];
            const zone = simulationState?.zone_densities?.find(z => z.cell_x === cellX && z.cell_y === cellY);

            const covered = observation.status === 'fresh' && observation.coverage?.[cellY]?.[cellX];
            if (density > 0.1 || cellType !== 'empty' || covered) {
                const los = zone?.los_level;
                tooltip.innerHTML = `
                    <div class="tooltip-row"><span class="tooltip-label">Cell</span><span class="tooltip-value">(${cellX}, ${cellY})</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">Type</span><span class="tooltip-value">${escapeHtml(cellType)}</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">Cell source</span><span class="tooltip-value">${covered ? 'Observed' : 'Simulated'}</span></div>
                    <div class="tooltip-row"><span class="tooltip-label">Smoothed density</span><span class="tooltip-value">${density.toFixed(2)} p/m²</span></div>
                    ${los ? `<div class="tooltip-row"><span class="tooltip-label">LoS · ${sourceLabels[zone.source] || 'Simulated'}</span><span class="tooltip-value" style="color:${losToColor(los)}">${escapeHtml(los)}</span></div>` : ''}
                `;
                tooltip.style.left = (e.clientX + 12) + 'px';
                tooltip.style.top = (e.clientY + 12) + 'px';
                tooltip.classList.add('visible');
            } else {
                tooltip.classList.remove('visible');
            }
        } else {
            tooltip.classList.remove('visible');
        }
    }
});

canvas.addEventListener('mouseup', () => {
    isDragging = false;
    canvas.style.cursor = 'grab';
});

canvas.addEventListener('mouseleave', () => {
    isDragging = false;
    canvas.style.cursor = 'grab';
    tooltip.classList.remove('visible');
});

// ═══════════════════════════════════════════════════════════════════
// VISION PIPELINE CONTROLS
// ═══════════════════════════════════════════════════════════════════

const visionCommandStatus = document.getElementById('vision-command-status');
const crowdModelSelect = document.getElementById('vision-crowd-model');
const crowdModelNote = document.getElementById('vision-crowd-model-note');
let crowdModelState = null;

function renderCrowdModelStatus(info) {
    if (!info || !crowdModelSelect) return;
    crowdModelState = info;
    if (info.mode === 'default' || info.mode === 'crowdhuman') {
        crowdModelSelect.value = info.mode;
    }
    crowdModelSelect.disabled = Boolean(info.running || info.pilot_override);
    if (!crowdModelNote) return;
    if (info.pilot_override) {
        crowdModelNote.hidden = false;
        crowdModelNote.textContent = 'Pilot detection model override is active.';
        return;
    }
    const selected = (info.modes || []).find(item => item.mode === crowdModelSelect.value);
    if (!selected) {
        crowdModelNote.hidden = true;
        crowdModelNote.textContent = '';
        return;
    }
    crowdModelNote.hidden = false;
    if (!selected.verified) {
        crowdModelNote.textContent = selected.error || `${selected.filename} is unavailable.`;
    } else if (selected.non_commercial) {
        crowdModelNote.textContent = `${selected.architecture} · ${selected.image_size}px · max ${selected.max_det} · non-commercial (${selected.license}).`;
    } else {
        crowdModelNote.textContent = `${selected.architecture} · standard person detector.`;
    }
}

async function refreshCrowdModel() {
    if (!crowdModelSelect) return;
    try {
        const response = await fetch('/api/vision/crowd-model');
        if (!response.ok) return;
        const data = await response.json();
        if (data.status === 'disabled') return;
        renderCrowdModelStatus(data);
    } catch (error) {
        console.error('Crowd detector mode status unavailable', error);
    }
}

crowdModelSelect?.addEventListener('change', async () => {
    const mode = crowdModelSelect.value;
    crowdModelSelect.disabled = true;
    try {
        const response = await fetch('/api/vision/crowd-model', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode }),
        });
        const data = await response.json();
        if (!response.ok || data.status !== 'selected') {
            visionCommandStatus.textContent = typeof data.detail === 'string'
                ? data.detail : 'Could not change the crowd detector.';
            await refreshCrowdModel();
            return;
        }
        renderCrowdModelStatus(data);
        updateVisionDashboard({ model_manager: data.model_manager, crowd_model: data.mode });
        const selected = (data.modes || []).find(item => item.mode === data.mode);
        visionCommandStatus.textContent = selected
            ? `Crowd detector set to ${selected.label}.`
            : 'Crowd detector updated.';
    } catch (error) {
        visionCommandStatus.textContent = 'Could not change the crowd detector.';
        console.error(error);
        await refreshCrowdModel();
    }
});

function captureOptions(payload = {}) {
    const cameraId = cameraIdInput.value.trim();
    return {
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(cameraId ? { ...payload, camera_id: cameraId } : payload),
    };
}

async function runVisionCommand(path, options, accepted, successMessage) {
    try {
        const response = await fetch(path, { method: 'POST', ...options });
        const data = await response.json();
        if (!response.ok || !accepted.includes(data.status)) {
            if (data.metric_depth?.status === 'unavailable') {
                updateMetricDepthStatus(data.metric_depth);
                visionCommandStatus.textContent = 'Metric depth could not start. Check the pilot preflight.';
                return;
            }
            const detail = data.detail || data.message;
            visionCommandStatus.textContent = typeof detail === 'string' ? detail : 'Vision command was rejected.';
            return;
        }
        visionCommandStatus.textContent = successMessage;
    } catch (error) {
        visionCommandStatus.textContent = 'Vision command could not be confirmed.';
        console.error(error);
    }
}

btnVisionStart.addEventListener('click', async () => {
    btnVisionStart.disabled = true;
    visionCommandStatus.textContent = 'Starting camera…';
    await runVisionCommand('/api/vision/start', cameraIdInput.value.trim() ? captureOptions() : {}, [
        'started', 'already_running',
    ], 'Camera open. Waiting for a calibrated frame.');
    btnVisionStart.disabled = false;
});

btnVisionStop.addEventListener('click', () =>
    runVisionCommand('/api/vision/stop', {}, ['stopped'], 'Capture stopped.'));

// ═══════════════════════════════════════════════════════════════════
// VIDEO FILE PICKER & SCAN
// ═══════════════════════════════════════════════════════════════════

let selectedVideoPaths = [];
const videoFileList = document.getElementById('video-file-list');

function updateFileListUI() {
    if (!videoFileList) return;
    if (selectedVideoPaths.length === 0) {
        videoFileList.innerHTML = '<span style="color:var(--text-dim);">No files selected</span>';
        return;
    }
    let html = '';
    selectedVideoPaths.forEach((p, i) => {
        const name = p.split(/[\\/]/).pop();
        const isFolder = !name.includes('.');
        const icon = isFolder ? '📂' : '🎬';
        html += `<div style="display:flex;justify-content:space-between;align-items:center;padding:2px 0;border-bottom:1px solid rgba(255,255,255,0.04);">`;
        html += `<span style="color:var(--text-primary);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:200px;" title="${escapeHtml(p)}">${icon} ${escapeHtml(name)}</span>`;
        html += `<button type="button" data-remove-video="${i}" aria-label="Remove video path" style="color:var(--text-dim);background:none;border:0;cursor:pointer;padding:0 4px;">✕</button>`;
        html += `</div>`;
    });
    videoFileList.innerHTML = html;
}

videoFileList?.addEventListener('click', event => {
    const button = event.target.closest('button[data-remove-video]');
    if (!button) return;
    selectedVideoPaths.splice(Number(button.dataset.removeVideo), 1);
    updateFileListUI();
});

const btnPickFiles = document.getElementById('btn-pick-files');
if (btnPickFiles) {
    btnPickFiles.addEventListener('click', () => {
        btnPickFiles.textContent = '⏳ Opening...';
        fetch('/api/vision/pick-files', { method: 'POST' })
            .then(r => r.json())
            .then(data => {
                if (data.paths && data.paths.length > 0) {
                    data.paths.forEach(p => {
                        if (!selectedVideoPaths.includes(p)) selectedVideoPaths.push(p);
                    });
                    updateFileListUI();
                }
                btnPickFiles.textContent = '📁 PC Files';
            })
            .catch(err => {
                console.error(err);
                btnPickFiles.textContent = '📁 PC Files';
            });
    });
}

const btnPickFolder = document.getElementById('btn-pick-folder');
if (btnPickFolder) {
    btnPickFolder.addEventListener('click', () => {
        btnPickFolder.textContent = '⏳ Opening...';
        fetch('/api/vision/pick-folder', { method: 'POST' })
            .then(r => r.json())
            .then(data => {
                if (data.path) {
                    if (!selectedVideoPaths.includes(data.path)) selectedVideoPaths.push(data.path);
                    updateFileListUI();
                }
                btnPickFolder.textContent = '📂 PC Folder';
            })
            .catch(err => {
                console.error(err);
                btnPickFolder.textContent = '📂 PC Folder';
            });
    });
}

const btnClearFiles = document.getElementById('btn-clear-files');
if (btnClearFiles) {
    btnClearFiles.addEventListener('click', () => {
        selectedVideoPaths = [];
        updateFileListUI();
        const pathInput = document.getElementById('video-path-input');
        if (pathInput) pathInput.value = '';
    });
}

const uploadVideo = document.getElementById('upload-video');
const btnUploadVideo = document.getElementById('btn-upload-video');
btnUploadVideo?.addEventListener('click', () => uploadVideo.click());
uploadVideo?.addEventListener('change', async () => {
    const file = uploadVideo.files[0];
    uploadVideo.value = '';
    if (!file) return;
    if (!file.size || file.size > 512 * 1024 * 1024) {
        visionCommandStatus.textContent = 'Choose a non-empty video up to 512 MiB.';
        return;
    }
    const params = new URLSearchParams({ extension: file.name.slice(file.name.lastIndexOf('.')) });
    const cameraId = cameraIdInput.value.trim();
    if (cameraId) params.set('camera_id', cameraId);
    btnUploadVideo.disabled = true;
    visionCommandStatus.textContent = 'Uploading to the GPU PC…';
    try {
        await runVisionCommand(`/api/vision/upload?${params}`, {
            headers: { 'Content-Type': 'application/octet-stream' }, body: file,
        }, ['scanning'], '');
    } finally {
        btnUploadVideo.disabled = false;
    }
});

const btnScanVideo = document.getElementById('btn-scan-video');
const videoPathInput = document.getElementById('video-path-input');
function chosenVideoPaths() {
    const input = videoPathInput?.value.trim() || '';
    return [...new Set([...selectedVideoPaths, ...input.split(',').map(p => p.trim()).filter(Boolean)])];
}

if (btnScanVideo) {
    btnScanVideo.addEventListener('click', async () => {
        const allPaths = chosenVideoPaths();

        if (allPaths.length === 0) {
            alert('Please select video files or folders first.');
            return;
        }

        btnScanVideo.disabled = true;
        visionCommandStatus.textContent = 'Starting replay…';
        await runVisionCommand('/api/vision/scan-video', captureOptions({ paths: allPaths }),
            ['scanning'], '');
        btnScanVideo.disabled = false;
    });
}

const pilotControls = document.getElementById('pilot-model-controls');
const pilotSelection = document.getElementById('pilot-model-selection');
const pilotTasks = { detection: 'Detection', forecast: 'Movement', condition: 'Crowd conditions' };
const pilotRoute = '/api/vision/pilot-models';
let pilotVersions = [];
let pilotView = null;
let pilotReplaySeen = '';

async function refreshPilotModels() {
    if (!pilotControls) return;
    try {
        const response = await fetch(pilotRoute);
        if (!response.ok) return;
        const registry = await response.json();
        pilotControls.hidden = false;
        const digest = pilotSelection.value;
        pilotVersions = registry.versions;
        pilotSelection.replaceChildren();
        for (const version of pilotVersions) {
            const status = version.active ? ' · active' : version.replay ? ' · replayed' : '';
            const option = new Option(`${pilotTasks[version.task]} · ${version.version}${status}`, version.digest);
            pilotSelection.add(option);
        }
        if (pilotVersions.some(version => version.digest === digest)) pilotSelection.value = digest;
    } catch (error) {
        console.error('Pilot model registry unavailable', error);
    }
}

document.getElementById('pilot-model-refresh')?.addEventListener('click', refreshPilotModels);
document.getElementById('pilot-model-replay')?.addEventListener('click', async () => {
    const model = pilotVersions.find(version => version.digest === pilotSelection.value);
    const paths = chosenVideoPaths();
    if (!model || paths.length !== 1) {
        visionCommandStatus.textContent = 'Select one model version and one recording.';
        return;
    }
    pilotReplaySeen = '';
    await runVisionCommand('/api/vision/scan-video',
        captureOptions({ paths, pilot_versions: { [model.task]: model.version } }),
        ['scanning'], 'Replaying the selected model…');
});
for (const action of ['activate', 'rollback']) {
    document.getElementById(`pilot-model-${action}`)?.addEventListener('click', async () => {
        const model = pilotVersions.find(version => version.digest === pilotSelection.value);
        if (!model) return;
        const payload = action === 'activate'
            ? { task: model.task, version: model.version, digest: model.digest }
            : { task: model.task };
        await runVisionCommand(`${pilotRoute}/${action}`, captureOptions(payload), ['selected'],
            action === 'activate' ? 'Pilot model activated.' : 'Previous pilot model restored.');
        await refreshPilotModels();
        await refreshCrowdModel();
    });
}
refreshPilotModels();

function drawPilotModelLayer() {
    if (!pilotView) return;
    ctx.save();
    if (layers.paths) {
        ctx.strokeStyle = '#48bdd1';
        ctx.lineWidth = 1.5;
        for (const path of pilotView.paths) {
            ctx.beginPath();
            path.points.forEach(([x, y], index) => {
                if (index === 0) ctx.moveTo(x * CELL_SIZE, y * CELL_SIZE);
                else ctx.lineTo(x * CELL_SIZE, y * CELL_SIZE);
            });
            ctx.stroke();
        }
    }
    if (layers.agents && pilotView.source === 'replay') {
        ctx.fillStyle = '#48bdd1';
        for (const person of pilotView.people) {
            ctx.beginPath();
            ctx.arc(person.x * CELL_SIZE, person.y * CELL_SIZE, 2.5, 0, Math.PI * 2);
            ctx.fill();
        }
    }
    ctx.restore();
}

function updatePilotModelOutput(data) {
    pilotView = data.pilot_models || null;
    const output = document.getElementById('pilot-model-output');
    if (output) {
        output.hidden = !pilotView;
        const models = Object.entries(pilotView?.models || {})
            .map(([task, model]) => `${pilotTasks[task]} ${model.version}`);
        const formatTime = value => pilotView.source === 'replay'
            ? `${value.toFixed(1)} s` : new Date(value * 1000).toLocaleTimeString();
        const conditions = (pilotView?.conditions || []).flatMap(item =>
            item.labels.map(label => `${item.zone_id || 'Whole view'} · ${label.replaceAll('_', ' ')} (${formatTime(item.start_sec)}–${formatTime(item.end_sec)})`));
        if (pilotView?.detection_count != null) models.push(`${pilotView.detection_count} detected`);
        output.textContent = [...models, ...conditions].join(' | ');
    }
    const replay = data.pilot_replay;
    const key = replay ? JSON.stringify(replay) : '';
    if (key && key !== pilotReplaySeen) {
        pilotReplaySeen = key;
        visionCommandStatus.textContent = replay.status === 'completed' ? 'Model replay verified.' : replay.detail;
        if (replay.status === 'completed') refreshPilotModels();
    }
}

// ═══════════════════════════════════════════════════════════════════
// VISION DASHBOARD UPDATE
// ═══════════════════════════════════════════════════════════════════

function updateMetricDepthStatus(depth, captureSource) {
    const element = document.getElementById('vision-depth-status');
    if (!element) return;

    element.hidden = depth?.configured !== true || captureSource === 'replay' || depth.status === 'skipped_replay';
    if (element.hidden) {
        element.textContent = '';
        return;
    }

    const modes = { compare: 'Compare', screen: 'Screen', fuse: 'Fuse' };
    const states = {
        pending: 'Waiting for camera',
        ready: 'Waiting for a sample',
        degraded: depth.mode === 'compare' ? 'Comparison unavailable' : 'Using homography',
        unavailable: 'Unavailable',
    };
    const count = value => Number.isSafeInteger(value) && value >= 0 ? value : 0;
    const parts = ['Metric depth'];
    if (Object.hasOwn(modes, depth.mode)) parts.push(modes[depth.mode]);
    const device = metricDepthDeviceLabel(depth.device);
    if (device) parts.push(device);
    if (Number.isSafeInteger(depth.worker_restarts) && depth.worker_restarts > 0) {
        parts.push(`${depth.worker_restarts} worker restarts`);
    }

    const frames = count(depth.frames_sampled);
    if (depth.status !== 'ready' || frames === 0) {
        parts.push(Object.hasOwn(states, depth.status) ? states[depth.status] : 'Unavailable');
    }
    if (depth.status === 'ready' || depth.status === 'degraded') {
        if (frames > 0 && depth.mode === 'compare') {
            parts.push(`${count(depth.people_projected)} / ${count(depth.people_evaluated)} projected`);
            if (Number.isFinite(depth.mean_projected_shift_m) && depth.mean_projected_shift_m >= 0) {
                parts.push(`${depth.mean_projected_shift_m.toFixed(2)} m mean shift`);
            }
        }
        if (frames > 0 && depth.mode === 'fuse') parts.push(`${count(depth.people_fused)} fused`);
        if (frames > 0 && depth.mode !== 'compare') parts.push(`${count(depth.people_rejected)} excluded`);
        if (count(depth.people_fallback) > 0) parts.push(`${depth.people_fallback} fallbacks`);
        if (count(depth.frames_skipped_busy) > 0) parts.push(`${depth.frames_skipped_busy} busy skips`);
    }
    element.textContent = parts.join(' · ');
}

function updateVisionDashboard(data) {
    if (!data) return;
    updatePilotModelOutput(data);
    if (crowdModelSelect) {
        if (data.crowd_model === 'default' || data.crowd_model === 'crowdhuman') {
            crowdModelSelect.value = data.crowd_model;
        }
        const activeCapture = ['connecting', 'streaming', 'stopping'].includes(data.stream_status);
        const pilotDet = Boolean(pilotView?.models?.detection || crowdModelState?.pilot_override);
        crowdModelSelect.disabled = activeCapture || pilotDet;
    }

    const fpsEl = document.getElementById('vision-fps');
    const latencyEl = document.getElementById('vision-latency');
    const modeEl = document.getElementById('vision-mode');
    if (fpsEl) fpsEl.textContent = data.fps || '0';
    if (latencyEl) latencyEl.textContent = (data.latency_ms || 0) + 'ms';
    if (modeEl) modeEl.textContent = data.stream_status || data.mode || 'idle';

    const healthEl = document.getElementById('vision-capture-health');
    const health = data.capture_health;
    const replayStatus = document.getElementById('vision-replay-status');
    if (replayStatus) {
        let message = '';
        if (health?.source === 'replay' && data.stream_status !== 'stopped') {
            if (health.replay_error) message = health.replay_error;
            else if (data.stream_status === 'ended') message = `Replay complete. ${health.processed_frames} frames processed.`;
            else if (data.stream_status === 'connecting') message = 'Starting video analysis…';
            else if (data.stream_status === 'streaming') message = 'Analyzing video…';
        }
        if (replayStatus.textContent !== message) replayStatus.textContent = message;
        replayStatus.hidden = !message;
    }
    updateMetricDepthStatus(health?.metric_depth, health?.source);
    if (healthEl) {
        healthEl.hidden = !health?.source;
        if (health?.source) {
            document.getElementById('vision-frame-age').textContent = Number.isFinite(health.latest_frame_age_sec)
                ? `${health.latest_frame_age_sec.toFixed(1)} s ago` : '—';
            document.getElementById('vision-processing-p95').textContent = Number.isFinite(health.capture_to_observation_p95_ms)
                ? `${health.capture_to_observation_p95_ms.toFixed(1)} ms` : '—';
            document.getElementById('vision-processed-count').textContent = health.processed_frames;
            document.getElementById('vision-read-failures').textContent = health.read_failures;
            document.getElementById('vision-reconnects').textContent = `${health.reconnect_successes} / ${health.reconnect_attempts}`;
        }
    }

    const sceneEl = document.getElementById('vision-scene-description');
    const scene = data.vlm_analysis;
    if (sceneEl) {
        sceneEl.hidden = !scene?.summary;
        const elapsed = Math.floor(Math.max(0, Number(scene?.captured_at) || 0));
        const timestamp = scene?.source === 'replay'
            ? `${Math.floor(elapsed / 60)}:${String(elapsed % 60).padStart(2, '0')}`
            : new Date(scene?.captured_at * 1000).toLocaleTimeString();
        sceneEl.textContent = scene?.summary
            ? `Scene description (${timestamp}) ${scene.summary}`
            : '';
    }

    const detEl = document.getElementById('vision-detections');
    if (detEl && (data.detections || data.stream_status && data.stream_status !== 'streaming')) {
        let html = '';
        for (const [task, count] of Object.entries(data.detections || {})) {
            const colorMap = { crowd: '#3b82f6', traffic: '#f59e0b', anomaly: '#ef4444', flow: '#8b5cf6' };
            const color = Object.hasOwn(colorMap, task) ? colorMap[task] : '#64748b';
            html += `<div class="vision-det-row">`;
            const label = task === 'surveillance' ? 'Custom surveillance detector' : task;
            html += `<span class="vision-det-label" style="color:${color}">● ${escapeHtml(label)}</span>`;
            html += `<span class="vision-det-count">${Number(count)}</span></div>`;
        }
        if (health?.surveillance?.error) {
            html += `<div class="vision-det-row">Custom surveillance detector unavailable. ${escapeHtml(health.surveillance.error)}</div>`;
        }
        detEl.innerHTML = html || '<div style="color:var(--text-dim);font-size:0.72rem;">No detections</div>';
    }

    const progressEl = document.getElementById('vision-progress');
    if (progressEl && data.total_frames > 0) {
        const pct = Math.round((data.frame / data.total_frames) * 100);
        progressEl.style.width = pct + '%';
        progressEl.parentElement.style.display = 'block';
    } else if (progressEl) {
        progressEl.parentElement.style.display = data.mode === 'video' || data.mode === 'batch' ? 'block' : 'none';
    }

    const modelEl = document.getElementById('vision-model-status');
    const vramStatusEl = document.getElementById('vision-vram-status');

    if (data.model_manager) {
        const mm = data.model_manager;

        if (modelEl && mm.models) {
            let html = '';
            for (const [name, info] of Object.entries(mm.models)) {
                const icon = info.loaded ? '●' : '○';
                const color = info.loaded ? '#22c55e' : '#64748b';
                const title = info.loaded ? `${escapeHtml(info.device)} | VRAM: ${Number(info.vram_mb)} MB | Latency: ${Number(info.last_inference_ms)} ms` : 'Not loaded';
                html += `<span title="${title}" style="color:${color};margin-right:8px;font-size:0.7rem;cursor:help;">${icon} ${escapeHtml(name)}</span>`;
            }
            if (health?.scene_model) {
                const { loaded, device } = health.scene_model;
                html += `<span style="color:${loaded ? '#22c55e' : '#64748b'}">${loaded ? '●' : '○'} SmolVLM2 (${escapeHtml(device.toUpperCase())})</span>`;
            }
            modelEl.innerHTML = html;
        }

        if (vramStatusEl) {
            const spanEl = vramStatusEl.querySelector('span');
            const barEl = document.getElementById('vram-bar');

            if (mm.gpu_available) {
                spanEl.textContent = `Detectors (${mm.device}): ${mm.models_vram_mb} MB VRAM`;
                spanEl.title = `PyTorch allocation ${mm.used_vram_mb} MB / ${mm.total_vram_mb} MB. SmolVLM2 runs separately.`;
                const pct = Math.min(100, (mm.models_vram_mb / mm.total_vram_mb) * 100);
                if (barEl) {
                    barEl.style.width = pct + '%';
                    barEl.style.backgroundColor = pct > 90 ? 'var(--los-critical)' : pct > 75 ? 'var(--los-d)' : 'var(--accent-purple)';
                }
            } else {
                spanEl.textContent = 'YOLO device: CPU';
                spanEl.removeAttribute('title');
                if (barEl) barEl.style.width = '0%';
            }
        }
    }


}

// ═══════════════════════════════════════════════════════════════════
// EVENT SETUP — wires to /api/ingress
// ═══════════════════════════════════════════════════════════════════

const PRESETS = {
    weekday:  { archetype: 'gate',      attendance: 18000, start_hour: 8,  scale: 1.0, weekend: false },
    matchday: { archetype: 'concourse', attendance: 45000, start_hour: 16, scale: 1.5, weekend: false },
    sellout:  { archetype: 'concourse', attendance: 60000, start_hour: 17, scale: 2.0, weekend: false },
};

async function applyIngress(partial) {
    try {
        const res = await fetch('/api/ingress', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(partial),
        });
        const data = await res.json();
        refreshIngressReadout();
        return data;
    } catch (err) {
        console.error('[Event Setup] /api/ingress failed:', err);
    }
}

// GET /api/ingress shape: { enabled, config: {sensor_id, source, ...}, current_rate_per_hour, curve }
function updateIngressReadout(data) {
    const el = document.getElementById('es-readout');
    if (!el || !data) return;
    const cfg = data.config || {};
    if (cfg.profile_type === 'unavailable') {
        el.textContent = 'Measured arrival profile unavailable.';
        return;
    }
    const perHour = data.current_rate_per_hour ?? 0;
    const src = cfg.sensor_id ?? cfg.source ?? 'sensor data';
    const state = data.enabled === false ? ' · paused' : '';
    const profile = cfg.profile_type === 'measured_per_gate' ? 'Measured profile' : 'Simulation profile';
    el.textContent = `${profile} · ${Math.round(perHour).toLocaleString()} arrivals/hr · ${src}${state}`;
}

function refreshIngressReadout() {
    fetch('/api/ingress').then(r => r.json()).then(updateIngressReadout).catch(() => {});
}

function hourLabel(h) {
    const hh = Math.floor(h), mm = Math.round((h - hh) * 60);
    return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
}

function debounce(fn, ms) {
    let t;
    return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

function initEventSetup() {
    if (!document.getElementById('es-attendance')) return;

    document.querySelectorAll('.preset-btn').forEach(btn => {
        btn.addEventListener('click', async () => {
            document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const p = PRESETS[btn.dataset.preset];
            document.getElementById('es-attendance').value = p.attendance;
            document.getElementById('es-hour').value = p.start_hour;
            document.getElementById('es-scale').value = p.scale;
            document.getElementById('es-attendance-val').textContent = p.attendance.toLocaleString();
            document.getElementById('es-hour-val').textContent = hourLabel(p.start_hour);
            document.getElementById('es-scale-val').textContent = p.scale.toFixed(1) + '×';
            await applyIngress(p);
        });
    });

    const debounced = debounce(applyIngress, 250);

    document.getElementById('es-attendance').addEventListener('input', e => {
        document.getElementById('es-attendance-val').textContent = Number(e.target.value).toLocaleString();
        debounced({ attendance: Number(e.target.value) });
    });

    document.getElementById('es-hour').addEventListener('input', e => {
        document.getElementById('es-hour-val').textContent = hourLabel(Number(e.target.value));
        debounced({ start_hour: Number(e.target.value) });
    });

    document.getElementById('es-scale').addEventListener('input', e => {
        document.getElementById('es-scale-val').textContent = Number(e.target.value).toFixed(1) + '×';
        debounced({ scale: Number(e.target.value) });
    });

    document.querySelectorAll('.day-btn').forEach(btn => {
        btn.addEventListener('click', async () => {
            document.querySelectorAll('.day-btn').forEach(b => b.classList.remove('on'));
            btn.classList.add('on');
            await applyIngress({ weekend: btn.dataset.weekend === 'true' });
        });
    });

    let paused = false;
    document.getElementById('es-pause').addEventListener('click', async e => {
        paused = !paused;
        e.target.textContent = paused ? 'Resume arrivals' : 'Pause arrivals';
        await applyIngress({ enabled: !paused });
    });

    refreshIngressReadout();
    setInterval(refreshIngressReadout, 5000);  // rate follows the hourly curve as sim time advances
}

async function refreshSimDevice() {
    const labelEl = document.getElementById('sim-device-label');
    const barEl = document.getElementById('sim-vram-bar');
    if (!labelEl) return;
    try {
        const res = await fetch('/api/simulation/device');
        if (!res.ok) return;
        const info = await res.json();
        const isGpu = info.backend === 'pytorch_cuda' && info.vram_total_mb > 0;
        if (isGpu) {
            const gpuShort = (info.gpu_name || info.device || 'CUDA GPU')
                .replace(/^NVIDIA GeForce\s+/i, '')
                .replace(/\s+Laptop GPU$/i, '');
            const physMs = Number.isFinite(info.last_physics_ms) ? info.last_physics_ms.toFixed(1) : '0.0';
            labelEl.textContent = `${gpuShort} · VRAM ${Math.round(info.vram_reserved_mb)}/${Math.round(info.vram_total_mb)} MB · ${physMs}ms`;
            labelEl.title = `${info.gpu_name || info.device} | Allocated ${info.vram_allocated_mb} MB | Reserved ${info.vram_reserved_mb} MB | Density ${info.last_density_ms}ms | Kernels: ${(info.active_kernels || []).join(', ')}`;
            if (barEl) {
                const pct = Math.min(100, Math.max(2, Math.round((info.vram_reserved_mb / info.vram_total_mb) * 100)));
                barEl.style.width = `${pct}%`;
                barEl.style.backgroundColor = pct > 90 ? 'var(--los-critical)' : pct > 75 ? 'var(--los-d)' : 'var(--accent-cyan)';
            }
        } else {
            labelEl.textContent = `Compute: CPU (${info.device || 'cpu'})`;
            labelEl.title = 'PyTorch CUDA simulation inactive';
            if (barEl) barEl.style.width = '0%';
        }
    } catch (_err) {
        // Ignore transient poll errors while server restarts
    }
}

async function checkConfig() {
    try {
        const res = await fetch('/api/config');
        if (res.ok) {
            const cfg = await res.json();
            if (cfg.vision_enabled === false || cfg.vision_mode === 'external') {
                const pVision = document.getElementById('panel-vision');
                const pDetections = document.getElementById('panel-detections');
                if (pVision) pVision.style.display = 'none';
                if (pDetections) pDetections.style.display = 'none';
            } else {
                if (cfg.vision_mode === 'upload') {
                    for (const id of ['btn-vision-start', 'btn-pick-files', 'btn-pick-folder', 'btn-clear-files',
                        'btn-scan-video', 'video-path-input', 'video-file-list']) {
                        const localControl = document.getElementById(id);
                        if (localControl) localControl.style.display = 'none';
                    }
                }
                refreshCrowdModel();
            }
        }
    } catch (e) {
        // Ignore fetch errors, keep defaults
    }
}

// ═══════════════════════════════════════════════════════════════════
// INIT
// ═══════════════════════════════════════════════════════════════════

checkConfig();
refreshSimDevice();
setInterval(refreshSimDevice, 2000);
fetchApLog();
initEventSetup();
updateAllUI();
initWebSocket();
requestAnimationFrame(draw);
