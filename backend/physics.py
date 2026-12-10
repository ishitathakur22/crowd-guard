"""
Social Force Model — vectorised physics over flat neighbour-pair arrays.

Implements Helbing & Molnar's Social Force Model with desire, exponential
repulsion, body compression, tangential friction, wall repulsion and boundary
containment. Force constants, caps and integration order are unchanged from the
scalar formulation.

Why this shape: the scalar version loops per agent and then per neighbour in
Python, doing small numpy operations on 2-element vectors, so it pays numpy call
overhead for every interaction. It measured 58 ms per substep at 200 agents, 344 ms
at 500 and 1 338 ms at 1 000 — the largest single cost in the tick, and the reason
the engine could not hold real time at its own default crowd size. Here the
neighbour list is built once per substep as an (src, dst) index pair array, and
each force term is one vectorised expression over it. Measured after the rewrite:
4.3 ms per substep at 200 agents, 77 ms at 1 000.

Truncation
----------
Both implementations drop interactions beyond `INTERACTION_CUTOFF` (3 m).
The vectorised summation uses a different order from the scalar reference,
so parity is checked to relative tolerance rather than bit-for-bit.

Determinism
-----------
Every quantity here is a pure function of the agent state. The one place the
scalar code drew randomness was separating two agents at exactly the same point;
that angle is now derived from the pair's indices, so the function is pure and two
runs of the same seed stay bit-identical.

That determinism depends on `Agent.vel` having a per-instance default. It once
defaulted to a shared `Point` instance, and mutating velocity in place — which
this implementation does — silently rewrote every agent's velocity at once.

B is the repulsion range in A*exp(-d/B), so a *wider* B makes repulsion reach
further and act on more neighbours, not less. An earlier version used B=0.3 in the
belief it gentled the falloff; summed over a crowd, braking dominated the desire
term and the simulated crowd walked at 0.42 m/s, a third of a real pedestrian's
1.3 m/s, so it jammed instead of flowing — only 37 of 150 agents reached an exit in
150 s. B=0.10 lifts the measured crowd speed to about 0.95 m/s with no wall
penetration. See `scripts/tune_sfm.py`.
"""

import numpy as np
from time import perf_counter
from typing import List, Tuple, Dict, Optional

from .models import Agent, Point, AGENT_PROFILES
from .physics_parameters import (
    DEFAULT_SFM, INTERACTION_CUTOFF, SFMParameters, angular_repulsion_weight,
)
from .rng import Rng
from .sim_device import get_torch, is_cuda_device, resolve_sim_device

#: Cell size for the neighbour search. At least the cutoff, so a 3x3 window of
#: cells always covers the full interaction radius.
CELL_SIZE = 3.0


class SpatialHash:
    """
    Spatial hash grid for neighbour queries.

    Retained for API compatibility. The force calculation builds its pair list with
    `_build_pairs`, which produces the same information as one flat array; this
    class is no longer on the hot path.
    """

    def __init__(self, cell_size: float = 3.0):
        self.cell_size = cell_size
        self.grid: Dict[Tuple[int, int], List[int]] = {}

    def clear(self):
        self.grid.clear()

    def insert(self, index: int, x: float, y: float):
        cx = int(x / self.cell_size)
        cy = int(y / self.cell_size)
        self.grid.setdefault((cx, cy), []).append(index)

    def query_neighbors(self, x: float, y: float) -> List[int]:
        """Return indices of all agents in the same or adjacent cells."""
        cx = int(x / self.cell_size)
        cy = int(y / self.cell_size)
        neighbors = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neighbors.extend(self.grid.get((cx + dx, cy + dy), ()))
        return neighbors


def _build_pairs(xy: np.ndarray, width: float, height: float):
    """
    Directed neighbour pairs (src, dst) using a uniform cell list.

    Agents are bucketed into cells, then for each of the nine neighbouring offsets
    the bucket ranges are located with `searchsorted` and expanded with `repeat`, so
    the whole search is a handful of vectorised operations regardless of crowd size.
    Out-of-range neighbour cells map to an index of -1, which resolves to an empty
    range instead of wrapping onto a real cell in the row above.
    """
    n = xy.shape[0]
    ncx = int(np.ceil(width / CELL_SIZE)) + 3
    ncy = int(np.ceil(height / CELL_SIZE)) + 3

    cx = np.clip(np.floor(xy[:, 0] / CELL_SIZE).astype(np.int64), 0, ncx - 1)
    cy = np.clip(np.floor(xy[:, 1] / CELL_SIZE).astype(np.int64), 0, ncy - 1)
    cell_ids = cy * ncx + cx

    order = np.argsort(cell_ids, kind="stable")
    sorted_ids = cell_ids[order]

    src_parts, dst_parts = [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            tcx = cx + dx
            tcy = cy + dy
            valid = (tcx >= 0) & (tcx < ncx) & (tcy >= 0) & (tcy < ncy)
            target = np.where(valid, tcy * ncx + tcx, -1)

            lo = np.searchsorted(sorted_ids, target, side="left")
            hi = np.searchsorted(sorted_ids, target, side="right")
            counts = np.where(valid, hi - lo, 0)
            total = int(counts.sum())
            if total == 0:
                continue

            src = np.repeat(np.arange(n), counts)
            starts = np.repeat(lo, counts)
            offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
            dst = order[starts + offsets]

            keep = src != dst
            if keep.any():
                src_parts.append(src[keep])
                dst_parts.append(dst[keep])

    if not src_parts:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(src_parts), np.concatenate(dst_parts)


class SocialForceModel:
    """Vectorised Social Force Model with optional CUDA GPU acceleration."""

    _GPU_TILE_SIZE = 512

    def __init__(self, dt: float = 0.1, tau: float | None = None,
                 grid_width: int = 40, grid_height: int = 30, rng: Rng = None,
                 *, parameters: SFMParameters = DEFAULT_SFM,
                 device: str | None = None):
        self.rng = rng or Rng()
        self.dt = dt
        self.tau = parameters.tau if tau is None else tau
        self.A = parameters.A
        self.B = parameters.B
        self.k = parameters.k
        self.kappa = parameters.kappa
        self.rear_force_weight = parameters.rear_force_weight

        self.grid_width = grid_width
        self.grid_height = grid_height

        self.device = resolve_sim_device(device)
        self.use_gpu = is_cuda_device(self.device)
        self.last_step_ms: float = 0.0

        self.spatial_hash = SpatialHash(cell_size=3.0)

        self._wall_set: set = set()
        self._wall_grid = None
        self._has_walls: bool = False
        self._wall_set_initialized = False

        # Persistent CUDA buffers to keep VRAM resident and avoid per-tick churn
        self._gpu_wall_grid = None
        self._gpu_wall_offsets_x = None
        self._gpu_wall_offsets_y = None
        self._gpu_pos_min = None
        self._gpu_pos_max = None
        self._gpu_f_stuck = None
        self._gpu_capacity: int = 0
        self._gpu_state = None  # (cap, 9): pos(2), vel(2), mass, radius, speed, target(2)
        self._gpu_max_speed = None
        self._gpu_forces = None
        if self.use_gpu:
            self._init_gpu_constants()
            self._ensure_gpu_capacity(512)

    def _init_gpu_constants(self) -> None:
        torch = get_torch()
        if not self.use_gpu or torch is None:
            return
        dev = torch.device(self.device)
        self._gpu_wall_offsets_x = torch.tensor([-1, 0, 1] * 3, dtype=torch.int64, device=dev)
        self._gpu_wall_offsets_y = torch.tensor(
            [-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=torch.int64, device=dev
        )
        self._gpu_pos_min = torch.tensor([0.1, 0.1], dtype=torch.float64, device=dev)
        self._gpu_pos_max = torch.tensor(
            [self.grid_width - 0.1, self.grid_height - 0.1],
            dtype=torch.float64,
            device=dev,
        )
        self._gpu_f_stuck = torch.tensor([500.0, 0.0], dtype=torch.float64, device=dev)

    def _ensure_gpu_capacity(self, count: int) -> None:
        torch = get_torch()
        if not self.use_gpu or torch is None:
            return
        if count <= self._gpu_capacity:
            return
        cap = max(512, 1 << (count - 1).bit_length())
        dev = torch.device(self.device)
        self._gpu_state = torch.empty((cap, 9), dtype=torch.float64, device=dev)
        self._gpu_max_speed = torch.empty((cap,), dtype=torch.float64, device=dev)
        self._gpu_forces = torch.empty((cap, 2), dtype=torch.float64, device=dev)
        self._gpu_capacity = cap

    # ── wall grid ─────────────────────────────────────────────────

    def _ensure_wall_grid(self, walls):
        if self._wall_set_initialized and self._wall_set == set(walls):
            return
        self._wall_set = set(walls)
        grid = np.zeros((self.grid_height, self.grid_width), dtype=bool)
        for wx, wy in walls:
            if 0 <= wy < self.grid_height and 0 <= wx < self.grid_width:
                grid[wy, wx] = True
        self._wall_grid = grid
        self._has_walls = bool(grid.any())
        self._wall_set_initialized = True
        if self.use_gpu:
            torch = get_torch()
            if torch is not None:
                self._gpu_wall_grid = torch.from_numpy(grid).to(self.device)

    @staticmethod
    def _extract_agent_arrays(agents: List[Agent], include_targets: bool = True):
        """Pack agent fields into contiguous NumPy arrays once per step/tick."""
        pos = np.array([[a.pos.x, a.pos.y] for a in agents], dtype=np.float64)
        vel = np.array([[a.vel.x, a.vel.y] for a in agents], dtype=np.float64)
        mass = np.array([a.mass for a in agents], dtype=np.float64)
        radius = np.array([a.radius for a in agents], dtype=np.float64)
        speed = np.array([a.desired_speed for a in agents], dtype=np.float64)
        active = np.array([a.status != "arrived" for a in agents], dtype=bool)
        if not include_targets:
            return pos, vel, mass, radius, speed, active, None
        target = np.array([
            [(a.path[0].x + 0.5), (a.path[0].y + 0.5)] if a.path
            else [(a.goal.x + 0.5), (a.goal.y + 0.5)]
            for a in agents
        ], dtype=np.float64).reshape(-1, 2)
        return pos, vel, mass, radius, speed, active, target

    # ── forces ────────────────────────────────────────────────────

    def calculate_forces(self, agents: List[Agent], walls: List[Tuple[int, int]],
                         real_agents: List[Dict] = None) -> np.ndarray:
        n = len(agents)
        forces = np.zeros((n, 2), dtype=np.float64)
        if n == 0:
            return forces

        self._ensure_wall_grid(walls)

        pos, vel, mass, radius, speed, active, target = self._extract_agent_arrays(
            agents, include_targets=True
        )
        act = np.flatnonzero(active)
        if act.size == 0:
            return forces

        if self.use_gpu:
            torch = get_torch()
            if torch is not None:
                pos_t, vel_t, mass_t, radius_t, speed_t, target_t, forces_t, act_t, _ = (
                    self._upload_agent_state_gpu(pos, vel, mass, radius, speed, target, active, act)
                )
                rp_t = self._upload_real_agents_gpu(real_agents, pos_t.device)
                self._calculate_forces_gpu(
                    forces_t, pos_t, vel_t, mass_t, radius_t, speed_t, target_t,
                    act_t, rp_t,
                )
                return forces_t.cpu().numpy()

        # ━━━ 1. DESIRE FORCE ━━━
        delta = target[act] - pos[act]
        dist = np.linalg.norm(delta, axis=1)
        moving = dist > 0.1
        heading = None
        if self.rear_force_weight < 1:
            heading = np.zeros_like(pos)
        if moving.any():
            idx = act[moving]
            e = delta[moving] / dist[moving, None]
            if heading is not None:
                heading[idx] = e
            v_desired = speed[idx, None] * e
            forces[idx] += (mass[idx, None] / self.tau) * (v_desired - vel[idx])

        # ━━━ 2. INTER-AGENT REPULSION ━━━
        src, dst = _build_pairs(pos[act], self.grid_width, self.grid_height)
        if src.size:
            ai = act[src]
            aj = act[dst]

            d_ij = pos[ai] - pos[aj]
            d = np.linalg.norm(d_ij, axis=1)
            r_ij = radius[ai] + radius[aj]

            near = d < INTERACTION_CUTOFF
            ai, aj = ai[near], aj[near]
            d_ij, d, r_ij = d_ij[near], d[near], r_ij[near]

            if ai.size:
                safe = np.maximum(d, 1e-12)
                n_ij = d_ij / safe[:, None]

                # Exponential social repulsion
                repulsion = self.A * np.exp((r_ij - d) / self.B)
                if heading is not None:
                    repulsion *= self._perception(heading[ai], n_ij)
                f_rep = repulsion[:, None] * n_ij

                # Body compression acts along the normal; friction acts along the
                # tangent. They cannot be folded into one scalar times n_ij.
                overlap = r_ij - d
                touch = overlap > 0
                if touch.any():
                    normals = n_ij[touch]
                    tangent = np.stack((-normals[:, 1], normals[:, 0]), axis=1)
                    dv = vel[aj[touch]] - vel[ai[touch]]
                    dv_t = np.einsum("ij,ij->i", dv, tangent)
                    depth = overlap[touch]
                    compression = self.k * depth
                    friction = self.kappa * depth * dv_t
                    f_rep[touch] += compression[:, None] * normals + friction[:, None] * tangent

                # Cap per-pair force so a deep overlap cannot explode
                mag = np.linalg.norm(f_rep, axis=1)
                too_big = mag > 2000.0
                if too_big.any():
                    f_rep[too_big] *= (2000.0 / mag[too_big])[:, None]

                # Bodies at the same spot: separate. Angle from the pair indices,
                # not the RNG, so this stays a pure function of the state.
                coincident = d < 0.05
                if coincident.any():
                    spread = ((ai[coincident].astype(np.int64) * 2654435761
                               + aj[coincident].astype(np.int64) * 40503) % 1000)
                    angles = (spread / 1000.0) * 2.0 * np.pi
                    f_rep[coincident] = np.stack(
                        (np.cos(angles), np.sin(angles)), axis=1
                    ) * 200.0

                np.add.at(forces, ai, f_rep)

        # ━━━ 2b. REAL AGENT REPULSION (Vision Pipeline) ━━━
        if real_agents:
            rp = np.array([[r["x"], r["y"]] for r in real_agents], dtype=float).reshape(-1, 2)
            if rp.size:
                r_radius = 0.3
                diff = pos[act][:, None, :] - rp[None, :, :]
                d = np.linalg.norm(diff, axis=2)

                coincident = np.count_nonzero(d < 0.05, axis=1)
                if coincident.any():
                    rows = np.flatnonzero(coincident)
                    angles = ((act[rows].astype(np.int64) * 2654435761) % 1000) / 1000.0 * 2 * np.pi
                    forces[act[rows]] += np.stack(
                        (np.cos(angles), np.sin(angles)), axis=1
                    ) * (200.0 * coincident[rows, None])

                near = (d < INTERACTION_CUTOFF) & (d >= 0.05)
                if near.any():
                    rows, cols = np.nonzero(near)
                    n_ij = diff[rows, cols] / d[rows, cols][:, None]
                    dd = d[rows, cols]
                    rr = radius[act[rows]] + r_radius
                    ov = rr - dd
                    # Real agents get a stronger repulsion: they are ground truth.
                    repulsion = self.A * 1.2 * np.exp((rr - dd) / self.B)
                    if heading is not None:
                        repulsion *= self._perception(heading[act[rows]], n_ij)
                    f = repulsion[:, None] * n_ij
                    contact = ov > 0
                    if contact.any():
                        f[contact] += (self.k * ov[contact])[:, None] * n_ij[contact]
                    mag = np.linalg.norm(f, axis=1)
                    big = mag > 2000.0
                    if big.any():
                        f[big] *= (2000.0 / mag[big])[:, None]
                    np.add.at(forces, act[rows], f)

        # ━━━ 3. WALL REPULSION ━━━
        self._apply_wall_forces(forces, pos, radius, act)

        return forces

    # ── CUDA GPU kernels ──────────────────────────────────────────

    def _upload_real_agents_gpu(self, real_agents: Optional[List[Dict]], dev):
        if not real_agents:
            return None
        torch = get_torch()
        rp = np.array([[r["x"], r["y"]] for r in real_agents], dtype=np.float64).reshape(-1, 2)
        if rp.size == 0:
            return None
        return torch.from_numpy(rp).to(dev)

    def _perception_gpu(self, heading_broadcast, outward):
        """Directional social-repulsion weight on CUDA without global RNG or branching."""
        torch = get_torch()
        cosine = (-torch.sum(heading_broadcast * outward, dim=-1)).clamp(-1.0, 1.0)
        weight = self.rear_force_weight + (1.0 - self.rear_force_weight) * (1.0 + cosine) * 0.5
        has_heading = heading_broadcast.ne(0).any(dim=-1)
        return torch.where(has_heading, weight, 1.0)

    def _upload_agent_state_gpu(
        self, pos, vel, mass, radius, speed, target, active, act, include_max_speed: bool = False
    ):
        """Pack and transfer agent arrays to persistent GPU buffer in a single H2D copy."""
        torch = get_torch()
        n = pos.shape[0]
        self._ensure_gpu_capacity(n)
        dev = torch.device(self.device)
        packed = np.ascontiguousarray(np.column_stack((pos, vel, mass, radius, speed, target)))
        state_t = self._gpu_state[:n]
        state_t.copy_(torch.from_numpy(packed))

        pos_t = state_t[:, 0:2]
        vel_t = state_t[:, 2:4]
        mass_t = state_t[:, 4]
        radius_t = state_t[:, 5]
        speed_t = state_t[:, 6]
        target_t = state_t[:, 7:9]
        forces_t = self._gpu_forces[:n]

        if include_max_speed:
            self._gpu_max_speed[:n].copy_(speed_t * 1.5)
        if act.size == n:
            active_t = None
            act_t = None
        else:
            active_t = torch.from_numpy(active).to(dev)
            act_t = torch.from_numpy(act).to(dev)
        return pos_t, vel_t, mass_t, radius_t, speed_t, target_t, forces_t, act_t, active_t

    def _calculate_forces_gpu(
        self,
        forces_t,
        pos_t,
        vel_t,
        mass_t,
        radius_t,
        speed_t,
        target_t,
        act_t,
        rp_t,
    ) -> None:
        torch = get_torch()
        dev = pos_t.device
        all_active = act_t is None
        if all_active:
            pos_act = pos_t
            vel_act = vel_t
            mass_act = mass_t
            radius_act = radius_t
            speed_act = speed_t
            target_act = target_t
            orig_act = torch.arange(pos_t.shape[0], device=dev)
        else:
            forces_t.zero_()
            pos_act = pos_t[act_t]
            vel_act = vel_t[act_t]
            mass_act = mass_t[act_t]
            radius_act = radius_t[act_t]
            speed_act = speed_t[act_t]
            target_act = target_t[act_t]
            orig_act = act_t

        m = int(pos_act.shape[0])
        if m == 0:
            return

        # 1. Desire force
        delta = target_act - pos_act
        dist = torch.linalg.norm(delta, dim=1)
        moving = dist > 0.1
        e = torch.where(
            moving[:, None],
            delta / dist.clamp(min=1e-12)[:, None],
            0.0,
        )
        heading_act = e if self.rear_force_weight < 1.0 else None
        forces_act = torch.where(
            moving[:, None],
            (mass_act[:, None] / self.tau) * (speed_act[:, None] * e - vel_act),
            0.0,
        )

        # 2. Inter-agent repulsion (tiled deterministic reduction; zero atomicAdd)
        if m > 1:
            col_indices = torch.arange(m, device=dev)
            two_pi = 2.0 * torch.pi
            tile = self._GPU_TILE_SIZE
            for r0 in range(0, m, tile):
                r1 = min(r0 + tile, m)
                row_indices = col_indices[r0:r1]
                act_row = orig_act[r0:r1]
                pos_row = pos_act[r0:r1]
                vel_row = vel_act[r0:r1]
                rad_row = radius_act[r0:r1]

                d_ij = pos_row[:, None, :] - pos_act[None, :, :]
                d = torch.linalg.norm(d_ij, dim=2)
                not_self = row_indices[:, None] != col_indices[None, :]
                near = not_self & (d < INTERACTION_CUTOFF)
                coinc = near & (d < 0.05)
                regular = near & (~coinc)

                n_ij = d_ij / d.clamp(min=1e-12).unsqueeze(-1)
                r_ij = rad_row[:, None] + radius_act[None, :]
                repulsion = self.A * torch.exp((r_ij - d) / self.B)
                if heading_act is not None:
                    repulsion = repulsion * self._perception_gpu(
                        heading_act[r0:r1, None, :], n_ij
                    )

                tangent = torch.stack((-n_ij[..., 1], n_ij[..., 0]), dim=-1)
                dv = vel_act[None, :, :] - vel_row[:, None, :]
                dv_t = torch.sum(dv * tangent, dim=2)
                overlap = (r_ij - d).clamp(min=0.0)
                f_rep = (
                    repulsion.unsqueeze(-1) * n_ij
                    + (self.k * overlap).unsqueeze(-1) * n_ij
                    + (self.kappa * overlap * dv_t).unsqueeze(-1) * tangent
                )
                mag = torch.linalg.norm(f_rep, dim=2)
                scale = torch.where(mag > 2000.0, 2000.0 / mag.clamp(min=1e-12), 1.0)
                f_rep = f_rep * scale.unsqueeze(-1)

                spread = (act_row[:, None] * 2654435761 + orig_act[None, :] * 40503) % 1000
                angles = (spread.to(torch.float64) / 1000.0) * two_pi
                f_coinc = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1) * 200.0

                f_pair = torch.where(
                    coinc.unsqueeze(-1),
                    f_coinc,
                    torch.where(regular.unsqueeze(-1), f_rep, 0.0),
                )
                forces_act[r0:r1].add_(f_pair.sum(dim=1))

        # 2b. Real agent repulsion (Vision pipeline detections)
        if rp_t is not None and rp_t.shape[0] > 0:
            two_pi = 2.0 * torch.pi
            diff = pos_act[:, None, :] - rp_t[None, :, :]
            d = torch.linalg.norm(diff, dim=2)
            coinc_count = (d < 0.05).sum(dim=1)
            angles_r = ((orig_act * 2654435761) % 1000).to(torch.float64) / 1000.0 * two_pi
            forces_act.add_(
                torch.stack((torch.cos(angles_r), torch.sin(angles_r)), dim=-1)
                * (200.0 * coinc_count.to(torch.float64).unsqueeze(-1))
            )

            near_r = (d < INTERACTION_CUTOFF) & (d >= 0.05)
            n_ij = diff / d.clamp(min=1e-12).unsqueeze(-1)
            rr = radius_act[:, None] + 0.3
            ov = rr - d
            repulsion = self.A * 1.2 * torch.exp(ov / self.B)
            if heading_act is not None:
                repulsion = repulsion * self._perception_gpu(heading_act[:, None, :], n_ij)
            f_real = (
                repulsion.unsqueeze(-1) * n_ij
                + (self.k * ov.clamp(min=0.0)).unsqueeze(-1) * n_ij
            )
            mag = torch.linalg.norm(f_real, dim=2)
            scale = torch.where(mag > 2000.0, 2000.0 / mag.clamp(min=1e-12), 1.0)
            f_real = torch.where(near_r.unsqueeze(-1), f_real * scale.unsqueeze(-1), 0.0)
            forces_act.add_(f_real.sum(dim=1))

        if all_active:
            forces_t.copy_(forces_act)
        else:
            forces_t[act_t] = forces_act

        # 3. Wall & boundary repulsion
        self._apply_wall_forces_gpu(forces_t, pos_t, radius_t)

    def _apply_wall_forces_gpu(self, forces_t, pos_t, radius_t) -> None:
        torch = get_torch()
        if self._has_walls and self._gpu_wall_grid is not None:
            h, w = self._gpu_wall_grid.shape
            nx = pos_t[:, 0].to(torch.int64)[:, None] + self._gpu_wall_offsets_x[None, :]
            ny = pos_t[:, 1].to(torch.int64)[:, None] + self._gpu_wall_offsets_y[None, :]
            inside = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
            nxc = nx.clamp(0, w - 1)
            nyc = ny.clamp(0, h - 1)
            hit = inside & self._gpu_wall_grid[nyc, nxc]

            wall_center = torch.stack(
                (nxc.to(torch.float64) + 0.5, nyc.to(torch.float64) + 0.5),
                dim=-1,
            )
            d_iw = pos_t[:, None, :] - wall_center
            norm = torch.linalg.norm(d_iw, dim=-1)
            n_iw = d_iw / norm.clamp(min=1e-12).unsqueeze(-1)
            d = (norm - 0.5).clamp(min=0.05)
            contact = (d < radius_t[:, None]).to(torch.float64)
            f_wall = (
                self.A * torch.exp((radius_t[:, None] - d) / self.B)
                + self.k * (radius_t[:, None] - d) * contact
            ).unsqueeze(-1) * n_iw
            f_wall = torch.where((norm < 0.05).unsqueeze(-1), self._gpu_f_stuck, f_wall)
            mag = torch.linalg.norm(f_wall, dim=-1)
            scale = torch.where(mag > 1500.0, 1500.0 / mag.clamp(min=1e-12), 1.0)
            f_wall = torch.where(hit.unsqueeze(-1), f_wall * scale.unsqueeze(-1), 0.0)
            forces_t.add_(f_wall.sum(dim=1))

        margin = 0.5
        strength = 500.0
        px = pos_t[:, 0]
        py = pos_t[:, 1]
        forces_t[:, 0] += strength * (
            (margin - px).clamp(min=0.0) - (px - (self.grid_width - margin)).clamp(min=0.0)
        )
        forces_t[:, 1] += strength * (
            (margin - py).clamp(min=0.0) - (py - (self.grid_height - margin)).clamp(min=0.0)
        )

    def _integrate_gpu(self, pos_t, vel_t, forces_t, mass_t, max_speed_t, active_t) -> None:
        torch = get_torch()
        all_active = active_t is None
        acc = forces_t / mass_t[:, None]
        if not all_active:
            acc = torch.where(active_t[:, None], acc, 0.0)
        acc_mag = torch.linalg.norm(acc, dim=1)
        acc = acc * torch.where(acc_mag > 30.0, 30.0 / acc_mag.clamp(min=1e-12), 1.0)[:, None]

        new_vel = vel_t + acc * self.dt
        speed = torch.linalg.norm(new_vel, dim=1)
        over = (speed > max_speed_t) if all_active else (active_t & (speed > max_speed_t))
        new_vel = new_vel * torch.where(over, max_speed_t / speed.clamp(min=1e-12), 1.0)[:, None]

        new_pos = (pos_t + new_vel * self.dt).clamp(
            min=self._gpu_pos_min, max=self._gpu_pos_max
        )

        if self._has_walls and self._gpu_wall_grid is not None:
            h, w = self._gpu_wall_grid.shape
            nx = new_pos[:, 0].to(torch.int64)
            ny = new_pos[:, 1].to(torch.int64)
            inside = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
            blocked = inside & self._gpu_wall_grid[ny.clamp(0, h - 1), nx.clamp(0, w - 1)]
            new_pos = torch.where(blocked[:, None], pos_t, new_pos)
            new_vel = torch.where(blocked[:, None], 0.0, new_vel)

        if all_active:
            pos_t.copy_(new_pos)
            vel_t.copy_(new_vel)
        else:
            pos_t.copy_(torch.where(active_t[:, None], new_pos, pos_t))
            vel_t.copy_(torch.where(active_t[:, None], new_vel, vel_t))

    def _perception(self, heading, outward):
        # Apply directional attention only to the social force. Contact remains
        # physical in every direction. With no goal heading, use full repulsion.
        cosine = np.clip(-np.einsum("ij,ij->i", heading, outward), -1.0, 1.0)
        weight = angular_repulsion_weight(cosine, self.rear_force_weight)
        return np.where(heading.any(axis=1), weight, 1.0)

    def _apply_wall_forces(self, forces, pos, radius, act):
        """Repel agents from wall cells in their 3x3 neighbourhood, vectorised."""
        wall_grid = self._wall_grid
        if wall_grid is not None and wall_grid.any():
            h, w = wall_grid.shape
            cx = pos[:, 0].astype(np.int64)
            cy = pos[:, 1].astype(np.int64)

            agent_parts, wall_x, wall_y = [], [], []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx = cx + dx
                    ny = cy + dy
                    inside = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
                    nxc = np.clip(nx, 0, w - 1)
                    nyc = np.clip(ny, 0, h - 1)
                    hit = inside & wall_grid[nyc, nxc]
                    if hit.any():
                        idx = np.flatnonzero(hit)
                        agent_parts.append(idx)
                        wall_x.append(nxc[idx])
                        wall_y.append(nyc[idx])

            if agent_parts:
                ai = np.concatenate(agent_parts)
                wx = np.concatenate(wall_x).astype(float)
                wy = np.concatenate(wall_y).astype(float)

                wall_center = np.stack((wx + 0.5, wy + 0.5), axis=1)
                d_iw = pos[ai] - wall_center
                norm = np.linalg.norm(d_iw, axis=1)
                safe = np.maximum(norm, 1e-12)
                n_iw = d_iw / safe[:, None]

                # Distance to the edge of the wall cell (approx 0.5 m half-width)
                d = np.maximum(0.05, norm - 0.5)
                r_i = radius[ai]

                f_wall = (self.A * np.exp((r_i - d) / self.B))[:, None] * n_iw
                contact = d < r_i
                if contact.any():
                    f_wall[contact] += (self.k * (r_i - d)[contact])[:, None] * n_iw[contact]

                # Agent sitting exactly on a wall centre: push out along +x
                stuck = norm < 0.05
                if stuck.any():
                    f_wall[stuck] = np.array([500.0, 0.0])

                mag = np.linalg.norm(f_wall, axis=1)
                big = mag > 1500.0
                if big.any():
                    f_wall[big] *= (1500.0 / mag[big])[:, None]

                np.add.at(forces, ai, f_wall)

        # ━━━ Boundary repulsion (soft walls at the grid edges) ━━━
        margin = 0.5
        strength = 500.0
        low_x = pos[:, 0] < margin
        high_x = pos[:, 0] > self.grid_width - margin
        low_y = pos[:, 1] < margin
        high_y = pos[:, 1] > self.grid_height - margin
        if low_x.any():
            forces[low_x, 0] += strength * (margin - pos[low_x, 0])
        if high_x.any():
            forces[high_x, 0] -= strength * (pos[high_x, 0] - (self.grid_width - margin))
        if low_y.any():
            forces[low_y, 1] += strength * (margin - pos[low_y, 1])
        if high_y.any():
            forces[high_y, 1] -= strength * (pos[high_y, 1] - (self.grid_height - margin))

    # ── integration ───────────────────────────────────────────────

    def step_substeps(
        self,
        agents: List[Agent],
        walls: List[Tuple[int, int]],
        real_agents: List[Dict] = None,
        substeps: int = 1,
    ) -> None:
        """Advance positions for `substeps` integration steps, keeping state GPU-resident."""
        steps = max(1, int(substeps))
        n = len(agents)
        if n == 0:
            self.last_step_ms = 0.0
            return

        t0 = perf_counter()
        if self.use_gpu:
            torch = get_torch()
            if torch is not None:
                self._ensure_wall_grid(walls)
                pos, vel, mass, radius, speed, active, target = self._extract_agent_arrays(
                    agents, include_targets=True
                )
                if not active.any():
                    self.last_step_ms = 0.0
                    return
                act = np.flatnonzero(active)
                n = len(agents)
                (
                    pos_t, vel_t, mass_t, radius_t, speed_t, target_t, forces_t,
                    act_t, active_t,
                ) = self._upload_agent_state_gpu(
                    pos, vel, mass, radius, speed, target, active, act, include_max_speed=True
                )
                max_speed_t = self._gpu_max_speed[:n]
                rp_t = self._upload_real_agents_gpu(real_agents, pos_t.device)

                for _ in range(steps):
                    self._calculate_forces_gpu(
                        forces_t, pos_t, vel_t, mass_t, radius_t, speed_t, target_t,
                        act_t, rp_t,
                    )
                    self._integrate_gpu(
                        pos_t, vel_t, forces_t, mass_t, max_speed_t, active_t
                    )

                out_pos_vel = self._gpu_state[:n, 0:4].cpu().numpy()
                self._write_back_agents(
                    agents, active, out_pos_vel[:, 0:2], out_pos_vel[:, 2:4]
                )
                self.last_step_ms = (perf_counter() - t0) * 1000.0
                return

        for _ in range(steps):
            self._update_positions_cpu(agents, walls, real_agents)
        self.last_step_ms = (perf_counter() - t0) * 1000.0

    def update_positions(self, agents: List[Agent], walls: List[Tuple[int, int]],
                         real_agents: List[Dict] = None):
        if self.use_gpu:
            self.step_substeps(agents, walls, real_agents, substeps=1)
            return
        self._update_positions_cpu(agents, walls, real_agents)

    def _update_positions_cpu(self, agents: List[Agent], walls: List[Tuple[int, int]],
                              real_agents: List[Dict] = None):
        forces = self.calculate_forces(agents, walls, real_agents)
        n = len(agents)
        if n == 0:
            return

        pos, vel, mass, _radius, speed_arr, active, _ = self._extract_agent_arrays(
            agents, include_targets=False
        )
        max_speed = speed_arr * 1.5
        if not active.any():
            return

        # a = F/m, clamped so a deep overlap cannot fling anyone across the venue
        acc = np.zeros_like(forces)
        acc[active] = forces[active] / mass[active, None]
        acc_mag = np.linalg.norm(acc, axis=1)
        too_fast = acc_mag > 30.0
        if too_fast.any():
            acc[too_fast] *= (30.0 / acc_mag[too_fast])[:, None]

        # v = u + at
        new_vel = vel + acc * self.dt
        speed = np.linalg.norm(new_vel, axis=1)
        over = active & (speed > max_speed)
        if over.any():
            new_vel[over] *= (max_speed[over] / speed[over])[:, None]

        # s = s + v*dt
        new_pos = pos + new_vel * self.dt
        new_pos[:, 0] = np.clip(new_pos[:, 0], 0.1, self.grid_width - 0.1)
        new_pos[:, 1] = np.clip(new_pos[:, 1], 0.1, self.grid_height - 0.1)

        # Wall collision: an agent may not end a step inside a wall cell.
        wall_grid = self._wall_grid
        if wall_grid is not None and wall_grid.any():
            nx = new_pos[:, 0].astype(np.int64)
            ny = new_pos[:, 1].astype(np.int64)
            h, w = wall_grid.shape
            inside = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
            blocked = np.zeros(n, dtype=bool)
            blocked[inside] = wall_grid[ny[inside], nx[inside]]
            if blocked.any():
                new_pos[blocked] = pos[blocked]
                new_vel[blocked] = 0.0

        self._write_back_agents(agents, active, new_pos, new_vel)

    @staticmethod
    def _write_back_agents(agents: List[Agent], active: np.ndarray,
                           new_pos: np.ndarray, new_vel: np.ndarray) -> None:
        # Write back by mutating the existing Point objects: constructing a new
        # Point per agent per substep would run pydantic validation thousands of
        # times a tick for no benefit. This is only safe because Agent.vel has a
        # per-instance default (see models.py) - a shared default would have this
        # loop overwriting every agent's velocity with the last one's.
        pos_x = new_pos[:, 0].tolist()
        pos_y = new_pos[:, 1].tolist()
        vel_x = new_vel[:, 0].tolist()
        vel_y = new_vel[:, 1].tolist()
        for i, a in enumerate(agents):
            if not active[i]:
                continue
            a.pos.x = pos_x[i]
            a.pos.y = pos_y[i]
            a.vel.x = vel_x[i]
            a.vel.y = vel_y[i]
