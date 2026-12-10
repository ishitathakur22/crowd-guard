"""
Simulation Compute Device Resolver and Telemetry.

Resolves the compute device for crowd simulation physics, density estimation,
and batch forecast evaluation (`auto`, `cpu`, `cuda`, `cuda:N`) without
importing anything under `backend.vision` so `ENABLE_VISION=0` stays isolated
and deployments without PyTorch cleanly fall back to NumPy CPU execution.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Sequence

SIM_DEVICE_ENV = "CROWD_SIM_DEVICE"

try:
    import torch as _torch
except ImportError:  # pragma: no cover - optional in CPU-only deploy envs
    _torch = None


def get_torch():
    """Return the imported `torch` module, or None if PyTorch is unavailable."""
    return _torch


def is_cuda_device(device: str | None) -> bool:
    """Return True if the resolved device string targets a CUDA GPU."""
    return isinstance(device, str) and device.startswith("cuda")


def cuda_is_available() -> bool:
    """Return True if PyTorch and at least one CUDA device are available."""
    return bool(_torch is not None and _torch.cuda.is_available())


def resolve_sim_device(device: str | None = None) -> str:
    """Resolve simulation compute device to `'cpu'` or a PyTorch `'cuda:N'`."""
    raw = os.environ.get(SIM_DEVICE_ENV, "auto") if device is None else device
    requested = str(raw).strip().lower()
    if requested == "cpu":
        return "cpu"
    if requested == "auto":
        return "cuda:0" if cuda_is_available() else "cpu"

    match = re.fullmatch(r"cuda(?::([0-9]+))?", requested)
    if match is None:
        raise ValueError("Simulation device must be auto, cpu, cuda, or cuda:N")

    index = int(match[1] or 0)
    count = _torch.cuda.device_count() if cuda_is_available() else 0
    if index >= count:
        raise RuntimeError(
            f"Simulation device cuda:{index} requested but PyTorch can use {count} CUDA device(s)"
        )
    return f"cuda:{index}"


def sim_device_status(
    device: str,
    active_kernels: Sequence[str] = (),
    *,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build JSON-serializable telemetry describing the simulation device & VRAM."""
    requested = str(os.environ.get(SIM_DEVICE_ENV, "auto")).strip().lower()
    on_cuda = is_cuda_device(device) and cuda_is_available()

    gpu_name: str | None = None
    vram_allocated_mb = 0.0
    vram_reserved_mb = 0.0
    vram_total_mb = 0.0

    if on_cuda and _torch is not None:
        try:
            dev = _torch.device(device)
            props = _torch.cuda.get_device_properties(dev)
            gpu_name = props.name
            vram_allocated_mb = round(_torch.cuda.memory_allocated(dev) / (1024 * 1024), 2)
            vram_reserved_mb = round(_torch.cuda.memory_reserved(dev) / (1024 * 1024), 2)
            vram_total_mb = round(props.total_memory / (1024 * 1024), 2)
        except Exception:
            on_cuda = False

    payload: Dict[str, Any] = {
        "device": device if on_cuda else ("cpu" if device == "cpu" else device),
        "requested": requested,
        "backend": "pytorch_cuda" if on_cuda else "numpy_cpu",
        "cuda_available": cuda_is_available(),
        "gpu_name": gpu_name,
        "vram_allocated_mb": vram_allocated_mb,
        "vram_reserved_mb": vram_reserved_mb,
        "vram_total_mb": vram_total_mb,
        "active_kernels": list(active_kernels) if on_cuda else [],
    }
    if extra:
        payload.update(extra)
    return payload
