"""
Model Manager — Centralized launcher for all AI models.

Handles:
  - Loading/unloading models to GPU/CPU
  - VRAM tracking per model
  - Model lifecycle management
  - Status reporting for the dashboard
"""

import os
import re
import time
import logging
import torch
from typing import Dict, Optional
from dataclasses import dataclass
from functools import cached_property

logger = logging.getLogger("ModelManager")


def resolve_device(device: str | None = None) -> str:
    """Resolve a vision device to CPU or a logical PyTorch CUDA ordinal."""
    requested = os.environ.get("CROWD_VISION_DEVICE", "auto") if device is None else device
    requested = requested.strip().lower()
    if requested == "cpu":
        return "cpu"
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    match = re.fullmatch(r"cuda(?::([0-9]+))?", requested)
    if match is None:
        raise ValueError("Vision device must be auto, cpu, cuda, or cuda:N")
    index = int(match[1] or 0)
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if index >= count:
        raise RuntimeError(f"Vision device cuda:{index} requested but PyTorch can use {count} CUDA device(s)")
    return f"cuda:{index}"


@dataclass
class ModelInfo:
    """Metadata for a loaded model."""
    name: str
    type: str  # "yolo" | "depth" | "vlm"
    path: str
    loaded: bool = False
    device: str = "cpu"
    vram_mb: float = 0.0
    load_time_sec: float = 0.0
    inference_count: int = 0
    last_inference_ms: float = 0.0


class ModelManager:
    """
    Centralized model launcher and VRAM tracker.

    All models in the project are registered and loaded through this manager.
    It tracks GPU memory before/after each model load to report per-model VRAM usage,
    and provides a single status endpoint for the dashboard.
    """

    def __init__(self):
        self._models: Dict[str, ModelInfo] = {}

    @cached_property
    def device(self) -> str:
        device = resolve_device()
        logger.info("Default vision device: %s", device)
        return device

    @cached_property
    def _gpu_info(self) -> tuple[str, float]:
        if self.device == "cpu":
            return "", 0.0
        props = torch.cuda.get_device_properties(self.device)
        return props.name, round(props.total_memory / (1024 ** 2), 1)

    def _get_gpu_memory_used_mb(self, device: str) -> float:
        """Get current GPU memory usage in MB."""
        if device == "cpu":
            return 0.0
        return round(torch.cuda.memory_allocated(device) / (1024 ** 2), 1)

    def _get_gpu_memory_reserved_mb(self, device: str) -> float:
        """Get total GPU memory reserved by PyTorch in MB."""
        if device == "cpu":
            return 0.0
        return round(torch.cuda.memory_reserved(device) / (1024 ** 2), 1)

    def register(self, name: str, model_type: str, path: str, *, device: str | None = None) -> ModelInfo:
        """Register a model for tracking (does NOT load it yet)."""
        info = ModelInfo(name=name, type=model_type, path=path, device=device or self.device)
        self._models[name] = info
        logger.info(f"Registered model: {name} ({model_type}) @ {path}")
        return info

    def load_model(self, name: str, loader_fn, *, model_bytes=None) -> bool:
        """
        Load a model using the provided loader function.
        Tracks VRAM before/after to calculate per-model usage.

        Args:
            name: Registered model name
            loader_fn: Callable that performs the actual model loading. Must return True/False.
            model_bytes: Optional callable returning the model's CUDA tensor bytes.
        """
        if name not in self._models:
            logger.error(f"Model '{name}' is not registered.")
            return False

        info = self._models[name]

        if not os.path.exists(info.path):
            logger.error(f"Weight file not found for '{name}': {info.path}")
            return False

        vram_before = self._get_gpu_memory_used_mb(info.device) if model_bytes is None else 0.0
        start_time = time.time()

        logger.info(f"Loading '{name}' from {info.path} on {info.device}...")

        try:
            success = loader_fn()
            if not success:
                logger.error(f"Loader returned failure for '{name}'.")
                return False
        except Exception as e:
            logger.error(f"Exception loading '{name}': {e}")
            return False

        load_time = round(time.time() - start_time, 2)
        vram_after = self._get_gpu_memory_used_mb(info.device)
        vram_used = round(model_bytes() / (1024 ** 2) if model_bytes else vram_after - vram_before, 1)

        info.loaded = True
        info.load_time_sec = load_time
        info.vram_mb = max(vram_used, 0.0)  # Can be 0 on CPU

        logger.info(
            f"  ✓ '{name}' loaded in {load_time}s | "
            f"VRAM: +{info.vram_mb} MB | "
            f"Total GPU memory used on {info.device}: {vram_after} MB"
        )

        return True

    def unload_model(self, name: str, unloader_fn=None):
        """Unload a model and free VRAM."""
        if name not in self._models:
            return

        info = self._models[name]
        if unloader_fn:
            unloader_fn()

        info.loaded = False
        info.vram_mb = 0.0
        logger.info(f"Unloaded model: {name}")

        if info.device.startswith("cuda:"):
            torch.cuda.empty_cache()

    def unregister(self, name: str):
        self._models.pop(name, None)

    def record_inference(self, name: str, latency_ms: float):
        """Record an inference call for a model."""
        if name in self._models:
            self._models[name].inference_count += 1
            self._models[name].last_inference_ms = round(latency_ms, 1)

    def get_status(self) -> dict:
        """Return full status report for the dashboard."""
        models_status = {}
        total_vram_used = 0.0

        for name, info in self._models.copy().items():
            models_status[name] = {
                "loaded": info.loaded,
                "type": info.type,
                "device": info.device,
                "vram_mb": info.vram_mb,
                "load_time_sec": info.load_time_sec,
                "inference_count": info.inference_count,
                "last_inference_ms": info.last_inference_ms,
            }
            if info.loaded:
                total_vram_used += info.vram_mb

        gpu_name, total_vram_mb = self._gpu_info
        return {
            "device": self.device,
            "gpu_name": gpu_name,
            "gpu_available": self.device.startswith("cuda:"),
            "total_vram_mb": total_vram_mb,
            "used_vram_mb": self._get_gpu_memory_used_mb(self.device),
            "reserved_vram_mb": self._get_gpu_memory_reserved_mb(self.device),
            "models_vram_mb": round(total_vram_used, 1),
            "models": models_status,
        }

    def is_loaded(self, name: str) -> bool:
        return self._models.get(name, ModelInfo(name="", type="", path="")).loaded


# ━━━ Singleton instance ━━━
model_manager = ModelManager()
