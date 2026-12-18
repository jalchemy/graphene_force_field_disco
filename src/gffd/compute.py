"""JAX compute initialization, precision settings, and physical constants."""

from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax

# Exact SI / atomic unit conversion constants
EV_PER_A_TO_NN: float = 1.602176634
EV_PER_A2_TO_NM: float = 16.02176634
KB_EV_PER_K: float = 8.617333262e-5
GRAPHENE_CC_A: float = 1.420
FRAME_DT_S: float = 33.5


def init_jax(prefer_gpu: bool = True, enable_x64: bool = True) -> dict[str, Any]:
    """Initialize JAX with x64 precision and graceful GPU-to-CPU fallback.

    Args:
        prefer_gpu: Whether to attempt GPU device discovery before falling back to CPU.
        enable_x64: Enable float64/int64 precision (strongly recommended for potentials).

    Returns:
        Dictionary summarizing active backend, devices, precision, and JAX version.
    """
    jax.config.update("jax_enable_x64", enable_x64)

    backend = "cpu"
    devices = []
    gpu_error: str | None = None

    if prefer_gpu and os.environ.get("JAX_PLATFORMS", "").lower() != "cpu":
        try:
            gpu_devices = jax.devices("gpu")
            if gpu_devices:
                backend = "gpu"
                devices = [str(d) for d in gpu_devices]
        except Exception as exc:  # noqa: BLE001
            gpu_error = str(exc)

    if not devices:
        cpu_devices = jax.devices("cpu")
        backend = "cpu"
        devices = [str(d) for d in cpu_devices]

    return {
        "jax_version": jax.__version__,
        "backend": backend,
        "devices": devices,
        "x64_enabled": bool(jax.config.jax_enable_x64),
        "gpu_fallback_reason": gpu_error,
    }
