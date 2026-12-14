"""
Array backend selection: CuPy on a GPU, NumPy everywhere else.

Every stage of the pipeline is written against `xp` (the array module), so the
same code runs on a laptop for development and tests, and on a GPU for scale.
Only the hot spots that benefit from hand-written CUDA (see kernels.py) have a
GPU-specific path, and each one has a NumPy reference it is tested against.

Choose with the RISKSIM_BACKEND environment variable: auto (default) | cpu | gpu
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Backend:
    xp: ModuleType
    is_gpu: bool
    device_name: str

    @property
    def name(self) -> str:
        return "gpu" if self.is_gpu else "cpu"

    def asarray(self, a: Any, dtype=None):
        return self.xp.asarray(a, dtype=dtype)

    def to_numpy(self, a: Any) -> np.ndarray:
        if self.is_gpu and not isinstance(a, np.ndarray):
            return self.xp.asnumpy(a)
        return np.asarray(a)

    def synchronize(self) -> None:
        if self.is_gpu:
            self.xp.cuda.Device().synchronize()


def _gpu_backend() -> Backend:
    import cupy as cp  # noqa: WPS433 (optional dependency)

    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("no CUDA device")
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    return Backend(xp=cp, is_gpu=True, device_name=name)


def _cpu_backend() -> Backend:
    return Backend(xp=np, is_gpu=False, device_name="cpu")


_CACHED: dict[str, Backend] = {}


def get_backend(prefer: str | None = None) -> Backend:
    """Return the requested backend. 'auto' falls back to CPU when no GPU is usable."""
    prefer = (prefer or os.environ.get("RISKSIM_BACKEND", "auto")).lower()
    if prefer in _CACHED:
        return _CACHED[prefer]
    if prefer == "cpu":
        b = _cpu_backend()
    elif prefer == "gpu":
        b = _gpu_backend()
    elif prefer == "auto":
        try:
            b = _gpu_backend()
        except Exception:
            b = _cpu_backend()
    else:
        raise ValueError(f"unknown backend {prefer!r}; use auto, cpu or gpu")
    _CACHED[prefer] = b
    return b
