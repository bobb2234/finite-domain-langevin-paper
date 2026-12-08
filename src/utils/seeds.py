"""Reproducible seeding with explicit CPU / CUDA separation.

Design
------
One integer seed per run is expanded into named, independent streams so that a stream
cannot be perturbed by a change in another stream's consumption order:

    seed 42
      ├── "data"        -> training batches from the mixture
      ├── "oracle"      -> independent oracle samples for evaluation (Phase 5)
      ├── "model_init"  -> parameter initialisation
      ├── "dsm_noise"   -> training noise levels and Gaussian noise
      └── "langevin"    -> sampler noise

Stream seeds are derived with BLAKE2b over ``f"{seed}:{stream}"`` rather than via
``SeedSequence`` so the mapping is explicit, stable across NumPy versions, and auditable.

CPU and CUDA RNG state are handled by separate, explicit functions:
``seed_cpu`` touches the Python, NumPy-legacy and CPU torch generators; ``seed_cuda``
touches only the CUDA generators and cuDNN flags. Device-agnostic runs call both through
:func:`set_global_seeds`, and the report records exactly what each did.
"""

from __future__ import annotations

import hashlib
import os
import random
from typing import Any, Iterable

import numpy as np
import torch

from src.utils.device import DeviceSpec

STREAMS: tuple[str, ...] = ("data", "oracle", "model_init", "dsm_noise", "langevin")

_UINT32_MAX = 2**32 - 1


def seed_for(seed: int, stream: str) -> int:
    """Deterministically map ``(seed, stream)`` to a 32-bit integer."""
    if stream not in STREAMS:
        raise ValueError(f"Unknown stream {stream!r}; expected one of {STREAMS}")
    digest = hashlib.blake2b(f"{int(seed)}:{stream}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % _UINT32_MAX


def make_generators(
    seed: int, streams: Iterable[str] = STREAMS
) -> dict[str, np.random.Generator]:
    """Named NumPy generators, one per stream, independent of consumption order."""
    return {name: np.random.default_rng(seed_for(seed, name)) for name in streams}


def seed_cpu(seed: int) -> None:
    """Seed the CPU-side generators explicitly (Python, NumPy legacy, torch CPU)."""
    random.seed(seed)
    np.random.seed(seed)  # legacy global NumPy RNG; new code uses default_rng
    torch.manual_seed(seed)  # seeds the CPU generator (and all CUDA generators, see below)


def seed_cuda(seed: int, spec: DeviceSpec | None = None) -> bool:
    """Seed CUDA generators explicitly. Returns True if CUDA seeding happened.

    ``torch.manual_seed`` already seeds every CUDA generator, but we call
    ``manual_seed_all`` anyway so the CPU/CUDA coupling is explicit rather than implied.
    """
    if not torch.cuda.is_available():
        return False
    index = spec.index if spec is not None and spec.index is not None else None
    if index is None:
        torch.cuda.manual_seed_all(seed)
    else:
        torch.cuda.manual_seed(seed + index)
    return True


def configure_determinism(enabled: bool = True) -> dict[str, Any]:
    """Request deterministic kernels and record what was actually configured.

    CUDA BLAS requires ``CUBLAS_WORKSPACE_CONFIG`` to be set *before* the CUDA context is
    created; we set it defensively here and report whether it took effect.
    """
    report: dict[str, Any] = {"requested": bool(enabled)}

    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = bool(enabled)

    try:
        torch.use_deterministic_algorithms(bool(enabled))
        report["deterministic_algorithms"] = bool(enabled)
    except Exception as exc:  # pragma: no cover - defensive
        report["deterministic_algorithms"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"

    report["cublas_workspace_config"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    report["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
    report["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
    report["numpy_version"] = np.__version__
    report["torch_version"] = torch.__version__
    return report


def set_global_seeds(
    seed: int,
    spec: DeviceSpec | None = None,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Seed every RNG the project may use, on CPU and (if present) CUDA.

    Returns a JSON-serialisable report to embed in the run metadata, so the exact seeding
    behaviour of every run is recorded rather than assumed.
    """
    seed = int(seed)
    seed_cpu(seed)
    cuda_seeded = seed_cuda(seed, spec)
    det = configure_determinism(deterministic)
    return {
        "base_seed": seed,
        "stream_seeds": {name: seed_for(seed, name) for name in STREAMS},
        "cpu": {"python": True, "numpy_legacy": True, "torch": True},
        "cuda": {"seeded": cuda_seeded, "manual_seed_all": cuda_seeded},
        "determinism": det,
    }
