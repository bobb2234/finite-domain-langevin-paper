"""Centralised device selection.

This module is the **only** place in the codebase that is allowed to name a device
literal. Everything else receives a :class:`DeviceSpec` (or its ``torch_device``) from
:func:`select_device` and passes it through. ``tests/test_device_policy.py`` enforces that.

Selection policy (per the project decision to keep the CPU-only PyTorch wheel):

1. ``preference="auto"``  -> CUDA if ``torch.cuda.is_available()`` else CPU.
2. ``"cpu"``              -> CPU, always.
3. ``"cuda"``/``"cuda:N"``-> requested GPU, or a :class:`DeviceError` explaining why not.

Nothing here installs anything or mutates the environment.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Any, Iterator

import torch

CPU = "cpu"
CUDA = "cuda"
VALID_PREFERENCES = ("auto", "cpu", "cuda")


class DeviceError(RuntimeError):
    """Raised when the requested device cannot be used."""


@dataclass(frozen=True)
class DeviceSpec:
    """Resolved device descriptor, JSON-serialisable except for ``torch_device``."""

    type: str
    index: int | None
    name: str
    is_cuda: bool
    total_memory_bytes: int | None = None
    capability: str | None = None
    torch_version: str = ""
    cuda_build: str | None = None

    @property
    def torch_device(self) -> torch.device:
        """The ``torch.device`` to pass to tensor factories."""
        if self.type == CPU or self.index is None:
            return torch.device(self.type)
        return torch.device(self.type, self.index)

    @property
    def label(self) -> str:
        """Human-readable identifier used in logs, e.g. ``cpu`` or ``cuda:0``."""
        return f"{self.type}:{self.index}" if self.index is not None and self.type != CPU else self.type

    def describe(self) -> dict[str, Any]:
        """Full metadata record, embedded in every experiment's ``env.json``."""
        return {
            "device": self.label,
            "type": self.type,
            "index": self.index,
            "name": self.name,
            "is_cuda": self.is_cuda,
            "total_memory_mib": (
                round(self.total_memory_bytes / 2**20, 1)
                if self.total_memory_bytes is not None
                else None
            ),
            "capability": self.capability,
            "torch_version": self.torch_version,
            "cuda_build": self.cuda_build,
        }


def _cpu_spec() -> DeviceSpec:
    return DeviceSpec(
        type=CPU,
        index=None,
        name=_cpu_name(),
        is_cuda=False,
        total_memory_bytes=None,
        capability=None,
        torch_version=torch.__version__,
        cuda_build=torch.version.cuda,
    )


def _cpu_name() -> str:
    import platform

    return f"CPU ({platform.machine()}, {platform.processor() or 'unknown'} )".strip()


def _cuda_spec(index: int) -> DeviceSpec:
    if not torch.cuda.is_available():
        raise DeviceError(
            "CUDA was requested but torch.cuda.is_available() is False.\n"
            f"  torch.version.cuda = {torch.version.cuda!r} (None means a CPU-only wheel).\n"
            "  The project deliberately does not install CUDA packages automatically; "
            "re-run with device preference 'cpu' or 'auto', or install a CUDA-enabled "
            "wheel explicitly."
        )
    count = torch.cuda.device_count()
    if index >= count:
        raise DeviceError(f"CUDA device {index} requested but only {count} device(s) are visible.")
    props = torch.cuda.get_device_properties(index)
    return DeviceSpec(
        type=CUDA,
        index=index,
        name=props.name,
        is_cuda=True,
        total_memory_bytes=int(props.total_memory),
        capability=f"{props.major}.{props.minor}",
        torch_version=torch.__version__,
        cuda_build=torch.version.cuda,
    )


def select_device(preference: str = "auto") -> DeviceSpec:
    """Resolve a device preference string into a :class:`DeviceSpec`.

    Parameters
    ----------
    preference:
        ``"auto"`` (CUDA if usable, else CPU), ``"cpu"``, ``"cuda"`` (device 0) or
        ``"cuda:N"``.

    Raises
    ------
    DeviceError
        If a CUDA device is requested but cannot be used, with an actionable message.
    ValueError
        If the preference string is not understood.
    """
    if preference is None:
        preference = "auto"
    pref = str(preference).strip().lower()

    if pref == "auto":
        return _cuda_spec(0) if torch.cuda.is_available() else _cpu_spec()
    if pref == CPU:
        return _cpu_spec()
    if pref == CUDA:
        return _cuda_spec(0)
    if pref.startswith("cuda:"):
        raw = pref.split(":", 1)[1]
        if not raw.isdigit():
            raise ValueError(f"Malformed CUDA device preference: {preference!r}")
        return _cuda_spec(int(raw))
    raise ValueError(
        f"Unknown device preference {preference!r}; expected one of {VALID_PREFERENCES} "
        "or 'cuda:N'."
    )


def describe_devices() -> dict[str, Any]:
    """Inventory of what is available, for environment records and the benchmark script."""
    cuda_devices = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            cuda_devices.append(
                {
                    "index": i,
                    "name": props.name,
                    "capability": f"{props.major}.{props.minor}",
                    "total_memory_mib": round(props.total_memory / 2**20, 1),
                    "multi_processor_count": props.multi_processor_count,
                }
            )
    return {
        "torch_version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": len(cuda_devices),
        "cuda_devices": cuda_devices,
        "selected_default": select_device("auto").label,
    }


def synchronize(device: torch.device | DeviceSpec | None = None) -> None:
    """Block until pending work on ``device`` completes (no-op on CPU)."""
    spec = device if isinstance(device, DeviceSpec) else None
    is_cuda = spec.is_cuda if spec is not None else torch.cuda.is_available()
    if is_cuda and torch.cuda.is_available():
        torch.cuda.synchronize(spec.index if spec and spec.index is not None else None)


def empty_cache(device: torch.device | DeviceSpec | None = None) -> None:
    """Release cached CUDA blocks (no-op on CPU)."""
    spec = device if isinstance(device, DeviceSpec) else None
    is_cuda = spec.is_cuda if spec is not None else torch.cuda.is_available()
    if is_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()


def memory_stats(device: torch.device | DeviceSpec) -> dict[str, float]:
    """Memory usage in MiB. Returns an empty dict for non-CUDA devices."""
    spec = device if isinstance(device, DeviceSpec) else None
    is_cuda = spec.is_cuda if spec is not None else getattr(device, "type", CPU) == CUDA
    if not is_cuda or not torch.cuda.is_available():
        return {}
    index = spec.index if spec is not None else (device.index or 0)
    free_b, total_b = torch.cuda.mem_get_info(index)
    return {
        "allocated_mib": torch.cuda.memory_allocated(index) / 2**20,
        "reserved_mib": torch.cuda.memory_reserved(index) / 2**20,
        "free_mib": free_b / 2**20,
        "total_mib": total_b / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(index) / 2**20,
    }


def reset_peak_memory(device: torch.device | DeviceSpec | None = None) -> None:
    """Reset the CUDA peak-memory counter (no-op on CPU)."""
    spec = device if isinstance(device, DeviceSpec) else None
    is_cuda = spec.is_cuda if spec is not None else torch.cuda.is_available()
    if is_cuda and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


@contextlib.contextmanager
def timed(device: torch.device | DeviceSpec | None = None) -> Iterator[dict[str, float]]:
    """Wall-clock timer that synchronises CUDA before/after measuring.

    Usage::

        with timed(spec) as t:
            ...work...
        print(t["seconds"])
    """
    out: dict[str, float] = {}
    synchronize(device)
    start = time.perf_counter()
    try:
        yield out
    finally:
        synchronize(device)
        out["seconds"] = time.perf_counter() - start
