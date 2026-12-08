"""Environment capture for experiment metadata.

Every run writes the record produced by :func:`build_env_record` to ``env.json``, which
satisfies two brief requirements at once: the selected device is always recorded, and
hardware/software context is reproducible without re-reading the console output.
"""

from __future__ import annotations

import importlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from src.utils.device import DeviceSpec, describe_devices

_TRACKED = ("torch", "numpy", "scipy", "matplotlib", "pandas", "yaml", "pytest")


def _version(module: str) -> str | None:
    try:
        return str(getattr(importlib.import_module(module), "__version__", "unknown"))
    except Exception:
        return None


def git_info(cwd: Path | None = None) -> dict[str, Any]:
    """Commit hash and dirty flag, or an explicit reason why they are unavailable."""
    if shutil.which("git") is None:
        return {"available": False, "reason": "git not on PATH"}
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            cwd=str(cwd) if cwd else None,
        )
        if head.returncode != 0:
            return {"available": False, "reason": "not a git repository"}
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            cwd=str(cwd) if cwd else None,
        )
        return {
            "available": True,
            "commit": head.stdout.strip(),
            "dirty": bool(dirty.stdout.strip()),
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def build_env_record(
    spec: DeviceSpec,
    *,
    seed_report: dict[str, Any] | None = None,
    dtype: str | None = None,
    validation_dtype: str | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Assemble the metadata record written alongside every run."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "packages": {name: _version(name) for name in _TRACKED},
        "device": spec.describe(),
        "device_inventory": describe_devices(),
        "precision": {
            "primary_dtype": dtype,
            "validation_dtype": validation_dtype,
            "mixed_precision": False,
            "note": "mixed precision disabled by default; requires a benchmark before use",
        },
        "seeding": seed_report,
        "git": git_info(cwd),
    }


def write_env_record(path: Path, record: dict[str, Any]) -> None:
    """Write the environment record as pretty JSON (atomic replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(path)


def torch_dtype(name: str) -> torch.dtype:
    """Map a config string to a torch dtype, rejecting anything unexpected."""
    mapping = {"float32": torch.float32, "float64": torch.float64}
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype {name!r}; expected one of {sorted(mapping)}") from exc
