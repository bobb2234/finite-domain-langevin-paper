"""Checkpoint save/load with metadata, written atomically.

Checkpoints carry the run id, step, config hash and environment record so a resumed run
can prove it continued the same experiment instead of silently changing protocol.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn


def save_checkpoint(
    path: Path,
    *,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Serialise model/optimiser state plus metadata. Returns the written path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "step": int(step),
        "model_state": model.state_dict(),
        "metadata": dict(metadata or {}),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(
    path: Path,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Load a checkpoint dict (``torch.load`` with ``weights_only=False`` for metadata)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # older torch without weights_only
        payload = torch.load(path, map_location=map_location)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"{path} is not a checkpoint written by save_checkpoint()")
    payload.setdefault("step", -1)
    payload.setdefault("metadata", {})
    payload["_strict"] = strict
    return payload


def restore(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Restore model (and optionally optimiser) state; returns the checkpoint metadata."""
    payload = load_checkpoint(path, map_location=map_location, strict=strict)
    model.load_state_dict(payload["model_state"], strict=strict)
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    return {
        "step": payload["step"],
        "metadata": payload["metadata"],
    }
