"""Read stored sampling artifacts back into arrays.

Rationale (D2): a metric definition must be re-applicable without re-running the sampler.  A-14's
mandatory sensitivity check (``r_hit`` over five values) and any later re-analysis depend on this.
The stored file is written by ``src.sampling.langevin.write_samples``; this module only reads it
and validates that the arrays are mutually consistent, so a truncated or mismatched file fails
loudly instead of producing a plausible-looking rate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_KEYS = ("final_positions", "trajectory", "initial_positions")


def load_samples(path: str | Path) -> dict[str, Any]:
    """Load a ``langevin_samples.npz`` written by the sampler.

    Returns a dict with at least ``final_positions`` (N, D), ``initial_positions`` (N, D),
    ``trajectory`` (n_snapshots, N, D) and ``snapshot_steps`` (n_snapshots,).  Unknown extra
    arrays are returned unchanged so new diagnostics never break old readers.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Sampling artifact not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}

    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise KeyError(f"{path} is missing required arrays {missing}; found {sorted(data)}")

    final = data["final_positions"]
    initial = data["initial_positions"]
    if final.ndim != 2 or initial.ndim != 2:
        raise ValueError("final_positions and initial_positions must be 2-D (N, D)")
    if final.shape != initial.shape:
        raise ValueError(
            f"final_positions {final.shape} and initial_positions {initial.shape} disagree"
        )
    trajectory = data["trajectory"]
    if trajectory.ndim != 3 or trajectory.shape[1:] != final.shape:
        raise ValueError(
            f"trajectory {trajectory.shape} is not (snapshots, *{final.shape})"
        )
    if not np.isfinite(final).all():
        raise ValueError(f"{path} contains non-finite final positions")
    return data


def final_positions(path: str | Path) -> np.ndarray:
    """Convenience: just the final particle positions."""
    return load_samples(path)["final_positions"]


__all__ = ["REQUIRED_KEYS", "final_positions", "load_samples"]
