"""Escape fractions for final particle positions.

Provenance
----------
The paper reports "Esc (|h|>2)" and "Esc (>L/2)" (Table 1) and names "relative escape" in the
Figure 1 caption, but defines neither ``h`` nor "relative escape"
(`docs/PAPER_AUDIT.md` §13, `docs/METRIC_SPEC.md` §1).

Evidence used, and nothing else:

* **I** — Figure 3's axes are labelled "h1", i.e. ``h`` is the particle's coordinate vector.
* **I** — at ``L = 4`` the two escape columns are identical (0.621 vs 0.621) because ``L/2 = 2``:
  they threshold the same quantity at the same value.
* **I** — ``Esc (>L/2) > 0`` at ``L = 6`` means samples outside the grid are retained and
  reported; the sampler applies no projection (``docs/SAMPLING_SPEC.md`` §6).

Because the norm is not stated, both norms are computed and reported; ``linf`` is the configured
default (A-14) and every report names the norm it used.  The inequality is strict, matching the
paper's ``>``.  "Relative escape" as a *ratio* is deliberately **not** invented here: it would
require an oracle escape rate under the same schedule, which Phase 7 does not produce.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import torch

ESCAPE_NORMS = ("linf", "l2")


def _points(points: Any) -> torch.Tensor:
    tensor = torch.as_tensor(points, dtype=torch.float64)
    if tensor.ndim == 1:
        tensor = tensor.reshape(1, -1)
    if tensor.ndim != 2:
        raise ValueError(f"points must be (N, D), got shape {tuple(tensor.shape)}")
    return tensor


def norm_value(points: Any, norm: str = "linf") -> torch.Tensor:
    """``(N,)`` norm of each point (``linf`` = max absolute coordinate, ``l2`` = Euclidean)."""
    a = _points(points)
    if a.shape[0] == 0:
        return torch.zeros(0, dtype=torch.float64)
    if norm == "linf":
        return a.abs().max(dim=1).values
    if norm == "l2":
        return a.pow(2).sum(dim=1).sqrt()
    raise ValueError(f"Unknown norm {norm!r}; expected one of {ESCAPE_NORMS}")


def threshold_fraction(points: Any, threshold: float, *, norm: str = "linf") -> dict[str, Any]:
    """Fraction of points with ``||x||_norm > threshold`` (strict), plus count and denominator."""
    a = _points(points)
    n = int(a.shape[0])
    values = norm_value(a, norm=norm)
    count = int((values > float(threshold)).sum().item())
    return {
        "threshold": float(threshold),
        "norm": norm,
        "n_particles": n,
        "n_beyond": count,
        "fraction": (float(count) / n) if n else None,
        "inequality": "strict >",
    }


def outside_domain_fraction(points: Any, extent: float) -> dict[str, Any]:
    """Fraction with any coordinate outside ``[-extent/2, extent/2]`` (per-coordinate test)."""
    a = _points(points)
    n = int(a.shape[0])
    half = float(extent) / 2.0
    if n == 0:
        return {"extent": float(extent), "half_extent": half, "n_particles": 0,
                "n_outside": 0, "fraction": None}
    outside = (a.abs() > half).any(dim=1)
    count = int(outside.sum().item())
    return {
        "extent": float(extent),
        "half_extent": half,
        "n_particles": n,
        "n_outside": count,
        "fraction": float(count) / n,
        "definition": "any coordinate outside [-L/2, L/2]",
    }


def escape_report(
    points: Any,
    *,
    extent: float,
    absolute_threshold: float = 2.0,
    relative_fraction: float = 0.5,
    norm: str = "linf",
    extra_thresholds: Iterable[float] = (),
) -> dict[str, Any]:
    """All escape quantities reported for one run.

    ``relative_fraction`` is the fraction of the *extent* used for the grid-relative test
    (``L/2`` at the default 0.5), matching the paper's ``Esc (>L/2)`` column.
    """
    if not float(extent) > 0:
        raise ValueError(f"extent must be positive, got {extent!r}")
    thresholds = [float(absolute_threshold)] + [float(t) for t in extra_thresholds]
    relative = float(relative_fraction) * float(extent)

    by_norm: dict[str, Any] = {}
    for chosen in ESCAPE_NORMS:
        by_norm[chosen] = {
            "absolute": threshold_fraction(points, absolute_threshold, norm=chosen),
            "relative_to_extent": {
                **threshold_fraction(points, relative, norm=chosen),
                "fraction_of_extent": float(relative_fraction),
            },
            "extra_thresholds": {
                f"{t:g}": threshold_fraction(points, t, norm=chosen) for t in thresholds[1:]
            },
        }

    return {
        "provenance": (
            "h = particle position (I: Figure 3 axes are labelled h1; the two escape rules "
            "coincide at L=4). Norm not stated in paper -> both reported, linf configured."
        ),
        "configured_norm": norm,
        "by_norm": by_norm,
        "outside_domain": outside_domain_fraction(points, extent),
        "relative_escape_ratio": None,
        "relative_escape_note": (
            "The paper names 'relative escape' (Figure 1 caption) but never defines it. No ratio "
            "is invented here: that would require an oracle escape rate under the same schedule."
        ),
    }


def escape_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Resolve escape options from a run config, with the documented defaults."""
    metrics = (config or {}).get("metrics", {})
    escape = metrics.get("escape", {}) if isinstance(metrics.get("escape"), Mapping) else {}
    return {
        "absolute_threshold": float(escape.get("absolute_threshold", 2.0)),
        "relative_fraction": float(escape.get("relative_fraction", 0.5)),
        "norm": str(escape.get("norm", "linf")),
    }


__all__ = [
    "ESCAPE_NORMS",
    "escape_config",
    "escape_report",
    "norm_value",
    "outside_domain_fraction",
    "threshold_fraction",
]
