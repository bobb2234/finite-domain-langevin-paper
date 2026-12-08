"""Hit-rate and per-mode occupancy under an explicit, parameterised radius.

Provenance
----------
The paper reports a "hit rate" in every table (abstract, Tables 1, 2, A1, §4.3) and **never
defines it** (`docs/PAPER_AUDIT.md` §13; `docs/METRIC_SPEC.md` §1).  A-14 remains unresolved
from the paper.  Everything below is therefore a documented **assumption**, not a reading:

    d_i      = min_k ||x_i - mu_k||      (norm selectable, default l2)
    hit_i    = 1[ d_i <= r_hit ]         (inclusive by default)
    hit_rate = mean_i hit_i              (null when there are no particles)

Consequences fixed here, each stated in ``docs/METRIC_SPEC.md`` §2:

* the rate is **per particle** (deduced from the paper's granularity, not from a sentence);
* two particles in one mode are two hits;
* a particle inside two radii is **one** hit, credited to its nearest centre (ties -> lower index);
* the radius never depends on ``L``, so an L-comparison cannot be circular;
* zero particles gives ``hit_rate = None`` rather than a silent ``0.0``.

The radius is a **required argument**.  There is no module-level constant: the value comes from
``metrics.hit_radius`` in the run's config and is recorded next to every produced report, so a
rate can always be recomputed at another radius from stored samples (A-14's mitigation).

Distances are computed in float64 regardless of the sampling dtype: the metric is a small,
cheap comparison and float64 removes any chance that an on-the-radius point flips because of
float32 rounding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

HIT_NORMS = ("l2", "linf")


def _as_points(points: Any, name: str = "points") -> torch.Tensor:
    """Validate and return a ``(N, D)`` float64 tensor of coordinates."""
    tensor = torch.as_tensor(points, dtype=torch.float64)
    if tensor.ndim == 1:
        tensor = tensor.reshape(1, -1)
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be (N, D), got shape {tuple(tensor.shape)}")
    if tensor.shape[1] < 1:
        raise ValueError(f"{name} must have at least one coordinate")
    return tensor


def _as_centers(centers: Any) -> torch.Tensor:
    tensor = _as_points(centers, "centers")
    if tensor.shape[0] < 1:
        raise ValueError("centers must contain at least one mode")
    return tensor


def _distance(a: torch.Tensor, b: torch.Tensor, norm: str) -> torch.Tensor:
    """Pairwise distance matrix ``(N, K)`` between points ``a`` and centres ``b``."""
    if norm == "l2":
        delta = a[:, None, :] - b[None, :, :]
        return delta.pow(2).sum(dim=-1).sqrt()
    if norm == "linf":
        delta = (a[:, None, :] - b[None, :, :]).abs()
        return delta.max(dim=-1).values
    raise ValueError(f"Unknown norm {norm!r}; expected one of {HIT_NORMS}")


def nearest_mode(
    points: Any,
    centers: Any,
    *,
    norm: str = "l2",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance to and index of the nearest centre for every point.

    Returns ``(distance[N], index[N])`` as float64 / int64 tensors.  Ties are resolved to the
    **lowest** centre index by ``torch.min``'s first-occurrence semantics; this is part of the
    documented convention, not an accident of the implementation.
    """
    a = _as_points(points)
    b = _as_centers(centers)
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"points have D={a.shape[1]} but centers have D={b.shape[1]}")
    if a.shape[0] == 0:
        return torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.long)
    distances = _distance(a, b, norm)
    values, indices = distances.min(dim=1)
    return values, indices


def hit_mask(
    points: Any,
    centers: Any,
    radius: float,
    *,
    norm: str = "l2",
    inclusive: bool = True,
) -> torch.Tensor:
    """Boolean ``(N,)`` mask: is each point within ``radius`` of some centre?"""
    radius = float(radius)
    if not radius > 0:
        raise ValueError(f"radius must be positive, got {radius!r}")
    distance, _ = nearest_mode(points, centers, norm=norm)
    return distance <= radius if inclusive else distance < radius


@dataclass(frozen=True)
class HitReport:
    """One run's hit statistics.  JSON-serialisable through :meth:`as_dict`."""

    radius: float
    norm: str
    inclusive: bool
    n_particles: int
    n_hits: int
    hit_rate: float | None
    unique_modes: int
    n_modes: int
    occupancy: list[int]
    occupancy_fraction: list[float]
    empty_modes: list[int]
    all_modes_hit: bool
    no_modes_hit: bool
    distance_min: float | None
    distance_median: float | None
    distance_max: float | None
    mean_hit_rate_sd: float | None  # binomial SE, informational only
    by_component: dict[str, Any] | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "definition": (
                "per-particle: hit_i = 1[min_k ||x_i - mu_k||_norm <= radius]; "
                "rate = mean_i hit_i; zero particles -> null"
            ),
            "provenance": "C (A-14 unresolved in PAPER_AUDIT section 13; METRIC_SPEC section 2)",
            "radius": self.radius,
            "norm": self.norm,
            "inclusive": self.inclusive,
            "n_particles": self.n_particles,
            "n_hits": self.n_hits,
            "hit_rate": self.hit_rate,
            "binomial_se": self.mean_hit_rate_sd,
            "n_modes": self.n_modes,
            "unique_modes_reached": self.unique_modes,
            "occupancy": list(self.occupancy),
            "occupancy_fraction": list(self.occupancy_fraction),
            "empty_modes": list(self.empty_modes),
            "all_modes_hit": self.all_modes_hit,
            "no_modes_hit": self.no_modes_hit,
            "distance_to_nearest_min": self.distance_min,
            "distance_to_nearest_median": self.distance_median,
            "distance_to_nearest_max": self.distance_max,
            "by_generating_component": self.by_component,
        }


def hit_report(
    points: Any,
    centers: Any,
    radius: float,
    *,
    norm: str = "l2",
    inclusive: bool = True,
    component: Sequence[int] | Any | None = None,
) -> HitReport:
    """Full hit report for one run's final particle positions.

    Parameters
    ----------
    points:
        Final positions, ``(N, D)``.
    centers:
        Mixture centres, ``(K, D)``, in index order.
    radius:
        ``r_hit``; required, never defaulted inside this function.
    component:
        Optional generating-component label per initial particle.  Used only for the
        ``by_generating_component`` *diagnostic*, which is not the metric.
    """
    a = _as_points(points)
    b = _as_centers(centers)
    distance, nearest = nearest_mode(a, b, norm=norm)
    mask = hit_mask(a, b, radius, norm=norm, inclusive=inclusive)
    n = int(a.shape[0])
    k = int(b.shape[0])
    hits = int(mask.sum().item())

    occupancy = torch.zeros(k, dtype=torch.long)
    if hits:
        counted = torch.bincount(nearest[mask], minlength=k)
        occupancy = counted.to(torch.long)

    fractions = (
        [float(v) / hits for v in occupancy.tolist()] if hits else [0.0] * k
    )
    rate = float(hits) / n if n else None
    se = float(np.sqrt(rate * (1.0 - rate) / n)) if (n and rate is not None) else None

    by_component = None
    if component is not None:
        labels = torch.as_tensor(component, dtype=torch.long).reshape(-1)
        if labels.numel() != n:
            raise ValueError(
                f"component labels ({labels.numel()}) must match particles ({n})"
            )
        table: dict[str, Any] = {}
        for index in range(k):
            selected = labels == index
            count = int(selected.sum().item())
            table[str(index)] = {
                "n": count,
                "n_hits": int(mask[selected].sum().item()) if count else 0,
                "hit_rate": (float(mask[selected].float().mean()) if count else None),
            }
        by_component = table

    return HitReport(
        radius=float(radius),
        norm=norm,
        inclusive=bool(inclusive),
        n_particles=n,
        n_hits=hits,
        hit_rate=rate,
        unique_modes=int((occupancy > 0).sum().item()),
        n_modes=k,
        occupancy=[int(v) for v in occupancy.tolist()],
        occupancy_fraction=fractions,
        empty_modes=[int(i) for i in torch.nonzero(occupancy == 0).flatten().tolist()],
        all_modes_hit=bool(k > 0 and int((occupancy > 0).sum().item()) == k),
        no_modes_hit=bool(int((occupancy > 0).sum().item()) == 0),
        distance_min=float(distance.min()) if n else None,
        distance_median=float(distance.median()) if n else None,
        distance_max=float(distance.max()) if n else None,
        mean_hit_rate_sd=se,
        by_component=by_component,
    )


def hit_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Resolve the metric's options from a run config, with documented defaults.

    Only ``radius`` has a config entry that matters scientifically
    (``metrics.hit_radius``).  ``metrics.hit.norm`` / ``metrics.hit.inclusive`` are optional
    and default to the conventions in ``docs/METRIC_SPEC.md`` §2.
    """
    metrics = (config or {}).get("metrics", {})
    hit = metrics.get("hit", {}) if isinstance(metrics.get("hit"), Mapping) else {}
    return {
        "radius": float(metrics["hit_radius"]),
        "norm": str(hit.get("norm", "l2")),
        "inclusive": bool(hit.get("inclusive", True)),
    }


__all__ = [
    "HIT_NORMS",
    "HitReport",
    "hit_config",
    "hit_mask",
    "hit_report",
    "nearest_mode",
]
