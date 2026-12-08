"""Diagnostic score-field evaluation against the exact oracle score.

Purpose
-------
Phase 6 brief §8: compare the model score with the exact score on a **fixed deterministic**
set of points, and report MAE / RMSE / max error / relative error *by region* rather than as
one aggregate number. Nothing here is a metric of sampler success; it is a diagnostic of the
trained score field, and it is not used to tune hyperparameters.

Point sets are built by fixed rules from the mixture itself (no RNG at all), so every run
evaluates exactly the same points and the comparison is reproducible without seeding:

===============  =======================================================================
region           rule
===============  =======================================================================
``centers``      each mode centre, plus +-sigma_data/2 along each axis
``between``      midpoints of every pair of distinct centres (de-duplicated)
``near_boundary`` points on ``|x| = L/2`` at the lattice coordinates that lie inside
``outside``      ``L/2 + {0.5, 1, 2}`` on the same lattice coordinates, plus the four
                 corner directions
``low_density``  centres of the lattice plaquettes (equidistant from four modes)
===============  =======================================================================

Two references are reported, and the difference between them matters:

* ``smoothed`` -- ``grad log p_{sigma_k}``, the *population target of DSM at level k*
  (the model's score at level ``k`` is trained towards this, and nothing else);
* ``unsmoothed`` -- ``grad log p``, the exact oracle score. At small ``sigma`` the two
  coincide; at large ``sigma`` they differ *by construction*, so an error against the
  unsmoothed score at a coarse level is not evidence of a training defect.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import torch

from src.data.gaussian_mixture import GaussianMixture
from src.training.score_matching import NoiseLadder, smoothed_score


# ---------------------------------------------------------------------------------------
# fixed deterministic point sets
# ---------------------------------------------------------------------------------------
def _unique_rows(x: torch.Tensor, decimals: int = 9) -> torch.Tensor:
    """De-duplicate rows while preserving order (rounding only for the comparison key)."""
    keyed = torch.round(x.detach().to(torch.float64) * 10**decimals).to(torch.int64)
    seen: set[tuple[int, ...]] = set()
    keep: list[int] = []
    for i, row in enumerate(keyed.tolist()):
        key = tuple(row)
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return x[keep]


def diagnostic_regions(
    mixture: GaussianMixture,
    half_extent: float,
    dtype: torch.dtype = torch.float64,
    outside_distances: Sequence[float] = (0.5, 1.0, 2.0),
) -> dict[str, torch.Tensor]:
    """The fixed region point sets described in the module docstring."""
    if not float(half_extent) > 0:
        raise ValueError(f"half_extent must be positive, got {half_extent!r}")
    centers = mixture.centers_.to(dtype=dtype)
    sigma = float(mixture.sigma)

    # -- near each mode -----------------------------------------------------------------
    offsets = torch.tensor(
        [[0.0, 0.0], [sigma / 2.0, 0.0], [-sigma / 2.0, 0.0], [0.0, sigma / 2.0], [0.0, -sigma / 2.0]],
        dtype=dtype,
    )
    region_centers = (centers.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1, 2)

    # -- between modes ------------------------------------------------------------------
    n = centers.shape[0]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    region_between = _unique_rows(
        torch.stack([0.5 * (centers[i] + centers[j]) for i, j in pairs])
    )

    # -- on and beyond the boundary -----------------------------------------------------
    axis_values = sorted(
        {
            float(v)
            for v in centers.reshape(-1).tolist()
            if abs(float(v)) <= float(half_extent) + 1e-12
        }
    )
    half = float(half_extent)
    boundary: list[list[float]] = []
    for t in axis_values:
        for sgn in (-1.0, 1.0):
            boundary.append([sgn * half, t])
            boundary.append([t, sgn * half])
    region_boundary = _unique_rows(torch.tensor(boundary, dtype=dtype))

    outside: list[list[float]] = []
    for d in outside_distances:
        for t in axis_values:
            for sgn in (-1.0, 1.0):
                outside.append([sgn * (half + float(d)), t])
                outside.append([t, sgn * (half + float(d))])
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    outside.append([sx * (half + float(d)), sy * (half + float(d))])
    region_outside = _unique_rows(torch.tensor(outside, dtype=dtype))

    # -- low-density plaquette centres ---------------------------------------------------
    xs = sorted({float(v) for v in centers[:, 0].tolist()})
    ys = sorted({float(v) for v in centers[:, 1].tolist()})
    plaquettes: list[list[float]] = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        for y0, y1 in zip(ys[:-1], ys[1:]):
            plaquettes.append([0.5 * (x0 + x1), 0.5 * (y0 + y1)])
    if not plaquettes:  # single-mode or one-dimensional lattice: fall back to axis midpoints
        for a, b in zip(xs[:-1], xs[1:]):
            plaquettes.append([0.5 * (a + b), 0.0])
    region_low_density = _unique_rows(torch.tensor(plaquettes, dtype=dtype))

    return {
        "centers": region_centers,
        "between_modes": region_between,
        "near_boundary": region_boundary,
        "outside": region_outside,
        "low_density": region_low_density,
    }


# ---------------------------------------------------------------------------------------
# error statistics
# ---------------------------------------------------------------------------------------
def score_error_stats(
    pred: torch.Tensor,
    ref: torch.Tensor,
    relative_floor: float = 1e-3,
) -> dict[str, Any]:
    """Error statistics of ``pred`` against ``ref`` for a point set.

    Definitions (``Delta = pred - ref``, both ``(N, D)``):

    * ``mae``  = mean over points of ``||Delta||_2``   (a vector-norm average, so a
      systematic offset in both coordinates is not halved);
    * ``mae_componentwise`` = mean over points and dims of ``|Delta_d|``;
    * ``rmse`` = ``sqrt(mean over points and dims of Delta_d^2)``;
    * ``max_abs`` = max over points of ``||Delta||_2``; ``max_componentwise`` = max ``|Delta_d|``;
    * relative statistics use only points with ``||ref||_2 >= relative_floor``, because
      ``||Delta||/||ref||`` at a near-zero reference divides by nothing but rounding noise.
      The number excluded is reported, not hidden.
    """
    pred = torch.as_tensor(pred, dtype=torch.float64)
    ref = torch.as_tensor(ref, dtype=torch.float64)
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} vs ref {tuple(ref.shape)}")
    diff = pred - ref
    abs_err = torch.linalg.vector_norm(diff, dim=-1)
    ref_norm = torch.linalg.vector_norm(ref, dim=-1)

    mask = ref_norm >= float(relative_floor)
    n_relative = int(mask.sum())
    if n_relative:
        rel = abs_err[mask] / ref_norm[mask]
        relative = {
            "mean": float(rel.mean()),
            "median": float(rel.median()),
            "max": float(rel.max()),
            "n_points": n_relative,
            "floor": float(relative_floor),
        }
    else:
        relative = {"mean": None, "median": None, "max": None, "n_points": 0, "floor": float(relative_floor)}

    return {
        "n_points": int(pred.shape[0]),
        "mae": float(abs_err.mean()),
        "mae_componentwise": float(diff.abs().mean()),
        "rmse": float(torch.sqrt(diff.pow(2).mean())),
        "max_abs": float(abs_err.max()),
        "max_componentwise": float(diff.abs().max()),
        "mean_ref_norm": float(ref_norm.mean()),
        "mean_pred_norm": float(torch.linalg.vector_norm(pred, dim=-1).mean()),
        "cosine_similarity": float(
            torch.nn.functional.cosine_similarity(pred, ref, dim=-1, eps=1e-12).mean()
        ),
        "relative": relative,
    }


def _model_dtype(model: torch.nn.Module) -> torch.dtype:
    return next(model.parameters()).dtype


def score_error_map(
    model: torch.nn.Module,
    mixture: GaussianMixture,
    sigma: float,
    level: int,
    extent: float,
    n: int = 161,
) -> dict[str, torch.Tensor]:
    """Absolute score error on an ``n x n`` lattice over ``[-extent, extent]^2``.

    Plots a *population target* error: model score at ``level`` against the exact smoothed
    score ``grad log p_sigma`` with ``sigma`` the level's own value. The lattice is fixed by
    ``extent`` and ``n`` (no RNG), so figures are reproducible.
    """
    axis = torch.linspace(-float(extent), float(extent), int(n), dtype=torch.float64)
    grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
    points = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)

    model_dtype = _model_dtype(model)
    with torch.enable_grad():
        pred = model.score(
            points.to(dtype=model_dtype),
            torch.full((points.shape[0],), int(level), dtype=torch.long),
        )
    pred = pred.detach().to(torch.float64)
    reference = mixture.to(dtype=mixture.centers_.dtype).score(points)
    error = torch.linalg.vector_norm(pred - reference, dim=-1).reshape(int(n), int(n))

    # The smoothed score is the population target of the trained level; report it too so a
    # figure can show which reference the error is measured against.
    smoothed = smoothed_score(mixture.to(dtype=mixture.centers_.dtype), points, sigma)
    error_vs_smoothed = torch.linalg.vector_norm(pred - smoothed, dim=-1).reshape(int(n), int(n))

    return {
        "x": grid_x,
        "y": grid_y,
        "error_vs_oracle": error,
        "error_vs_smoothed": error_vs_smoothed,
        "pred": pred.reshape(int(n), int(n), 2),
        "reference": reference.reshape(int(n), int(n), 2),
        "smoothed": smoothed.reshape(int(n), int(n), 2),
    }


def score_field_report(
    model: torch.nn.Module,
    mixture: GaussianMixture,
    ladder: NoiseLadder,
    regions: Mapping[str, torch.Tensor],
    levels: Iterable[int],
    relative_floor: float = 1e-3,
) -> dict[str, Any]:
    """Model score vs exact smoothed and unsmoothed scores, per level and per region.

    The model score is evaluated through ``model.score`` -- the single canonical
    ``s = -grad_x E`` in this codebase -- in the model's own dtype, then compared in
    float64 so the comparison itself is not limited by float32 subtraction.
    """
    model_dtype = _model_dtype(model)
    reference = mixture.to(dtype=mixture.centers_.dtype)
    report: dict[str, Any] = {"levels": [], "point_counts": {}}

    for name, points in regions.items():
        report["point_counts"][name] = int(points.shape[0])
    report["point_counts"]["total"] = int(sum(p.shape[0] for p in regions.values()))

    aggregate: dict[str, list[dict[str, Any]]] = {"smoothed": [], "unsmoothed": []}

    for level in levels:
        level = int(level)
        sigma = float(ladder.sigmas(dtype=torch.float64)[level])
        level_entry: dict[str, Any] = {"level": level, "sigma": sigma, "regions": {}}
        for name, points in regions.items():
            x_model = points.to(dtype=model_dtype)
            # ``score`` differentiates the energy, so grad mode must be on; detach at once.
            with torch.enable_grad():
                pred = model.score(
                    x_model, torch.full((x_model.shape[0],), level, dtype=torch.long)
                )
            pred = pred.detach().to(torch.float64)
            ref_smoothed = smoothed_score(reference, points, sigma)
            ref_unsmoothed = reference.score(points)
            stats_smoothed = score_error_stats(pred, ref_smoothed, relative_floor)
            stats_unsmoothed = score_error_stats(pred, ref_unsmoothed, relative_floor)
            level_entry["regions"][name] = {
                "vs_smoothed": stats_smoothed,
                "vs_unsmoothed": stats_unsmoothed,
            }
            aggregate["smoothed"].append(stats_smoothed)
            aggregate["unsmoothed"].append(stats_unsmoothed)
        report["levels"].append(level_entry)

    report["aggregate"] = {
        key: {
            "mae": float(torch.tensor([s["mae"] for s in rows]).mean()),
            "rmse": float(torch.tensor([s["rmse"] for s in rows]).mean()),
            "max_abs": float(torch.tensor([s["max_abs"] for s in rows]).max()),
            "mean_cosine_similarity": float(
                torch.tensor([s["cosine_similarity"] for s in rows]).mean()
            ),
            "n_evaluations": len(rows),
        }
        for key, rows in aggregate.items()
    }
    return report


__all__ = [
    "diagnostic_regions",
    "score_error_map",
    "score_error_stats",
    "score_field_report",
]
