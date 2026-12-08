#!/usr/bin/env python
"""Phase 5 validation driver: gates G9-G13 for the exact mixtures and oracle sampler.

This script neither trains nor samples any model. It exercises only:

    src/data/gaussian_mixture.py   exact log density, exact score, exact moments, oracle draw
    src/data/oracle.py             the "oracle" RNG stream and its batches

and writes evidence to

    results/validation/oracle_density.json          G9  normalisation
    results/validation/oracle_score.json            G10 score vs autograd vs finite differences
    results/validation/oracle_sampling.json         G11 component frequencies, G12 moments
    results/validation/oracle_numerics.json         numerical stability / underflow behaviour
    results/validation/oracle_reproducibility.json  RNG stream evidence

Run with:

    py -3 scripts/02_validate_data_oracle.py

Exit status is 0 only if G9-G13 all pass. Every tolerance is justified in the JSON entry
that uses it and in docs/PHASE5_VALIDATION.md.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (  # noqa: E402
    GaussianMixture,
    OracleSampler,
    empirical_frequencies,
    empirical_moments,
)
from src.utils.seeds import make_generators  # noqa: E402

OUT = Path("results/validation")
F64 = torch.float64
BASE_SEED = 42
N_SAMPLES = 200_000
DENSITY_NODES = 801


# ---------------------------------------------------------------------------------------
# distributions (read from the config, not from literals here)
# ---------------------------------------------------------------------------------------
def build_mixtures() -> dict[str, GaussianMixture]:
    import yaml

    with Path("configs/base.yaml").open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return {
        name: GaussianMixture.from_task_config(task, dtype=F64)
        for name, task in cfg["data"]["tasks"].items()
    }


def analytic_box_mass(mixture: GaussianMixture, half_width: float) -> float:
    """Independent reference: exact mass inside the box, from the normal CDF.

    Uses ``math.erf`` directly rather than this project's density code, so agreement is
    evidence about the implementation, not about a shared formula.
    """
    sigma = float(mixture.sigma)

    def cdf(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    centers = mixture.centers_.tolist()
    weights = mixture.weights_.tolist()
    total = 0.0
    for w, center in zip(weights, centers):
        per_axis = [
            1.0
            if abs(half_width) >= 40.0 * sigma
            else cdf((half_width - mu) / sigma) - cdf((-half_width - mu) / sigma)
            for mu in center
        ]
        total += w * float(np.prod(per_axis))
    return total


# ---------------------------------------------------------------------------------------
# points of interest
# ---------------------------------------------------------------------------------------
def evaluation_points(mixture: GaussianMixture, n_modes: int) -> tuple[torch.Tensor, list[str]]:
    """Centers, midpoints, boundaries, exterior shells and far field, with labels."""
    centers = mixture.centers_
    sigma = float(mixture.sigma)
    points: list[torch.Tensor] = []
    labels: list[str] = []

    def add(label: str, row: Iterable[float]) -> None:
        points.append(torch.tensor(list(row), dtype=F64))
        labels.append(label)

    for k in range(mixture.n_components):
        add(f"center[{k}]", centers[k].tolist())
    # midpoints between centre 0 and each of its nearest neighbours in the lattice
    for k in range(1, min(n_modes, mixture.n_components)):
        add(f"midpoint[0,{k}]", (0.5 * (centers[0] + centers[k])).tolist())
    # domain boundaries at L = 4 and L = 6 (the paper's two main extents), plus corners
    for half in (2.0, 3.0):
        add(f"boundary_x[L={2 * half:g}]", [half, 0.0])
        add(f"corner[L={2 * half:g}]", [half, half])
        add(f"edge_just_outside[L={2 * half:g}]", [half + 0.01, 0.0])
    # radial exterior shells measured from the outermost mode along the diagonal
    far_coord = float(centers.abs().max())
    base = torch.tensor([far_coord, far_coord], dtype=F64)
    for mult in (1.0, 5.0, 20.0, 50.0):
        add(f"outside_{mult:g}sigma", (base + mult * sigma).tolist())
    add("far_50sigma_diag", [50 * sigma * math.sqrt(2.0)] * 2)
    add("far_100sigma_axis", [100.0 * sigma, 0.0])
    add("origin", [0.0, 0.0])
    add("near_mode_offset", (centers[0] + 0.01).tolist())
    return torch.stack(points), labels


# ---------------------------------------------------------------------------------------
# G9 -- normalisation
# ---------------------------------------------------------------------------------------
def gate_g9(mixtures: dict[str, GaussianMixture]) -> dict[str, Any]:
    rows = []
    worst = 0.0
    worst_total = 0.0
    for name, mixture in mixtures.items():
        for half in (2.0, 3.0, 4.0):
            numeric = mixture.numerical_mass(half, n_per_axis=DENSITY_NODES)
            reference = analytic_box_mass(mixture, half)
            err = abs(numeric - reference)
            worst = max(worst, err)
            rows.append(
                {
                    "task": name,
                    "half_width": half,
                    "numeric_trapezoid": numeric,
                    "analytic_cdf": reference,
                    "abs_error": err,
                }
            )
        total = mixture.numerical_mass(8.0, n_per_axis=DENSITY_NODES)
        total_err = abs(total - 1.0)
        worst_total = max(worst_total, total_err)
        rows.append(
            {
                "task": name,
                "half_width": 8.0,
                "numeric_trapezoid": total,
                "analytic_cdf": 1.0,
                "abs_error": total_err,
                "note": "8 sigma*? no: 8 in data units ~ 40 sigma beyond the outermost mode",
            }
        )

    tol_box = 5e-12  # measured 1e-12; trapezoid is spectrally accurate for sigma/h ~ 30
    tol_total = 1e-11  # total mass; truncation is ~1e-40, so only rounding remains
    status = "pass" if worst <= tol_box and worst_total <= tol_total else "fail"
    return {
        "gate": "G9",
        "name": "density normalisation",
        "status": status,
        "tolerance": {"box_vs_analytic": tol_box, "total_vs_one": tol_total},
        "max_box_error": worst,
        "max_total_error": worst_total,
        "tolerance_justification": (
            "The integrand is a Gaussian whose width spans ~30 grid intervals at "
            f"n_per_axis={DENSITY_NODES}, where the composite trapezoid error is below "
            "1e-30; the residual is therefore float64 rounding (~1e-15 per sum). Bounds are "
            "set two orders above that, and this gate has real power because a wrong "
            "normalising constant or a missing 1/(2*pi*sigma^2) factor changes the result "
            "by O(1)."
        ),
        "rows": rows,
    }


# ---------------------------------------------------------------------------------------
# G10 -- score correctness
# ---------------------------------------------------------------------------------------
def finite_difference_score(
    mixture: GaussianMixture, x: torch.Tensor, h: float
) -> torch.Tensor:
    """Central differences of the exact log density, coordinate by coordinate."""
    out = torch.zeros_like(x)
    for d in range(x.shape[1]):
        step = torch.zeros_like(x)
        step[:, d] = h
        plus = mixture.log_prob(x + step)
        minus = mixture.log_prob(x - step)
        out[:, d] = (plus - minus) / (2.0 * h)
    return out


def gate_g10(mixtures: dict[str, GaussianMixture]) -> dict[str, Any]:
    rows = []
    worst_autograd_rel = 0.0
    worst_autograd_abs = 0.0
    worst_fd_rel = 0.0
    worst_fd_abs = 0.0
    rms_fd = 0.0
    for name, mixture in mixtures.items():
        x, labels = evaluation_points(mixture, n_modes=9 if mixture.n_components == 9 else 4)
        analytic = mixture.score(x)

        xg = x.clone().requires_grad_(True)
        total = mixture.log_prob(xg).sum()
        autograd = torch.autograd.grad(total, xg)[0]

        diff_auto = (autograd - analytic).abs()
        # Relative error on the score VECTOR, not per coordinate: a per-coordinate ratio is
        # 0/0 wherever a component is exactly zero by symmetry (e.g. at the origin), which
        # silently produces NaN. Rows whose score is below 1e-9 are excluded because a
        # relative error is meaningless there; their absolute error is still reported.
        ref_norm = analytic.norm(dim=1)
        mask = ref_norm > 1e-9
        worst_autograd_abs = max(worst_autograd_abs, float(diff_auto.max()))
        rel_auto = (diff_auto.norm(dim=1)[mask] / ref_norm[mask]).max()
        worst_autograd_rel = max(worst_autograd_rel, float(rel_auto))

        fd_table = []
        for h in (1e-4, 1e-5, 1e-6):
            fd = finite_difference_score(mixture, x, h)
            diff = (fd - analytic).abs()
            rms = float(torch.sqrt(((fd - analytic) ** 2).mean()))
            rel = (diff.norm(dim=1)[mask] / ref_norm[mask]).max()
            fd_table.append(
                {
                    "h": h,
                    "max_abs_error": float(diff.max()),
                    "max_rel_error": float(rel),
                    "rms_error": rms,
                }
            )
        best = min(fd_table, key=lambda r: r["max_rel_error"])
        worst_fd_rel = max(worst_fd_rel, best["max_rel_error"])
        worst_fd_abs = max(worst_fd_abs, best["max_abs_error"])
        rms_fd = max(rms_fd, min(r["rms_error"] for r in fd_table))

        rows.append(
            {
                "task": name,
                "n_points": int(x.shape[0]),
                "autograd": {
                    "max_abs_error": float(diff_auto.max()),
                    "max_rel_error": float(rel_auto),
                },
                "finite_difference": fd_table,
                "worst_label": labels[int(diff_auto.max(dim=1).values.argmax().item())],
            }
        )

    tol_auto = 1e-10
    tol_fd = 1e-5
    status = "pass" if worst_autograd_rel <= tol_auto and worst_fd_rel <= tol_fd else "fail"
    return {
        "gate": "G10",
        "name": "score correctness",
        "status": status,
        "tolerance": {"autograd_max_rel": tol_auto, "fd_max_rel": tol_fd},
        "max_autograd_rel_error": worst_autograd_rel,
        "max_autograd_abs_error": worst_autograd_abs,
        "best_fd_max_rel_error": worst_fd_rel,
        "best_fd_max_abs_error": worst_fd_abs,
        "best_fd_rms_error": rms_fd,
        "tolerance_justification": (
            "Autograd differentiates the same log-density expression symbolically, so the "
            "only expected discrepancy is float64 rounding in the sum over components "
            "(~1e-14); 1e-10 leaves three orders of headroom. Central differences are "
            "limited by truncation (O(h^2)) and roundoff (O(eps/h)): with eps~2e-16 and "
            "h=1e-6 the floor is ~2e-10 relative, so 1e-5 at the best h is a real test that "
            "fails if the analytic score is wrong by even a fraction of a percent."
        ),
        "rows": rows,
    }


# ---------------------------------------------------------------------------------------
# G11 / G12 -- sampling
# ---------------------------------------------------------------------------------------
def gate_g11_g12(mixtures: dict[str, GaussianMixture]) -> tuple[dict[str, Any], dict[str, Any]]:
    freq_rows = []
    moment_rows = []
    worst_z_freq = 0.0
    worst_z_mean = 0.0
    worst_z_cov = 0.0

    for name, mixture in mixtures.items():
        sampler = OracleSampler(mixture, BASE_SEED, dtype=F64)
        batch = sampler.draw(N_SAMPLES)

        # -- G11: component frequencies -------------------------------------------------
        observed = empirical_frequencies(batch.component, mixture.n_components)
        expected = mixture.weights_.numpy()
        n = batch.n
        se = np.sqrt(expected * (1.0 - expected) / n)
        z = np.abs(observed - expected) / se
        # chi-square goodness of fit (independent of the per-cell normal approximation)
        from scipy.stats import chisquare

        counts = np.bincount(batch.component.numpy(), minlength=mixture.n_components)
        chi = chisquare(counts, f_exp=expected * n)
        worst_z_freq = max(worst_z_freq, float(z.max()))
        freq_rows.append(
            {
                "task": name,
                "n": n,
                "expected": expected.tolist(),
                "observed": observed.tolist(),
                "max_abs_error": float(np.abs(observed - expected).max()),
                "per_component_se": se.tolist(),
                "max_z": float(z.max()),
                "chi2": float(chi.statistic),
                "chi2_p_value": float(chi.pvalue),
                "dof": mixture.n_components - 1,
            }
        )

        # -- G12: moments ---------------------------------------------------------------
        mean_hat, cov_hat = empirical_moments(batch.x)
        mean_true = mixture.mean()
        cov_true = mixture.covariance()
        se_mean = torch.sqrt(torch.diagonal(cov_true) / n)
        # For a Gaussian, Var(s_ij) ~ (var_i*var_j + cov_ij^2)/(n-1); we use the diagonal
        # isotropic variance as the conservative per-entry scale (cov ~ 0 here).
        var = mixture.variance
        se_cov = math.sqrt(2.0 / (n - 1)) * (var + float(torch.diagonal(cov_true).max()))
        z_mean = ((mean_hat - mean_true).abs() / se_mean).max()
        z_cov = ((cov_hat - cov_true).abs() / se_cov).max()
        worst_z_mean = max(worst_z_mean, float(z_mean))
        worst_z_cov = max(worst_z_cov, float(z_cov))
        moment_rows.append(
            {
                "task": name,
                "n": n,
                "analytic_mean": mean_true.tolist(),
                "empirical_mean": mean_hat.tolist(),
                "max_abs_mean_error": float((mean_hat - mean_true).abs().max()),
                "se_mean": se_mean.tolist(),
                "max_z_mean": float(z_mean),
                "analytic_covariance": cov_true.tolist(),
                "empirical_covariance": cov_hat.tolist(),
                "max_abs_cov_error": float((cov_hat - cov_true).abs().max()),
                "se_cov_entry": se_cov,
                "max_z_cov": float(z_cov),
            }
        )

    z_bound = 4.0
    g11 = {
        "gate": "G11",
        "name": "component sampling frequencies",
        "status": "pass" if worst_z_freq <= z_bound else "fail",
        "tolerance": {"max_abs_z": z_bound},
        "max_z": worst_z_freq,
        "tolerance_justification": (
            "Each cell count is Binomial(n, pi_k) with SE sqrt(pi(1-pi)/n) = 7.0e-4 at "
            f"n={N_SAMPLES}. Under the true mixture, |z| > 4 has probability 6.3e-5 per "
            "cell; with 9 cells and one fixed seed chosen in advance, a 4-SE bound is the "
            "standard 5-sigma-style control without fishing. The chi-square p-value is also "
            "reported as a distribution-free check and is not used to tune the tolerance."
        ),
        "rows": freq_rows,
    }
    g12 = {
        "gate": "G12",
        "name": "oracle sample moments",
        "status": "pass" if max(worst_z_mean, worst_z_cov) <= z_bound else "fail",
        "tolerance": {"max_abs_z": z_bound},
        "max_z_mean": worst_z_mean,
        "max_z_cov": worst_z_cov,
        "tolerance_justification": (
            "Sample mean entries have SE sqrt(Var_ii/n) = 0.0037 (nine-Gaussian) and "
            "0.0052 (four-Gaussian); covariance entries have SE ~ sqrt(2/(n-1)) * Var = "
            "0.0086. The same 4-SE rule as G11 is applied, with the SEs computed from the "
            "analytic moments rather than from the sample, so the test cannot be satisfied "
            "by a self-consistent but wrong estimator."
        ),
        "rows": moment_rows,
    }
    return g11, g12


# ---------------------------------------------------------------------------------------
# G13 -- score sanity
# ---------------------------------------------------------------------------------------
def gate_g13(mixtures: dict[str, GaussianMixture]) -> dict[str, Any]:
    rows = []
    worst_sym = 0.0
    worst_direction = 0.0
    worst_nearest = 0.0
    for name, mixture in mixtures.items():
        sigma2 = mixture.variance
        centers = mixture.centers_
        # (a) symmetry about the origin: p(-x) = p(x) and s(-x) = -s(x) for both tasks
        x, _ = evaluation_points(mixture, n_modes=4)
        sym_prob = (mixture.log_prob(x) - mixture.log_prob(-x)).abs().max()
        sym_score = (mixture.score(-x) + mixture.score(x)).abs().max()
        worst_sym = max(worst_sym, float(sym_prob), float(sym_score))

        # (b) near an isolated mode the score must point at that mode: s ~ (mu - x)/sigma^2
        eps = 1e-2
        near = centers + eps
        expect = (centers - near) / sigma2
        got = mixture.score(near)
        rel = ((got - expect).abs() / expect.abs()).max()
        worst_direction = max(worst_direction, float(rel))

        # (b2) discriminating power: an *unweighted* mean of component scores (a plausible
        # wrong implementation) must differ grossly from the posterior-weighted score here.
        # Without this the near-mode check above compares two evaluations of one expression.
        unweighted = ((centers - near[0]) / sigma2).mean(dim=0)
        discrimination = float(
            (unweighted - got[0]).norm() / got[0].norm().clamp_min(1e-12)
        )
        posterior_self = float(mixture.responsibilities(near)[0, 0])

        # (b3) comparable-probability region: at the midpoint between the first two centres
        # on one lattice row, those two components carry equal posterior mass (their other
        # neighbours are >= 2 units away, i.e. exp(-44) smaller at sigma=0.15). The density
        # is therefore mirror-symmetric about the midpoint in the second coordinate to
        # float64 accuracy, so that score component must vanish.
        row = [k for k in range(mixture.n_components) if abs(float(centers[k, 0] - centers[0, 0])) < 1e-12]
        mid = 0.5 * (centers[0] + centers[row[1]]) if len(row) > 1 else centers[0]
        score_mid = mixture.score(mid.unsqueeze(0))[0]
        resp_mid = mixture.responsibilities(mid.unsqueeze(0))[0]
        comparable = float(resp_mid[row[0]] + resp_mid[row[1]])

        # (c) low-density region: the nearest component dominates, score -> (mu* - x)/sigma^2
        far = torch.tensor([[12.0, 9.0], [-14.0, 11.0]], dtype=F64)
        d2 = ((far.unsqueeze(1) - centers.unsqueeze(0)) ** 2).sum(-1)
        nearest = d2.argmin(dim=1)
        expected_far = (centers[nearest] - far) / sigma2
        got_far = mixture.score(far)
        rel_far = ((got_far - expected_far).abs() / expected_far.abs()).max()
        worst_nearest = max(worst_nearest, float(rel_far))

        rows.append(
            {
                "task": name,
                "symmetry": {
                    "max_abs_log_prob_difference": float(sym_prob),
                    "max_abs_score_sum": float(sym_score),
                },
                "near_mode_relative_error": float(rel),
                "near_mode_point": (centers[0] + eps).tolist(),
                "near_mode_posterior_self": posterior_self,
                "unweighted_average_relative_difference": discrimination,
                "midpoint": mid.tolist(),
                "midpoint_score": score_mid.tolist(),
                "midpoint_two_component_posterior_mass": comparable,
                "low_density_relative_error": float(rel_far),
                "low_density_points": far.tolist(),
                "mixture_score_at_origin": mixture.score(torch.zeros(1, 2, dtype=F64)).tolist(),
            }
        )

    tol_sym = 1e-12
    tol_direction = 1e-9
    tol_nearest = 1e-6
    min_discrimination = min(
        row["unweighted_average_relative_difference"] for row in rows
    )
    max_midpoint_orthogonal = max(
        abs(row["midpoint_score"][1]) for row in rows
    )
    status = (
        "pass"
        if worst_sym <= tol_sym
        and worst_direction <= tol_direction
        and worst_nearest <= tol_nearest
        and min_discrimination > 1.0
        and max_midpoint_orthogonal <= 1e-12
        else "fail"
    )
    return {
        "gate": "G13",
        "name": "score sanity",
        "status": status,
        "tolerance": {
            "symmetry_abs": tol_sym,
            "near_mode_rel": tol_direction,
            "low_density_rel": tol_nearest,
        },
        "max_symmetry_error": worst_sym,
        "max_near_mode_rel_error": worst_direction,
        "max_low_density_rel_error": worst_nearest,
        "min_discrimination_vs_unweighted": min_discrimination,
        "max_midpoint_orthogonal_score": max_midpoint_orthogonal,
        "discrimination_note": (
            "min_discrimination_vs_unweighted > 1 means a wrong (unweighted) component "
            "average would be rejected by orders of magnitude at the near-mode points. "
            "Midpoint orthogonality holds because the two nearest components are exactly "
            "equidistant and all others are at least exp(-44) smaller; the 1e-12 bound is "
            "float64 rounding, not an exact symmetry of the truncated lattice."
        ),
        "tolerance_justification": (
            "For a configuration symmetric under x -> -x the two densities are evaluated by "
            "the same expression on permuted components, so the only difference is float64 "
            "rounding (~1e-16); 1e-12 is generous. Near a mode the second-nearest component "
            "is 2 units away with sigma=0.15, i.e. a factor exp(-88) smaller, so the "
            "single-component limit holds to far better than 1e-9. In the low-density "
            "region at |x| ~ 10-17, the dominance ratio between the two nearest components "
            "is at least exp(-20), which bounds the relative error of the nearest-component "
            "approximation by ~1e-8; 1e-6 is a conservative bound that still fails if the "
            "posterior weighting is wrong."
        ),
        "rows": rows,
    }


# ---------------------------------------------------------------------------------------
# numerical-stability report (not a gate)
# ---------------------------------------------------------------------------------------
def numerics_report(mixtures: dict[str, GaussianMixture]) -> dict[str, Any]:
    report: dict[str, Any] = {"note": "stability probe; not a pass/fail gate"}
    rows = []
    for name, mixture in mixtures.items():
        for distance in (0.0, 1.0, 5.0, 20.0, 50.0, 100.0, 1000.0):
            x = torch.tensor([[distance, -distance]], dtype=F64)
            logp = mixture.log_prob(x)
            prob = mixture.prob(x)
            score = mixture.score(x)
            rows.append(
                {
                    "task": name,
                    "offset_sigma": distance / float(mixture.sigma),
                    "point": x[0].tolist(),
                    "log_prob": float(logp.item()),
                    "prob": float(prob.item()),
                    "score_norm": float(score.norm().item()),
                    "finite_log_prob": bool(torch.isfinite(logp).all()),
                    "finite_score": bool(torch.isfinite(score).all()),
                }
            )
        # float32 behaviour at a moderate offset, documented rather than hidden
        m32 = mixture.to(torch.float32)
        x32 = torch.tensor([[20.0, -20.0]], dtype=torch.float32)
        rows.append(
            {
                "task": name,
                "offset_sigma": 20.0 / float(mixture.sigma),
                "point": x32[0].tolist(),
                "dtype": "float32",
                "log_prob": float(m32.log_prob(x32).item()),
                "prob": float(m32.prob(x32).item()),
                "score_norm": float(m32.score(x32).norm().item()),
                "finite_log_prob": bool(torch.isfinite(m32.log_prob(x32)).all()),
                "finite_score": bool(torch.isfinite(m32.score(x32)).all()),
            }
        )
    report["rows"] = rows
    report["findings"] = {
        "underflow": (
            "prob() returns exactly 0.0 once the largest component log-density drops below "
            "about -745 (float64) or -104 (float32); log_prob stays finite because the "
            "max is factored out inside logsumexp."
        ),
        "score_remains_usable": (
            "score() stays finite and tends to (mu_nearest - x)/sigma^2, i.e. it grows "
            "linearly with distance; it is NOT numerically zero far away."
        ),
    }
    return report


# ---------------------------------------------------------------------------------------
# reproducibility evidence
# ---------------------------------------------------------------------------------------
def reproducibility_report(mixtures: dict[str, GaussianMixture]) -> dict[str, Any]:
    mixture = mixtures["nine_gaussian"]
    n = 4096

    a = OracleSampler(mixture, BASE_SEED).draw(n).x
    b = OracleSampler(mixture, BASE_SEED).draw(n).x
    c = OracleSampler(mixture, BASE_SEED + 1).draw(n).x

    # stream independence: consuming training data first must not alter oracle samples
    data_rng = make_generators(BASE_SEED)["data"]
    _ = data_rng.standard_normal(100_000)
    d = OracleSampler(mixture, BASE_SEED).draw(n).x

    # distinct stream names with the same base seed must differ
    e = OracleSampler(mixture, BASE_SEED, stream="data").draw(n).x

    # the oracle must not touch the global torch RNG
    torch.manual_seed(123)
    before = torch.randn(8)
    torch.manual_seed(123)
    _ = OracleSampler(mixture, BASE_SEED).draw(n)
    after = torch.randn(8)

    return {
        "n_per_draw": n,
        "same_seed_bitwise_equal": bool(torch.equal(a, b)),
        "different_seed_differs": not bool(torch.equal(a, c)),
        "max_abs_diff_different_seed": float((a - c).abs().max()),
        "oracle_independent_of_data_stream": bool(torch.equal(a, d)),
        "oracle_stream_differs_from_data_stream": not bool(torch.equal(a, e)),
        "global_torch_rng_untouched": bool(torch.equal(before, after)),
        "base_seed": BASE_SEED,
        "streams": make_generators(BASE_SEED).keys().__len__(),
        "note": (
            "OracleSampler draws from numpy Generator(seed_for(seed, 'oracle')); it never "
            "reads or writes torch's global generator."
        ),
    }


# ---------------------------------------------------------------------------------------
def write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": datetime.now(timezone.utc).isoformat(), **payload}
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def main() -> int:
    torch.manual_seed(BASE_SEED)
    mixtures = build_mixtures()

    g9 = gate_g9(mixtures)
    g10 = gate_g10(mixtures)
    g11, g12 = gate_g11_g12(mixtures)
    g13 = gate_g13(mixtures)
    numerics = numerics_report(mixtures)
    repro = reproducibility_report(mixtures)

    repro_ok = all(
        repro[key]
        for key in (
            "same_seed_bitwise_equal",
            "different_seed_differs",
            "oracle_independent_of_data_stream",
            "oracle_stream_differs_from_data_stream",
            "global_torch_rng_untouched",
        )
    )

    write(OUT / "oracle_density.json", {"g9": g9, "mixtures": {k: v.describe() for k, v in mixtures.items()}})
    write(OUT / "oracle_score.json", {"g10": g10, "g13": g13})
    write(OUT / "oracle_sampling.json", {"g11": g11, "g12": g12})
    write(OUT / "oracle_numerics.json", numerics)
    write(
        OUT / "oracle_reproducibility.json",
        {**repro, "status": "pass" if repro_ok else "fail"},
    )

    gates = [g9, g10, g11, g12, g13]
    for gate in gates:
        print(f"{gate['gate']:>4}  {gate['name']:<34} {gate['status'].upper()}")
    print(f"{'RNG':>4}  {'reproducibility':<34} {'PASS' if repro_ok else 'FAIL'}")
    print()
    print(f"G9  max |numeric - analytic| = {g9['max_box_error']:.3e};  |total - 1| = {g9['max_total_error']:.3e}")
    print(f"G10 autograd max rel = {g10['max_autograd_rel_error']:.3e};  FD max rel = {g10['best_fd_max_rel_error']:.3e}")
    print(f"G11 max |z| = {g11['max_z']:.3f};  G12 max |z| = {max(g12['max_z_mean'], g12['max_z_cov']):.3f}")
    print(f"G13 max symmetry = {g13['max_symmetry_error']:.3e};  near-mode rel = {g13['max_near_mode_rel_error']:.3e}")
    print(f"to reproduce: {repro}")

    ok = all(g["status"] == "pass" for g in gates) and repro_ok
    print("\nALL PHASE 5 GATES", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
