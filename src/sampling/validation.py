"""Analytic validation of the Langevin sampler, independent of any trained model.

Five checks, each with a result that can be stated as a number rather than an impression.  They
are used twice: by ``tests/test_langevin_sampler.py`` as the CI gate, and by
``scripts/04_sample_langevin.py`` to write ``results/validation/phase7_sampler_validation.json``
so the measured values exist as an artifact and not only in a test log.

The reference score comes from the same canonical path as every model — a scalar energy
differentiated by :class:`src.models.base.EnergyModel.score` — so these tests exercise the
sampler and the score convention together, not a parallel implementation
(brief Stage 5, test E).

Tolerances are **module constants fixed before any run** and are echoed into every result:

* ``STATIONARY_TOLERANCE = 0.02`` — the Monte-Carlo standard error of the variance estimator at
  ``n_chains = 200_000``, ``steps = 50``, ``a = 0.75`` is ≈ 0.6 %, so 2 % is ≈ 3σ.  The
  discriminating signal is much larger: the two epsilon conventions differ by ≈ 17 % at
  ``epsilon = 0.5``.
* ``ZERO_SCORE_TOLERANCE = 0.01`` — variance of ``T * epsilon * N(0, 1)``; the MC error at
  ``n = 100_000`` is ≈ 0.45 %.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from src.models.base import EnergyModel
from src.sampling.langevin import LangevinConfig, LangevinSampler
from src.training.score_matching import NoiseLadder

STATIONARY_TOLERANCE = 0.02
ZERO_SCORE_TOLERANCE = 0.01
STATIONARY_EPSILON = 0.5
STATIONARY_TAU = 1.0
STATIONARY_CHAINS = 200_000
STATIONARY_STEPS = 50
ZERO_SCORE_CHAINS = 100_000
ZERO_SCORE_STEPS = 20
ZERO_SCORE_EPSILON = 0.005
RNG_SEED = 20_261_202


class AnalyticQuadraticEnergy(EnergyModel):
    """``E(x) = ||x - c||^2 / (2 tau^2)``; score ``-(x - c)/tau^2``, level-independent."""

    model_name = "analytic_quadratic"

    def __init__(self, tau: float = STATIONARY_TAU, center: tuple[float, float] = (0.0, 0.0)):
        super().__init__()
        self.tau = float(tau)
        self.register_buffer("center", torch.tensor(center, dtype=torch.float64))

    def energy(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        return (x - self.center).pow(2).sum(dim=1) / (2.0 * self.tau**2)


class ZeroScoreEnergy(EnergyModel):
    """``E(x) = 0``; the score is identically zero, so only the noise term acts."""

    model_name = "zero_score"

    def energy(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        return (x * 0.0).sum(dim=1)


def single_level(extent: float = 6.0) -> NoiseLadder:
    """A one-level ladder, so ``total_steps == steps_per_level`` exactly."""
    return NoiseLadder(sigma_max=1.0, sigma_min=1.0, n_levels=1)


def _var(values: torch.Tensor) -> float:
    flat = values.reshape(-1).to(torch.float64)
    return float(flat.var(unbiased=True))


def exact_stationary_variance(epsilon: float, tau: float, convention: str = "half") -> float:
    """Closed-form stationary variance of the discrete recursion (not the continuum limit)."""
    if convention == "half":
        return tau**2 / (1.0 - epsilon / (4.0 * tau**2))
    if convention == "full":
        return tau**2 / (1.0 - epsilon / (2.0 * tau**2))
    raise ValueError(f"Unknown convention {convention!r}")


def stationary_variance_check(
    *,
    convention: str = "half",
    epsilon: float = STATIONARY_EPSILON,
    tau: float = STATIONARY_TAU,
    n_chains: int = STATIONARY_CHAINS,
    steps: int = STATIONARY_STEPS,
    seed: int = RNG_SEED,
    tolerance: float = STATIONARY_TOLERANCE,
) -> dict[str, Any]:
    """Test A: does the chain preserve the analytic stationary variance?

    ``x_0`` is drawn from the *exact* discrete stationary law, so the ensemble stays stationary
    under a correct recursion.  A wrong drift/noise pair moves the measured variance away from
    ``V_exact`` (≈ 17 % at these settings), far beyond the 2 % tolerance.
    """
    expected = exact_stationary_variance(epsilon, tau, convention)
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal((int(n_chains), 2)) * math.sqrt(expected)

    config = LangevinConfig(
        epsilon=epsilon,
        epsilon_convention=convention,
        init="gaussian",
        anneal=True,
        extent=6.0,
        n_levels=1,
        steps_per_level=int(steps),
        trajectory_stride=int(steps),
    )
    sampler = LangevinSampler(
        AnalyticQuadraticEnergy(tau=tau),
        single_level(),
        config,
        seed=seed,
        dtype=torch.float64,
    )
    result = sampler.run(int(n_chains), x0=torch.as_tensor(x0, dtype=torch.float64))
    measured = _var(result.final)
    rel_exact = abs(measured - expected) / expected
    rel_continuum = abs(measured - tau**2) / tau**2

    return {
        "test": "A_stationary_variance",
        "convention": convention,
        "epsilon": float(epsilon),
        "tau": float(tau),
        "drift_coefficient_alpha": config.drift_and_noise()[0],
        "noise_std": config.drift_and_noise()[1],
        "n_chains": int(n_chains),
        "steps": int(steps),
        "seed": int(seed),
        "expected_variance_exact_discrete": expected,
        "expected_variance_continuum_tau_squared": float(tau**2),
        "measured_variance": measured,
        "relative_error_vs_exact": rel_exact,
        "relative_error_vs_continuum": rel_continuum,
        "tolerance": float(tolerance),
        "passed": bool(rel_exact <= tolerance),
        "note": (
            "Compared with the exact discrete stationary variance, so that discretisation bias is "
            "not mistaken for a sampler bug. The gap to tau^2 is reported separately as the "
            "measured bias; it equals epsilon/(4 tau^2) for the half convention."
        ),
    }


def zero_score_check(
    *,
    epsilon: float = ZERO_SCORE_EPSILON,
    n_chains: int = ZERO_SCORE_CHAINS,
    steps: int = ZERO_SCORE_STEPS,
    seed: int = RNG_SEED,
    tolerance: float = ZERO_SCORE_TOLERANCE,
) -> dict[str, Any]:
    """Test B: with a zero score the state must be pure accumulated noise."""
    out: dict[str, Any] = {"test": "B_zero_score"}
    for convention in ("half", "full"):
        config = LangevinConfig(
            epsilon=epsilon,
            epsilon_convention=convention,
            init="gaussian",
            extent=6.0,
            n_levels=1,
            steps_per_level=int(steps),
            trajectory_stride=int(steps),
        )
        sampler = LangevinSampler(
            ZeroScoreEnergy(), single_level(), config, seed=seed, dtype=torch.float64
        )
        result = sampler.run(
            int(n_chains), x0=torch.zeros(int(n_chains), 2, dtype=torch.float64)
        )
        _, noise_std = config.drift_and_noise()
        expected = float(steps) * noise_std**2
        measured = _var(result.final)
        mean = float(result.final.mean())
        spread = float(result.final.std())
        n_values = int(result.final.numel())
        out[convention] = {
            "epsilon": float(epsilon),
            "steps": int(steps),
            "expected_variance": expected,
            "measured_variance": measured,
            "relative_error": abs(measured - expected) / expected,
            "measured_mean": mean,
            "mean_within_4se": bool(abs(mean) <= 4.0 * spread / math.sqrt(n_values)),
            "tolerance": float(tolerance),
            "passed": bool(abs(measured - expected) / expected <= tolerance),
        }
    out["variance_ratio_full_over_half"] = (
        out["full"]["measured_variance"] / out["half"]["measured_variance"]
    )
    out["expected_ratio"] = 2.0
    out["ratio_passed"] = bool(abs(out["variance_ratio_full_over_half"] - 2.0) <= 0.02)
    out["passed"] = bool(
        out["half"]["passed"]
        and out["full"]["passed"]
        and out["ratio_passed"]
        and out["half"]["mean_within_4se"]
        and out["full"]["mean_within_4se"]
    )
    return out


def determinism_check(seed: int = 42) -> dict[str, Any]:
    """Test C: same seed/config/device is bitwise identical; a different seed is not."""

    def run(seed_value: int):
        config = LangevinConfig(
            epsilon=0.005,
            epsilon_convention="half",
            init="gaussian",
            extent=6.0,
            n_levels=3,
            steps_per_level=5,
            trajectory_stride=1,
        )
        sampler = LangevinSampler(
            AnalyticQuadraticEnergy(tau=1.5, center=(0.5, -0.5)),
            NoiseLadder(sigma_max=0.5, sigma_min=0.01, n_levels=3),
            config,
            seed=seed_value,
            dtype=torch.float64,
        )
        return sampler.run(32)

    a = run(seed)
    b = run(seed)
    c = run(seed + 1)
    same_final = bool(torch.equal(a.final, b.final))
    same_trajectory = bool(torch.equal(a.trajectory, b.trajectory))
    same_rows = a.per_step == b.per_step
    different_seed = not bool(torch.equal(a.final, c.final))
    return {
        "test": "C_determinism",
        "seed": int(seed),
        "bitwise_identical_final": same_final,
        "bitwise_identical_trajectory": same_trajectory,
        "identical_per_step_rows": bool(same_rows),
        "different_seed_changes_trajectory": bool(different_seed),
        "passed": bool(same_final and same_trajectory and same_rows and different_seed),
    }


def outside_domain_check(seed: int = 42) -> dict[str, Any]:
    """Test D: positions may leave the box, are never clipped, and clamping is opt-in."""
    extent = 1.0

    def run(clamp: bool):
        config = LangevinConfig(
            epsilon=0.01,
            epsilon_convention="half",
            init="gaussian",
            clamp_to_grid=clamp,
            extent=extent,
            n_levels=1,
            steps_per_level=100,
            trajectory_stride=50,
        )
        sampler = LangevinSampler(
            ZeroScoreEnergy(), single_level(extent), config, seed=seed, dtype=torch.float64
        )
        return sampler.run(500, x0=torch.zeros(500, 2, dtype=torch.float64))

    free = run(False)
    half = extent / 2.0
    outside = (free.final.abs() > half).any(dim=1)
    clamped = run(True)

    return {
        "test": "D_outside_domain",
        "extent": extent,
        "n_particles": int(free.final.shape[0]),
        "unclamped": {
            "max_abs_coordinate": float(free.final.abs().max()),
            "mean_abs_coordinate": float(free.final.abs().mean()),
            "fraction_outside_domain": float(outside.float().mean()),
            "clipped_total": int(free.clipped_total),
            "left_the_box": bool(float(free.final.abs().max()) > half),
            "not_reflected": bool(float(free.final.abs().mean()) > half),
        },
        "clamped": {
            "max_abs_coordinate": float(clamped.final.abs().max()),
            "within_box": bool(float(clamped.final.abs().max()) <= half + 1e-12),
            "clipped_total": int(clamped.clipped_total),
        },
        "passed": bool(
            float(free.final.abs().max()) > half
            and int(free.clipped_total) == 0
            and float(free.final.abs().mean()) > half
            and bool(clamped.final.abs().max() <= half + 1e-12)
            and int(clamped.clipped_total) > 0
        ),
        "note": (
            "No reflection or wrapping: with a zero score the chain is a random walk, so a "
            "reflected walk would have mean |x| <= L/2. It does not."
        ),
    }


def recursion_check() -> dict[str, Any]:
    """Test E: the step equals the documented formula using the canonical model score."""
    config = LangevinConfig(
        epsilon=0.02,
        epsilon_convention="half",
        init="gaussian",
        extent=6.0,
        n_levels=1,
        steps_per_level=1,
        trajectory_stride=1,
    )
    model = AnalyticQuadraticEnergy(tau=1.0, center=(1.0, -1.0))
    sampler = LangevinSampler(model, single_level(), config, seed=7, dtype=torch.float64)
    x0 = torch.tensor([[0.0, 0.0], [0.25, 0.5]], dtype=torch.float64)
    noise = torch.tensor([[1.0, -2.0], [0.5, 0.25]], dtype=torch.float64)
    levels = torch.zeros(2, dtype=torch.long)

    drift, noise_std = config.drift_and_noise()
    expected = x0 + drift * model.score(x0.clone(), levels).detach() + noise_std * noise
    x1, row = sampler.step(x0.clone(), 0, step_index=0, noise=noise)
    max_diff = float((x1 - expected).abs().max())

    # sign: one drift-only step must move toward the well at (1, -1)
    x2, _ = sampler.step(torch.zeros(1, 2, dtype=torch.float64), 0,
                         step_index=1, noise=torch.zeros(1, 2))
    toward_well = bool(x2[0, 0] > 0 and x2[0, 1] < 0)

    return {
        "test": "E_recursion_and_score_path",
        "recursion": config.recursion_string(),
        "max_abs_difference_from_formula": max_diff,
        "bitwise_equal": bool(torch.equal(x1, expected)),
        "drift_moves_toward_energy_minimum": toward_well,
        "step_row": row,
        "passed": bool(torch.equal(x1, expected) and toward_well),
    }


def run_all() -> dict[str, Any]:
    """All five checks, with the pre-declared tolerances recorded alongside."""
    return {
        "provenance": (
            "analytic checks; no trained model, no paper constant, no tuning. Tolerances were "
            "fixed in src/sampling/validation.py before the measurements were taken."
        ),
        "tolerances": {
            "stationary_variance_relative": STATIONARY_TOLERANCE,
            "zero_score_variance_relative": ZERO_SCORE_TOLERANCE,
        },
        "checks": {
            "A_stationary_half": stationary_variance_check(convention="half"),
            "A_stationary_full": stationary_variance_check(convention="full"),
            "B_zero_score": zero_score_check(),
            "C_determinism": determinism_check(),
            "D_outside_domain": outside_domain_check(),
            "E_recursion": recursion_check(),
        },
    }


__all__ = [
    "AnalyticQuadraticEnergy",
    "STATIONARY_TOLERANCE",
    "ZERO_SCORE_TOLERANCE",
    "ZERO_SCORE_STEPS",
    "ZERO_SCORE_CHAINS",
    "ZERO_SCORE_EPSILON",
    "STATIONARY_CHAINS",
    "STATIONARY_EPSILON",
    "STATIONARY_STEPS",
    "STATIONARY_TAU",
    "ZeroScoreEnergy",
    "determinism_check",
    "exact_stationary_variance",
    "outside_domain_check",
    "recursion_check",
    "run_all",
    "single_level",
    "stationary_variance_check",
    "zero_score_check",
]
