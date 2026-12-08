"""Unit tests for the DSM target, loss and the exact Gaussian-smoothed reference.

The target convention is the one place where a wrong sign still produces a *decreasing*
loss while learning the opposite score, so these tests check the analytic optimum rather
than the fact that the loss goes down.

Analytic facts used (derived here, not taken from the paper):

For ``p = N(0, 1)``, ``x ~ p``, ``z ~ N(0, 1)``, ``x~ = x + sigma z`` and the linear score
family ``s_a(x~) = a x~``:

    E[loss(a)] = a^2 (1 + sigma^2) + 2 a + 1/sigma^2
    argmin_a   = -1 / (1 + sigma^2)                  <- the true smoothed score coefficient
    min value  = 1 / (sigma^2 (1 + sigma^2))

which gives two independent quantities to check (the optimum *and* the value at it).
"""

from __future__ import annotations

import math

import torch

from src.data.gaussian_mixture import GaussianMixture
from src.models.domain import Grid
from src.models.spectral_energy import SpectralEnergy
from src.training.score_matching import (
    NoiseLadder,
    dsm_loss,
    dsm_target,
    sample_dsm_noise,
    smoothed_log_prob,
    smoothed_score,
)

F64 = torch.float64


def _gaussian_samples(
    n: int, sigma: float, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x ~ N(0, 1)``, standardised noise ``z ~ N(0, 1)``, and ``x~ = x + sigma z``."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, generator=gen, dtype=F64)
    z = torch.randn(n, 1, generator=gen, dtype=F64)
    return x, z, x + sigma * z


# ---------------------------------------------------------------------------------------
# target convention
# ---------------------------------------------------------------------------------------
def test_dsm_target_is_minus_noise_over_sigma() -> None:
    noise = torch.tensor([[1.0, -2.0], [0.5, 0.0]], dtype=F64)
    sigma = torch.tensor([[0.5], [0.25]], dtype=F64)
    target = dsm_target(noise, sigma)
    expected = -noise / sigma
    assert torch.allclose(target, expected, atol=0.0, rtol=1e-15)
    # Explicit spot check: z = (1, -2) at sigma = 0.5 -> (-2, +4). A displacement-based
    # target would give (-1, +2) here: the factor sigma is exactly the ambiguity this test
    # removes.
    assert torch.allclose(target[0], torch.tensor([-2.0, 4.0], dtype=F64))
    displacement = noise * sigma
    assert not torch.allclose(target, -displacement, rtol=1e-3)
    # Equivalence with the displacement form: t = -(x~ - x)/sigma^2.
    assert torch.allclose(target, -displacement / sigma**2, rtol=1e-15)


def test_dsm_target_points_back_toward_the_data() -> None:
    """A sample displaced along +d must have a target along -d (sign, per coordinate)."""
    noise = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=F64)
    target = dsm_target(noise, torch.tensor([[0.2], [0.2]], dtype=F64))
    # Compare only where the coordinate actually moved (0 * anything is -0.0, not negative).
    assert (target[noise != 0] * noise[noise != 0] < 0).all()


def test_dsm_loss_reduction_normalises_over_batch_and_coordinates() -> None:
    gen = torch.Generator().manual_seed(1)
    noise = torch.randn(6, 2, generator=gen, dtype=F64)
    sigma = torch.full((6, 1), 0.3, dtype=F64)
    score = 0.5 * noise
    per_sample = dsm_loss(score, noise, sigma, reduction="none")
    summed = dsm_loss(score, noise, sigma, reduction="sum")
    mean = dsm_loss(score, noise, sigma, reduction="mean")
    assert per_sample.shape == (6,)
    assert torch.allclose(summed, per_sample.sum(), rtol=1e-12)
    # "mean" divides by both the batch size and the 2 coordinates (A-11).
    assert torch.allclose(mean, per_sample.sum() / (6 * 2), rtol=1e-12)
    assert torch.allclose(mean, score.new_tensor(0.0) + (score - dsm_target(noise, sigma)).pow(2).mean(), rtol=1e-12)


# ---------------------------------------------------------------------------------------
# population optimum: Monte Carlo vs closed form
# ---------------------------------------------------------------------------------------
def test_population_optimum_is_the_true_smoothed_gaussian_score() -> None:
    sigma = 0.4
    n = 400_000
    x, z, x_tilde = _gaussian_samples(n, sigma, seed=7)

    # Least squares for s_a(x~) = a x~ on the DSM objective:
    #   a* = <x~, t> / <x~, x~>  with t = -z/sigma, because the loss is (a x~ - t)^2.
    target = dsm_target(z, sigma)
    a_fit = float((x_tilde * target).sum() / (x_tilde * x_tilde).sum())
    a_true = -1.0 / (1.0 + sigma**2)

    # Standard error of the fitted slope, from the residual variance of the regression.
    resid = target - a_fit * x_tilde
    sxx = float((x_tilde * x_tilde).sum())
    se = math.sqrt(float((resid**2).sum()) / (n - 1) / sxx)
    assert abs(a_fit - a_true) < 4.0 * se, (a_fit, a_true, se)
    assert abs(a_fit - a_true) < 5e-3
    # A sign or scale error would land far outside these bounds.
    assert (a_fit < 0) and abs(a_fit + 1.0 / (1.0 + sigma**2)) < 5e-3


def test_population_loss_at_the_optimum_matches_the_closed_form() -> None:
    sigma = 0.4
    n = 400_000
    _, z, x_tilde = _gaussian_samples(n, sigma, seed=11)
    a_true = -1.0 / (1.0 + sigma**2)
    empirical = float(((a_true * x_tilde + z / sigma) ** 2).mean())
    expected = 1.0 / (sigma**2 * (1.0 + sigma**2))

    # Sample SD of the per-sample loss gives the standard error of the mean.
    per_sample = (a_true * x_tilde + z / sigma) ** 2
    se = float(per_sample.std(unbiased=True)) / math.sqrt(n)
    assert abs(empirical - expected) < 4.0 * se, (empirical, expected, se)
    assert abs(empirical - expected) / expected < 5e-3


def test_wrong_sign_convention_has_strictly_higher_population_loss() -> None:
    """Quantifies why a sign error is invisible in a loss-decay check alone."""
    sigma = 0.4
    n = 200_000
    _, z, x_tilde = _gaussian_samples(n, sigma, seed=13)
    a_true = -1.0 / (1.0 + sigma**2)
    wrong = -a_true  # same magnitude, flipped sign

    loss_true = float(((a_true * x_tilde + z / sigma) ** 2).mean())
    loss_wrong = float(((wrong * x_tilde + z / sigma) ** 2).mean())
    loss_zero = float((z / sigma).pow(2).mean())
    # A flipped sign is worse than predicting no score at all -- the quantitative reason a
    # loss-decay-only check cannot detect it.
    assert loss_true < loss_zero < loss_wrong


# ---------------------------------------------------------------------------------------
# noise ladder
# ---------------------------------------------------------------------------------------
def test_noise_ladder_is_geometric_and_reports_the_nearest_level() -> None:
    ladder = NoiseLadder(sigma_max=0.5, sigma_min=0.01, n_levels=15)
    sigmas = ladder.sigmas(dtype=F64)
    assert sigmas.shape == (15,)
    assert abs(float(sigmas[0]) - 0.5) < 1e-12
    assert abs(float(sigmas[-1]) - 0.01) < 1e-15
    ratios = sigmas[1:] / sigmas[:-1]
    assert torch.allclose(ratios, ratios[0].expand_as(ratios), rtol=1e-12)

    level = ladder.level_for_sigma(0.15)
    assert abs(float(sigmas[level]) - 0.15) == float((sigmas - 0.15).abs().min())


def test_noise_is_drawn_per_example() -> None:
    import numpy as np

    ladder = NoiseLadder(0.5, 0.01, 15)
    levels, eps = sample_dsm_noise(ladder, 4096, np.random.default_rng(3), dim=2)
    assert levels.shape == (4096,) and eps.shape == (4096, 2)
    # Per-example levels: a global level would be constant.
    assert len(set(levels.tolist())) > 1
    # All 15 levels appear at roughly uniform frequency (A-09: uniform over levels).
    counts = np.bincount(levels, minlength=15)
    expected = 4096 / 15
    assert (counts > 0).all()
    assert np.all(np.abs(counts - expected) < 5 * np.sqrt(expected))


# ---------------------------------------------------------------------------------------
# exact smoothed reference
# ---------------------------------------------------------------------------------------
def test_smoothed_score_matches_finite_differences_of_smoothed_log_prob() -> None:
    mixture = GaussianMixture(
        [[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]], weights=None, sigma=0.15, dtype=F64
    )
    sigma = 0.15
    x = torch.tensor(
        [[-2.0, 0.0], [-1.0, 0.1], [-0.05, 0.0], [0.0, 1.5], [2.05, -0.1], [3.0, 3.0]], dtype=F64
    )
    analytic = smoothed_score(mixture, x, sigma)
    h = 1e-6
    fd = torch.zeros_like(analytic)
    for d in range(2):
        step = torch.zeros_like(x)
        step[:, d] = h
        fd[:, d] = (
            smoothed_log_prob(mixture, x + step, sigma) - smoothed_log_prob(mixture, x - step, sigma)
        ) / (2.0 * h)
    diff = torch.linalg.vector_norm(analytic - fd, dim=-1)
    scale = float(torch.linalg.vector_norm(analytic, dim=-1).max())
    # Field-relative tolerance: the absolute finite-difference error must be small compared
    # with the largest score in the set. A per-point relative error is not used because at a
    # mode centre the true score is ~1e-37 (contributions of the other modes cancel to
    # rounding), so dividing by it measures cancellation noise, not the derivative.
    assert float(diff.max()) < 1e-6 * scale, (float(diff.max()), scale)
    # Where the score is numerically meaningful, the per-point relative error is also tight.
    mask = torch.linalg.vector_norm(analytic, dim=-1) > 1e-3
    rel = diff[mask] / torch.linalg.vector_norm(analytic, dim=-1)[mask]
    assert float(rel.max()) < 1e-6, float(rel.max())


def test_smoothed_mixture_adds_variances_and_keeps_the_weights() -> None:
    from src.training.score_matching import smoothed_mixture

    mixture = GaussianMixture([[0.0, 0.0], [2.0, 0.0]], weights=[0.25, 0.75], sigma=0.15, dtype=F64)
    smoothed = smoothed_mixture(mixture, 0.2)
    assert abs(smoothed.sigma - math.sqrt(0.15**2 + 0.2**2)) < 1e-15
    assert torch.allclose(smoothed.weights_, mixture.weights_)


# ---------------------------------------------------------------------------------------
# end to end through the single model score
# ---------------------------------------------------------------------------------------
def test_dsm_loss_gradient_flows_through_the_canonical_model_score() -> None:
    model = SpectralEnergy(
        Grid(4.0, 32), 5, n_modes=6, rank=3, kappa=0.1, dtype=F64, init_scale=0.3, generator=None
    )
    gen = torch.Generator().manual_seed(5)
    x = (torch.rand(8, 2, generator=gen, dtype=F64) - 0.5) * 2.0
    levels = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2], dtype=torch.long)
    noise = torch.randn(8, 2, generator=gen, dtype=F64)
    sigma = NoiseLadder(0.5, 0.01, 5).sigma_at(levels, dtype=F64)
    x_tilde = x + sigma * noise

    score = model.score(x_tilde, levels, create_graph=True)
    loss = dsm_loss(score, noise, sigma)
    loss.backward()

    # Independent reconstruction of the same score from the model's energy: the loss must be
    # a function of exactly this quantity (no second, separately maintained score formula).
    x_ind = x_tilde.detach().clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(
        model.energy(x_ind, levels).sum(), x_ind, create_graph=True
    )
    independent = -grad
    assert torch.allclose(score, independent, atol=0, rtol=0)
    assert torch.allclose(loss, dsm_loss(independent, noise, sigma), atol=0, rtol=0)

    grads = [p.grad for p in model.parameters()]
    assert all(g is not None for g in grads)
    assert all(float(g.abs().sum()) > 0 for g in grads)
