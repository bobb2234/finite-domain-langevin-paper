"""Gate G4 (autograd score vs central finite differences) and the sign convention.

The score is defined once, in ``EnergyModel.score``, as ``-grad_x energy``. This file
checks three things:

1. the sign convention, on a model whose true score is known analytically;
2. that autograd agrees with central differences of the energy, inside the grid, exactly at
   the boundary and outside it where the interpolation saturates;
3. that the agreement is insensitive to the finite-difference step within a documented
   range (no cherry-picked h).
"""

from __future__ import annotations

import pytest
import torch

from src.models.base import EnergyModel
from src.models.domain import Grid
from src.models.spectral_energy import SpectralEnergy

F64 = torch.float64
L, N, K = 4.0, 64, 15


class QuadraticEnergy(EnergyModel):
    """E(x) = 0.5 * |x - c|^2 with a known score s = -(x - c); a sign-convention probe."""

    model_name = "quadratic"

    def __init__(self, center: tuple[float, float] = (1.0, -0.5)) -> None:
        super().__init__()
        self.register_buffer("center", torch.tensor(center, dtype=F64))

    def energy(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        delta = x - self.center.to(x.dtype)
        return 0.5 * (delta**2).sum(dim=-1)


def _spectral(seed: int = 0) -> SpectralEnergy:
    torch.manual_seed(seed)
    return SpectralEnergy(
        grid=Grid(extent=L, n_nodes=N),
        n_levels=K,
        n_modes=30,
        rank=24,
        kappa=0.1,
        dtype=F64,
        init_scale=0.5,
    )


def _central_difference(model: EnergyModel, x: torch.Tensor, level: torch.Tensor, h: float) -> torch.Tensor:
    """Central differences of the energy, one coordinate at a time."""
    grads = []
    for dim in range(x.shape[-1]):
        offset = torch.zeros_like(x)
        offset[:, dim] = h
        e_plus = model.energy(x + offset, level)
        e_minus = model.energy(x - offset, level)
        grads.append((e_plus - e_minus) / (2 * h))
    return -torch.stack(grads, dim=-1)


def test_sign_convention_points_downhill() -> None:
    model = QuadraticEnergy()
    x = torch.tensor([[2.0, 0.5], [0.0, 0.0]], dtype=F64)
    level = torch.zeros(2, dtype=torch.long)
    score = model.score(x, level)
    expected = -(x - model.center)
    assert torch.allclose(score, expected, atol=1e-12)
    # the score at x must point towards the centre (the energy minimum)
    step = x + 0.1 * score
    assert float((step - model.center).abs().sum()) < float((x - model.center).abs().sum())


def test_score_shape_matches_input() -> None:
    model = _spectral()
    x = torch.randn(7, 2, dtype=F64)
    level = torch.zeros(7, dtype=torch.long)
    assert model.score(x, level).shape == (7, 2)


def test_g4_autograd_matches_finite_differences_everywhere() -> None:
    model = _spectral()
    half = L / 2
    x = torch.tensor(
        [
            [0.0, 0.0],  # centre
            [-1.3, 0.8],  # interior
            [half, half],  # exactly on the boundary corner
            [-half, 0.4],  # boundary edge
            [half + 0.1, -0.2],  # just outside (0.1 units ~ 1 kappa)
            [half + 0.5, half + 0.5],  # outside by 5 kappa
            [-(half + 1.0), 0.0],  # outside by 10 kappa
        ],
        dtype=F64,
    )
    level = torch.full((x.shape[0],), 7, dtype=torch.long)

    autograd_score = model.score(x, level)
    fd_score = _central_difference(model, x, level, h=1e-6)

    abs_err = (autograd_score - fd_score).detach().abs()
    scale = autograd_score.detach().abs().clamp_min(1e-12)
    rel_err = abs_err / scale

    assert float(abs_err.max()) < 1e-7, f"G4 failed: max abs error {float(abs_err.max()):.3e}"
    significant = autograd_score.detach().abs() > 1e-6
    if bool(significant.any()):
        worst = float(rel_err[significant].max())
        assert worst < 1e-6, f"G4 failed: max relative error {worst:.3e}"


def test_g4_error_is_insensitive_to_step_size() -> None:
    model = _spectral(seed=3)
    x = torch.tensor([[0.3, -0.7], [1.9, 1.9]], dtype=F64)
    level = torch.full((2,), 12, dtype=torch.long)
    exact = model.score(x, level)
    errors = {}
    for h in (1e-4, 1e-5, 1e-6):
        fd = _central_difference(model, x, level, h=h)
        errors[h] = float(((exact - fd).detach().abs() / exact.detach().abs().clamp_min(1e-9)).max())
    assert max(errors.values()) < 1e-6, f"FD agreement too loose across steps: {errors}"


def test_g4_saturating_region_has_small_but_finite_score() -> None:
    """Only the coordinate that leaves the grid should decay; x2 stays interior."""
    model = _spectral()
    level = torch.zeros(1, dtype=torch.long)
    near = torch.tensor([[2.0, 0.0]], dtype=F64)
    far = torch.tensor([[2.0 + 5 * 0.1, 0.0]], dtype=F64)
    s_near = model.score(near, level)
    s_far = model.score(far, level)
    assert torch.isfinite(s_far).all()
    assert float(s_far[0, 0].abs()) < float(s_near[0, 0].abs()), "x1 score should decay"


def test_score_accepts_input_that_already_requires_grad() -> None:
    model = _spectral()
    x = torch.randn(4, 2, dtype=F64, requires_grad=True)
    level = torch.zeros(4, dtype=torch.long)
    out = model.score(x, level)
    assert out.shape == (4, 2)
    assert out.requires_grad is False  # create_graph defaults to False


def test_create_graph_allows_differentiating_the_score() -> None:
    model = _spectral()
    x = torch.randn(4, 2, dtype=F64, requires_grad=True)
    level = torch.zeros(4, dtype=torch.long)
    score = model.score(x, level, create_graph=True)
    (grad,) = torch.autograd.grad(score.sum(), x)
    assert torch.isfinite(grad).all()


def test_energy_shape_contract_enforced() -> None:
    class BadEnergy(EnergyModel):
        model_name = "bad"

        def energy(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
            return x.sum(dim=-1, keepdim=True)  # (B, 1) instead of (B,)

    bad = BadEnergy()
    with pytest.raises(RuntimeError, match="expected"):
        bad.score(torch.randn(3, 2, dtype=F64), torch.zeros(3, dtype=torch.long))
