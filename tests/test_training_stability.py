"""Stability checks and the diagnostic point sets.

The stability checks are objective and defined before the run (module docstring of
``src/training/trainer.py``): non-finite values, gradient explosion (1000x the first step),
parameter explosion (10x), pathological loss (100x), and silent zero gradients. A test that
these *can* fail matters as much as a test that they pass on a healthy run -- otherwise they
are decoration.
"""

from __future__ import annotations

import math

import torch

from src.data.datasets import MixtureBatchStream
from src.data.gaussian_mixture import GaussianMixture
from src.models.base import EnergyModel
from src.models.domain import Grid
from src.models.spectral_energy import SpectralEnergy
from src.training.diagnostics import diagnostic_regions, score_error_stats
from src.training.score_matching import NoiseLadder
from src.training.trainer import TrainConfig, Trainer

F32 = torch.float32


def _mixture() -> GaussianMixture:
    centers = [[-2.0, -2.0], [-2.0, 0.0], [-2.0, 2.0], [0.0, -2.0], [0.0, 0.0],
               [0.0, 2.0], [2.0, -2.0], [2.0, 0.0], [2.0, 2.0]]
    return GaussianMixture(centers, None, sigma=0.15, dtype=F32)


def _trainer(model: torch.nn.Module, *, steps: int = 4, seed: int = 42, nan_guard: bool = True) -> Trainer:
    mixture = _mixture()
    ladder = NoiseLadder(0.5, 0.01, 5)
    config = TrainConfig(
        steps=steps, batch_size=16, log_every=1, checkpoint_every=1000, nan_guard=nan_guard
    )
    return Trainer(model, MixtureBatchStream(mixture, 16, seed), ladder, config, seed)


class _DeadBranchModel(EnergyModel):
    """Energy that ignores one parameter: the classic silent zero-gradient failure."""

    model_name = "dead-branch"

    def __init__(self) -> None:
        super().__init__()
        self.live = torch.nn.Parameter(torch.tensor([0.1], dtype=F32))
        self.dead = torch.nn.Parameter(torch.tensor([0.7], dtype=F32))

    def energy(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        return self.live * x.pow(2).sum(dim=-1) + 0.0 * self.dead


class _NaNModel(EnergyModel):
    """Energy that produces NaN -- in the forward pass *and* the gradient -- at level 0.

    The poison is multiplied by an ``x``-dependent term on purpose: a NaN that does not
    depend on ``x`` would leave ``grad_x`` finite and the test would pass for the wrong
    reason (the first version of this fixture did exactly that).
    """

    model_name = "nan-model"

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor([0.1], dtype=F32))

    def energy(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        base = self.scale * x.pow(2).sum(dim=-1)
        poison = (level == 0).to(x.dtype) * float("nan") * x.sum(dim=-1)
        return base + poison


def test_healthy_run_passes_every_check() -> None:
    model = SpectralEnergy(
        Grid(4.0, 32), 5, n_modes=6, rank=3, kappa=0.1, dtype=F32, init_scale=0.2
    )
    summary = _trainer(model).train(write_csv=False)
    checks = summary.checks
    assert set(checks) == {
        "nonfinite",
        "grad_explosion",
        "param_explosion",
        "pathological_loss",
        "silent_zero_grad",
    }
    for name, check in checks.items():
        assert check["passed"], (name, check)
    assert math.isfinite(summary.final_loss)


def test_silent_zero_gradient_is_detected() -> None:
    summary = _trainer(_DeadBranchModel()).train(write_csv=False)
    check = summary.checks["silent_zero_grad"]
    assert check["passed"] is False
    assert check["parameters_with_zero_or_missing_grad"] == ["dead"]


def test_nonfinite_loss_aborts_loudly() -> None:
    trainer = _trainer(_NaNModel())
    try:
        trainer.train(write_csv=False)
    except RuntimeError as exc:
        assert "non-finite" in str(exc)
    else:  # pragma: no cover - the guard is the behaviour under test
        raise AssertionError("NaN loss did not raise with nan_guard=True")


def test_nonfinite_flag_is_recorded_when_the_guard_is_off() -> None:
    trainer = _trainer(_NaNModel(), nan_guard=False)
    summary = trainer.train(write_csv=False)
    assert summary.checks["nonfinite"]["passed"] is False


def test_gradient_clipping_path_runs() -> None:
    model = SpectralEnergy(
        Grid(4.0, 32), 5, n_modes=6, rank=3, kappa=0.1, dtype=F32, init_scale=0.2
    )
    mixture = _mixture()
    ladder = NoiseLadder(0.5, 0.01, 5)
    config = TrainConfig(
        steps=3, batch_size=16, log_every=1, checkpoint_every=1000, grad_clip=1e-6
    )
    trainer = Trainer(model, MixtureBatchStream(mixture, 16, 42), ladder, config, 42)
    summary = trainer.train(write_csv=False)
    # The clip is tiny relative to the observed gradients, so clipped steps move less than
    # unclipped ones: the loop must still complete and stay finite.
    assert all(math.isfinite(v) for v in summary.loss_trajectory)
    assert summary.checks["nonfinite"]["passed"]


# ---------------------------------------------------------------------------------------
# diagnostic point sets and error statistics
# ---------------------------------------------------------------------------------------
def test_diagnostic_regions_are_fixed_nonempty_and_distinct() -> None:
    mixture = _mixture()
    regions = diagnostic_regions(mixture, half_extent=3.0)
    assert set(regions) == {"centers", "between_modes", "near_boundary", "outside", "low_density"}
    for name, points in regions.items():
        assert points.ndim == 2 and points.shape[1] == 2, name
        assert points.shape[0] > 0, name
        assert float(points.abs().max()) < 1e4
        # No duplicate rows within a region (degenerate zero-error rows would flatter MAE).
        assert len({tuple(row) for row in points.tolist()}) == points.shape[0], name

    # Boundary points sit exactly on the grid edge; outside points lie strictly beyond it.
    edge = regions["near_boundary"].abs().max(dim=1).values
    assert torch.allclose(edge, torch.full_like(edge, 3.0))
    assert bool((regions["outside"].abs().max(dim=1).values > 3.0).all())
    # Centres region contains every mode centre.
    centres = mixture.centers_.to(torch.float64)
    for c in centres:
        assert any(torch.allclose(c, row) for row in regions["centers"])


def test_score_error_stats_reports_zero_for_identical_fields_and_excludes_tiny_references() -> None:
    ref = torch.tensor([[1.0, 0.0], [0.0, -2.0], [0.0, 1e-9]], dtype=torch.float64)
    stats = score_error_stats(ref.clone(), ref)
    assert stats["mae"] == 0.0
    assert stats["rmse"] == 0.0
    assert stats["max_abs"] == 0.0
    assert stats["relative"]["n_points"] == 2  # the 1e-9 reference point is excluded
    assert stats["relative"]["mean"] == 0.0
    assert stats["n_points"] == 3

    shifted = score_error_stats(ref + torch.tensor([1.0, 1.0]), ref)
    assert abs(shifted["mae"] - math.sqrt(2.0)) < 1e-12
    assert abs(shifted["max_abs"] - math.sqrt(2.0)) < 1e-12
    assert shifted["relative"]["n_points"] == 2
