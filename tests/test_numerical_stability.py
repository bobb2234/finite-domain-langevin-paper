"""Gate G7: finite energies and gradients across declared regions, dtypes and extremes.

Regions: interior, boundary, 1 kappa outside, 5 kappa outside, and far outside (5L).
Dtypes: float32 and float64. Extremes: very small and very large kappa, extreme level
indices, and the degenerate rank-1 / single-mode configurations.

"Finite" is the assertion; magnitude is not asserted here because magnitude is the thing
under study (and is measured in the saturation analysis, not fixed by fiat).
"""

from __future__ import annotations

import pytest
import torch

from src.models.domain import Grid
from src.models.laplacian_basis import LaplacianBasis
from src.models.mlp_energy import MLPEnergy
from src.models.rff_energy import RFFEnergy
from src.models.spectral_energy import SpectralEnergy

L, N, K = 4.0, 4, 15


def _points(extent: float, dtype: torch.dtype) -> torch.Tensor:
    half = extent / 2
    return torch.tensor(
        [
            [0.0, 0.0],
            [half, -half],
            [half + 0.1, half],
            [-half - 0.5, 0.3],
            [5 * extent, -5 * extent],
            [-5 * extent, 5 * extent],
        ],
        dtype=dtype,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mode", ["paper_symbols", "dense", "capacity_matched"])
def test_spectral_energy_and_score_are_finite(dtype: torch.dtype, mode: str) -> None:
    torch.manual_seed(0)
    model = SpectralEnergy(
        grid=Grid(extent=L, n_nodes=64),
        n_levels=K,
        capacity_mode=mode,
        kappa=0.1,
        dtype=dtype,
        init_scale=0.05,
    )
    x = _points(L, dtype)
    for level in (0, K - 1):
        lvl = torch.full((x.shape[0],), level, dtype=torch.long)
        energy = model.energy(x, lvl)
        score = model.score(x, lvl)
        assert torch.isfinite(energy).all(), f"non-finite energy ({dtype}, {mode}, level {level})"
        assert torch.isfinite(score).all(), f"non-finite score ({dtype}, {mode}, level {level})"


@pytest.mark.parametrize("kappa", [0.005, 0.01, 0.1, 1.0, 5.0])
def test_extreme_kappa_stays_finite(kappa: float) -> None:
    torch.manual_seed(0)
    model = SpectralEnergy(
        grid=Grid(extent=L, n_nodes=64),
        n_levels=K,
        kappa=kappa,
        dtype=torch.float64,
        init_scale=0.05,
    )
    x = _points(L, torch.float64)
    lvl = torch.zeros(x.shape[0], dtype=torch.long)
    assert torch.isfinite(model.energy(x, lvl)).all()
    assert torch.isfinite(model.score(x, lvl)).all()


def test_far_field_energy_is_finite_and_approximately_frozen() -> None:
    """Saturation means the energy stops changing, not that it becomes NaN or explodes."""
    torch.manual_seed(0)
    model = SpectralEnergy(
        grid=Grid(extent=L, n_nodes=64), n_levels=K, dtype=torch.float64, init_scale=0.5
    )
    near = torch.tensor([[2.0, 0.0]], dtype=torch.float64)
    far = torch.tensor([[2.0 + 10.0, 0.0]], dtype=torch.float64)
    lvl = torch.zeros(1, dtype=torch.long)
    e_near = model.energy(near, lvl).detach()
    e_far = model.energy(far, lvl).detach()
    assert torch.isfinite(e_far).all()
    assert float((e_far - e_near).abs()) < 10.0 * float(e_near.abs()) + 1.0


def test_backward_through_score_is_finite() -> None:
    torch.manual_seed(0)
    model = SpectralEnergy(Grid(L, 64), K, dtype=torch.float64, init_scale=0.1)
    x = _points(L, torch.float64).requires_grad_(True)
    lvl = torch.full((x.shape[0],), 3, dtype=torch.long)
    score = model.score(x, lvl, create_graph=True)
    loss = (score**2).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_baselines_are_finite(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    x = _points(L, dtype)
    lvl = torch.zeros(x.shape[0], dtype=torch.long)
    for model in (
        RFFEnergy(n_levels=K, dtype=dtype),
        MLPEnergy(n_levels=K, dtype=dtype),
    ):
        assert torch.isfinite(model.energy(x, lvl)).all(), model.model_name
        assert torch.isfinite(model.score(x, lvl)).all(), model.model_name


def test_single_mode_and_rank_one_degenerate_cases() -> None:
    torch.manual_seed(0)
    model = SpectralEnergy(
        Grid(L, 32), n_levels=K, n_modes=1, rank=1, dtype=torch.float64, init_scale=0.1
    )
    x = _points(L, torch.float64)
    lvl = torch.zeros(x.shape[0], dtype=torch.long)
    assert torch.isfinite(model.energy(x, lvl)).all()
    assert torch.isfinite(model.score(x, lvl)).all()


def test_basis_table_is_finite_for_all_modes_and_kinds() -> None:
    for kind in ("neumann", "dirichlet"):
        basis = LaplacianBasis(Grid(L, 64), n_modes=30, kind=kind)
        table = basis.table(dtype=torch.float64)
        assert torch.isfinite(table).all()
        assert float(table.abs().max()) <= 2.0  # normalized modes are O(1)


def test_no_nan_from_zero_energy_region() -> None:
    """A model initialized to near-zero must still produce finite scores."""
    torch.manual_seed(0)
    model = SpectralEnergy(Grid(L, 64), K, dtype=torch.float64, init_scale=0.0)
    x = torch.zeros(3, 2, dtype=torch.float64)
    lvl = torch.zeros(3, dtype=torch.long)
    assert float(model.energy(x, lvl).detach().abs().max()) == 0.0
    assert torch.isfinite(model.score(x, lvl)).all()
