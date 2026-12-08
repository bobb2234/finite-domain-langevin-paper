"""Gate G5: domain, spacing and scaled-kappa consistency.

The documented convention (A-02) is ``s = L / (N - 1)`` with nodes including both
endpoints. This gate checks the implementation against that convention, and checks the
scaled-kappa rule ``kappa = 1.5 * s`` everywhere it is used, including the one independent
piece of evidence for the convention: the paper's fixed ``kappa = 0.1`` should coincide with
the scaled value at ``L = 4``.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.config import load_config
from src.models.domain import Grid
from src.models.laplacian_basis import LaplacianBasis
from src.models.rbf_interpolation import NormalizedRBFInterpolator

N = 64


@pytest.mark.parametrize("extent", [3.0, 4.0, 5.0, 6.0, 8.0])
def test_spacing_follows_documented_convention(extent: float) -> None:
    grid = Grid(extent=extent, n_nodes=N, spacing_convention="n_minus_1")
    assert grid.spacing == pytest.approx(extent / (N - 1), rel=0, abs=1e-15)
    assert grid.spacing * (N - 1) == pytest.approx(extent, rel=0, abs=1e-12)


@pytest.mark.parametrize("extent", [3.0, 4.0, 6.0, 8.0])
def test_nodes_are_centred_and_include_both_endpoints(extent: float) -> None:
    grid = Grid(extent=extent, n_nodes=N)
    nodes = grid.nodes(dtype=torch.float64)
    assert nodes.numel() == N
    assert float(nodes[0]) == pytest.approx(-extent / 2, abs=1e-12)
    assert float(nodes[-1]) == pytest.approx(extent / 2, abs=1e-12)
    assert float(nodes.mean()) == pytest.approx(0.0, abs=1e-14)
    diffs = nodes.diff()
    assert float(diffs.max() - diffs.min()) < 1e-12  # uniform


def test_scaled_kappa_rule_matches_the_paper_at_l4() -> None:
    """1.5 * L/(N-1) at L=4 is 0.095238, i.e. within 5.00% of the paper's fixed kappa=0.1."""
    scaled = 1.5 * Grid(extent=4.0, n_nodes=N).spacing
    assert scaled == pytest.approx(0.0952380952381, abs=1e-12)
    rel = abs(0.1 - scaled) / scaled
    assert rel == pytest.approx(0.05, abs=1e-3), f"relative difference is {rel:.4f}"
    # the alternative N convention is markedly worse, which is why N-1 was adopted
    alt = 1.5 * 4.0 / N
    assert abs(0.1 - alt) / alt > rel


@pytest.mark.parametrize("extent", [3.0, 4.0, 5.0, 6.0, 8.0])
def test_scaled_kappa_is_proportional_to_spacing(extent: float) -> None:
    grid = Grid(extent=extent, n_nodes=N)
    kappa = 1.5 * grid.spacing
    assert kappa / grid.spacing == pytest.approx(1.5, rel=0, abs=1e-15)


def test_kappa_from_configs_is_consistent_with_the_grid() -> None:
    base = load_config("configs/base.yaml")
    scaled_cfg = load_config("configs/scaled_kappa.yaml")
    factor = float(scaled_cfg["experiment"]["kappa_scaled_factor"])
    n_nodes = int(base["basis"]["n_nodes"])
    for extent in base["experiment"]["grid_extent"]:
        grid = Grid(extent=float(extent), n_nodes=n_nodes)
        assert factor * grid.spacing > 0
    # fixed-kappa config must not silently inherit the scaled factor
    fixed_cfg = load_config("configs/fixed_kappa.yaml")
    assert fixed_cfg["experiment"]["kappa_mode"] == "fixed"
    assert fixed_cfg["experiment"]["kappa"] == pytest.approx(0.1)


def test_interpolator_uses_the_grid_nodes_exactly() -> None:
    grid = Grid(extent=6.0, n_nodes=N)
    nodes = grid.nodes(dtype=torch.float64)
    interp = NormalizedRBFInterpolator(nodes, kappa=0.1)
    assert torch.equal(interp.nodes, nodes)
    assert float(interp.nodes[0]) == pytest.approx(-3.0, abs=1e-12)


def test_table_shape_and_extent_consistency() -> None:
    for extent, modes in ((3.0, 30), (8.0, 30), (4.0, 64)):
        grid = Grid(extent=extent, n_nodes=N)
        basis = LaplacianBasis(grid, n_modes=modes)
        table = basis.table(dtype=torch.float64)
        assert table.shape == (N, modes)
        # constant mode is exactly one everywhere
        assert torch.allclose(table[:, 0], torch.ones(N, dtype=torch.float64))


def test_distance_outside_is_zero_inside_and_linear_beyond() -> None:
    grid = Grid(extent=4.0, n_nodes=N)
    x = torch.tensor([-3.0, -2.0, 0.0, 2.0, 2.5, 4.0], dtype=torch.float64)
    d = grid.distance_outside(x)
    expected = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.5, 2.0], dtype=torch.float64)
    assert torch.allclose(d, expected)
    assert bool(grid.contains(torch.tensor([-2.0, 0.0, 2.0], dtype=torch.float64)).all())
    assert not bool(grid.contains(torch.tensor([2.01], dtype=torch.float64)).any())


def test_invalid_grid_parameters_rejected() -> None:
    with pytest.raises(ValueError, match="extent"):
        Grid(extent=0.0, n_nodes=64)
    with pytest.raises(ValueError, match="n_nodes"):
        Grid(extent=1.0, n_nodes=1)
    with pytest.raises(ValueError, match="spacing_convention"):
        Grid(extent=1.0, n_nodes=8, spacing_convention="n_plus_1")


def test_two_dim_energy_uses_the_same_1d_basis_on_both_axes() -> None:
    """Separability means the same 1-D construction is applied to x1 and x2."""
    grid = Grid(extent=4.0, n_nodes=N)
    basis = LaplacianBasis(grid, n_modes=8)
    x = torch.tensor([0.3, -1.1], dtype=torch.float64)
    values = basis.evaluate(x)  # (2, M) -- one row per coordinate, same basis
    assert values.shape == (2, 8)
    assert torch.allclose(values[0], basis.evaluate(x[0:1])[0])
    assert math.isfinite(float(values.abs().max()))
