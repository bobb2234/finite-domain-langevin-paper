"""Gates G1 (orthonormality) and G2 (eigenvalue consistency).

Tolerances are justified in docs/MATHEMATICAL_SPEC.md:
* G1: float64 Gram matrix should equal the identity up to rounding, ~1e-15; the gate
  tolerance 1e-10 leaves four orders of margin for a quadrature that is exact in theory.
* G2(a): the analytic construction differentiated twice by autograd should satisfy the
  eigenvalue equation to rounding; 1e-10 relative.
* G2(b): the *discrete* finite-difference operator converges to the analytic eigenvalues at
  second order, so its absolute error is O(s^2) and is NOT driven to zero at fixed N. The
  gate therefore checks the observed convergence rate (2.0 +/- 0.2), which is the
  meaningful statement, rather than pretending a fixed-grid discretisation is exact.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.models.domain import Grid
from src.models.laplacian_basis import LaplacianBasis, discrete_laplacian_eigenvalues

F64 = torch.float64
L, N, M = 4.0, 64, 30


@pytest.fixture()
def basis() -> LaplacianBasis:
    return LaplacianBasis(Grid(extent=L, n_nodes=N), n_modes=M, kind="neumann")


def test_g1_gram_matrix_is_identity(basis: LaplacianBasis) -> None:
    gram = basis.gram(dtype=F64)
    identity = torch.eye(M, dtype=F64)
    max_err = float((gram - identity).abs().max())
    assert max_err < 1e-10, f"G1 failed: max|G - I| = {max_err:.3e}"
    # report the achieved precision, not just the pass
    assert max_err < 1e-13


def test_g1_quadrature_weights_represent_average_inner_product(basis: LaplacianBasis) -> None:
    w = basis.quadrature_weights(dtype=F64)
    assert abs(float(w.sum()) - 1.0) < 1e-12
    assert w[0] == pytest.approx(0.5 * basis.grid.spacing / L)
    assert w[len(w) // 2] == pytest.approx(basis.grid.spacing / L)


def test_g1_dirichlet_basis_is_also_orthonormal() -> None:
    b = LaplacianBasis(Grid(extent=L, n_nodes=N), n_modes=M, kind="dirichlet")
    max_err = float((b.gram(dtype=F64) - torch.eye(M, dtype=F64)).abs().max())
    assert max_err < 1e-10


def test_g1_eigenvalues_are_ascending_and_match_formula(basis: LaplacianBasis) -> None:
    lam = basis.eigenvalues(dtype=F64)
    assert bool((lam.diff() > 0).all()), "eigenvalues must be strictly increasing"
    expected = torch.tensor([(m * math.pi / L) ** 2 for m in range(M)], dtype=F64)
    assert torch.allclose(lam, expected, rtol=1e-12, atol=0.0)
    assert lam[0] == 0.0  # constant Neumann mode


def _pde_residual_relative(basis: LaplacianBasis) -> float:
    """max_m max|psi_m'' + lambda_m psi_m| / max|lambda_m psi_m|, second derivatives by autograd."""
    x = torch.linspace(-L / 2, L / 2, 21, dtype=F64, requires_grad=True)
    psi = basis.evaluate(x)
    lam = basis.eigenvalues(dtype=F64)
    worst = 0.0
    for m in range(basis.n_modes):
        (d1,) = torch.autograd.grad(psi[:, m].sum(), x, create_graph=True)
        (d2,) = torch.autograd.grad(d1.sum(), x, create_graph=True)
        residual = (d2 + lam[m] * psi[:, m]).abs().max().detach()
        scale = (lam[m] * psi[:, m]).abs().max().detach().clamp_min(1.0)
        worst = max(worst, float(residual) / float(scale))
    return worst


def test_g2_pde_residual_from_autograd(basis: LaplacianBasis) -> None:
    rel = _pde_residual_relative(basis)
    assert rel < 1e-10, f"G2 failed: relative PDE residual {rel:.3e}"


def _analytic_eigenvalues(n_modes: int) -> torch.Tensor:
    return torch.tensor([(m * math.pi / L) ** 2 for m in range(n_modes)], dtype=F64)


def _weighted_eigenvalue_error(n_nodes: int, n_modes: int = 8) -> float:
    """Max *relative* eigenvalue error over modes m >= 1 (m = 0 is exactly zero)."""
    grid = Grid(extent=L, n_nodes=n_nodes)
    discrete = discrete_laplacian_eigenvalues(grid, n_modes=n_modes, weighted=True)
    analytic = _analytic_eigenvalues(n_modes)
    rel = (discrete[1:] - analytic[1:]).abs() / analytic[1:]
    return float(rel.max())


def test_g2_lumped_mass_operator_converges_at_second_order() -> None:
    """The trapezoid-mass discretisation (consistent with our inner product) is O(s^2)."""
    errors = {n: _weighted_eigenvalue_error(n) for n in (32, 64, 128)}
    rate_32_64 = math.log2(errors[32] / errors[64])
    rate_64_128 = math.log2(errors[64] / errors[128])
    assert 1.9 < rate_32_64 < 2.1, f"observed rate {rate_32_64:.3f}; errors={errors}"
    assert 1.9 < rate_64_128 < 2.1, f"observed rate {rate_64_128:.3f}; errors={errors}"
    assert errors[64] < 2e-2


def test_g2_unweighted_operator_has_a_first_order_measure_bias() -> None:
    """Documented finding: the bare path-graph Laplacian spans N*s, not (N-1)*s.

    Its spectrum is exactly (4/s^2) sin^2(m*pi/(2N)), which converges to (m*pi/L)^2 only at
    O(1/N) -- the leading factor is ((N-1)/N)^2. Recorded rather than hidden; it is why the
    trapezoid-mass operator above is the one used for validation.
    """
    n_modes = 5
    grid = Grid(L, N)
    s = grid.spacing
    naive = discrete_laplacian_eigenvalues(grid, n_modes=n_modes, weighted=False)
    m = torch.arange(n_modes, dtype=F64)
    closed_form = 4.0 / s**2 * torch.sin(m * math.pi / (2 * N)) ** 2
    assert torch.allclose(naive, closed_form, rtol=1e-10, atol=1e-12), (
        f"naive spectrum is not (4/s^2)sin^2(m pi/2N): {naive.tolist()} vs {closed_form.tolist()}"
    )
    ratio = naive[1:] / _analytic_eigenvalues(n_modes)[1:]
    predicted = ((N - 1) / N) ** 2
    assert bool((ratio < 1).all()), "the bias should make discrete eigenvalues too small"
    assert abs(float(ratio[0]) - predicted) < 1e-3, (
        f"m=1 ratio {float(ratio[0]):.6f} vs ((N-1)/N)^2 = {predicted:.6f}"
    )


def test_g2_table_equals_analytic_evaluation_at_the_nodes(basis: LaplacianBasis) -> None:
    nodes = basis.grid.nodes(dtype=F64)
    assert torch.equal(basis.evaluate(nodes), basis.table(dtype=F64))


def test_basis_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="Unsupported basis kind"):
        LaplacianBasis(Grid(4.0, 64), 10, kind="periodic")
    with pytest.raises(ValueError, match="n_modes"):
        LaplacianBasis(Grid(4.0, 8), 9)
