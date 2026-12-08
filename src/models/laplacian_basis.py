"""Laplacian eigenfunctions on the bounded interval, tabulated on the grid.

Provenance
----------
* "products of Laplacian eigenfunctions on a bounded grid of extent L": paper abstract
  and section 1 (class A).
* Which Laplacian eigenfunctions (boundary condition) is **not** stated: assumption
  **A-02**. Neumann (cosine) is the default because a cosine basis does not vanish at the
  boundary, so out-of-grid behaviour is a genuine interpolation-saturation question; a
  Dirichlet basis would be identically zero outside for trivial reasons. Dirichlet is
  implemented so the choice can be tested (A-02 sensitivity check), not because the paper
  prefers it.
* Analytic eigenfunctions sampled on the grid (rather than graph-Laplacian eigenvectors):
  assumption **A-02** (the paper's "Laplacian eigenmaps" citation is ambiguous).

Mathematics (see docs/MATHEMATICAL_SPEC.md)
-------------------------------------------
For ``x in [-L/2, L/2]`` with Neumann conditions ``u'(+-L/2) = 0``:

    psi_0(x) = 1
    psi_m(x) = sqrt(2) * cos(m*pi*(x + L/2) / L),   m = 1, 2, ...
    -psi_m'' = lambda_m psi_m,   lambda_m = (m*pi/L)^2

chosen so that ``<psi_m, psi_n> = (1/L) * integral_{-L/2}^{L/2} psi_m psi_n dx = delta_mn``.

For Dirichlet conditions ``u(+-L/2) = 0``:

    psi_m(x) = sqrt(2) * sin(m*pi*(x + L/2) / L),   m = 1, 2, ...
    lambda_m = (m*pi/L)^2

The object is parameter-free and holds no device-bound state; tensors are created on the
dtype/device requested by the caller.
"""

from __future__ import annotations

import math
from typing import Literal

import torch

from src.models.domain import Grid

BasisKind = Literal["neumann", "dirichlet"]


class LaplacianBasis:
    """Analytic 1-D Laplacian eigenfunctions and their grid tabulation."""

    def __init__(self, grid: Grid, n_modes: int, kind: BasisKind = "neumann") -> None:
        if kind not in ("neumann", "dirichlet"):
            raise ValueError(
                f"Unsupported basis kind {kind!r}. Only 'neumann' and 'dirichlet' are "
                "implemented; periodic (complex exponential) modes are a different "
                "real-valued energy construction and are not claimed here (see A-02)."
            )
        if not 1 <= int(n_modes) <= grid.n_nodes:
            raise ValueError(f"n_modes must satisfy 1 <= n_modes <= n_nodes ({grid.n_nodes})")
        self.grid = grid
        self.n_modes = int(n_modes)
        self.kind = kind

    # -- spectral data -----------------------------------------------------------------
    def mode_indices(self, dtype: torch.dtype = torch.float64, device: torch.device | None = None) -> torch.Tensor:
        """The integer mode numbers ``m`` used by this basis (cosine starts at 0)."""
        start = 0 if self.kind == "neumann" else 1
        return torch.arange(start, start + self.n_modes, dtype=dtype, device=device)

    def eigenvalues(self, dtype: torch.dtype = torch.float64, device: torch.device | None = None) -> torch.Tensor:
        """Analytic eigenvalues ``lambda_m = (m*pi/L)^2``, ascending."""
        m = self.mode_indices(dtype=dtype, device=device)
        return (m * math.pi / self.grid.extent) ** 2

    # -- evaluation --------------------------------------------------------------------
    def _angle(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Argument ``m*pi*(x + L/2)/L`` broadcast to ``(..., n_modes)``."""
        return (x.unsqueeze(-1) + self.grid.half_extent) * (m * math.pi / self.grid.extent)

    def evaluate(
        self,
        x: torch.Tensor,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Analytic eigenfunctions at arbitrary points, shape ``(..., n_modes)``."""
        dtype = dtype or x.dtype
        device = device or x.device
        m = self.mode_indices(dtype=dtype, device=device)
        angle = self._angle(x.to(dtype=dtype), m)
        if self.kind == "neumann":
            values = torch.cos(angle)
            scale = torch.where(m == 0, torch.ones_like(m), torch.full_like(m, math.sqrt(2.0)))
            return values * scale
        return math.sqrt(2.0) * torch.sin(angle)

    def table(
        self,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Tabulated eigenfunctions at the grid nodes, shape ``(n_nodes, n_modes)``."""
        nodes = self.grid.nodes(dtype=dtype, device=device)
        return self.evaluate(nodes, dtype=dtype, device=device)

    # -- discrete inner product ---------------------------------------------------------
    def quadrature_weights(
        self,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Trapezoid weights divided by ``L``; they sum to 1 and represent ``(1/L)*int``.

        The composite trapezoid rule integrates trigonometric polynomials of degree
        ``< N`` exactly, so the discrete Gram matrix equals ``delta_mn`` for all
        ``m + n <= N - 1`` -- which holds for the default ``M = 30`` on ``N = 64``.
        """
        n = self.grid.n_nodes
        w = torch.full((n,), 1.0, dtype=dtype, device=device)
        w[0] = 0.5
        w[-1] = 0.5
        return w * (self.grid.spacing / self.grid.extent)

    def gram(
        self,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Discrete Gram matrix ``G_mn = sum_j w_j psi_m(x_j) psi_n(x_j)``, shape ``(M, M)``."""
        table = self.table(dtype=dtype, device=device)
        w = self.quadrature_weights(dtype=dtype, device=device)
        return (table * w[:, None]).T @ table

    # -- diagnostics -------------------------------------------------------------------
    def discrete_eigenvalues(
        self,
        n_modes: int | None = None,
        weighted: bool = True,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Eigenvalues of the discrete operator on this grid (validation only).

        ``weighted=True`` solves the lumped-mass (finite-element) problem
        ``K v = lambda M v`` with trapezoidal mass, which is the discretisation consistent
        with this basis' inner product and converges at ``O(s^2)``.

        ``weighted=False`` uses the bare path-graph Laplacian, whose spectrum is
        ``(4/s^2) sin^2(m pi / (2N))``: it converges to the analytic values only at
        ``O(1/N)`` because its uniform measure covers ``N*s`` rather than ``(N-1)*s``.
        Both are provided so gate G2 can report which operator is used.
        """
        return discrete_laplacian_eigenvalues(
            self.grid,
            n_modes=n_modes or self.n_modes,
            weighted=weighted,
            dtype=dtype,
            device=device,
        )

    def describe(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "n_modes": self.n_modes,
            "mode_range": [0, self.n_modes - 1] if self.kind == "neumann" else [1, self.n_modes],
            "eigenvalue_formula": "(m*pi/L)^2",
            "normalization": "orthonormal under (1/L) * integral",
            "grid": self.grid.describe(),
        }


def stiffness_matrix(
    grid: Grid, dtype: torch.dtype = torch.float64, device: torch.device | None = None
) -> torch.Tensor:
    """1-D stiffness matrix ``K`` with ``(Kv)_j = (2 v_j - v_{j-1} - v_{j+1}) / s``.

    Reflecting ends (``v_{-1} = v_1``) with the endpoint entries halved so that the matrix
    is symmetric and annihilates constants.
    """
    n = grid.n_nodes
    k = torch.zeros(n, n, dtype=dtype, device=device)
    idx = torch.arange(n, device=device)
    k[idx, idx] = 2.0
    k[idx[1:], idx[:-1]] = -1.0
    k[idx[:-1], idx[1:]] = -1.0
    k[0, 0] = 1.0
    k[-1, -1] = 1.0
    return k / grid.spacing


def mass_matrix(
    grid: Grid, dtype: torch.dtype = torch.float64, device: torch.device | None = None
) -> torch.Tensor:
    """Lumped (trapezoidal) mass matrix: ``diag(s * [0.5, 1, ..., 1, 0.5])``."""
    n = grid.n_nodes
    w = torch.ones(n, dtype=dtype, device=device)
    w[0] = 0.5
    w[-1] = 0.5
    return torch.diag(w * grid.spacing)


def discrete_laplacian_eigenvalues(
    grid: Grid,
    n_modes: int,
    weighted: bool = True,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Lowest ``n_modes`` eigenvalues of the discrete Neumann Laplacian, ascending."""
    k = stiffness_matrix(grid, dtype=dtype, device=device)
    if weighted:
        m = mass_matrix(grid, dtype=dtype, device=device)
        inv_sqrt = torch.diag(torch.diagonal(m).rsqrt())
        operator = inv_sqrt @ k @ inv_sqrt
    else:
        operator = k / grid.spacing
    return torch.linalg.eigvalsh(operator)[:n_modes]
