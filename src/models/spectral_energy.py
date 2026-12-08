"""Separable spectral energy model (candidate formulation, NOT the paper's exact model).

Provenance
----------
* "Separable spectral energy ... expand the potential in products of Laplacian
  eigenfunctions" -- paper title/abstract (class A for the *family*).
* ``M = 30``, ``R = 24``, "818 parameters" -- paper Table 0 (class A as symbols).
* What ``M`` and ``R`` mean, and hence the functional form: **missing** in the paper.
  This module implements candidate **S1** from ASSUMPTIONS A-01, explicitly labelled:

      E(x, k) = sum_{r=1}^{R} g[k, r] * a_r(x1) * b_r(x2)
      a_r(x1) = sum_{i=1}^{M} A[r, i] * u_i_hat(x1)
      b_r(x2) = sum_{j=1}^{M} B[r, j] * u_j_hat(x2)

  where ``u_i_hat`` is the *RBF-interpolated* tabulated eigenfunction (that is what makes
  the model saturate outside the grid) and ``k`` is the discrete noise-level index.

**No per-level additive constant.** ``E`` deliberately has no ``+ c[k]`` term: a constant
that depends only on the noise level vanishes in ``s = -grad_x E``, so it would be an
unidentifiable parameter adding 15 to every count without changing any score. (An earlier
draft included it, which is what made an exact 818-parameter configuration possible; that
coincidence was a reason to drop it, not to keep it -- matching a paper's count by adding
dead weights is the kind of reverse-engineering the brief forbids.)

Capacity modes (one interface, three parameterizations, all measured not asserted):

=================  ==========================================  ======
mode               parameterization                            params
=================  ==========================================  ======
paper_symbols      S1 with M=30, R=24 (the paper's integers)   1800
dense              full tensor product C in R^{30x30} + gate    915
capacity_matched   S1 with M=29, R=11 (closest form to 818)     803
=================  ==========================================  ======

``capacity_matched`` exists only so a capacity-controlled comparison is possible: 803 is
-1.8% against the paper's 818, inside the project's 5% rule (D5). There is no evidence the
paper used it (A-01). The primary model does **not** match 818 and must never be described
as capacity-matched.
"""

from __future__ import annotations

from typing import Any, Literal

import torch
from torch import nn

from src.models.base import EnergyModel
from src.models.domain import Grid
from src.models.laplacian_basis import LaplacianBasis
from src.models.rbf_interpolation import NormalizedRBFInterpolator

CapacityMode = Literal["paper_symbols", "dense", "capacity_matched"]


def spectral_param_count(n_modes: int, rank: int, n_levels: int) -> int:
    """Parameters of candidate S1: two mode matrices plus per-level rank gates."""
    return 2 * n_modes * rank + n_levels * rank


# Closest S1 configuration to the paper's 818: 2*29*11 + 15*11 = 803 (-1.8%).
CAPACITY_MATCHED = (29, 11)


class SpectralEnergy(EnergyModel):
    """Candidate S1: rank-structured separable spectral energy on a bounded grid."""

    model_name = "spectral"

    def __init__(
        self,
        grid: Grid,
        n_levels: int,
        n_modes: int = 30,
        rank: int = 24,
        kappa: float = 0.1,
        capacity_mode: CapacityMode = "paper_symbols",
        basis_kind: str = "neumann",
        kernel: str = "gaussian",
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
        init_scale: float = 0.05,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if capacity_mode not in ("paper_symbols", "dense", "capacity_matched"):
            raise ValueError(
                f"Unknown capacity_mode {capacity_mode!r}; expected 'paper_symbols', "
                "'dense' or 'capacity_matched'"
            )
        if capacity_mode == "capacity_matched":
            n_modes, rank = CAPACITY_MATCHED
        self.capacity_mode = capacity_mode
        self.n_modes = int(n_modes)
        self.rank = int(rank)
        self.n_levels = int(n_levels)
        self.grid = grid
        self.basis = LaplacianBasis(grid, self.n_modes, kind=basis_kind)

        nodes = grid.nodes(dtype=dtype, device=device)
        self.interp = NormalizedRBFInterpolator(nodes, kappa=kappa, kernel=kernel)
        self.register_buffer("table", self.basis.table(dtype=dtype, device=device).clone())

        def rand(*shape: int) -> nn.Parameter:
            t = torch.empty(*shape, dtype=dtype, device=device)
            with torch.no_grad():
                t.normal_(mean=0.0, std=init_scale, generator=generator)
            return nn.Parameter(t)

        if capacity_mode == "dense":
            self.C = rand(self.n_modes, self.n_modes)
            self.level_scale = rand(self.n_levels)
        else:
            self.A = rand(self.n_modes, self.rank)
            self.B = rand(self.n_modes, self.rank)
            self.g = rand(self.n_levels, self.rank)

    # -- model -------------------------------------------------------------------------
    def _modes(self, x: torch.Tensor) -> torch.Tensor:
        """Interpolated 1-D eigenfunctions at ``x`` of shape ``(B,)`` -> ``(B, M)``."""
        return self.interp.interpolate(x, self.table)

    def energy(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        u1 = self._modes(x[:, 0])
        u2 = self._modes(x[:, 1])
        if self.capacity_mode == "dense":
            e = torch.einsum("bi,ij,bj->b", u1, self.C, u2)
            return e * self.level_scale.index_select(0, level)
        a = u1 @ self.A  # (B, R)
        b = u2 @ self.B
        g = self.g.index_select(0, level)  # (B, R)
        return (a * b * g).sum(dim=-1)

    # -- introspection -----------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info.update(
            {
                "capacity_mode": self.capacity_mode,
                "n_modes": self.n_modes,
                "rank": self.rank,
                "n_levels": self.n_levels,
                "formulation": "S1 (candidate; see ASSUMPTIONS A-01)",
                "grid": self.grid.describe(),
                "basis": self.basis.describe(),
                "rbf": self.interp.describe(),
            }
        )
        return info


def basis_saturation_curve(
    basis: LaplacianBasis,
    kappa: float,
    mode: int = 1,
    distances: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
    kernel: str = "gaussian",
) -> dict[str, torch.Tensor]:
    """Measure ``|d/dx u_hat_mode(x)|`` beyond the grid edge.

    Returns distances ``d`` (in input units and in units of kappa), the measured gradient
    magnitude, and the analytic single-neighbour prediction
    ``exp(-d * spacing / kappa^2)`` for the Gaussian kernel, so the empirical decay can be
    compared with theory instead of merely fitted.
    """
    nodes = basis.grid.nodes(dtype=dtype, device=device)
    interp = NormalizedRBFInterpolator(nodes, kappa=kappa, kernel=kernel)
    table = basis.table(dtype=dtype, device=device)

    if distances is None:
        distances = torch.logspace(-2, 1.0, 60, dtype=dtype, device=device)
    x = basis.grid.half_extent + distances
    x.requires_grad_(True)
    values = interp.interpolate(x, table[:, mode])
    (grad,) = torch.autograd.grad(values.sum(), x)
    pred = torch.exp(-distances * basis.grid.spacing / kappa**2)
    # normalise the prediction to match the measured gradient at the first point
    pred = pred * (grad.detach()[0].abs() / pred[0])
    return {
        "distance": distances.detach(),
        "distance_in_kappa": (distances / kappa).detach(),
        "grad_magnitude": grad.detach().abs(),
        "prediction_two_node": pred.detach(),
    }


__all__ = ["SpectralEnergy", "spectral_param_count", "basis_saturation_curve", "CAPACITY_MATCHED"]
