"""Normalized RBF interpolation of grid-tabulated functions.

Provenance
----------
* "normalized RBF interpolation" of grid-tabulated eigenfunctions: paper section 1
  (class A for the *existence* of the construction).
* Kernel family, bandwidth convention and stabilization: assumption **A-05/A-06**.

Form (see docs/MATHEMATICAL_SPEC.md)
------------------------------------
For nodes ``x_j`` and bandwidth ``kappa``:

    w_j(x) = phi(|x - x_j|; kappa)
    W(x)   = sum_j w_j(x)
    u_hat(x) = sum_j [ w_j(x) / W(x) ] * u(x_j)

with ``phi_gauss(r) = exp(-r^2 / (2 kappa^2))`` and ``phi_laplace(r) = exp(-r / kappa)``.

Two implementation notes that are exact algebra, not approximations:

1. **Max-shift.** ``w_j / sum_k w_k`` is invariant under multiplying every weight by a
   common factor, so we evaluate ``exp(log w_j - max_k log w_k)``. This is the identical
   quantity wherever the naive form is representable, and it stays finite where the naive
   form would underflow to ``0/0`` (beyond roughly ``39 kappa`` for float64). Without it,
   the interpolant would be ``NaN`` far outside the grid -- exactly the regime the paper is
   about -- so the shift is a correctness requirement rather than a convenience.
2. **Normalization is exact by construction**: every row of ``weights()`` sums to one to
   machine precision, at the centre, at the boundary and arbitrarily far outside. What
   changes outside the grid is not normalization but *which* nodes carry the weight: the
   weights concentrate on the nearest node, so the interpolant freezes at that node's
   value and its derivative decays. That is the saturation the paper describes.

The polynomial augmentation hinted at by the paper ("up to explicit polynomial terms") is
deliberately not implemented: its degree and coefficient convention are unstated (A-06),
and inventing one would silently change capacity. ``poly_degree != 0`` raises.
"""

from __future__ import annotations

import torch
from torch import nn

KernelKind = str


class NormalizedRBFInterpolator(nn.Module):
    """Differentiable normalized RBF interpolation weights over a fixed node set.

    The node coordinates are a registered buffer so ``.to(device)`` moves them with the
    module; the object never constructs a device itself.
    """

    def __init__(
        self,
        nodes: torch.Tensor,
        kappa: float,
        kernel: KernelKind = "gaussian",
        poly_degree: int = 0,
        eps_num: float = 1e-300,
    ) -> None:
        super().__init__()
        if kernel not in ("gaussian", "laplace"):
            raise ValueError(f"Unsupported kernel {kernel!r}; expected 'gaussian' or 'laplace'")
        if not float(kappa) > 0:
            raise ValueError(f"kappa must be positive, got {kappa!r}")
        if int(poly_degree) != 0:
            raise NotImplementedError(
                "Polynomial augmentation (rbf.poly_degree != 0) is not implemented: the "
                "paper's 'up to explicit polynomial terms' does not specify a degree or a "
                "coefficient convention (ASSUMPTIONS A-06), and guessing one would silently "
                "add capacity."
            )
        self.register_buffer("nodes", nodes.detach().clone())
        self.kappa = float(kappa)
        self.kernel = kernel
        self.poly_degree = int(poly_degree)
        self.eps_num = float(eps_num)

    # -- weights -----------------------------------------------------------------------
    def log_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Un-normalized log weights, shape ``(B, N)``."""
        d2 = (x.unsqueeze(-1) - self.nodes) ** 2
        if self.kernel == "gaussian":
            return -d2 / (2.0 * self.kappa**2)
        return -torch.sqrt(d2) / self.kappa

    def weights(self, x: torch.Tensor) -> torch.Tensor:
        """Normalized weights, shape ``(B, N)``; rows sum to one to machine precision."""
        log_w = self.log_weights(x)
        shift = log_w.max(dim=-1, keepdim=True).values.detach()
        w = torch.exp(log_w - shift)
        total = w.sum(dim=-1, keepdim=True).clamp_min(self.eps_num)
        return w / total

    # -- interpolation -----------------------------------------------------------------
    def interpolate(self, x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Interpolate node values ``(N, ...)`` at points ``x`` of shape ``(B,)``."""
        return self.weights(x) @ values

    def derivative(self, x: torch.Tensor, values: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
        """Exact ``d/dx`` of the interpolant, via autograd (not a finite difference)."""
        x64 = x if x.requires_grad else x.detach().clone().requires_grad_(True)
        out = self.interpolate(x64, values)
        (grad,) = torch.autograd.grad(out.sum(), x64, create_graph=create_graph)
        return grad

    # -- diagnostics -------------------------------------------------------------------
    def describe(self) -> dict[str, object]:
        return {
            "kernel": self.kernel,
            "kappa": self.kappa,
            "poly_degree": self.poly_degree,
            "n_nodes": int(self.nodes.numel()),
            "normalized": True,
            "stabilization": "max-shifted log weights (exact partition-of-unity)",
        }


def partition_of_unity_error(interpolator: NormalizedRBFInterpolator, x: torch.Tensor) -> float:
    """Max absolute deviation of row sums from 1 (float64 evaluation)."""
    with torch.no_grad():
        return float((interpolator.weights(x).sum(dim=-1) - 1.0).abs().max())


def nearest_node_index(nodes: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Index of the nearest node, used to verify the far-field saturation limit."""
    return (x.unsqueeze(-1) - nodes).abs().argmin(dim=-1)
