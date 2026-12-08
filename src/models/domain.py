"""Bounded domain and uniform grid.

Provenance
----------
* Extent ``L`` and the fixed node count ``N = 64``: paper Table 0 (class A).
* Centred domain ``[-L/2, L/2]``: assumption **A-02**. The paper only says "bounded grid
  of extent L"; centring is required for the reported escape threshold ``|h| > L/2`` to
  mean "outside the grid".
* Spacing ``s = L / (N - 1)``: assumption **A-02**, supported by the audit's consistency
  argument -- ``1.5 * 4/63 = 0.09524 ~= 0.1``, the paper's fixed kappa at ``L = 4``.

The grid is a pure description object: it holds no tensors and therefore no device.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

SpacingConvention = Literal["n_minus_1", "n"]


@dataclass(frozen=True)
class Grid:
    """Uniform 1-D grid on ``[-extent/2, extent/2]`` with ``n_nodes`` points."""

    extent: float
    n_nodes: int
    spacing_convention: SpacingConvention = "n_minus_1"

    def __post_init__(self) -> None:
        if not float(self.extent) > 0:
            raise ValueError(f"extent must be positive, got {self.extent!r}")
        if int(self.n_nodes) < 2:
            raise ValueError(f"n_nodes must be >= 2, got {self.n_nodes!r}")
        if self.spacing_convention not in ("n_minus_1", "n"):
            raise ValueError(
                f"spacing_convention must be 'n_minus_1' or 'n', got {self.spacing_convention!r}"
            )

    # -- geometry ----------------------------------------------------------------------
    @property
    def half_extent(self) -> float:
        return self.extent / 2.0

    @property
    def spacing(self) -> float:
        """Node spacing. ``L/(N-1)`` is the documented convention (A-02)."""
        divisor = self.n_nodes - 1 if self.spacing_convention == "n_minus_1" else self.n_nodes
        return self.extent / divisor

    @property
    def n_intervals(self) -> int:
        return self.n_nodes - 1

    def nodes(self, dtype: torch.dtype = torch.float64, device: torch.device | None = None) -> torch.Tensor:
        """Node coordinates, endpoints included: ``[-L/2, ..., L/2]``."""
        return torch.linspace(
            -self.half_extent,
            self.half_extent,
            self.n_nodes,
            dtype=dtype,
            device=device,
        )

    def cell_centers(
        self, dtype: torch.dtype = torch.float64, device: torch.device | None = None
    ) -> torch.Tensor:
        """Midpoints between consecutive nodes (length ``N-1``)."""
        nodes = self.nodes(dtype=dtype, device=device)
        return 0.5 * (nodes[:-1] + nodes[1:])

    # -- membership --------------------------------------------------------------------
    def contains(self, x: torch.Tensor, tolerance: float = 0.0) -> torch.Tensor:
        """Elementwise ``|x| <= L/2 + tolerance``."""
        return x.abs() <= self.half_extent + tolerance

    def distance_outside(self, x: torch.Tensor) -> torch.Tensor:
        """Distance beyond the boundary, zero inside: ``max(|x| - L/2, 0)``."""
        return (x.abs() - self.half_extent).clamp_min(0.0)

    # -- diagnostics -------------------------------------------------------------------
    def describe(self) -> dict[str, float | int | str]:
        return {
            "extent": self.extent,
            "n_nodes": self.n_nodes,
            "half_extent": self.half_extent,
            "spacing": self.spacing,
            "spacing_convention": self.spacing_convention,
            "domain": f"[-{self.half_extent:g}, {self.half_extent:g}]",
        }
