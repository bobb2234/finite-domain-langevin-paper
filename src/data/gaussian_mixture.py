"""Exact 2-D Gaussian mixtures used by the paper's two tasks.

Provenance
----------
=============================  ===================================================  =========
 parameter                      value                                                class
=============================  ===================================================  =========
 nine-Gaussian: component count 9                                                    [C]
 nine-Gaussian: centers         3x3 lattice at {-2, 0, 2}^2, pitch 2.0              [C]
 nine-Gaussian: weights         uniform 1/9                                         [C]
 nine-Gaussian: covariance      isotropic, sigma = 0.15, untruncated                [C]
 four-Gaussian: centers         (-1,-1), (-1,1), (1,-1), (1,1)                       [A]
 four-Gaussian: weights         uniform 1/4                                         [C]
 four-Gaussian: covariance      isotropic, sigma = 0.15, untruncated                [C]
=============================  ===================================================  =========

The paper names "a nine-Gaussian mixture" and states the four-Gaussian centers only. Every
other parameter is an assumption recorded in ``ASSUMPTIONS.md`` A-07; the evidence for the
pitch-2.0 reading is quoted there and in ``docs/DATA_AND_ORACLE_SPEC.md`` section 2. No
mixture parameter in this module is presented as a paper fact.

What is implemented
-------------------
* ``component_log_prob`` -- exact per-component log density.
* ``log_prob`` -- exact mixture log density, computed with ``logsumexp`` (never ``log(sum(exp))``).
* ``responsibilities`` -- the exact posterior over components, ``softmax(log pi_k + log N_k)``.
* ``score`` -- the exact analytic score, ``sum_k r_k (mu_k - x) / sigma^2`` (change of variables
  of the Gaussian score, weighted by the exact posterior).
* ``sample`` -- the oracle sampler (component then Gaussian), driven by a caller-supplied
  NumPy ``Generator``.

This module is independent of ``src/models``: it contains no ``EnergyModel``, no Laplacian
basis, no interpolation, and no autograd need. Phase 5 uses it as the ground-truth reference
against which model scores will later be compared.

Conventions
-----------
* Precision: ``float64`` by default. Use ``.to(torch.float32)`` for training-scale sampling;
  the sampling path itself always draws in float64 and casts at the end.
* Covariance: isotropic only. A full covariance is not implemented because neither task
  needs one and the paper does not specify one; requesting it raises rather than guessing.
* Truncation: not implemented. The paper never says the components are truncated, and
  truncation would change the normalising constant. ``from_task_config`` refuses ``true``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_LOG_2PI = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class GaussianMixture:
    """Exact isotropic Gaussian mixture in ``dim`` dimensions.

    Parameters
    ----------
    centers:
        ``(K, D)`` component means (sequence or tensor).
    weights:
        ``(K,)`` mixing weights; ``None`` means uniform and they are always normalised to sum
        to one (validation happens after normalisation, so a small rounding residual is fine).
    sigma:
        Common isotropic standard deviation. Must be positive.
    dtype:
        Internal precision. ``float64`` is the default because all Phase 5 validation is in
        float64; shift to ``float32`` explicitly for training-scale work.
    """

    centers: torch.Tensor | Sequence[Sequence[float]]
    weights: torch.Tensor | Sequence[float] | None = None
    sigma: float = 0.15
    dtype: torch.dtype = torch.float64
    _centers: torch.Tensor = field(init=False, repr=False, compare=False)
    _weights: torch.Tensor = field(init=False, repr=False, compare=False)

    # -- construction ------------------------------------------------------------------
    def __post_init__(self) -> None:
        centers = torch.as_tensor(self.centers, dtype=self.dtype).clone()
        if centers.ndim == 1:
            centers = centers.reshape(-1, 1)
        if centers.ndim != 2:
            raise ValueError(f"centers must be 2-D (K, D), got shape {tuple(centers.shape)}")
        n_components, dim = centers.shape
        if n_components < 1 or dim < 1:
            raise ValueError(f"centers must be non-empty, got shape {tuple(centers.shape)}")
        if not bool(torch.isfinite(centers).all()):
            raise ValueError("centers contain non-finite values")

        if self.weights is None:
            weights = torch.full((n_components,), 1.0 / n_components, dtype=self.dtype)
        else:
            weights = torch.as_tensor(self.weights, dtype=self.dtype).clone().reshape(-1)
            if weights.numel() != n_components:
                raise ValueError(
                    f"weights must have {n_components} entries, got {weights.numel()}"
                )
            if not bool(torch.isfinite(weights).all()):
                raise ValueError("weights contain non-finite values")
            if bool((weights < 0).any()):
                raise ValueError("weights must be non-negative")
            total = float(weights.sum())
            if total <= 0.0:
                raise ValueError("weights must have a positive sum")
            weights = weights / total

        sigma = float(self.sigma)
        if not (sigma > 0.0 and math.isfinite(sigma)):
            raise ValueError(f"sigma must be finite and positive, got {sigma!r}")

        object.__setattr__(self, "_centers", centers)
        object.__setattr__(self, "_weights", weights)
        object.__setattr__(self, "sigma", sigma)

    @classmethod
    def from_task_config(
        cls,
        task: Mapping[str, Any],
        dtype: torch.dtype = torch.float64,
    ) -> "GaussianMixture":
        """Build from a ``data.tasks.*`` block of ``configs/base.yaml``.

        Refuses settings this module does not implement (non-isotropic covariance,
        truncation) instead of silently substituting something else.
        """
        unknown = set(task) - {"centers", "weights", "cov", "sigma", "truncate"}
        if unknown:
            raise ValueError(f"Unrecognised task-config keys: {sorted(unknown)}")
        if "centers" not in task:
            raise ValueError("task config must define 'centers'")
        cov = str(task.get("cov", "isotropic"))
        if cov != "isotropic":
            raise ValueError(
                f"cov={cov!r} is not implemented: the paper specifies no covariance "
                "structure, and this project only implements the documented isotropic "
                "assumption (ASSUMPTIONS.md A-07)"
            )
        if bool(task.get("truncate", False)):
            raise ValueError(
                "truncate=true is not implemented: the paper never states truncation, and "
                "truncating would change the normalising constant (ASSUMPTIONS.md A-07)"
            )
        return cls(
            centers=task["centers"],
            weights=task.get("weights"),
            sigma=float(task.get("sigma", 0.15)),
            dtype=dtype,
        )

    # -- basic properties --------------------------------------------------------------
    @property
    def centers_(self) -> torch.Tensor:
        """``(K, D)`` centers in the internal dtype."""
        return self._centers

    @property
    def weights_(self) -> torch.Tensor:
        """``(K,)`` normalised weights in the internal dtype."""
        return self._weights

    @property
    def n_components(self) -> int:
        return int(self._centers.shape[0])

    @property
    def dim(self) -> int:
        return int(self._centers.shape[1])

    @property
    def log_weights(self) -> torch.Tensor:
        return torch.log(self._weights)

    @property
    def variance(self) -> float:
        """``sigma**2``, the common per-coordinate variance."""
        return float(self.sigma) ** 2

    def to(self, dtype: torch.dtype | None = None, device: torch.device | None = None) -> "GaussianMixture":
        """Return a copy in ``dtype``/``device`` (either may be ``None`` to keep it)."""
        centers = self._centers.to(dtype=dtype or self._centers.dtype, device=device)
        weights = self._weights.to(dtype=centers.dtype, device=centers.device)
        return GaussianMixture(centers, weights, self.sigma, dtype=centers.dtype)

    # -- exact density -----------------------------------------------------------------
    def _diff(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(x, dtype=self._centers.dtype, device=self._centers.device)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"x must have shape (N, {self.dim}), got {tuple(x.shape)}")
        return x.unsqueeze(1) - self._centers.unsqueeze(0)  # (N, K, D)

    def component_log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Exact ``log N(x | mu_k, sigma^2 I)`` for every component, shape ``(N, K)``."""
        diff = self._diff(x)
        maha = (diff**2).sum(dim=-1) / self.variance
        return -0.5 * (maha + self.dim * (_LOG_2PI + 2.0 * math.log(self.sigma)))

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Exact mixture log density ``log sum_k pi_k N(x | mu_k, sigma^2 I)``, shape ``(N,)``.

        Implemented with ``logsumexp``; the largest component log-density is factored out
        internally, so the result stays finite for points where every component underflows in
        linear space (e.g. 100 sigma outside the mixture).
        """
        return torch.logsumexp(self.component_log_prob(x) + self.log_weights, dim=1)

    def prob(self, x: torch.Tensor) -> torch.Tensor:
        """Mixture density. May underflow to exactly ``0`` far from the data -- expected."""
        return torch.exp(self.log_prob(x))

    def responsibilities(self, x: torch.Tensor) -> torch.Tensor:
        """Exact posterior ``p(component k | x)``, shape ``(N, K)``; rows sum to one."""
        joint = self.component_log_prob(x) + self.log_weights
        return torch.softmax(joint, dim=1)

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Exact score ``grad_x log p(x)``, shape ``(N, D)``.

        For an isotropic component, ``grad_x log N(x | mu_k, sigma^2 I) = (mu_k - x)/sigma^2``.
        The mixture score is the posterior-weighted average of these:

            grad log p(x) = sum_k r_k(x) * (mu_k - x) / sigma^2,   r_k = p(k | x).

        No autograd, no interpolation, no model code is involved: this is the oracle.
        """
        diff = self._diff(x)  # (N, K, D): x - mu_k
        r = self.responsibilities(x)  # (N, K)
        return -(r.unsqueeze(-1) * diff).sum(dim=1) / self.variance

    # -- analytic moments --------------------------------------------------------------
    def mean(self) -> torch.Tensor:
        """Analytic mixture mean ``sum_k pi_k mu_k``, shape ``(D,)``."""
        return (self._weights.unsqueeze(-1) * self._centers).sum(dim=0)

    def covariance(self) -> torch.Tensor:
        """Analytic mixture covariance ``sum_k pi_k (sigma^2 I + (mu_k - mu)(mu_k - mu)^T)``."""
        mu = self.mean()
        centered = self._centers - mu.unsqueeze(0)
        outer = centered.unsqueeze(-1) * centered.unsqueeze(-2)
        within = torch.eye(self.dim, dtype=self._centers.dtype, device=self._centers.device) * self.variance
        return (self._weights.view(-1, 1, 1) * (outer + within)).sum(dim=0)

    # -- oracle sampling ---------------------------------------------------------------
    def sample_components(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw component indices ``~ Categorical(weights)``, shape ``(n,)`` int64."""
        if int(n) < 0:
            raise ValueError("n must be non-negative")
        weights = self._weights.detach().to(dtype=torch.float64).cpu().numpy()
        return rng.choice(weights.size, size=int(n), p=weights).astype(np.int64)

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        component: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Draw ``n`` exact samples: pick a component, then that component's Gaussian.

        This is *not* Langevin sampling and shares no code with the model sampler. All draws
        come from the supplied Generator, so the caller controls the stream explicitly.

        ``component`` lets a caller that has already drawn the labels (e.g.
        :class:`src.data.oracle.OracleSampler`, which reports them alongside the samples)
        reuse them instead of consuming a second set of draws. Passing them here is the only
        way to keep labels and coordinates aligned: two independent calls would agree in
        distribution but not sample by sample.
        """
        n = int(n)
        if n < 0:
            raise ValueError("n must be non-negative")
        if component is None:
            idx = self.sample_components(n, rng)
        else:
            idx = np.asarray(component, dtype=np.int64).reshape(-1)
            if idx.size != n:
                raise ValueError(f"component must have length {n}, got {idx.size}")
            if n and (idx.min() < 0 or idx.max() >= self.n_components):
                raise ValueError("component indices out of range")
        z = rng.standard_normal((n, self.dim))
        centers = self._centers.detach().to(dtype=torch.float64).cpu().numpy()
        x = centers[idx] + float(self.sigma) * z
        return torch.as_tensor(x, dtype=dtype or self.dtype, device=device)

    # -- validation helpers ------------------------------------------------------------
    def numerical_mass(
        self,
        half_width: float,
        n_per_axis: int = 801,
        chunk: int = 65536,
    ) -> float:
        """Mass inside ``[-half_width, half_width]^dim`` by composite trapezoid quadrature.

        Goes through :meth:`log_prob`, so it tests the implemented density rather than an
        analytic shortcut. Rows are processed in chunks to bound memory; the integrand is
        smooth and the trapezoid rule is spectrally accurate for a Gaussian whose width spans
        several intervals, so the reported value is limited by rounding, not by the rule.
        """
        if not (half_width > 0 and n_per_axis > 1):
            raise ValueError("half_width must be positive and n_per_axis > 1")
        axis = torch.linspace(
            -float(half_width),
            float(half_width),
            int(n_per_axis),
            dtype=self._centers.dtype,
            device=self._centers.device,
        )
        spacing = float(axis[1] - axis[0])
        weights = torch.full_like(axis, spacing)
        weights[0] *= 0.5
        weights[-1] *= 0.5

        if self.dim == 1:
            density = torch.exp(self.log_prob(axis.unsqueeze(-1)))
            return float((density * weights).sum())

        if self.dim != 2:
            raise NotImplementedError("numerical_mass implements 1-D and 2-D only")

        grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
        flat = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)
        # Separable trapezoid weights, INCLUDING the spacing factors. A plain rectangle sum is
        # wrong here by O(h): several modes sit exactly on the box boundary, where the density
        # has an endpoint maximum rather than a vanishing tail, so the omitted half-intervals
        # do not cancel. Measured: 0.4504 (rectangle) vs 0.44444 (exact) at half_width=2.
        pair = (weights.unsqueeze(0) * weights.unsqueeze(1)).reshape(-1)
        total = 0.0
        for start in range(0, flat.shape[0], int(chunk)):
            stop = start + int(chunk)
            density = torch.exp(self.log_prob(flat[start:stop]))
            total += float((density * pair[start:stop]).sum())
        return total

    # -- reporting ---------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description (parameters are rounded only for display)."""
        centers = self._centers.detach().to(dtype=torch.float64).cpu()
        weights = self._weights.detach().to(dtype=torch.float64).cpu()
        mean = self.mean().detach().to(dtype=torch.float64).cpu()
        cov = self.covariance().detach().to(dtype=torch.float64).cpu()
        return {
            "n_components": self.n_components,
            "dim": self.dim,
            "sigma": float(self.sigma),
            "variance_per_coordinate": self.variance,
            "covariance_structure": "isotropic (sigma^2 I), untruncated",
            "weights": [float(w) for w in weights],
            "centers": [[float(v) for v in row] for row in centers],
            "analytic_mean": [float(v) for v in mean],
            "analytic_covariance": [[float(v) for v in row] for row in cov],
            "log_weights_sum": float(self.log_weights.exp().sum()),
            "dtype": str(self._centers.dtype).replace("torch.", ""),
        }
