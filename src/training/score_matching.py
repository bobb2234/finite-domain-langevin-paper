"""Denoising score matching: the noise ladder, the target, the loss, and exact smoothed scores.

Provenance
----------
The paper says only that the objective is score matching with multi-scale noise (audit §7:
"Score matching [2,10]" and "multi-scale score-based models [3]"), that training uses Adam,
2000 steps, a cosine LR schedule, batch 512 and ``lr = 8e-3``, and that score-error maps are
made at ``sigma = 0.15``. Everything below about the *noise law*, the *target convention*,
the *reduction* and the *weighting* is an assumption:

=====================  =========================================================  =========
 item                   implemented here                                          provenance
=====================  =========================================================  =========
ladder                 geometric ``sigma_1 = 0.5`` to ``sigma_15 = 0.01``        A-09 (C)
levels shared with      yes: the same 15 indices condition the model              A-09 (C)
the Langevin sampler
level per sample        ``k ~ Uniform{0..14}`` independently per example          A-09 (C)
noise per sample        ``z ~ N(0, I)`` independently per example                 A-09 (C)
target                  ``-z / sigma_k``  (equivalently ``-(x~ - x)/sigma_k^2``)   A-08/A-10 (C)
loss                    unweighted mean over batch and both coordinates           A-11 (C)
``sigma^2`` weighting   none                                                      A-11 (C)
=====================  =========================================================  =========

Equations (``x`` data, ``z ~ N(0, I)``, ``x~ = x + sigma_k z``, model score
``s_theta = -grad_x E_theta``):

    t(x~, z, k)  = -z / sigma_k
    L(theta)     = mean_{i,d} [ s_theta(x~_i, k_i)_d - t_i,d ]^2
                 = mean_{i,d} [ s_theta(x~_i, k_i)_d + z_i,d / sigma_k ]^2

``t`` is the score of the Gaussian corruption kernel,
``grad_x~ log N(x~ | x, sigma_k^2 I) = -(x~ - x)/sigma_k^2 = -z/sigma_k``, which is the
standard DSM target and - in expectation over the noise given ``x~`` - the score of the
smoothed data distribution ``grad log p_{sigma_k}(x~)`` (Tweedie). Tests in
``tests/test_dsm_target.py`` verify the sign *and* the scale independently: for
``p = N(0, 1)`` the population objective is minimised exactly at ``a* = -1/(1+sigma^2)``
(the true smoothed score coefficient) and its minimum is exactly
``1 / (sigma^2 (1 + sigma^2))``.

The model score is *not* re-implemented here. Callers pass the output of
:meth:`src.models.base.EnergyModel.score`, so the codebase keeps exactly one score,
``s = -grad_x E``.

Exact smoothed reference
------------------------
``p_sigma`` of an isotropic Gaussian mixture is again an isotropic Gaussian mixture:
convolving ``N(mu_k, sigma_data^2 I)`` with ``N(0, sigma^2 I)`` gives
``N(mu_k, (sigma_data^2 + sigma^2) I)`` with unchanged weights. :func:`smoothed_mixture`
therefore returns another :class:`GaussianMixture`, and its ``log_prob`` / ``score`` are the
*same* audited code as the unsmoothed oracle. This gives an exact, model-free reference for
both the DSM target and the Phase 6 score-field diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch

from src.data.gaussian_mixture import GaussianMixture

DSM_NOISE_STREAM = "dsm_noise"


@dataclass(frozen=True)
class NoiseLadder:
    """Geometric noise ladder shared by DSM training and the Langevin sampler.

    ``sigma_k = sigma_max * (sigma_min / sigma_max) ** (k / (K - 1))`` for ``k = 0..K-1``.
    The paper's levels are 1-indexed; internally level ``k`` is 0-indexed, so paper level 1
    is index 0. Values themselves are assumption A-09.
    """

    sigma_max: float = 0.5
    sigma_min: float = 0.01
    n_levels: int = 15

    def __post_init__(self) -> None:
        if int(self.n_levels) < 1:
            raise ValueError(f"n_levels must be >= 1, got {self.n_levels!r}")
        if not (0.0 < float(self.sigma_min) <= float(self.sigma_max)):
            raise ValueError(
                "require 0 < sigma_min <= sigma_max, got "
                f"sigma_min={self.sigma_min!r}, sigma_max={self.sigma_max!r}"
            )
        object.__setattr__(self, "sigma_max", float(self.sigma_max))
        object.__setattr__(self, "sigma_min", float(self.sigma_min))
        object.__setattr__(self, "n_levels", int(self.n_levels))

    @classmethod
    def from_config(cls, sampling: Mapping[str, Any]) -> "NoiseLadder":
        """Build from the ``sampling`` block of ``configs/base.yaml``."""
        return cls(
            sigma_max=float(sampling["sigma_max"]),
            sigma_min=float(sampling["sigma_min"]),
            n_levels=int(sampling["n_levels"]),
        )

    def sigmas(self, dtype: torch.dtype = torch.float64, device: torch.device | None = None) -> torch.Tensor:
        """All ``n_levels`` noise levels, ascending index -> descending sigma."""
        if self.n_levels == 1:
            values = torch.tensor([self.sigma_max], dtype=dtype)
        else:
            ratio = self.sigma_min / self.sigma_max
            k = torch.arange(self.n_levels, dtype=dtype)
            values = self.sigma_max * ratio ** (k / (self.n_levels - 1))
        return values.to(device=device)

    def sigma_at(
        self,
        levels: torch.Tensor,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Per-example ``sigma`` for integer ``levels``, returned as ``(B, 1)``."""
        table = self.sigmas(dtype=dtype, device=device)
        levels = torch.as_tensor(levels, dtype=torch.long, device=device).reshape(-1)
        if levels.numel() and (int(levels.min()) < 0 or int(levels.max()) >= self.n_levels):
            raise ValueError(
                f"levels must lie in [0, {self.n_levels - 1}], got "
                f"[{int(levels.min())}, {int(levels.max())}]"
            )
        return table.index_select(0, levels).unsqueeze(-1)

    def level_for_sigma(self, sigma: float) -> int:
        """Index of the level whose ``sigma`` is closest to ``sigma`` (log-scale nearest)."""
        if not float(sigma) > 0:
            raise ValueError(f"sigma must be positive, got {sigma!r}")
        values = self.sigmas(dtype=torch.float64)
        return int((values - float(sigma)).abs().argmin())

    def describe(self) -> dict[str, Any]:
        return {
            "n_levels": self.n_levels,
            "sigma_max": self.sigma_max,
            "sigma_min": self.sigma_min,
            "spacing": "geometric",
            "values": [float(v) for v in self.sigmas(dtype=torch.float64)],
            "indexing": "internal level 0 == paper level 1",
            "provenance": "A-09 (assumption)",
        }


# ---------------------------------------------------------------------------------------
# noise and target
# ---------------------------------------------------------------------------------------
def sample_dsm_noise(
    ladder: NoiseLadder,
    n: int,
    rng: np.random.Generator,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one noise level and one *standardised* noise vector per example.

    Returns ``(levels, noise)`` with shapes ``(n,)`` int64 and ``(n, dim)`` float64, where
    ``noise ~ N(0, I)`` and the perturbed sample is ``x~ = x + sigma_level * noise``.
    Levels are drawn first and the noise second from the same generator, so the two draws
    are reproducible in isolation.
    """
    if int(n) < 0:
        raise ValueError(f"n must be non-negative, got {n!r}")
    levels = rng.integers(0, ladder.n_levels, size=int(n), dtype=np.int64)
    noise = rng.standard_normal((int(n), int(dim)))
    return levels, noise


def dsm_target(noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """``t = -noise / sigma`` for the **standardised** noise ``noise = (x~ - x)/sigma``.

    Equivalently ``t = -(x~ - x)/sigma^2``; the two differ by a factor ``sigma`` and only the
    standardised form is used in this project (A-08/A-10). Passing a *displacement* here
    instead of a standardised noise would shrink the target by ``sigma`` and quietly train an
    under-scaled score, so the parameter is named for what it is and the docstring of
    :func:`dsm_loss` repeats the convention.

    Sign: a noise draw along ``+d`` produces a target along ``-d``, i.e. pointing back to the
    data. A sign error trains the opposite score and still yields a decreasing loss; that is
    why ``tests/test_dsm_target.py`` checks the analytic optimum rather than loss decay.
    """
    noise = torch.as_tensor(noise)
    sigma = torch.as_tensor(sigma, dtype=noise.dtype, device=noise.device)
    if bool((sigma <= 0).any()):
        raise ValueError("sigma must be strictly positive")
    return -noise / sigma


def dsm_loss(
    score: torch.Tensor,
    noise: torch.Tensor,
    sigma: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Denoising score matching loss for pre-computed model scores.

    Parameters
    ----------
    score:
        ``s_theta(x~, k)`` of shape ``(B, D)``, produced by ``EnergyModel.score``.
    noise:
        **Standardised** noise ``z`` of shape ``(B, D)`` with ``x~ = x + sigma * z`` and
        ``z ~ N(0, I)``. Not the displacement: the target is ``-z / sigma``.
    sigma:
        Per-example noise level, shape ``(B, 1)`` or ``(B,)`` (broadcast to ``(B, D)``).
    reduction:
        ``"mean"`` averages over the batch *and* the coordinates (A-11); ``"sum"`` sums;
        ``"none"`` returns the per-sample sum of squares, shape ``(B,)``.
    """
    residual = score - dsm_target(noise, sigma)
    squared = residual.pow(2)
    if reduction == "none":
        return squared.sum(dim=-1)
    if reduction == "mean":
        return squared.mean()
    if reduction == "sum":
        return squared.sum()
    raise ValueError(f"Unknown reduction {reduction!r}; expected 'mean', 'sum' or 'none'")


# ---------------------------------------------------------------------------------------
# exact Gaussian-smoothed density and score (model-free reference)
# ---------------------------------------------------------------------------------------
def smoothed_mixture(mixture: GaussianMixture, sigma: float) -> GaussianMixture:
    """``p * N(0, sigma^2 I)`` as another isotropic :class:`GaussianMixture`.

    Exact, not an approximation: the convolution of two isotropic Gaussians is isotropic
    Gaussian with the variances added, and the mixture weights are unchanged. Reusing the
    mixture class means the smoothed reference is the *same* audited log-density and score
    code as the unsmoothed oracle -- no second formula is introduced.
    """
    if not float(sigma) >= 0:
        raise ValueError(f"sigma must be non-negative, got {sigma!r}")
    effective = math.sqrt(float(mixture.sigma) ** 2 + float(sigma) ** 2)
    return GaussianMixture(
        mixture.centers_,
        mixture.weights_,
        sigma=effective,
        dtype=mixture.centers_.dtype,
    )


def smoothed_log_prob(mixture: GaussianMixture, x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Exact ``log p_sigma(x)`` of the Gaussian-smoothed mixture, shape ``(N,)``."""
    return smoothed_mixture(mixture, sigma).log_prob(x)


def smoothed_score(mixture: GaussianMixture, x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Exact ``grad_x log p_sigma(x)``, shape ``(N, D)``: the DSM population target."""
    return smoothed_mixture(mixture, sigma).score(x)


__all__ = [
    "DSM_NOISE_STREAM",
    "NoiseLadder",
    "dsm_loss",
    "dsm_target",
    "sample_dsm_noise",
    "smoothed_log_prob",
    "smoothed_mixture",
    "smoothed_score",
]
