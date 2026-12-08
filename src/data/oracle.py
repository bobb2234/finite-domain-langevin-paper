"""Oracle sampler and oracle score for the exact data-generating distribution.

This module is the *reference*, not a model. It contains no Langevin dynamics, no score
network, no interpolated basis and no fitted quantity: samples come from the closed-form
mixture and scores from :meth:`GaussianMixture.score`.

RNG policy
----------
Phase 3 derives one independent NumPy stream per named purpose from a single base seed
(:func:`src.utils.seeds.seed_for`). The oracle sampler owns its own stream, ``"oracle"``,
which is disjoint from ``"data"`` (training batches), ``"model_init"``, ``"dsm_noise"`` and
``"langevin"``. Consequences, all verified in ``tests/test_oracle_reproducibility.py``:

* identical base seed -> identical oracle samples;
* a different base seed -> different samples;
* drawing training data (``"data"``) does not change the oracle stream, and vice versa;
* the oracle never touches the global ``torch``/``numpy`` RNG states.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.data.gaussian_mixture import GaussianMixture
from src.utils.seeds import make_generators, seed_for

ORACLE_STREAM = "oracle"


@dataclass(frozen=True)
class OracleBatch:
    """A batch of exact samples plus the component that generated each one."""

    x: torch.Tensor
    component: torch.Tensor
    seed: int
    stream: str

    @property
    def n(self) -> int:
        return int(self.x.shape[0])


class OracleSampler:
    """Exact mixture sampler driven by one explicit, named RNG stream.

    Parameters
    ----------
    mixture:
        The data-generating distribution.
    seed:
        Base seed (the same integer used for the run's other streams).
    stream:
        Stream name; defaults to ``"oracle"``. Kept as a parameter so a test can prove that
        two differently named streams are statistically and bitwise independent.
    """

    def __init__(
        self,
        mixture: GaussianMixture,
        seed: int,
        stream: str = ORACLE_STREAM,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.mixture = mixture
        self.seed = int(seed)
        self.stream = str(stream)
        self.dtype = dtype if dtype is not None else mixture.dtype
        self.device = device
        # Exactly one generator, derived from (seed, stream); no global RNG is read or written.
        self.rng = make_generators(self.seed, streams=(self.stream,))[self.stream]

    def draw(self, n: int) -> OracleBatch:
        """Draw ``n`` exact samples and the component label that produced each one."""
        component = self.mixture.sample_components(n, self.rng)
        # One label draw only: passing the indices through keeps the labels aligned with the
        # coordinates (a second internal draw would agree marginally but not per sample).
        x = self.mixture.sample(
            n, self.rng, dtype=self.dtype, device=self.device, component=component
        )
        return OracleBatch(
            x=x,
            component=torch.as_tensor(component, dtype=torch.long, device=self.device),
            seed=self.seed,
            stream=self.stream,
        )

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Exact score of the mixture at ``x`` (delegates to the closed form)."""
        return self.mixture.score(x)

    def describe(self) -> dict[str, Any]:
        return {
            "stream": self.stream,
            "stream_seed": seed_for(self.seed, self.stream),
            "base_seed": self.seed,
            "dtype": str(self.dtype).replace("torch.", ""),
            "algorithm": "component ~ Categorical(pi); x = mu_component + sigma * N(0, I)",
            "mixture": self.mixture.describe(),
        }


def oracle_samples(
    mixture: GaussianMixture,
    n: int,
    seed: int,
    stream: str = ORACLE_STREAM,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> OracleBatch:
    """One-shot convenience wrapper around :class:`OracleSampler`."""
    return OracleSampler(mixture, seed, stream=stream, dtype=dtype, device=device).draw(n)


def oracle_score(mixture: GaussianMixture, x: torch.Tensor) -> torch.Tensor:
    """Exact score of ``mixture`` at ``x`` (no model code, no interpolation, no autograd)."""
    return mixture.score(x)


def empirical_moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample mean and (``ddof=1``) sample covariance of ``x``, shape ``(D,)`` and ``(D, D)``."""
    x = torch.as_tensor(x, dtype=torch.float64)
    mean = x.mean(dim=0)
    centered = x - mean
    cov = centered.T @ centered / max(x.shape[0] - 1, 1)
    return mean, cov


def empirical_frequencies(component: torch.Tensor, n_components: int) -> np.ndarray:
    """Empirical component frequencies in index order."""
    counts = np.bincount(np.asarray(component, dtype=np.int64), minlength=int(n_components))
    total = counts.sum()
    return counts / total if total else counts.astype(np.float64)
