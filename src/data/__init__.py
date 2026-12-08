"""Data generation for the two synthetic tasks.

Contents (Phase 5):

* :mod:`src.data.gaussian_mixture` -- the exact mixture, its log density, responsibilities,
  analytic score, analytic moments and oracle draw.
* :mod:`src.data.oracle` -- the ``"oracle"`` RNG stream, oracle batches and moment helpers.
* :mod:`src.data.datasets` -- infinite seeded training batches; ``batch(step)`` is a pure
  function of the step index, so resume needs no RNG state.

All mixture parameters come from ``configs/base.yaml`` (``data.tasks.*``) and are assumptions
(``ASSUMPTIONS.md`` A-07) except the four-Gaussian centers; nothing here hardcodes a parameter.
"""

from src.data.datasets import DATA_STREAM, MixtureBatchStream, TrainingBatch, step_generator
from src.data.gaussian_mixture import GaussianMixture
from src.data.oracle import (
    ORACLE_STREAM,
    OracleBatch,
    OracleSampler,
    empirical_frequencies,
    empirical_moments,
    oracle_samples,
    oracle_score,
)

__all__ = [
    "DATA_STREAM",
    "GaussianMixture",
    "MixtureBatchStream",
    "ORACLE_STREAM",
    "TrainingBatch",
    "OracleBatch",
    "OracleSampler",
    "empirical_frequencies",
    "empirical_moments",
    "oracle_samples",
    "oracle_score",
    "step_generator",
]
