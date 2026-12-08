"""Samplers (Phase 7).

Contents
--------
* :mod:`src.sampling.langevin` -- the documented annealed Langevin recursion, with the
  epsilon convention explicit (``ASSUMPTIONS.md`` A-16) and step-keyed RNG (D15).
* :mod:`src.sampling.validation` -- analytic checks against a quadratic energy and a zero
  score, used both as tests and to write the validation artifact.

There is no oracle *sampler* here: the exact mixture sampler lives in ``src/data/oracle.py``
(Phase 5) and is not a Langevin chain.
"""

from src.sampling.langevin import (
    CONVENTIONS,
    INITIALISATIONS,
    LANGEVIN_STREAM,
    LangevinConfig,
    LangevinResult,
    LangevinSampler,
    SamplingError,
    write_samples,
)

__all__ = [
    "CONVENTIONS",
    "INITIALISATIONS",
    "LANGEVIN_STREAM",
    "LangevinConfig",
    "LangevinResult",
    "LangevinSampler",
    "SamplingError",
    "write_samples",
]
