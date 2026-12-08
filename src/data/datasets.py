"""Infinite seeded training batches from the analytic mixture.

Provenance
----------
* No dataset size, resampling scheme, normalisation or train/test split is stated in the
  paper (audit §8). The choices implemented here are assumption **A-12**: raw coordinates,
  no normalisation, and a fresh batch from the analytic mixture at every step -- "infinite
  stream", so there is no epoch and no fixed training set to memorise.
* Mixture parameters come from ``configs/base.yaml`` via
  :meth:`src.data.gaussian_mixture.GaussianMixture.from_task_config` and remain assumptions
  (A-07) except the four-Gaussian centers.

RNG policy (important)
----------------------
A batch is a **pure function of its step index**. The generator for step ``t`` is

    numpy.random.default_rng(SeedSequence([seed_for(seed, stream), t, key]))

so:

* retracing the same step gives the same batch -- a resumed run does not need to replay the
  stream, and a checkpoint is sufficient state;
* logging extra diagnostics at arbitrary intervals cannot shift later batches (there is no
  shared stream position to consume);
* the ``data`` stream is independent of ``oracle``, ``model_init``, ``dsm_noise`` and
  ``langevin``: the same seed produces the same batches regardless of what the other streams
  or the global torch / NumPy RNG have done.

This is a deliberate departure from a single long-lived generator, documented as D15 in
``docs/IMPLEMENTATION_DECISIONS.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.data.gaussian_mixture import GaussianMixture
from src.utils.seeds import seed_for

DATA_STREAM = "data"


def step_generator(seed: int, stream: str, step: int, key: int = 0) -> np.random.Generator:
    """Deterministic generator for one ``(seed, stream, step, key)`` cell.

    ``key`` separates independent draws that belong to the same step and stream (for
    example the noise levels and the noise vectors), so adding a second draw cannot change
    the first.
    """
    if int(step) < 0:
        raise ValueError(f"step must be non-negative, got {step!r}")
    sequence = np.random.SeedSequence([seed_for(seed, stream), int(step), int(key)])
    return np.random.default_rng(sequence)


@dataclass(frozen=True)
class TrainingBatch:
    """One training batch: coordinates, the generating component, and its step index."""

    x: torch.Tensor
    component: torch.Tensor
    step: int

    @property
    def n(self) -> int:
        return int(self.x.shape[0])


class MixtureBatchStream:
    """Endless training batches drawn from the exact mixture on the ``data`` stream.

    Parameters
    ----------
    mixture:
        Data-generating distribution. Its internal dtype should already be the training
        dtype (``float32`` for training, per A-21); samples are cast again defensively.
    batch_size:
        Samples per batch (paper: 512).
    seed:
        Base run seed, combined with the stream name and step index.
    stream:
        Stream name; ``"data"`` by default. Parametrised so a test can prove independence
        from ``"oracle"``.
    """

    def __init__(
        self,
        mixture: GaussianMixture,
        batch_size: int,
        seed: int,
        stream: str = DATA_STREAM,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size!r}")
        self.mixture = mixture
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.stream = str(stream)
        self.dtype = dtype if dtype is not None else mixture.dtype
        self.device = device

    def batch(self, step: int) -> TrainingBatch:
        """Batch for ``step``; depends on nothing but ``(seed, stream, step)``."""
        rng = step_generator(self.seed, self.stream, step, key=0)
        component = self.mixture.sample_components(self.batch_size, rng)
        # Reuse the drawn labels so coordinates and components stay aligned per sample.
        x = self.mixture.sample(
            self.batch_size,
            rng,
            dtype=self.dtype,
            device=self.device,
            component=component,
        )
        return TrainingBatch(
            x=x,
            component=torch.as_tensor(component, dtype=torch.long, device=self.device),
            step=int(step),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "stream": self.stream,
            "stream_seed": seed_for(self.seed, self.stream),
            "base_seed": self.seed,
            "batch_size": self.batch_size,
            "dtype": str(self.dtype).replace("torch.", ""),
            "sampling": "fresh i.i.d. batch every step; batch(step) is a pure function of step",
            "normalisation": "none (raw coordinates, A-12)",
            "mixture": self.mixture.describe(),
        }


__all__ = ["DATA_STREAM", "MixtureBatchStream", "TrainingBatch", "step_generator"]
