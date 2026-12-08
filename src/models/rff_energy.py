"""Random Fourier feature energy: the "unbounded" baseline.

Provenance
----------
* "RFF with 200 features (802 params), untuned", and RFF is "the unbounded baseline" --
  paper Table 0 and section 2 (class A).
* Lengthscale, whether the random frequencies are trained, and the conditioning scheme:
  assumption **A-19**.

Form
----
    E(x, k) = sum_f w_f * cos(W[:, f] . x + b_f)
    W in R^{2 x F}, b in R^{F}, w in R^{F}

``W`` and ``b`` are *parameters* (counted, therefore trainable) because the paper's stated
802 parameters for 200 features only makes sense if the features are counted:
``2*200 + 200 + 200 + 2 = 802``. Whether the original trained them is not stated; counting
them keeps the capacity comparison honest rather than silently shipping a 201-parameter
model as an "802-parameter baseline".

Measured count for the default configuration is **800** (``400 + 200 + 200``), i.e. -0.2%
against the paper's 802 and inside the 5% rule (D5/G6). The count is not tuned to 802: it is
the number of parameters that can actually influence the score.

Defect repaired 2026-12-03 (Phase 8, before any baseline result existed)
-----------------------------------------------------------------------
Two defects were found when the RFF baseline first ran under the frozen Phase 8 training
protocol and its stability check reported a silent zero-gradient parameter:

1. **Dead parameter.** The previous version added a per-level bias ``c[k]`` (``n_levels``
extra parameters, 815 total). A constant that depends only on the noise level cancels in
``s = -grad_x E``, so ``c[k]`` has an identically zero gradient and can never change a
score. It was dead capacity, and it mis-stated the baseline's parameter count. It is
removed rather than kept to make a count look closer to the paper's.
2. **Zero-initialised output layer.** ``w`` started at exactly zero, so at step 0 the
feature layer's gradient ``-w_f sin(...) x`` was exactly zero as well. ``w`` now starts from
``N(0, 1/sqrt(F))``, consistent with the single explicit normal-initialisation policy (D13).

Both changes are recorded in ``docs/PHASE8_DEFECT_BASELINES.md``; the pre-repair run artifact is
preserved under ``results/phase8/defects/``. The spectral model never had either defect
(``tests/test_parameter_accounting.py::test_no_unidentifiable_level_constant_exists``).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from src.models.base import EnergyModel


class RFFEnergy(EnergyModel):
    model_name = "rff"

    def __init__(
        self,
        n_levels: int,
        n_features: int = 200,
        dim: int = 2,
        lengthscale: float = 0.15,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if n_features < 1:
            raise ValueError("n_features must be positive")
        if not lengthscale > 0:
            raise ValueError("lengthscale must be positive")
        self.n_features = int(n_features)
        self.dim = int(dim)
        self.lengthscale = float(lengthscale)
        self.n_levels = int(n_levels)

        # Rahimi-Recht: omega ~ N(0, 1/lengthscale^2) for a Gaussian kernel of that scale.
        omega = torch.empty(dim, self.n_features, dtype=dtype, device=device)
        phase = torch.empty(self.n_features, dtype=dtype, device=device)
        with torch.no_grad():
            omega.normal_(mean=0.0, std=1.0 / self.lengthscale, generator=generator)
            phase.uniform_(0.0, 2.0 * math.pi, generator=generator)
        self.W = nn.Parameter(omega)
        self.b = nn.Parameter(phase)
        # Non-zero output weights (D13's single normal-initialisation policy). A zero-init
        # head makes the feature layer's gradient vanish at step 0 and leaves one step of
        # feature learning unused; see the defect note above.
        weights = torch.empty(self.n_features, dtype=dtype, device=device)
        with torch.no_grad():
            weights.normal_(mean=0.0, std=1.0 / math.sqrt(self.n_features), generator=generator)
        self.w = nn.Parameter(weights)

    def energy(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        features = torch.cos(x @ self.W + self.b)  # (B, F)
        return features @ self.w

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info.update(
            {
                "n_features": self.n_features,
                "lengthscale": self.lengthscale,
                "trainable_frequencies": True,
                "level_constant": "none (a per-level constant cannot affect s = -grad E)",
                "note": "untuned baseline (A-19); not a tuned comparison",
            }
        )
        return info
