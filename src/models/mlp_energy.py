"""Small MLP energy: the second matched-capacity baseline.

Provenance
----------
* "MLP with width 19 (856 params), untuned" -- paper Table 0 (class A).
* Depth, activation, and how the noise level enters: assumption **A-19**.

Why three hidden layers and a 3-dimensional input
-------------------------------------------------
A width-19 MLP on 2-D input gives 457 parameters with two hidden layers and 837 with
three, so the paper's 856 does not follow from the stated width alone (docs/PAPER_AUDIT.md
section 15). The reading

    3 -> 19 -> 19 -> 19 -> 1:  (3*19+19) + (19*19+19)*2 + (19+1) = 76 + 380 + 380 + 20 = 856

i.e. a third *input* channel and three hidden layers, accounts for all 856 slots. A third
input channel is the natural place for the noise level, which a multi-level score model
needs. The audit listed this reconstruction before implementation; it identifies the
reading, and it does **not** establish that the paper used this architecture.

Implemented count: **855**, not 856. The final linear layer has no bias, because a constant
added to the energy vanishes in ``s = -grad_x E``: that bias slot has an identically zero
gradient and can never change a score. It is a gauge constant, so counting it would overstate
this baseline's identifiable capacity (the same reason the spectral model has no per-level
constant). The missing scalar is recorded, not compensated for: 855 vs 856 is -0.1 %.

Defect repaired 2026-12-03 (Phase 8, before any MLP result existed): the output bias was
present in the first version, received no gradient at any step, and failed the
``silent_zero_grad`` stability check. It was removed rather than exempted from the check.
See ``docs/PHASE8_DEFECT_BASELINES.md``.

Initialization (decision D13, Phase 5)
--------------------------------------
The paper states nothing about initialization. Every ``nn.Linear`` is therefore initialized
from the *same* explicit distribution in both call paths:

    W ~ N(0, 1/width),   b = 0

where the draw uses the supplied ``generator`` when one is given and the global torch RNG
otherwise. Before Phase 5 the generator path used this normal while the default path kept
PyTorch's ``kaiming_uniform``, so a seeded run and an unseeded run came from different
distributions (audit E-2: first-layer std 0.3024 vs 0.2399). That mixed two model families
in one comparison; it is now impossible by construction. The spectral and RFF models use the
same convention (explicit normal, usable with or without a generator).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn.utils import skip_init

from src.models.base import EnergyModel


class MLPEnergy(EnergyModel):
    model_name = "mlp"

    def __init__(
        self,
        n_levels: int,
        width: int = 19,
        depth: int = 3,
        activation: str = "tanh",
        dim: int = 2,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth (hidden layers) must be >= 1")
        acts = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}
        if activation not in acts:
            raise ValueError(f"Unsupported activation {activation!r}; expected {sorted(acts)}")
        self.width = int(width)
        self.depth = int(depth)
        self.activation = activation
        self.n_levels = int(n_levels)
        self.dim = int(dim)
        self.init_scale = 1.0 / self.width**0.5

        layers: list[nn.Module] = []
        in_features = dim + 1  # coordinates plus the noise-level channel
        # ``skip_init`` leaves the parameters uninitialised instead of drawing PyTorch's
        # default kaiming values. That matters: a normal ``nn.Linear`` consumes global RNG
        # before our explicit draw, so a globally seeded run and a generator-seeded run would
        # start from different stream positions even with the same distribution. Skipping the
        # throw-away draw makes the two call paths bitwise identical for the same seed.
        # ``skip_init`` materialises parameters on a meta device, so it needs a concrete
        # target device; fall back to torch's current default (queried, never hardcoded, so
        # the device policy that concentrates device naming in src/utils/device.py holds).
        target = device if device is not None else torch.empty(0).device
        for _ in range(self.depth):
            layers.append(skip_init(nn.Linear, in_features, self.width, dtype=dtype, device=target))
            layers.append(acts[activation]())
            in_features = self.width
        # No output bias: a constant added to E vanishes in s = -grad_x E (gauge direction).
        layers.append(
            skip_init(nn.Linear, in_features, 1, bias=False, dtype=dtype, device=target)
        )
        self.net = nn.Sequential(*layers)

        # D13: one initialization distribution for both call paths. ``generator=None`` means
        # the global torch RNG, which is what an unseeded run expects; it does NOT mean
        # "keep PyTorch's default", because that would be a different distribution.
        for module in self.net:
            if isinstance(module, nn.Linear):
                with torch.no_grad():
                    module.weight.normal_(0.0, self.init_scale, generator=generator)
                    if module.bias is not None:
                        module.bias.zero_()

    # -- model -------------------------------------------------------------------------
    def _level_feature(self, level: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Map level indices to ``[0, 1]``; parameter-free, so it adds no capacity."""
        denom = max(self.n_levels - 1, 1)
        return (level.to(dtype) / denom).unsqueeze(-1)

    def energy(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        features = torch.cat([x, self._level_feature(level, x.dtype)], dim=-1)
        return self.net(features).squeeze(-1)

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info.update(
            {
                "width": self.width,
                "depth": self.depth,
                "activation": self.activation,
                "input_dim": self.dim + 1,
                "init": f"normal(0, {self.init_scale:.6g}), bias 0",
                "output_bias": "none (gauge constant; would be invisible to s = -grad E)",
                "note": (
                    "untuned baseline (A-19); the 3->19->19->19->1 reading accounts for the "
                    "paper's 856 slots, of which the output-bias slot is a gauge constant"
                ),
            }
        )
        return info
