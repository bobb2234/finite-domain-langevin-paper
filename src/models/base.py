"""The energy-model interface and the *single* score implementation.

Requirement (task brief, Phase 4 section 2): implement one canonical score,
``s(x) = -grad_x E(x)``, and do not maintain an independent approximate score formula.

Everything therefore goes through :meth:`EnergyModel.score`, which differentiates the
model's own ``energy`` with autograd. Models implement ``energy`` only; none of them
defines a score, a drift, or a force. ``tests/test_score_autograd.py`` (gate G4) checks the
autograd score against central finite differences of the energy, including outside the
grid where the basis saturates.

Sign convention: ``s = -grad E``, so Langevin motion runs *down* the energy. Any model
that used the opposite sign would push particles away from modes; the check is that the
score of a well of the energy points towards the well.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.utils.counting import count_parameters


class EnergyModel(nn.Module):
    """Base class: subclasses implement :meth:`energy` and inherit :meth:`score`.

    Parameters must be constructed by the caller on the intended device with the intended
    dtype; this class never selects either.
    """

    #: human-readable model name used in reports and capacity tables
    model_name: str = "energy"

    def energy(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        """Scalar energy per sample, shape ``(B,)``.

        Parameters
        ----------
        x:
            ``(B, D)`` coordinates.
        level:
            ``(B,)`` integer noise-level indices in ``[0, n_levels)``.
        """
        raise NotImplementedError

    def score(
        self,
        x: torch.Tensor,
        level: torch.Tensor,
        create_graph: bool = False,
    ) -> torch.Tensor:
        """``s(x) = -grad_x E(x, level)``, shape ``(B, D)``.

        This is the only score in the codebase. ``create_graph=True`` keeps the graph so
        the score can be differentiated again (needed for a score-matching loss).
        """
        if not x.requires_grad:
            x = x.detach().clone().requires_grad_(True)
        energy = self.energy(x, level)
        if energy.shape != (x.shape[0],):
            raise RuntimeError(
                f"{self.model_name}.energy returned shape {tuple(energy.shape)}, expected "
                f"({x.shape[0]},)"
            )
        (grad,) = torch.autograd.grad(
            energy.sum(), x, create_graph=create_graph, retain_graph=create_graph
        )
        return -grad

    # -- introspection -----------------------------------------------------------------
    def param_count(self, trainable_only: bool = True) -> int:
        """Measured parameter count (never a hand-written constant)."""
        return count_parameters(self, trainable_only=trainable_only)

    def describe(self) -> dict[str, Any]:
        """Metadata block recorded in experiment outputs."""
        return {
            "model": self.model_name,
            "parameters": self.param_count(trainable_only=False),
            "class": type(self).__name__,
        }
