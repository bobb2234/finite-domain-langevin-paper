"""Config -> (mixture, model) construction shared by the Phase 6 scripts.

Everything here is plumbing, not science: the values come from ``configs/`` and every
assumption behind them is referenced. Two pieces of logic deserve a note because they are
easy to get wrong silently:

*kappa resolution.* ``experiment.kappa_mode: fixed`` uses the paper's ``kappa = 0.1`` for
every ``L``; ``scaled`` uses ``kappa = kappa_scaled_factor * L/(N-1)`` (the resolution-matched
rule, A-02). The two are different bases and must never be mixed inside one run.

*initialization.* The model is built with an explicit ``torch.Generator`` derived from the
run's ``"model_init"`` stream (D7). Passing the generator rather than relying on
``torch.manual_seed`` is what makes the initialization reproducible independently of how much
global RNG anything else consumed; D13 guarantees each model class has exactly one
initialization distribution for both call paths.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from src.data.gaussian_mixture import GaussianMixture
from src.models.domain import Grid
from src.models.mlp_energy import MLPEnergy
from src.models.rff_energy import RFFEnergy
from src.models.spectral_energy import SpectralEnergy
from src.utils.seeds import seed_for


def resolve_kappa(cfg: Mapping[str, Any], extent: float) -> float:
    """Bandwidth for a grid of extent ``extent`` under ``experiment.kappa_mode``."""
    exp = cfg.get("experiment", {})
    mode = str(exp.get("kappa_mode", "fixed"))
    if mode == "fixed":
        return float(exp["kappa"])
    if mode == "scaled":
        grid = Grid(
            float(extent),
            int(cfg["basis"]["n_nodes"]),
            spacing_convention=str(cfg["basis"].get("spacing_convention", "n_minus_1")),
        )
        return float(exp["kappa_scaled_factor"]) * grid.spacing
    raise ValueError(f"Unknown kappa_mode {mode!r}; expected 'fixed' or 'scaled'")


def model_generator(seed: int, device: torch.device | None = None) -> torch.Generator:
    """Generator for the ``model_init`` stream (CPU generator; torch mirrors it per device)."""
    generator = torch.Generator(device="cpu" if device is None else device.type)
    generator.manual_seed(seed_for(seed, "model_init"))
    return generator


def build_mixture(cfg: Mapping[str, Any], *, task: str | None = None, dtype: torch.dtype) -> GaussianMixture:
    """Mixture for the configured (or named) task, in the requested dtype."""
    name = task if task is not None else str(cfg["data"]["task"])
    return GaussianMixture.from_task_config(cfg["data"]["tasks"][name], dtype=dtype)


def build_model(
    cfg: Mapping[str, Any],
    *,
    extent: float,
    n_levels: int,
    dtype: torch.dtype,
    device: torch.device | None = None,
    seed: int | None = None,
    kind: str | None = None,
    n_modes: int | None = None,
    rank: int | None = None,
    capacity_mode: str | None = None,
) -> torch.nn.Module:
    """Build the configured energy model for a grid of extent ``extent``.

    Optional arguments exist so the smoke configuration can use a deliberately tiny model
    (fewer modes) and so the diagnostic run can pin the capacity mode explicitly. None of
    them is used to move a parameter count towards 818.
    """
    model_cfg = cfg["model"]
    name = str(kind if kind is not None else model_cfg.get("kind", "spectral"))
    generator = None if seed is None else model_generator(seed, device)

    if name == "spectral":
        grid = Grid(
            float(extent),
            int(cfg["basis"]["n_nodes"]),
            spacing_convention=str(cfg["basis"].get("spacing_convention", "n_minus_1")),
        )
        return SpectralEnergy(
            grid=grid,
            n_levels=int(n_levels),
            n_modes=int(n_modes if n_modes is not None else cfg["basis"]["n_modes"]),
            rank=int(rank if rank is not None else model_cfg["rank"]),
            kappa=resolve_kappa(cfg, float(extent)),
            capacity_mode=str(
                capacity_mode if capacity_mode is not None else model_cfg.get("capacity_mode", "paper_symbols")
            ),
            basis_kind=str(cfg["basis"].get("kind", "neumann")),
            kernel=str(cfg["rbf"].get("kernel", "gaussian")),
            dtype=dtype,
            device=device,
            init_scale=float(model_cfg.get("init_scale", 0.05)),
            generator=generator,
        )
    if name == "rff":
        rff = model_cfg.get("rff", {})
        return RFFEnergy(
            n_levels=int(n_levels),
            n_features=int(rff.get("n_features", 200)),
            lengthscale=float(rff.get("lengthscale", 0.15)),
            dtype=dtype,
            device=device,
            generator=generator,
        )
    if name == "mlp":
        mlp = model_cfg.get("mlp", {})
        return MLPEnergy(
            n_levels=int(n_levels),
            width=int(mlp.get("width", 19)),
            depth=int(mlp.get("depth", 3)),
            activation=str(mlp.get("activation", "tanh")),
            dtype=dtype,
            device=device,
            generator=generator,
        )
    raise ValueError(f"Unknown model kind {name!r}; expected 'spectral', 'rff' or 'mlp'")


__all__ = ["build_mixture", "build_model", "model_generator", "resolve_kappa"]
