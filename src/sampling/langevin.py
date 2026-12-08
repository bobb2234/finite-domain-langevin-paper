"""Annealed (and single-level) Langevin sampling with one explicit recursion.

Provenance
----------
The paper states only: "15 levels x 50 steps; epsilon = 0.005 or 0.001" (Table 0), that epsilon
is a *step size* (Figure 2 caption), and that the sampler is the one of reference [3]
(Song & Ermon, NeurIPS 2019).  It never writes the recursion, the initialisation, whether chains
are carried between levels, or the per-level step-size treatment.  Those are assumptions A-16 and
A-17, formalised in ``docs/SAMPLING_SPEC.md``.

The implemented recursion (``epsilon_convention: half``, the default and the only convention used
for results) is the one of the cited sampler:

    x_{t+1} = x_t + (epsilon/2) * s_theta(x_t, k) + sqrt(epsilon) * z_t,     z_t ~ N(0, I)

with ``s_theta = -grad_x E_theta`` (the single canonical score, ``src/models/base.py``).  The
alternative convention ``x += epsilon * s + sqrt(2 epsilon) * z`` is available behind
``epsilon_convention: full`` so the factor-2 ambiguity is testable, not hidden
(``tests/test_langevin_sampler.py`` test A).

Deliberate omissions, all documented:

* the step size is **constant across levels** (the paper prints one number per run).  Reference
  [3] scales it as ``alpha_i ∝ sigma_i^2``; under A-09's ladder that would give ``alpha_0 = 12.5``
  at the coarsest level, i.e. a different protocol.
* no clipping, reflection or wrapping of positions: escape fractions in the paper are non-zero,
  which a projection would make impossible (SAMPLING_SPEC section 6).  ``clamp_to_grid`` exists
  only to make the alternative testable.
* no burn-in and no thinning: all 50 steps per level are part of the stated budget.

Determinism (D15, extended to sampling)
---------------------------------------
Every stochastic quantity is a pure function of ``(seed, stream, step, key)``: the chain noise at
global step ``t`` comes from ``default_rng(SeedSequence([seed_for(seed, "langevin"), t, 0]))`` and
the initial particles from ``key = 1``.  There is no long-lived generator, so a run is reproducible
from its metadata alone, instrumenting a step cannot shift a later draw, and the ``langevin``
stream is disjoint from ``data``, ``dsm_noise``, ``model_init`` and ``oracle``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from src.data.datasets import step_generator
from src.data.gaussian_mixture import GaussianMixture
from src.training.score_matching import NoiseLadder

LANGEVIN_STREAM = "langevin"
CONVENTIONS = ("half", "full")
INITIALISATIONS = ("data", "uniform_grid", "gaussian")

#: RNG cells reserved on the ``langevin`` stream: chain noise uses (step, 0), init uses (0, 1).
NOISE_KEY = 0
INIT_KEY = 1


class SamplingError(RuntimeError):
    """Raised when a chain produces a non-finite state or score."""


@dataclass(frozen=True)
class LangevinConfig:
    """The sampler's protocol, resolved from config with every value traceable."""

    epsilon: float
    epsilon_convention: str = "half"
    init: str = "data"
    anneal: bool = True
    clamp_to_grid: bool = False
    extent: float = 6.0
    n_levels: int = 15
    steps_per_level: int = 50
    trajectory_stride: int = 50

    def __post_init__(self) -> None:
        if not float(self.epsilon) > 0:
            raise ValueError(f"epsilon must be positive, got {self.epsilon!r}")
        if self.epsilon_convention not in CONVENTIONS:
            raise ValueError(
                f"epsilon_convention must be one of {CONVENTIONS}, got {self.epsilon_convention!r}"
            )
        if self.init not in INITIALISATIONS:
            raise ValueError(f"init must be one of {INITIALISATIONS}, got {self.init!r}")
        if not float(self.extent) > 0:
            raise ValueError(f"extent must be positive, got {self.extent!r}")
        if int(self.n_levels) < 1 or int(self.steps_per_level) < 1:
            raise ValueError("n_levels and steps_per_level must be >= 1")
        if int(self.trajectory_stride) < 1:
            raise ValueError(f"trajectory_stride must be >= 1, got {self.trajectory_stride!r}")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], *, extent: float) -> "LangevinConfig":
        """Build from ``configs/base.yaml``'s ``sampling`` block plus the run's extent."""
        sampling = cfg["sampling"]
        runtime = cfg.get("runtime", {})
        return cls(
            epsilon=float(sampling["epsilon"]),
            epsilon_convention=str(sampling.get("epsilon_convention", "half")),
            init=str(sampling.get("init", "data")),
            anneal=bool(sampling.get("anneal", True)),
            clamp_to_grid=bool(sampling.get("clamp_to_grid", False)),
            extent=float(extent),
            n_levels=int(sampling["n_levels"]),
            steps_per_level=int(sampling["steps_per_level"]),
            trajectory_stride=int(runtime.get("trajectory_stride", 50)),
        )

    # -- recursion coefficients ----------------------------------------------------------
    def drift_and_noise(self) -> tuple[float, float]:
        """``(drift coefficient alpha, noise standard deviation)`` for the chosen convention.

        ``half``: ``alpha = epsilon/2``, noise std ``sqrt(epsilon)`` (noise variance = 2 alpha).
        ``full``: ``alpha = epsilon``, noise std ``sqrt(2 epsilon)`` (also noise variance = 2 alpha).
        Both therefore target the same Gibbs stationary law *per unit alpha*; they differ by a
        factor of 2 in the effective step, which is the whole point of exposing the switch.
        """
        if self.epsilon_convention == "half":
            return float(self.epsilon) / 2.0, math.sqrt(float(self.epsilon))
        return float(self.epsilon), math.sqrt(2.0 * float(self.epsilon))

    @property
    def total_steps(self) -> int:
        return int(self.n_levels) * int(self.steps_per_level)

    def recursion_string(self) -> str:
        if self.epsilon_convention == "half":
            return "x_{t+1} = x_t + (epsilon/2) * s_theta(x_t, k) + sqrt(epsilon) * z_t"
        return "x_{t+1} = x_t + epsilon * s_theta(x_t, k) + sqrt(2*epsilon) * z_t"

    def describe(self, ladder: NoiseLadder | None = None) -> dict[str, Any]:
        drift, noise = self.drift_and_noise()
        payload: dict[str, Any] = {
            "provenance": {
                "epsilon_values": "A (Table 0)",
                "epsilon_is_a_step_size": "A (Figure 2 caption)",
                "sampler_family": "A (reference [3], cited in section 2)",
                "recursion": "C (A-16; not specified in paper)",
                "initialisation": "C (A-17; not specified in paper)",
                "chaining": "C (A-17; not specified in paper)",
                "constant_step_across_levels": "C (not specified in paper)",
                "no_boundary_constraint": "C (A-17) supported by I (non-zero escape in Table 1)",
            },
            "epsilon": float(self.epsilon),
            "epsilon_convention": self.epsilon_convention,
            "recursion": self.recursion_string(),
            "drift_coefficient_alpha": drift,
            "noise_std": noise,
            "noise_variance": noise * noise,
            "alpha_relationship": "noise_variance = 2 * alpha (generic form x += alpha*s + sqrt(2*alpha)*z)",
            "n_levels": int(self.n_levels),
            "steps_per_level": int(self.steps_per_level),
            "total_steps": self.total_steps,
            "init": self.init,
            "anneal": bool(self.anneal),
            "clamp_to_grid": bool(self.clamp_to_grid),
            "extent": float(self.extent),
            "trajectory_stride": int(self.trajectory_stride),
            "burn_in": 0,
            "thinning": 0,
        }
        if ladder is not None:
            payload["noise_ladder"] = ladder.describe()
        return payload


@dataclass
class LangevinResult:
    """Final positions, stored trajectory, and per-step / per-level instrumentation."""

    initial: torch.Tensor
    final: torch.Tensor
    trajectory: torch.Tensor
    snapshot_steps: list[int]
    per_step: list[dict[str, Any]]
    level_summaries: list[dict[str, Any]]
    resets: list[int]
    clipped_total: int
    component: torch.Tensor | None
    config: dict[str, Any]
    rng: dict[str, Any]
    dtype: str
    device: str

    @property
    def n_particles(self) -> int:
        return int(self.final.shape[0])

    def summary(self) -> dict[str, Any]:
        """Compact JSON-safe summary (no arrays) for metrics.json."""
        return {
            "n_particles": self.n_particles,
            "dtype": self.dtype,
            "device": self.device,
            "config": self.config,
            "rng": self.rng,
            "snapshot_steps": list(self.snapshot_steps),
            "n_snapshots": int(self.trajectory.shape[0]),
            "levels": self.level_summaries,
            "resets": list(self.resets),
            "clipped_total": int(self.clipped_total),
            "per_step_rows": len(self.per_step),
        }


class LangevinSampler:
    """Runs the documented recursion against any object exposing ``score(x, level)``.

    The sampler is model-agnostic on purpose: the analytic score used in the correctness tests
    and the trained energy model used in the integration run go through exactly the same code, so
    the tests exercise the sampler that produces results.
    """

    def __init__(
        self,
        model: Any,
        ladder: NoiseLadder,
        config: LangevinConfig,
        seed: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.ladder = ladder
        self.config = config
        self.seed = int(seed)
        self.dtype = dtype
        # Device policy (D12): no literal device is named outside ``src/utils/device.py``.
        # When no device is supplied, follow torch's current default (the same approach D13
        # uses for ``skip_init``) instead of writing "cpu".
        self.device = device if device is not None else torch.empty(0).device
        if ladder.n_levels != config.n_levels:
            raise ValueError(
                f"ladder has {ladder.n_levels} levels but config says {config.n_levels}"
            )

    # -- RNG ---------------------------------------------------------------------------
    def _noise(self, shape: tuple[int, ...], step: int) -> torch.Tensor:
        rng = step_generator(self.seed, LANGEVIN_STREAM, step, key=NOISE_KEY)
        values = rng.standard_normal(shape)
        return torch.as_tensor(values, dtype=self.dtype, device=self.device)

    def _init_rng(self) -> np.random.Generator:
        return step_generator(self.seed, LANGEVIN_STREAM, 0, key=INIT_KEY)

    def rng_report(self) -> dict[str, Any]:
        from src.utils.seeds import seed_for

        return {
            "stream": LANGEVIN_STREAM,
            "base_seed": self.seed,
            "stream_seed": seed_for(self.seed, LANGEVIN_STREAM),
            "scheme": "SeedSequence([seed_for(seed, 'langevin'), step, key]); no running stream",
            "noise_key": NOISE_KEY,
            "init_key": INIT_KEY,
            "cells": "one draw for the initial particles, one per step, none for diagnostics",
        }

    # -- initialisation ----------------------------------------------------------------
    def initial_state(
        self,
        n_particles: int,
        *,
        mixture: GaussianMixture | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Draw the starting particles under ``config.init`` (A-17).

        Returns ``(x0, component)``; ``component`` is ``None`` unless the initialisation is the
        data distribution, in which case it is the generating label (a diagnostic only).
        """
        n = int(n_particles)
        if n < 1:
            raise ValueError(f"n_particles must be >= 1, got {n}")
        rng = self._init_rng()
        if self.config.init == "data":
            if mixture is None:
                raise ValueError("init='data' requires the mixture")
            component = mixture.sample_components(n, rng)
            x = mixture.sample(
                n, rng, dtype=self.dtype, device=self.device, component=component
            )
            return torch.as_tensor(x, dtype=self.dtype, device=self.device), torch.as_tensor(
                component, dtype=torch.long, device=self.device
            )
        if self.config.init == "uniform_grid":
            half = self.config.extent / 2.0
            values = rng.uniform(-half, half, size=(n, 2))
            return torch.as_tensor(values, dtype=self.dtype, device=self.device), None
        values = rng.standard_normal((n, 2))
        return torch.as_tensor(values, dtype=self.dtype, device=self.device), None

    # -- one step ----------------------------------------------------------------------
    def step(
        self,
        x: torch.Tensor,
        level: int,
        *,
        step_index: int,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """One Langevin step at level index ``level``.

        ``noise`` exists so a test can supply the increment explicitly and check the recursion
        bit for bit; production code passes ``None`` and the draw comes from the step-keyed cell.
        """
        drift, noise_std = self.config.drift_and_noise()
        levels = torch.full((x.shape[0],), int(level), dtype=torch.long, device=x.device)

        # ``score`` differentiates the energy with autograd, so it must run with grad enabled;
        # its result carries no graph (create_graph=False) and no parameter gradient is built.
        score = self.model.score(x, levels)
        if score.shape != x.shape:
            raise SamplingError(
                f"model score returned {tuple(score.shape)}, expected {tuple(x.shape)}"
            )
        score = score.detach()
        if not bool(torch.isfinite(score).all()):
            raise SamplingError(f"non-finite score at step {step_index}, level {level}")

        if noise is None:
            noise = self._noise(tuple(x.shape), step_index)
        else:
            noise = torch.as_tensor(noise, dtype=x.dtype, device=x.device)

        x_next = x + drift * score + noise_std * noise
        clipped = 0
        if self.config.clamp_to_grid:
            half = self.config.extent / 2.0
            clipped = int((x_next.abs() > half).any(dim=1).sum().item())
            x_next = x_next.clamp(-half, half)

        if not bool(torch.isfinite(x_next).all()):
            raise SamplingError(f"non-finite state at step {step_index}, level {level}")

        displacement = (x_next - x).norm(dim=1)
        row = {
            "step": int(step_index),
            "level": int(level),
            "score_norm_mean": float(score.norm(dim=1).mean()),
            "score_norm_max": float(score.norm(dim=1).max()),
            "displacement_mean": float(displacement.mean()),
            "displacement_max": float(displacement.max()),
            "state_norm_mean": float(x_next.norm(dim=1).mean()),
            "state_norm_max": float(x_next.norm(dim=1).max()),
            "clipped": int(clipped),
        }
        return x_next, row

    # -- full run ----------------------------------------------------------------------
    def run(
        self,
        n_particles: int,
        *,
        mixture: GaussianMixture | None = None,
        x0: torch.Tensor | None = None,
        component: torch.Tensor | None = None,
        record: bool = True,
    ) -> LangevinResult:
        """Run levels in index order (coarsest -> finest), carrying the chain.

        ``x0`` is for tests that need a specific starting ensemble (e.g. the analytic stationary
        variance check); production runs let :meth:`initial_state` draw it.
        """
        if x0 is None:
            x, comp = self.initial_state(n_particles, mixture=mixture)
        else:
            x = torch.as_tensor(x0, dtype=self.dtype, device=self.device).clone()
            if x.ndim != 2:
                raise ValueError(f"x0 must be (N, D), got {tuple(x.shape)}")
            comp = component
        initial = x.detach().clone()
        if not bool(torch.isfinite(initial).all()):
            raise SamplingError("initial particles contain non-finite values")

        snapshots: list[torch.Tensor] = [initial.detach().clone()]
        snapshot_steps: list[int] = [0]
        per_step: list[dict[str, Any]] = []
        levels: list[dict[str, Any]] = []
        resets: list[int] = []
        clipped_total = 0
        gstep = 0

        sigmas = self.ladder.sigmas(dtype=torch.float64)
        for level in range(self.config.n_levels):
            if level > 0 and not self.config.anneal:
                x, comp_level = self.initial_state(n_particles, mixture=mixture)
                if comp is None:
                    comp = comp_level
                resets.append(level)
            start_norm = float(x.norm(dim=1).mean())
            level_scores: list[float] = []
            level_disp: list[float] = []
            clipped_here = 0
            for _ in range(self.config.steps_per_level):
                x, row = self.step(x, level, step_index=gstep)
                gstep += 1
                clipped_total += int(row["clipped"])
                clipped_here += int(row["clipped"])
                level_scores.append(row["score_norm_mean"])
                level_disp.append(row["displacement_mean"])
                if record:
                    per_step.append(row)
                if record and gstep % self.config.trajectory_stride == 0:
                    snapshots.append(x.detach().clone())
                    snapshot_steps.append(gstep)

            levels.append(
                {
                    "level": int(level),
                    "sigma": float(sigmas[level]),
                    "steps": int(self.config.steps_per_level),
                    "state_norm_mean_start": start_norm,
                    "state_norm_mean_end": float(x.norm(dim=1).mean()),
                    "score_norm_mean": float(np.mean(level_scores)),
                    "displacement_mean": float(np.mean(level_disp)),
                    "clipped": int(clipped_here),
                }
            )

        final = x.detach().clone()
        if not bool(torch.equal(snapshots[-1], final)):
            snapshots.append(final.clone())
            snapshot_steps.append(gstep)
        # always store the final state, exactly, as the last snapshot
        snapshots[-1] = final.clone()
        snapshot_steps[-1] = gstep

        return LangevinResult(
            initial=initial,
            final=final,
            trajectory=torch.stack(snapshots, dim=0),
            snapshot_steps=[int(s) for s in snapshot_steps],
            per_step=per_step,
            level_summaries=levels,
            resets=resets,
            clipped_total=int(clipped_total),
            component=comp,
            config=self.config.describe(self.ladder),
            rng=self.rng_report(),
            dtype=str(self.dtype).replace("torch.", ""),
            device=str(self.device),
        )


# ---------------------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------------------
def write_samples(path: str | Path, result: LangevinResult) -> Path:
    """Store the raw positions and per-step series (atomic replace, ``allow_pickle=False``)."""
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    arrays: dict[str, Any] = {
        "final_positions": result.final.detach().cpu().numpy(),
        "initial_positions": result.initial.detach().cpu().numpy(),
        "trajectory": result.trajectory.detach().cpu().numpy(),
        "snapshot_steps": np.asarray(result.snapshot_steps, dtype=np.int64),
        "step_index": np.asarray([r["step"] for r in result.per_step], dtype=np.int64),
        "level_of_step": np.asarray([r["level"] for r in result.per_step], dtype=np.int64),
        "score_norm_mean": np.asarray([r["score_norm_mean"] for r in result.per_step]),
        "displacement_mean": np.asarray([r["displacement_mean"] for r in result.per_step]),
        "state_norm_mean": np.asarray([r["state_norm_mean"] for r in result.per_step]),
    }
    if result.component is not None:
        arrays["component"] = result.component.detach().cpu().numpy()
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return path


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
