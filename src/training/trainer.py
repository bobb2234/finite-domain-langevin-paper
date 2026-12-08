"""Seeded DSM training loop with instrumentation, checkpointing and resume.

What is specified by the paper and what is not
----------------------------------------------
Specified (audit §7, §10; Table 0): Adam, 2000 steps, cosine LR schedule, batch 512,
initial ``lr = 8e-3``, denoising score matching as the objective family.

Assumed here (and configurable): the Adam ``betas``/``eps`` (defaults), the cosine endpoint
``lr_min = 0``, no weight decay, no gradient clipping, the schedule being per-step, mean
reduction, and the absence of warmup. These are A-13 (optimizer details) and A-11
(reduction). The brief for Phase 6 forbids filling any of them silently, so every one is
recorded in the run's ``config_resolved.yaml`` and echoed in ``TrainConfig.describe()``.

Determinism
-----------
Every stochastic quantity the loop consumes is a pure function of the step index:

* batches from :class:`src.data.datasets.MixtureBatchStream` (``data`` stream, keyed by step);
* noise levels and noise vectors from ``step_generator(seed, "dsm_noise", step)``;

so a resumed run continues the same trajectory without storing RNG state, and logging an
extra diagnostic at an arbitrary step cannot shift any later draw. No global RNG is read or
written by this module.

Stability checks
----------------
Four objective checks are evaluated while training; their thresholds are stated here once,
not chosen after looking at a result (the run cannot pass or fail on them silently -- they
are recorded in the summary and printed):

===================  ======================================================================
check                rule
===================  ======================================================================
``nonfinite``        loss, score, gradients or parameters contain NaN/Inf. With
                     ``nan_guard`` on (default) this raises immediately.
``grad_explosion``   ``max grad_norm > 1000 x grad_norm`` of the first step of the run
``param_explosion``  ``max param_norm > 10 x`` the parameter norm before the first update
``pathological_loss`` ``max loss (after the first step) > 100 x`` the first-step loss
``silent_zero_grad`` some trainable parameter has a ``None`` or exactly-zero gradient at a
                     checked step (a detached / dead branch)
===================  ======================================================================
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import nn

from src.config import config_hash
from src.data.datasets import MixtureBatchStream, step_generator
from src.training.score_matching import (
    DSM_NOISE_STREAM,
    NoiseLadder,
    dsm_loss,
    sample_dsm_noise,
)
from src.utils.checkpointing import restore, save_checkpoint
from src.utils.logging import CsvLogger

CSV_FIELDS: tuple[str, ...] = (
    "step",
    "lr",
    "dsm_loss",
    "grad_norm",
    "param_norm",
    "probe_score_norm",
    "elapsed_s",
)

GRAD_EXPLOSION_FACTOR = 1000.0
PARAM_EXPLOSION_FACTOR = 10.0
LOSS_PATHOLOGY_FACTOR = 100.0


@dataclass(frozen=True)
class TrainConfig:
    """Optimizer / schedule settings. Defaults equal ``configs/base.yaml``."""

    steps: int = 2000
    batch_size: int = 512
    lr: float = 8e-3
    lr_min: float = 0.0
    schedule: str = "cosine"
    betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip: float | None = None
    log_every: int = 10
    checkpoint_every: int = 500
    nan_guard: bool = True
    probe_every: int = 10

    def __post_init__(self) -> None:
        if int(self.steps) < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps!r}")
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}")
        if not float(self.lr) > 0:
            raise ValueError(f"lr must be positive, got {self.lr!r}")
        if self.schedule not in ("cosine", "constant"):
            raise ValueError(f"Unknown schedule {self.schedule!r}; expected 'cosine' or 'constant'")
        if int(self.log_every) < 1 or int(self.checkpoint_every) < 1:
            raise ValueError("log_every and checkpoint_every must be >= 1")

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        steps: int | None = None,
        batch_size: int | None = None,
        log_every: int | None = None,
        checkpoint_every: int | None = None,
        probe_every: int | None = None,
    ) -> "TrainConfig":
        """Build from the ``training`` block, with explicit per-experiment overrides."""
        tr = cfg["training"]
        betas = tr.get("betas", [0.9, 0.999])
        return cls(
            steps=int(steps if steps is not None else tr["steps"]),
            batch_size=int(batch_size if batch_size is not None else tr["batch_size"]),
            lr=float(tr["lr"]),
            lr_min=float(tr.get("lr_min", 0.0)),
            schedule=str(tr.get("schedule", "cosine")),
            betas=(float(betas[0]), float(betas[1])),
            adam_eps=float(tr.get("adam_eps", 1e-8)),
            weight_decay=float(tr.get("weight_decay", 0.0)),
            grad_clip=tr.get("grad_clip", None),
            log_every=int(log_every if log_every is not None else tr.get("log_every", 10)),
            checkpoint_every=int(
                checkpoint_every
                if checkpoint_every is not None
                else tr.get("checkpoint_every", 500)
            ),
            nan_guard=bool(tr.get("nan_guard", True)),
            probe_every=int(probe_every if probe_every is not None else tr.get("log_every", 10)),
        )

    # -- schedule ------------------------------------------------------------------------
    def learning_rate(self, step: int) -> float:
        """Learning rate for step ``step`` (0 <= step <= steps).

        Cosine: ``lr_min + 0.5 (lr - lr_min) (1 + cos(pi * t / T))`` with ``T = steps`` and
        ``t`` the step index, so ``lr(0) = lr`` and ``lr(T) = lr_min``. The endpoint and the
        per-step (rather than per-epoch) application are A-13.
        """
        if self.schedule == "constant":
            return float(self.lr)
        t = min(max(int(step), 0), int(self.steps))
        frac = t / float(self.steps)
        return float(self.lr_min + 0.5 * (self.lr - self.lr_min) * (1.0 + math.cos(math.pi * frac)))

    def describe(self) -> dict[str, Any]:
        return {
            "steps": int(self.steps),
            "batch_size": int(self.batch_size),
            "lr": float(self.lr),
            "lr_min": float(self.lr_min),
            "schedule": self.schedule,
            "betas": [float(b) for b in self.betas],
            "adam_eps": float(self.adam_eps),
            "weight_decay": float(self.weight_decay),
            "grad_clip": None if self.grad_clip is None else float(self.grad_clip),
            "loss_reduction": "mean over batch and coordinates (A-11)",
            "weighting": "none (A-11)",
            "nan_guard": bool(self.nan_guard),
            "log_every": int(self.log_every),
            "checkpoint_every": int(self.checkpoint_every),
            "probe_every": int(self.probe_every),
        }


@dataclass
class TrainingSummary:
    """Everything the loop measured, in a JSON-friendly form."""

    run_id: str | None
    seed: int
    start_step: int
    end_step: int
    param_count: int
    initial_loss: float
    final_loss: float
    min_loss: float
    loss_trajectory: list[float]
    logged_steps: list[int]
    learning_rates: list[float]
    grad_norms: list[float]
    param_norms: list[float]
    probe_score_norms: list[float | None]
    checks: dict[str, Any]
    seconds: float
    device: str
    dtype: str

    def metrics(self) -> dict[str, Any]:
        """Compact record for ``metrics.json`` / the validation JSON files."""
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "param_count": self.param_count,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "min_loss": self.min_loss,
            "loss_trajectory": self.loss_trajectory,
            "logged_steps": self.logged_steps,
            "learning_rates": self.learning_rates,
            "grad_norms": self.grad_norms,
            "param_norms": self.param_norms,
            "probe_score_norms": self.probe_score_norms,
            "checks": self.checks,
            "seconds": self.seconds,
            "device": self.device,
            "dtype": self.dtype,
        }


class Trainer:
    """Denoising-score-matching trainer for a scalar energy model.

    The model is trained through its **only** score, ``model.score`` (``s = -grad_x E``,
    implemented once in :class:`src.models.base.EnergyModel`), with ``create_graph=True`` so
    the loss can be differentiated to the parameters. No second score formula exists.
    """

    def __init__(
        self,
        model: nn.Module,
        batches: MixtureBatchStream,
        ladder: NoiseLadder,
        config: TrainConfig,
        seed: int,
        *,
        run: Any | None = None,
        probe: tuple[torch.Tensor, int] | None = None,
        csv_path: Path | str | None = None,
        checkpoint_path: Path | str | None = None,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        self.model = model
        self.batches = batches
        self.ladder = ladder
        self.config = config
        self.seed = int(seed)
        self.run = run
        self.probe = probe
        self.logger = logger or (lambda msg: None)

        params = list(model.parameters())
        if not params:
            raise ValueError("model has no parameters")
        self.device = params[0].device
        self.dtype = params[0].dtype

        self.optimizer = torch.optim.Adam(
            params,
            lr=float(config.lr),
            betas=tuple(config.betas),
            eps=float(config.adam_eps),
            weight_decay=float(config.weight_decay),
        )
        self.step = 0
        self._csv_path = Path(csv_path) if csv_path is not None else None
        # Periodic checkpoint target; written every ``checkpoint_every`` steps when set.
        self._checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self._csv: CsvLogger | None = None
        self._history: dict[str, list[float]] = {
            "loss": [],
            "lr": [],
            "grad_norm": [],
            "param_norm": [],
            "probe": [],
            "steps": [],
        }
        self._reference: dict[str, float] = {}
        self._zero_grad_params: set[str] = set()
        self._train_start = 0

    # -- helpers -------------------------------------------------------------------------
    def _param_norm(self) -> float:
        with torch.no_grad():
            total = sum(float(p.detach().pow(2).sum()) for p in self.model.parameters())
        return math.sqrt(total)

    def _grad_norm(self) -> float:
        total = 0.0
        for name, p in self.model.named_parameters():
            if p.grad is None:
                self._zero_grad_params.add(name)
                continue
            value = float(p.grad.detach().pow(2).sum())
            if value == 0.0:
                self._zero_grad_params.add(name)
            total += value
        return math.sqrt(total)

    def _check_finite(self, name: str, tensor: torch.Tensor, step: int) -> None:
        if torch.isfinite(tensor).all():
            return
        message = f"non-finite {name} at step {step} (DSM training aborted, not skipped)"
        if self.config.nan_guard:
            raise RuntimeError(message)
        self.logger(f"WARNING: {message}")

    def probe_score_norm(self) -> float | None:
        """Mean ``||s_theta||_2`` over the fixed probe batch (no RNG, no gradient)."""
        if self.probe is None:
            return None
        points, level = self.probe
        x = points.to(dtype=self.dtype, device=self.device)
        levels = torch.full((x.shape[0],), int(level), dtype=torch.long, device=self.device)
        # ``score`` differentiates the energy with autograd, so it must run with grad mode
        # enabled; the result is detached immediately so no graph outlives the probe.
        with torch.enable_grad():
            score = self.model.score(x, levels)
        return float(torch.linalg.vector_norm(score.detach(), dim=-1).mean())

    def _open_csv(self, path: Path) -> CsvLogger:
        return CsvLogger(path, CSV_FIELDS)

    # -- checkpointing -------------------------------------------------------------------
    def save(self, path: Path | str, *, tag: str) -> Path:
        """Write a checkpoint carrying the step, model, optimizer and run metadata."""
        metadata = {
            "run_id": getattr(self.run, "run_id", None),
            "seed": self.seed,
            "tag": tag,
            "config_hash": config_hash(self.run.config) if self.run is not None and self.run.config else None,
            "train_config": self.config.describe(),
            "noise_ladder": self.ladder.describe(),
            "param_count": int(sum(p.numel() for p in self.model.parameters())),
            "hyperparameters": getattr(self.model, "describe", lambda: {})(),
        }
        return save_checkpoint(
            Path(path), step=self.step, model=self.model, optimizer=self.optimizer, metadata=metadata
        )

    def restore(self, path: Path | str) -> dict[str, Any]:
        """Restore model + optimizer state and continue from the stored step."""
        info = restore(Path(path), self.model, self.optimizer, map_location=self.device)
        self.step = int(info["step"])
        self.logger(f"resumed from {path} at step {self.step}")
        return info

    # -- training ------------------------------------------------------------------------
    def train(self, *, end_step: int | None = None, write_csv: bool = True) -> TrainingSummary:
        """Run from the current step to ``end_step`` (default ``config.steps``)."""
        end_step = int(self.config.steps if end_step is None else end_step)
        start_step = self.step
        if end_step <= start_step:
            raise ValueError(f"end_step ({end_step}) must exceed start_step ({start_step})")

        if write_csv and self._csv_path is not None:
            self._csv = self._open_csv(self._csv_path)

        # Reference values for the stability checks, captured before the first update of
        # this call: parameter norm now, loss/gradient of the very first step.
        self._train_start = start_step
        self._reference.setdefault("param_norm", self._param_norm())

        seconds = 0.0
        try:
            for step in range(start_step, end_step):
                seconds += self._train_step(step)
        finally:
            if self._csv is not None:
                self._csv.close()
                self._csv = None

        return self._summary(start_step, end_step, seconds)

    def _train_step(self, step: int) -> float:
        began = time.perf_counter()
        self._set_lr(step)

        batch = self.batches.batch(step)
        rng = step_generator(self.seed, DSM_NOISE_STREAM, step, key=0)
        levels_np, noise_np = sample_dsm_noise(self.ladder, batch.n, rng, dim=batch.x.shape[1])

        levels = torch.as_tensor(levels_np, dtype=torch.long, device=self.device)
        noise = torch.as_tensor(noise_np, dtype=self.dtype, device=self.device)
        sigma = self.ladder.sigma_at(levels, dtype=self.dtype, device=self.device)
        x_tilde = batch.x + sigma * noise

        # One score, evaluated once: s = -grad_x E from EnergyModel.score.
        score = self.model.score(x_tilde, levels, create_graph=True)
        self._check_finite("score", score, step)
        loss = dsm_loss(score, noise, sigma)
        self._check_finite("loss", loss, step)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = self._grad_norm()
        if not math.isfinite(grad_norm):
            message = f"non-finite global gradient norm at step {step}"
            if self.config.nan_guard:
                raise RuntimeError(f"{message} (DSM training aborted, not skipped)")
            self.logger(f"WARNING: {message}")

        if self.config.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.config.grad_clip))

        self.optimizer.step()
        self.step = step + 1
        if self._checkpoint_path is not None and self.step % self.config.checkpoint_every == 0:
            self.save(self._checkpoint_path, tag=f"step{self.step}")
        param_norm = self._param_norm()
        if not math.isfinite(param_norm):
            message = f"non-finite parameter norm at step {step}"
            if self.config.nan_guard:
                raise RuntimeError(f"{message} (DSM training aborted, not skipped)")
            self.logger(f"WARNING: {message}")

        loss_value = float(loss.detach())
        self._history["loss"].append(loss_value)
        self._history["lr"].append(self.config.learning_rate(step))
        self._history["grad_norm"].append(grad_norm)
        self._history["param_norm"].append(param_norm)
        self._history["steps"].append(step)

        if step == self._train_start:
            self._reference["loss"] = loss_value
            self._reference["grad_norm"] = grad_norm

        probe = None
        if self.probe is not None and (step % self.config.probe_every == 0):
            probe = self.probe_score_norm()
            self._history["probe"].append(probe)

        if step % self.config.log_every == 0:
            self._record(step, loss_value, grad_norm, param_norm, probe)
        return time.perf_counter() - began

    def _set_lr(self, step: int) -> None:
        lr = self.config.learning_rate(step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _record(
        self,
        step: int,
        loss: float,
        grad_norm: float,
        param_norm: float,
        probe: float | None,
    ) -> None:
        row = {
            "step": step,
            "lr": self.config.learning_rate(step),
            "dsm_loss": loss,
            "grad_norm": grad_norm,
            "param_norm": param_norm,
            "probe_score_norm": probe,
        }
        if self._csv is not None:
            self._csv.log(row)
        self.logger(
            f"step {step:5d} lr {row['lr']:.3e} dsm_loss {loss:.6e} "
            f"|g| {grad_norm:.4e} |theta| {param_norm:.4e}"
            + ("" if probe is None else f" |s_probe| {probe:.4e}")
        )

    # -- summary -------------------------------------------------------------------------
    def _summary(self, start_step: int, end_step: int, seconds: float) -> TrainingSummary:
        losses = self._history["loss"]
        checks = self.checks()
        summary = TrainingSummary(
            run_id=getattr(self.run, "run_id", None),
            seed=self.seed,
            start_step=start_step,
            end_step=end_step,
            param_count=int(sum(p.numel() for p in self.model.parameters())),
            initial_loss=float(self._reference.get("loss", losses[0] if losses else math.nan)),
            final_loss=float(losses[-1] if losses else math.nan),
            min_loss=float(min(losses) if losses else math.nan),
            loss_trajectory=[float(v) for v in losses],
            logged_steps=[int(s) for s in self._history["steps"]],
            learning_rates=[float(v) for v in self._history["lr"]],
            grad_norms=[float(v) for v in self._history["grad_norm"]],
            param_norms=[float(v) for v in self._history["param_norm"]],
            probe_score_norms=[None if v is None else float(v) for v in self._history["probe"]],
            checks=checks,
            seconds=float(seconds),
            device=str(self.device),
            dtype=str(self.dtype).replace("torch.", ""),
        )
        return summary

    def checks(self) -> dict[str, Any]:
        """Objective stability checks with the thresholds stated in the module docstring."""
        losses = self._history["loss"]
        grads = self._history["grad_norm"]
        params = self._history["param_norm"]
        reference_loss = self._reference.get("loss", float("nan"))
        reference_grad = self._reference.get("grad_norm", float("nan"))
        reference_param = self._reference.get("param_norm", float("nan"))

        finite = bool(
            all(math.isfinite(v) for v in losses)
            and all(math.isfinite(v) for v in grads)
            and all(math.isfinite(v) for v in params)
        )
        tail = losses[1:] or losses
        max_loss = max(tail) if tail else float("nan")

        return {
            "nonfinite": {
                "passed": finite,
                "values_all_finite": finite,
                "nan_guard": bool(self.config.nan_guard),
            },
            "grad_explosion": {
                "passed": bool(math.isfinite(reference_grad) and reference_grad > 0 and max(grads) <= GRAD_EXPLOSION_FACTOR * reference_grad),
                "threshold_factor": GRAD_EXPLOSION_FACTOR,
                "reference_step_grad_norm": reference_grad,
                "max_grad_norm": max(grads) if grads else float("nan"),
                "ratio": (max(grads) / reference_grad) if grads and reference_grad else None,
            },
            "param_explosion": {
                "passed": bool(math.isfinite(reference_param) and reference_param > 0 and max(params) <= PARAM_EXPLOSION_FACTOR * reference_param),
                "threshold_factor": PARAM_EXPLOSION_FACTOR,
                "initial_param_norm": reference_param,
                "max_param_norm": max(params) if params else float("nan"),
                "ratio": (max(params) / reference_param) if params and reference_param else None,
            },
            "pathological_loss": {
                "passed": bool(math.isfinite(reference_loss) and reference_loss > 0 and max_loss <= LOSS_PATHOLOGY_FACTOR * reference_loss),
                "threshold_factor": LOSS_PATHOLOGY_FACTOR,
                "reference_loss": reference_loss,
                "max_loss_after_first_step": max_loss,
                "ratio": (max_loss / reference_loss) if reference_loss else None,
                "loss_decreased": bool(losses and losses[-1] < reference_loss),
            },
            "silent_zero_grad": {
                "passed": not self._zero_grad_params,
                "parameters_with_zero_or_missing_grad": sorted(self._zero_grad_params),
                "n_affected": len(self._zero_grad_params),
            },
        }

    def all_checks_passed(self) -> bool:
        return all(bool(c["passed"]) for c in self.checks().values())


def parameter_gradient_report(model: nn.Module) -> dict[str, Any]:
    """Per-parameter gradient norms (used by the tests and by failure diagnosis)."""
    rows: list[dict[str, Any]] = []
    for name, p in model.named_parameters():
        norm = None if p.grad is None else float(p.grad.detach().norm())
        rows.append({"name": name, "shape": list(p.shape), "numel": int(p.numel()), "grad_norm": norm})
    total = math.sqrt(sum((r["grad_norm"] or 0.0) ** 2 for r in rows))
    return {"parameters": rows, "total_grad_norm": total}


__all__ = [
    "CSV_FIELDS",
    "GRAD_EXPLOSION_FACTOR",
    "LOSS_PATHOLOGY_FACTOR",
    "PARAM_EXPLOSION_FACTOR",
    "TrainConfig",
    "Trainer",
    "TrainingSummary",
    "parameter_gradient_report",
]
