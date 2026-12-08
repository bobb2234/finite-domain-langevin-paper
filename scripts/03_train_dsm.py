#!/usr/bin/env python
"""Phase 6 driver: smoke training, one single-seed diagnostic run, score-field validation.

What this script does, in order:

1. **Smoke training** (``phase6.smoke``): a deliberately tiny model on 64-sample batches for
   20 steps, used only to verify forward pass, backward pass, optimizer update, checkpoint,
   resume, logging and reproducibility. It is *not* scientific evidence: neither the model
   (M=8, R=4) nor the budget resembles the paper's.
2. **Determinism and resume checks** within the smoke: two independent runs with the same
   seed are compared bitwise (initial parameters, loss trajectory, final parameters, probe
   scores), and a run interrupted at ``resume_split`` is resumed in a fresh process object and
   compared with the uninterrupted one.
3. **One diagnostic run** (``phase6.diagnostic``): the selected spectral model at the paper's
   ``L = 6``, fixed ``kappa = 0.1``, 2000 Adam steps, batch 512, cosine LR from 8e-3, seed 42,
   CPU, float32. No sweep, no tuning, no second seed.
4. **Score-field validation**: model score vs the exact oracle score on fixed deterministic
   point sets (near modes, between modes, on and beyond the grid edge, low-density regions),
   plus a lattice error map. Two references are reported: the Gaussian-smoothed score
   ``grad log p_sigma`` at the level's own sigma (the DSM population target) and the
   unsmoothed oracle score.

Nothing here runs Langevin sampling, defines a hit rate, or evaluates a final metric. The
paper's 818-parameter count is carried only as a display target to show that the measured
count does not match it.

Run with::

    py -3 scripts/03_train_dsm.py                # smoke, then diagnostic
    py -3 scripts/03_train_dsm.py --mode smoke    # pipeline check only
    py -3 scripts/03_train_dsm.py --mode diagnostic --steps 100   # shorter diagnostic

Exit status is 0 only if the smoke checks (determinism, resume, stability) pass and the
requested runs complete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import config_hash, load_config  # noqa: E402
from src.data.datasets import MixtureBatchStream  # noqa: E402
from src.training.diagnostics import (  # noqa: E402
    diagnostic_regions,
    score_error_map,
    score_field_report,
)
from src.training.protocol import build_mixture, build_model  # noqa: E402
from src.training.score_matching import NoiseLadder  # noqa: E402
from src.training.trainer import TrainConfig, Trainer  # noqa: E402
from src.utils.counting import capacity_check  # noqa: E402
from src.utils.device import select_device  # noqa: E402
from src.utils.env import build_env_record, torch_dtype, write_env_record  # noqa: E402
from src.utils.logging import get_logger, write_json  # noqa: E402
from src.utils.run import RunContext  # noqa: E402
from src.utils.seeds import set_global_seeds  # noqa: E402

CONFIG_PATH = "configs/phase6_dsm.yaml"
RUNS = Path("results/runs")
VALIDATION = Path("results/validation")
FIGURES = Path("figures/validation")

# Provenance carried into every artifact of this phase (see docs/TRAINING_SPEC.md).
ASSUMPTIONS_IN_FORCE = [
    "A-03 (scalar energy, s = -grad E)",
    "A-07 (mixture parameters)",
    "A-08 (DSM, target sign)",
    "A-09 (noise ladder and per-sample levels)",
    "A-10 (-z/sigma scaling)",
    "A-11 (unweighted mean reduction)",
    "A-12 (raw coordinates, infinite stream)",
    "A-13 (Adam details, cosine endpoint, no clipping)",
    "A-21 (float32 training)",
]
DECISIONS_IN_FORCE = [
    "D3 (single score implementation)",
    "D7 (named RNG streams)",
    "D13 (single MLP initialization distribution)",
    "D14 (noise level sampling: uniform over the 15 discrete levels)",
    "D15 (per-step RNG derivation: batch/noise are functions of the step index)",
]


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def _param_vector(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1).to(torch.float64).cpu() for p in model.parameters()])


def fingerprint(model: torch.nn.Module) -> dict[str, Any]:
    """Content hash and summary of the current parameters (bitwise comparison aid)."""
    vector = _param_vector(model)
    digest = hashlib.sha256(vector.numpy().tobytes()).hexdigest()[:16]
    return {
        "sha256_16": digest,
        "n_parameters": int(vector.numel()),
        "l2_norm": float(vector.norm()),
        "sum": float(vector.sum()),
    }


def max_abs_diff(a: torch.nn.Module, b: torch.nn.Module) -> float:
    return float((_param_vector(a) - _param_vector(b)).abs().max())


def bitwise_equal(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    pa, pb = list(a.parameters()), list(b.parameters())
    return all(torch.equal(x.detach(), y.detach()) for x, y in zip(pa, pb))


def resolve_levels(selectors: Iterable[Any], ladder: NoiseLadder, target_sigma: float) -> list[int]:
    """Map symbolic level selectors (``coarsest``, ``finest``, ...) to indices."""
    levels: list[int] = []
    for selector in selectors:
        if isinstance(selector, int):
            levels.append(int(selector))
        elif selector == "coarsest":
            levels.append(0)
        elif selector == "finest":
            levels.append(ladder.n_levels - 1)
        elif selector == "nearest_score_error_sigma":
            levels.append(ladder.level_for_sigma(target_sigma))
        else:
            raise ValueError(f"Unknown diagnostic level selector {selector!r}")
    return sorted(dict.fromkeys(levels))


def make_run(
    experiment: str,
    cfg: dict[str, Any],
    *,
    seed: int,
    spec: Any,
    tags: dict[str, Any],
    dtype_name: str,
    seed_report: dict[str, Any],
    purpose: str,
) -> RunContext:
    """Create a run directory and write its provenance records."""
    run = RunContext.create(RUNS, experiment, seed, tags=tags, config=cfg)
    run.write_config(cfg)
    env = build_env_record(
        spec,
        seed_report=seed_report,
        dtype=dtype_name,
        validation_dtype=str(cfg["project"]["validation_dtype"]),
        cwd=Path.cwd(),
    )
    env["phase"] = 6
    env["purpose"] = purpose
    write_env_record(run.path("env.json"), env)
    run.write_metadata(
        {
            "phase": 6,
            "purpose": purpose,
            "config_hash": config_hash(cfg),
            "assumptions_in_force": ASSUMPTIONS_IN_FORCE,
            "decisions_in_force": DECISIONS_IN_FORCE,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "repository": env.get("git"),
            "device": env.get("device"),
        }
    )
    return run


def build_everything(cfg: dict[str, Any], *, seed: int, device: torch.device, dtype: torch.dtype, **model_kwargs: Any):
    mixture = build_mixture(cfg, dtype=dtype)
    ladder = NoiseLadder.from_config(cfg["sampling"])
    model = build_model(
        cfg,
        extent=float(cfg["phase6"]["extent"]),
        n_levels=ladder.n_levels,
        dtype=dtype,
        device=device,
        seed=seed,
        **model_kwargs,
    ).to(device)
    return mixture, ladder, model


def probe_batch(cfg: dict[str, Any], mixture, ladder: NoiseLadder) -> tuple[torch.Tensor, int]:
    """Fixed diagnostic batch: the mode centres at the level nearest sigma = 0.15."""
    reference = mixture.to(dtype=torch.float64)
    regions = diagnostic_regions(reference, float(cfg["phase6"]["extent"]) / 2.0)
    level = ladder.level_for_sigma(float(cfg["metrics"]["score_error"]["sigma"]))
    return regions["centers"], level


def summarise_run(summary, model, cfg, *, paper_target: int) -> dict[str, Any]:
    return {
        "run_id": summary.run_id,
        "seed": summary.seed,
        "start_step": summary.start_step,
        "end_step": summary.end_step,
        "device": summary.device,
        "dtype": summary.dtype,
        "seconds": summary.seconds,
        "initial_loss": summary.initial_loss,
        "final_loss": summary.final_loss,
        "min_loss": summary.min_loss,
        "loss_trajectory": summary.loss_trajectory,
        "logged_steps": summary.logged_steps,
        "learning_rates": summary.learning_rates,
        "grad_norms": summary.grad_norms,
        "param_norms": summary.param_norms,
        "probe_score_norms": summary.probe_score_norms,
        "stability": summary.checks,
        "parameters": fingerprint(model),
        "capacity": capacity_check(
            int(summary.param_count),
            int(paper_target),
            label=f"{cfg['model']['kind']} (L={cfg['phase6']['extent']})",
        ),
        "capacity_note": (
            "The paper states 818 parameters but not an architecture from which it follows "
            "(PAPER_AUDIT sections 2 and 16; ASSUMPTIONS A-01). This model is NOT "
            "capacity-matched to the paper, the architecture was not altered to reach 818, "
            "and no such claim is made anywhere."
        ),
        "config_hash": config_hash(cfg),
    }


# ---------------------------------------------------------------------------------------
# smoke
# ---------------------------------------------------------------------------------------
def run_smoke(cfg: dict[str, Any], *, seed: int, spec, dtype: torch.dtype, seed_report) -> dict[str, Any]:
    log = get_logger("phase6.smoke")
    smoke = cfg["phase6"]["smoke"]
    steps = int(smoke["steps"])
    split = int(smoke["resume_split"])
    target_sigma = float(cfg["metrics"]["score_error"]["sigma"])
    model_kwargs = {"n_modes": int(smoke["n_modes"]), "rank": int(smoke["rank"])}

    train_cfg = TrainConfig.from_config(
        cfg,
        steps=steps,
        batch_size=int(smoke["batch_size"]),
        log_every=int(smoke["log_every"]),
        checkpoint_every=int(smoke["checkpoint_every"]),
        probe_every=int(smoke["log_every"]),
    )

    def fresh(name: str, purpose: str, *, with_run: bool):
        run = None
        mixture, ladder, model = build_everything(
            cfg, seed=seed, device=spec.torch_device, dtype=dtype, **model_kwargs
        )
        if with_run:
            run = make_run(
                "phase6_smoke",
                cfg,
                seed=seed,
                spec=spec,
                tags={"variant": name, "L": cfg["phase6"]["extent"], "steps": steps},
                dtype_name=str(cfg["project"]["dtype"]),
                seed_report=seed_report,
                purpose=purpose,
            )
        trainer = Trainer(
            model,
            MixtureBatchStream(mixture, int(smoke["batch_size"]), seed),
            ladder,
            train_cfg,
            seed,
            run=run,
            probe=probe_batch(cfg, mixture, ladder),
            csv_path=run.path("loss.csv") if run else None,
            checkpoint_path=run.path("checkpoint.pt") if run else None,
            logger=log.info,
        )
        return run, mixture, ladder, model, trainer

    t0 = time.perf_counter()
    run_a, mixture_a, ladder_a, model_a, trainer_a = fresh(
        "A", "smoke training run (reference)", with_run=True
    )
    initial_a = fingerprint(model_a)
    log.info("smoke A: %d parameters, %d steps", initial_a["n_parameters"], steps)
    summary_a = trainer_a.train()
    trainer_a.save(run_a.path("checkpoint_final.pt"), tag="final")
    run_a.write_metrics(summarise_run(summary_a, model_a, cfg, paper_target=int(cfg["phase6"]["paper_param_count"])))
    run_a.write_status("complete", steps=steps)

    # -- determinism: an independent second run with the same seed ----------------------
    run_b, _, _, model_b, trainer_b = fresh("B", "smoke determinism repeat", with_run=True)
    initial_b = fingerprint(model_b)
    summary_b = trainer_b.train(write_csv=False)
    trainer_b.save(run_b.path("checkpoint_final.pt"), tag="final")
    run_b.write_status("complete", steps=steps)

    determinism = {
        "same_seed": seed,
        "initial_params_bitwise_equal": bitwise_equal(model_a, model_b),
        "initial_params_max_abs_diff": max_abs_diff(model_a, model_b),
        "initial_params_fingerprint_a": initial_a,
        "initial_params_fingerprint_b": initial_b,
        "loss_trajectory_identical": summary_a.loss_trajectory == summary_b.loss_trajectory,
        "loss_trajectory_max_abs_diff": max(
            abs(x - y) for x, y in zip(summary_a.loss_trajectory, summary_b.loss_trajectory)
        ),
        "final_params_bitwise_equal": bitwise_equal(model_a, model_b),
        "final_params_max_abs_diff": max_abs_diff(model_a, model_b),
        "probe_score_norms_identical": summary_a.probe_score_norms == summary_b.probe_score_norms,
        "grad_norms_identical": summary_a.grad_norms == summary_b.grad_norms,
    }

    # -- resume: interrupt, checkpoint, resume, compare with the uninterrupted run --------
    run_c, _, _, model_c, trainer_c = fresh("C", "smoke resume (interrupted)", with_run=True)
    summary_c = trainer_c.train(end_step=split)
    split_ckpt = trainer_c.save(run_c.path("checkpoint_at_split.pt"), tag=f"step{split}")
    run_c.write_status("complete", steps=split)

    run_d, _, _, model_d, trainer_d = fresh("D", "smoke resume (continued)", with_run=True)
    info = trainer_d.restore(split_ckpt)
    summary_d = trainer_d.train(write_csv=False)
    trainer_d.save(run_d.path("checkpoint_final.pt"), tag="final")
    run_d.write_status("complete", steps=steps)

    resumed_trajectory = summary_c.loss_trajectory + summary_d.loss_trajectory
    resume = {
        "split_step": split,
        "restored_step": int(info["step"]),
        "final_params_bitwise_equal": bitwise_equal(model_a, model_d),
        "final_params_max_abs_diff": max_abs_diff(model_a, model_d),
        "loss_trajectory_identical": resumed_trajectory == summary_a.loss_trajectory,
        "loss_trajectory_max_abs_diff": max(
            abs(x - y) for x, y in zip(resumed_trajectory, summary_a.loss_trajectory)
        ),
        "resumed_trajectory": resumed_trajectory,
        "uninterrupted_trajectory": summary_a.loss_trajectory,
    }

    payload = {
        "phase": 6,
        "kind": "smoke (pipeline verification only; NOT scientific evidence)",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_hash": config_hash(cfg),
        "seed": seed,
        "device": spec.label,
        "dtype": str(dtype).replace("torch.", ""),
        "steps": steps,
        "batch_size": int(smoke["batch_size"]),
        "model": {"n_modes": int(smoke["n_modes"]), "rank": int(smoke["rank"]), "extent": cfg["phase6"]["extent"]},
        "parameters": initial_a,
        "results": {
            "run_a": summarise_run(summary_a, model_a, cfg, paper_target=int(cfg["phase6"]["paper_param_count"])),
            "run_b": summarise_run(summary_b, model_b, cfg, paper_target=int(cfg["phase6"]["paper_param_count"])),
            "run_c_interrupted": summarise_run(summary_c, model_c, cfg, paper_target=int(cfg["phase6"]["paper_param_count"])),
            "run_d_resumed": summarise_run(summary_d, model_d, cfg, paper_target=int(cfg["phase6"]["paper_param_count"])),
        },
        "determinism": determinism,
        "resume": resume,
        "checks_passed": {
            "determinism_bitwise": bool(
                determinism["initial_params_bitwise_equal"]
                and determinism["loss_trajectory_identical"]
                and determinism["final_params_bitwise_equal"]
            ),
            "resume_bitwise": bool(
                resume["final_params_bitwise_equal"] and resume["loss_trajectory_identical"]
            ),
            "stability": all(bool(c["passed"]) for c in summary_a.checks.values()),
        },
        "seconds": time.perf_counter() - t0,
        "provenance": {"assumptions": ASSUMPTIONS_IN_FORCE, "decisions": DECISIONS_IN_FORCE},
    }
    write_json(VALIDATION / "phase6_smoke.json", payload)

    log.info(
        "smoke done in %.1fs | determinism bitwise=%s | resume bitwise=%s | stability=%s",
        payload["seconds"],
        payload["checks_passed"]["determinism_bitwise"],
        payload["checks_passed"]["resume_bitwise"],
        payload["checks_passed"]["stability"],
    )
    return payload


# ---------------------------------------------------------------------------------------
# diagnostic run
# ---------------------------------------------------------------------------------------
def run_diagnostic(
    cfg: dict[str, Any],
    *,
    seed: int,
    spec,
    dtype: torch.dtype,
    seed_report,
    steps_override: int | None = None,
) -> dict[str, Any]:
    log = get_logger("phase6.diagnostic")
    diag = cfg["phase6"]["diagnostic"]
    steps = int(steps_override if steps_override is not None else diag["steps"])
    target_sigma = float(cfg["metrics"]["score_error"]["sigma"])
    paper_target = int(cfg["phase6"]["paper_param_count"])

    train_cfg = TrainConfig.from_config(
        cfg,
        steps=steps,
        batch_size=int(diag["batch_size"]),
        log_every=int(diag["log_every"]),
        checkpoint_every=int(diag["checkpoint_every"]),
        probe_every=int(diag["log_every"]),
    )

    mixture, ladder, model = build_everything(cfg, seed=seed, device=spec.torch_device, dtype=dtype)
    run = make_run(
        "phase6_diagnostic",
        cfg,
        seed=seed,
        spec=spec,
        tags={
            "L": cfg["phase6"]["extent"],
            "kappa": cfg["phase6"]["kappa_mode"],
            "steps": steps,
            "eps": "none",  # no Langevin step size is used in this phase
        },
        dtype_name=str(cfg["project"]["dtype"]),
        seed_report=seed_report,
        purpose="single-seed DSM diagnostic run (no sweep, no tuning)",
    )

    trainer = Trainer(
        model,
        MixtureBatchStream(mixture, int(diag["batch_size"]), seed),
        ladder,
        train_cfg,
        seed,
        run=run,
        probe=probe_batch(cfg, mixture, ladder),
        csv_path=run.path("loss.csv"),
        checkpoint_path=run.path("checkpoint.pt"),
        logger=log.info,
    )
    log.info(
        "diagnostic: model=%s params=%d L=%s kappa=%.4f steps=%d batch=%d seed=%d device=%s",
        model.model_name,
        sum(p.numel() for p in model.parameters()),
        cfg["phase6"]["extent"],
        model.interp.kappa,
        steps,
        int(diag["batch_size"]),
        seed,
        spec.label,
    )

    t0 = time.perf_counter()
    summary = trainer.train()
    wall = time.perf_counter() - t0
    trainer.save(run.path("checkpoint_final.pt"), tag="final")

    # -- score-field validation ---------------------------------------------------------
    reference = mixture.to(dtype=torch.float64)
    regions = diagnostic_regions(reference, float(cfg["phase6"]["extent"]) / 2.0)
    levels = resolve_levels(cfg["phase6"]["diagnostic_levels"], ladder, target_sigma)
    middle = ladder.level_for_sigma(target_sigma)
    log.info("evaluating the score field at levels %s (middle=%d)", levels, middle)

    report = score_field_report(model, reference, ladder, regions, levels=levels)
    report["phase"] = 6
    report["config_hash"] = config_hash(cfg)
    report["run_id"] = run.run_id
    report["seed"] = seed
    report["device"] = spec.label
    report["middle_level"] = middle
    report["middle_level_sigma"] = float(ladder.sigmas(dtype=torch.float64)[middle])
    report["target_sigma_note"] = (
        f"metrics.score_error.sigma = {target_sigma} (the paper's map sigma); the closest "
        f"trained level is index {middle} with sigma {float(ladder.sigmas(dtype=torch.float64)[middle]):.6f}. "
        "Model error is reported against BOTH the smoothed score at that level's sigma (the "
        "DSM population target) and the unsmoothed oracle score."
    )
    report["provenance"] = {"assumptions": ASSUMPTIONS_IN_FORCE, "decisions": DECISIONS_IN_FORCE}
    write_json(VALIDATION / "score_field_diagnostic.json", report)

    # -- error map figure --------------------------------------------------------------
    map_extent = (float(cfg["phase6"]["extent"]) / 2.0) * float(cfg["phase6"]["map_extent_factor"])
    error_map = score_error_map(
        model,
        reference,
        sigma=float(ladder.sigmas(dtype=torch.float64)[middle]),
        level=middle,
        extent=map_extent,
        n=int(cfg["phase6"]["map_resolution"]),
    )
    middle_regions = next(entry["regions"] for entry in report["levels"] if entry["level"] == middle)
    plot_score_map(
        error_map,
        reference,
        regions=middle_regions,
        half_extent=float(cfg["phase6"]["extent"]) / 2.0,
        extent=map_extent,
        level=middle,
        sigma=float(ladder.sigmas(dtype=torch.float64)[middle]),
        path=FIGURES / "score_field_diagnostic.png",
    )
    plot_training_curves(summary, path=FIGURES / "dsm_training_curves.png", title=run.run_id)

    payload = summarise_run(summary, model, cfg, paper_target=paper_target)
    payload["training_wall_seconds"] = wall
    payload["train_config"] = train_cfg.describe()
    payload["noise_ladder"] = ladder.describe()
    payload["model_description"] = model.describe()
    payload["score_field"] = {
        "levels": levels,
        "middle_level": middle,
        "middle_level_sigma": report["middle_level_sigma"],
        "point_counts": report["point_counts"],
        "aggregate": report["aggregate"],
        "regions_at_middle_level": middle_regions,
    }
    payload["assumptions"] = ASSUMPTIONS_IN_FORCE
    payload["decisions"] = DECISIONS_IN_FORCE
    payload["note"] = (
        "Diagnostic only. No hit rate, no Langevin sampling, no comparison with the paper's "
        "reported numbers, and no hyperparameter was chosen by looking at these errors."
    )
    run.write_metrics(payload)
    run.write_status("complete", steps=steps, final_loss=summary.final_loss)

    # A compact, self-contained summary next to the other validation artefacts.
    write_json(
        VALIDATION / "phase6_summary.json",
        {
            "phase": 6,
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config_hash": config_hash(cfg),
            "seed": seed,
            "device": spec.label,
            "dtype": str(dtype).replace("torch.", ""),
            "steps": steps,
            "run_id": run.run_id,
            "initial_loss": summary.initial_loss,
            "final_loss": summary.final_loss,
            "min_loss": summary.min_loss,
            "param_count": summary.param_count,
            "capacity": payload["capacity"],
            "stability": summary.checks,
            "score_field_aggregate": report["aggregate"],
            "score_field_middle_level": {
                "level": middle,
                "sigma": report["middle_level_sigma"],
                "regions": payload["score_field"]["regions_at_middle_level"],
            },
            "provenance": {"assumptions": ASSUMPTIONS_IN_FORCE, "decisions": DECISIONS_IN_FORCE},
        },
    )
    log.info("diagnostic done in %.1fs | final loss %.4e", wall, summary.final_loss)
    return payload


# ---------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------
def plot_training_curves(summary, *, path: Path, title: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.0))
    steps = summary.logged_steps

    axes[0, 0].plot(steps, summary.loss_trajectory, color="C0")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("DSM loss (mean over batch and coordinates)")
    axes[0, 0].set_xlabel("step")

    axes[0, 1].plot(steps, summary.grad_norms, color="C1")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("global gradient norm")
    axes[0, 1].set_xlabel("step")

    axes[1, 0].plot(steps, summary.learning_rates, color="C2")
    axes[1, 0].set_title("learning rate (cosine, per step)")
    axes[1, 0].set_xlabel("step")

    probe = [v for v in summary.probe_score_norms if v is not None]
    if probe:
        axes[1, 1].plot(steps[: len(probe)], probe, color="C3")
        axes[1, 1].set_title("mean ||score|| on the fixed probe batch")
        axes[1, 1].set_xlabel("step")
    else:
        axes[1, 1].axis("off")

    for ax in axes.reshape(-1):
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_score_map(
    error_map: dict[str, Any],
    mixture,
    *,
    regions: dict[str, Any],
    half_extent: float,
    extent: float,
    level: int,
    sigma: float,
    path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))

    error = error_map["error_vs_oracle"].numpy()
    ax = axes[0]
    image = ax.imshow(
        np.log10(np.clip(error, 1e-12, None)),
        origin="lower",
        extent=[-extent, extent, -extent, extent],
        cmap="magma",
        aspect="equal",
    )
    fig.colorbar(image, ax=ax, label="log10 ||s_model - s_oracle||")
    box = plt.Rectangle(
        (-half_extent, -half_extent), 2 * half_extent, 2 * half_extent,
        fill=False, edgecolor="white", linestyle="--", linewidth=1.2,
    )
    ax.add_patch(box)
    centers = mixture.centers_.to(torch.float64).numpy()
    ax.plot(centers[:, 0], centers[:, 1], "w+", markersize=8, markeredgewidth=1.4)
    ax.set_title(f"|s_model - s_oracle|, level {level} (sigma={sigma:.4f})")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")

    ax = axes[1]
    names = list(regions)
    smoothed = [regions[n]["vs_smoothed"]["mae"] for n in names]
    unsmoothed = [regions[n]["vs_unsmoothed"]["mae"] for n in names]
    index = np.arange(len(names))
    width = 0.38
    ax.bar(index - width / 2, smoothed, width, label=r"vs $\nabla\log p_\sigma$ (DSM target)", color="C0")
    ax.bar(index + width / 2, unsmoothed, width, label=r"vs $\nabla\log p$ (oracle)", color="C1")
    ax.set_yscale("log")
    ax.set_xticks(index)
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylabel("MAE of the score (2-norm, per point)")
    ax.set_title(f"Region-wise error at level {level} (sigma={sigma:.4f})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    ax.text(
        0.02, 0.02,
        "Full statistics: results/validation/score_field_diagnostic.json\n"
        "Left: dashed box = grid edge, white crosses = mode centres.",
        transform=ax.transAxes, fontsize=7, va="bottom",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", choices=("both", "smoke", "diagnostic"), default="both")
    parser.add_argument("--steps", type=int, default=None, help="override the diagnostic step count")
    args = parser.parse_args(argv)

    cfg = load_config(CONFIG_PATH)
    seed = int(cfg["phase6"]["seed"])
    spec = select_device(str(cfg["phase6"]["device"]))
    dtype = torch_dtype(str(cfg["project"]["dtype"]))
    seed_report = set_global_seeds(seed, spec, deterministic=bool(cfg["project"]["deterministic"]))
    log = get_logger("phase6")
    log.info("Phase 6 | config hash %s | seed %d | device %s", config_hash(cfg), seed, spec.label)

    exit_code = 0
    if args.mode in ("both", "smoke"):
        smoke = run_smoke(cfg, seed=seed, spec=spec, dtype=dtype, seed_report=seed_report)
        failed = [k for k, v in smoke["checks_passed"].items() if not v]
        if failed:
            log.error("smoke checks failed: %s -- refusing to start the diagnostic run", failed)
            return 1

    if args.mode in ("both", "diagnostic"):
        payload = run_diagnostic(
            cfg, seed=seed, spec=spec, dtype=dtype, seed_report=seed_report, steps_override=args.steps
        )
        failed = [k for k, v in payload["stability"].items() if not v["passed"]]
        if failed:
            log.error("stability checks failed on the diagnostic run: %s", failed)
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
