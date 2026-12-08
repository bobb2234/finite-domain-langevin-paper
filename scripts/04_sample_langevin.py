#!/usr/bin/env python
"""Phase 7 — Langevin sampling and metrics pipeline validation.

Two things happen here, and nothing else:

1. **Analytic validation** of the sampler and the recursion against a quadratic energy and a
   zero score (tests A–E of the brief). Writes
   ``results/validation/phase7_sampler_validation.json``.
2. **One minimal integration run** on the already-trained Phase 6 diagnostic checkpoint, with a
   deliberately small particle count, exercising sampler + metrics + logging + provenance
   end-to-end. Writes a run directory under ``results/runs/phase7_integration/`` plus
   ``results/validation/phase7_integration.json``.

Explicitly **not** done: no sweep of L, epsilon, seeds, particles, steps or hit radius; no
comparison with the paper's reported hit rates; no modification of the model or the DSM
objective. The run is a pipeline test, not a scientific result.

Usage
-----
    py -3 scripts/04_sample_langevin.py                 # validation + integration
    py -3 scripts/04_sample_langevin.py --mode validation
    py -3 scripts/04_sample_langevin.py --mode integration --n-particles 32
    py -3 scripts/04_sample_langevin.py --checkpoint path/to/checkpoint_final.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import config_hash, deep_merge, load_config  # noqa: E402
from src.metrics import escape_config, escape_report, hit_config, hit_report, load_samples  # noqa: E402
from src.sampling import LangevinConfig, LangevinSampler, write_samples  # noqa: E402
from src.sampling.validation import run_all as run_sampler_validation  # noqa: E402
from src.training.protocol import build_mixture, build_model  # noqa: E402
from src.training.score_matching import NoiseLadder  # noqa: E402
from src.utils.checkpointing import load_checkpoint  # noqa: E402
from src.utils.device import select_device  # noqa: E402
from src.utils.env import build_env_record, torch_dtype, write_env_record  # noqa: E402
from src.utils.logging import get_logger, write_json  # noqa: E402
from src.utils.run import RunContext  # noqa: E402
from src.utils.seeds import set_global_seeds  # noqa: E402

CONFIG_PATH = "configs/phase7_sampling.yaml"
RUNS = Path("results/runs")
VALIDATION = Path("results/validation")

ASSUMPTIONS_IN_FORCE = [
    "A-03 (scalar energy, s = -grad_x E)",
    "A-07 (mixture parameters)",
    "A-09 (15-level geometric noise ladder)",
    "A-14 (hit radius / h definition; UNRESOLVED in the paper)",
    "A-15 (evaluation sample size at paper scale)",
    "A-16 (epsilon convention: x += (eps/2) s + sqrt(eps) z)",
    "A-17 (data init, chains carried across levels, no projection)",
    "A-21 (float32 sampling, float64 validation)",
]
DECISIONS_IN_FORCE = [
    "D6 (precedence of float64 in validation tests)",
    "D7 (one seed, derived streams)",
    "D9 (unique run directory, no overwrite)",
    "D13 (single model-initialisation distribution; weights overwritten by the checkpoint)",
    "D15 (per-step RNG derivation; resume needs no RNG state)",
    "D17 (Phase 7 sampler: constant epsilon across levels, trajectory stride only for storage)",
]

# Subtrees that must agree between the Phase 6 checkpoint's config and this run's config,
# otherwise the state_dict would not correspond to the architecture being sampled.
ARCHITECTURE_KEYS = ("data", "basis", "rbf", "model")


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def tf_stats(values: torch.Tensor) -> dict[str, Any]:
    """Small JSON-safe descriptive block (float64 for stable reporting)."""
    v = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    if v.numel() == 0:
        return {"n": 0}
    return {
        "n": int(v.numel()),
        "mean": float(v.mean()),
        "std": float(v.std(unbiased=True)) if v.numel() > 1 else 0.0,
        "min": float(v.min()),
        "median": float(v.median()),
        "max": float(v.max()),
    }


def resolve_source_run(cfg: dict[str, Any], override: str | None) -> Path:
    """Find the Phase 6 run directory whose checkpoint is sampled."""
    if override:
        path = Path(override)
        if path.is_file():
            return path.resolve().parent
        if not path.is_dir():
            raise FileNotFoundError(f"--checkpoint path does not exist: {path}")
        return path
    experiment = str(cfg["phase7"]["source_experiment"])
    name = cfg["phase7"].get("source_run")
    root = RUNS / experiment
    if name:
        directory = root / str(name)
        if not directory.is_dir():
            raise FileNotFoundError(f"Configured source run not found: {directory}")
        return directory
    checkpoint = str(cfg["phase7"]["source_checkpoint"])
    candidates = sorted(
        p for p in root.iterdir() if p.is_dir() and (p / checkpoint).is_file()
    ) if root.is_dir() else []
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one run of {experiment!r} with {checkpoint!r}, found "
            f"{[p.name for p in candidates]}. Pass --checkpoint explicitly."
        )
    return candidates[0]


def check_architecture_compatible(cfg_now: dict[str, Any], cfg_source: dict[str, Any]) -> dict[str, Any]:
    """Refuse to sample a checkpoint built by a different architecture or basis."""
    compared: dict[str, bool] = {}
    for key in ARCHITECTURE_KEYS:
        compared[key] = deep_merge({}, {key: cfg_now.get(key)}) == deep_merge(
            {}, {key: cfg_source.get(key)}
        )
    for key in ("kappa_mode", "kappa", "kappa_scaled_factor"):
        compared[f"experiment.{key}"] = cfg_now.get("experiment", {}).get(key) == cfg_source.get(
            "experiment", {}
        ).get(key)
    if not all(compared.values()):
        bad = [k for k, ok in compared.items() if not ok]
        raise RuntimeError(
            "The sampling config does not match the checkpoint's config for "
            f"{bad}; refusing to sample a model that was not trained with this architecture."
        )
    return compared


def write_steps_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "step",
        "level",
        "score_norm_mean",
        "score_norm_max",
        "displacement_mean",
        "displacement_max",
        "state_norm_mean",
        "state_norm_max",
        "clipped",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def write_levels_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "level",
        "sigma",
        "steps",
        "state_norm_mean_start",
        "state_norm_mean_end",
        "score_norm_mean",
        "displacement_mean",
        "clipped",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


# ---------------------------------------------------------------------------------------
# stage 5 artifact
# ---------------------------------------------------------------------------------------
def validate_sampler(spec, seed_report: dict[str, Any], log) -> dict[str, Any]:
    log.info("running analytic sampler validation (tests A-E)")
    t0 = time.perf_counter()
    payload = run_sampler_validation()
    payload["phase"] = 7
    payload["stage"] = "5 — sampler correctness (analytic, no trained model)"
    payload["seconds"] = time.perf_counter() - t0
    payload["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload["device"] = spec.label
    payload["seeding"] = seed_report
    payload["source"] = "src/sampling/validation.py::run_all"
    payload["all_passed"] = all(v["passed"] for v in payload["checks"].values())
    write_json(VALIDATION / "phase7_sampler_validation.json", payload)
    log.info(
        "sampler validation: %s (%s)",
        "PASS" if payload["all_passed"] else "FAIL",
        {k: v["passed"] for k, v in payload["checks"].items()},
    )
    return payload


# ---------------------------------------------------------------------------------------
# stage 6 artifact
# ---------------------------------------------------------------------------------------
def run_integration(
    cfg: dict[str, Any],
    *,
    seed: int,
    spec,
    dtype: torch.dtype,
    seed_report: dict[str, Any],
    n_particles: int | None,
    checkpoint_override: str | None,
    log,
) -> dict[str, Any]:
    extent = float(cfg["phase7"]["extent"])
    particles = int(n_particles if n_particles is not None else cfg["phase7"]["n_particles"])
    source_dir = resolve_source_run(cfg, checkpoint_override)
    checkpoint_name = str(cfg["phase7"]["source_checkpoint"])
    checkpoint_path = source_dir / checkpoint_name
    source_cfg = load_config(source_dir / "config_resolved.yaml")
    source_meta = json.loads((source_dir / "metadata.json").read_text(encoding="utf-8"))
    comparisons = check_architecture_compatible(cfg, source_cfg)

    mixture = build_mixture(cfg, dtype=dtype)
    ladder = NoiseLadder.from_config(cfg["sampling"])
    model = build_model(
        cfg,
        extent=extent,
        n_levels=ladder.n_levels,
        dtype=dtype,
        device=spec.torch_device,
        seed=seed,
    ).to(spec.torch_device)
    checkpoint = load_checkpoint(checkpoint_path, map_location=spec.torch_device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()

    checkpoint_hash = checkpoint.get("metadata", {}).get("config_hash")
    source_hash = config_hash(source_cfg)
    if checkpoint_hash is not None and checkpoint_hash != source_hash:
        raise RuntimeError(
            f"checkpoint config hash {checkpoint_hash} != stored config hash {source_hash}; "
            "the checkpoint does not belong to this run's config."
        )

    sampling_cfg = LangevinConfig.from_config(cfg, extent=extent)
    sampler = LangevinSampler(
        model, ladder, sampling_cfg, seed, dtype=dtype, device=spec.torch_device
    )

    run = RunContext.create(
        RUNS,
        "phase7_integration",
        seed,
        tags={
            "L": extent,
            "kappa": str(cfg["experiment"]["kappa_mode"]),
            "eps": sampling_cfg.epsilon,
            "particles": particles,
        },
        config=cfg,
    )
    run.write_config(cfg)
    env = build_env_record(
        spec,
        seed_report=seed_report,
        dtype=str(cfg["project"]["dtype"]),
        validation_dtype=str(cfg["project"]["validation_dtype"]),
        cwd=Path.cwd(),
    )
    env["phase"] = 7
    env["purpose"] = "sampling + metrics pipeline validation (not a scientific result)"
    write_env_record(run.path("env.json"), env)
    run.write_metadata(
        {
            "phase": 7,
            "purpose": "pipeline integration: sampler, metrics, logging, provenance",
            "config_hash": config_hash(cfg),
            "source_run": source_dir.name,
            "source_run_directory": str(source_dir),
            "source_config_hash": source_hash,
            "source_checkpoint": checkpoint_path.name,
            "source_checkpoint_step": int(checkpoint.get("step", -1)),
            "source_metadata_purpose": source_meta.get("purpose"),
            "architecture_comparison": comparisons,
            "assumptions_in_force": ASSUMPTIONS_IN_FORCE,
            "decisions_in_force": DECISIONS_IN_FORCE,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "repository": env.get("git"),
            "device": env.get("device"),
        }
    )

    log.info(
        "integration: model=%s params=%d L=%.1f kappa=%.4f eps=%.4f convention=%s "
        "particles=%d levels=%d steps/level=%d seed=%d",
        model.model_name,
        sum(p.numel() for p in model.parameters()),
        extent,
        model.interp.kappa,
        sampling_cfg.epsilon,
        sampling_cfg.epsilon_convention,
        particles,
        sampling_cfg.n_levels,
        sampling_cfg.steps_per_level,
        seed,
    )

    t0 = time.perf_counter()
    result = sampler.run(particles, mixture=mixture)
    wall = time.perf_counter() - t0
    repeat = sampler.run(particles, mixture=mixture)
    deterministic = bool(torch.equal(result.final, repeat.final)) and (
        result.per_step == repeat.per_step
    )
    if not deterministic:
        raise RuntimeError("sampler is not deterministic for the same seed/config/device")

    samples_path = write_samples(run.path("langevin_samples.npz"), result)
    write_steps_csv(run.path("steps.csv"), result.per_step)
    write_levels_csv(run.path("levels.csv"), result.level_summaries)

    # -- metrics (definitions: docs/METRIC_SPEC.md) --------------------------------------
    centers = mixture.centers_.to(dtype)
    hcfg = hit_config(cfg)
    ecfg = escape_config(cfg)
    hit = hit_report(
        result.final,
        centers,
        hcfg["radius"],
        norm=hcfg["norm"],
        inclusive=hcfg["inclusive"],
        component=result.component,
    )
    escape = escape_report(
        result.final,
        extent=extent,
        absolute_threshold=ecfg["absolute_threshold"],
        relative_fraction=ecfg["relative_fraction"],
        norm=ecfg["norm"],
        extra_thresholds=[3.0],
    )
    escape_initial = escape_report(result.initial, extent=extent)

    # -- diagnostics (Stage 7) -----------------------------------------------------------
    score_means = torch.tensor([r["score_norm_mean"] for r in result.per_step])
    score_maxima = torch.tensor([r["score_norm_max"] for r in result.per_step])
    disp_means = torch.tensor([r["displacement_mean"] for r in result.per_step])
    disp_maxima = torch.tensor([r["displacement_max"] for r in result.per_step])
    final_norms = result.final.norm(dim=1)
    initial_norms = result.initial.norm(dim=1)
    reloaded = load_samples(samples_path)

    diagnostics = {
        "initial_norm": tf_stats(initial_norms),
        "final_norm": tf_stats(final_norms),
        "displacement_norm": {
            "per_step_mean": tf_stats(disp_means),
            "per_step_max": tf_stats(disp_maxima),
            "total_displacement_mean": float((result.final - result.initial).norm(dim=1).mean()),
            "total_displacement_max": float((result.final - result.initial).norm(dim=1).max()),
        },
        "score_norm": {
            "per_step_mean": tf_stats(score_means),
            "per_step_max": tf_stats(score_maxima),
        },
        "fraction_outside_domain": escape["outside_domain"]["fraction"],
        "fraction_beyond_2": escape["by_norm"][ecfg["norm"]]["absolute"]["fraction"],
        "fraction_beyond_3": escape["by_norm"][ecfg["norm"]]["extra_thresholds"]["3"]["fraction"],
        "fraction_beyond_L_over_2": escape["by_norm"][ecfg["norm"]]["relative_to_extent"]["fraction"],
        "escape_initial": escape_initial,
        "per_level": result.level_summaries,
        "snapshots_stored": len(result.snapshot_steps),
        "trajectory_stride": sampling_cfg.trajectory_stride,
        "stored_arrays": sorted(reloaded.keys()),
    }

    finite = bool(
        torch.isfinite(result.final).all()
        and torch.isfinite(result.initial).all()
        and torch.isfinite(result.trajectory).all()
        and torch.isfinite(score_means).all()
    )

    payload = {
        "phase": 7,
        "stage": "6-7 — minimal integration run + diagnostics",
        "kind": "pipeline validation (NOT a scientific result)",
        "run_id": run.run_id,
        "seed": seed,
        "extent": extent,
        "kappa": float(model.interp.kappa),
        "kappa_mode": str(cfg["experiment"]["kappa_mode"]),
        "n_particles": particles,
        "device": spec.label,
        "dtype": str(dtype).replace("torch.", ""),
        "wall_seconds": wall,
        "steps": sampling_cfg.total_steps,
        "sampler": result.config,
        "sampler_rng": result.rng,
        "checkpoint": {
            "path": str(checkpoint_path),
            "step": int(checkpoint.get("step", -1)),
            "config_hash": checkpoint_hash,
            "source_run": source_dir.name,
            "architecture_comparison": comparisons,
        },
        "determinism": {
            "same_seed_bitwise_identical": deterministic,
            "second_run_reused": True,
            "particle_count": particles,
        },
        "finite": finite,
        "diagnostics": diagnostics,
        "hit": hit.as_dict(),
        "escape": escape,
        "stored_artifact": str(samples_path),
        "provenance": {
            "assumptions": ASSUMPTIONS_IN_FORCE,
            "decisions": DECISIONS_IN_FORCE,
            "config_hash": config_hash(cfg),
            "source_config_hash": source_hash,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "notes": [
            "Hit and escape definitions are OUR documented assumptions (A-14 unresolved in the "
            "paper; docs/METRIC_SPEC.md). No comparison with the paper's reported rates is made "
            "or implied.",
            "Particle count is deliberately small (pipeline test). It is not the paper's "
            "evaluation scale and no hit rate here is a result.",
            "The step size is constant across levels under the documented half convention; the "
            "finest level's injected noise exceeds its own sigma. Reported, not corrected.",
        ],
    }

    run.write_metrics(payload)
    run.write_status("complete", steps=sampling_cfg.total_steps, n_particles=particles)
    write_json(VALIDATION / "phase7_integration.json", payload)

    log.info(
        "integration complete in %.2fs: hit rate %.4f (r=%.2f), unique modes %d/%d, "
        "outside domain %.3f, final |x| mean %.3f",
        wall,
        hit.hit_rate if hit.hit_rate is not None else float("nan"),
        hit.radius,
        hit.unique_modes,
        hit.n_modes,
        escape["outside_domain"]["fraction"],
        float(final_norms.mean()),
    )
    return payload


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=CONFIG_PATH, help="Phase 7 config file")
    parser.add_argument("--mode", choices=("all", "validation", "integration"), default="all")
    parser.add_argument("--seed", type=int, default=None, help="override phase7.seed")
    parser.add_argument("--n-particles", type=int, default=None, help="override phase7.n_particles")
    parser.add_argument("--checkpoint", default=None, help="explicit checkpoint file or run dir")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="a.b=c override")
    args = parser.parse_args(argv)

    log = get_logger("phase7")
    cfg = load_config(args.config, overrides=args.overrides)
    seed = int(args.seed if args.seed is not None else cfg["phase7"]["seed"])
    spec = select_device(str(cfg["phase7"].get("device", cfg["project"]["device"])))
    dtype = torch_dtype(str(cfg["project"]["dtype"]))
    seed_report = set_global_seeds(seed, spec, deterministic=bool(cfg["project"]["deterministic"]))

    validation = None
    if args.mode in ("all", "validation"):
        validation = validate_sampler(spec, seed_report, log)

    integration = None
    if args.mode in ("all", "integration"):
        integration = run_integration(
            cfg,
            seed=seed,
            spec=spec,
            dtype=dtype,
            seed_report=seed_report,
            n_particles=args.n_particles,
            checkpoint_override=args.checkpoint,
            log=log,
        )

    summary = {
        "phase": 7,
        "mode": args.mode,
        "sampler_validation_passed": (
            validation["all_passed"] if validation is not None else None
        ),
        "integration_finite": integration["finite"] if integration is not None else None,
        "integration_deterministic": (
            integration["determinism"]["same_seed_bitwise_identical"]
            if integration is not None
            else None
        ),
    }
    checks = [v for v in summary.values() if isinstance(v, bool)]
    summary["verdict"] = (
        "APPROVED" if checks and all(checks) else ("BLOCKED" if checks else "INCOMPLETE")
    )
    if args.mode == "all":
        write_json(VALIDATION / "phase7_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0 if summary["verdict"] != "BLOCKED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
