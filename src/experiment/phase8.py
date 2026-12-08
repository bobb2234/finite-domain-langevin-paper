"""Phase 8 — frozen matrix execution, artifact validation and analysis.

Scientific content lives in ``docs/PHASE8_PROTOCOL.md``; every value comes from
``configs/phase8.yaml`` (which inherits ``configs/base.yaml``). This module only executes it:

* :func:`preflight` checks the frozen matrix without running a single experiment and returns a
  PASS/FAIL verdict plus the protocol hash;
* :func:`train_one` / :func:`evaluate_one` / :func:`run_oracle` produce one artifact each, in a
  deterministic directory, and refuse to overwrite completed evidence;
* :func:`validate_block` checks counts, seeds, duplicates, finiteness and hash drift;
* :func:`analyse` builds the machine-readable tables and the paired statistics.

No metric, radius, sampler convention, particle count, seed or architectural setting is chosen
here: all of them are read from the frozen configuration.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from src.config import canonical_json, config_hash, load_config, save_config
from src.data.datasets import MixtureBatchStream
from src.data.oracle import OracleSampler, empirical_moments
from src.metrics import escape_report, hit_report
from src.sampling import LangevinConfig, LangevinSampler, write_samples
from src.training.protocol import build_mixture, build_model, resolve_kappa
from src.training.score_matching import NoiseLadder, smoothed_mixture
from src.training.trainer import TrainConfig, Trainer

#: Documents whose content is part of the protocol hash. Editing any of them after preflight
#: changes the hash of every subsequent run, which is how protocol drift is detected.
SPEC_FILES: dict[str, str] = {
    "protocol": "docs/PHASE8_PROTOCOL.md",
    "metric": "docs/METRIC_SPEC.md",
    "sampling": "docs/SAMPLING_SPEC.md",
    "training": "docs/TRAINING_SPEC.md",
    "data": "docs/DATA_AND_ORACLE_SPEC.md",
    "assumptions": "ASSUMPTIONS.md",
}

#: Config subtrees that describe the science. A change here is a protocol change.
SCIENTIFIC_SUBTREES: tuple[str, ...] = (
    "data",
    "basis",
    "rbf",
    "model",
    "training",
    "sampling",
    "metrics",
)

#: Paper-reported values, transcribed from ``docs/REPORTED_RESULTS.md`` (class A). Used only for
#: side-by-side display in the results tables; never as ground truth and never as a target.
PAPER_REFERENCE: dict[str, Any] = {
    "source": "docs/REPORTED_RESULTS.md (transcribed from paper/research.pdf)",
    "hit": {
        "primary_eps0p005": {4.0: (0.271, 0.027), 6.0: (0.517, 0.023), 8.0: (0.501, 0.026)},
        "fixed_kappa_descriptive": {3.0: (0.058, 0.004), 5.0: (0.234, 0.044)},
        "scaled_eps0p005": {
            3.0: (0.082, 0.013),
            4.0: (0.264, 0.038),
            5.0: (0.342, 0.023),
            6.0: (0.533, 0.043),
            8.0: (0.496, 0.009),
        },
        "scaled_eps0p001": {4.0: (0.229, 0.008), 6.0: (0.510, 0.031), 8.0: (0.607, 0.024)},
        "baselines": {"rff": (0.389, 0.023), "mlp": (0.438, 0.031), "oracle": (0.796, 0.009)},
        "task2": {"spectral_L4": (0.044, 0.006), "spectral_L6": (0.478, 0.073), "oracle": (0.741, 0.015)},
    },
    "escape_primary_linf_gt2": {
        3.0: (0.895, 0.007),
        4.0: (0.621, 0.038),
        5.0: (0.614, 0.021),
        6.0: (0.183, 0.031),
        8.0: (0.269, 0.020),
    },
    "escape_primary_linf_gtL2": {
        3.0: (0.902, 0.008),
        4.0: (0.621, 0.038),
        5.0: (0.540, 0.029),
        6.0: (0.039, 0.008),
        8.0: (0.077, 0.016),
    },
    "params": {"spectral": 818, "rff": 802, "mlp": 856},
}

# ---------------------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _num(value: float) -> str:
    """Compact numeric token used in directory names (0.005 -> '0p005', 6.0 -> '6')."""
    f = float(value)
    if f == int(f):
        return str(int(f))
    return f"{f:g}".replace(".", "p")


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomic JSON write (never leaves a half-written artifact behind)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def file_sha256(path: str | Path) -> str:
    """Full SHA-256 of a file (checkpoint / document hashing)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def spec_hashes(root: str | Path = ".") -> dict[str, str]:
    """SHA-256 of every specification document referenced by the protocol hash."""
    root = Path(root)
    hashes: dict[str, str] = {}
    for name, relative in SPEC_FILES.items():
        path = root / relative
        hashes[name] = file_sha256(path) if path.exists() else "missing"
    return hashes


def environment_record(device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """Compact, JSON-safe software/hardware record attached to every artifact."""
    return {
        "created_utc": _now(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": _scipy_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "cwd": str(Path.cwd()),
        "cuda_available": bool(torch.cuda.is_available()),
    }


def _scipy_version() -> str:
    try:
        import scipy  # noqa: PLC0415

        return scipy.__version__
    except Exception:  # pragma: no cover - scipy is a declared dependency
        return "missing"


def frozen_metrics(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The metric configuration actually used, read from the frozen Phase 8 block."""
    block = cfg["phase8"]["metrics"]
    return {
        "radius": float(block["hit_radius"]),
        "norm": str(block["hit_norm"]),
        "inclusive": bool(block["hit_inclusive"]),
        "relative_fraction": float(block["relative_fraction"]),
        "thresholds": [float(t) for t in block["escape_thresholds"]],
        "escape_norms": [str(n) for n in block["escape_norms"]],
    }


def project_root_configization(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The scientific part of a resolved configuration (what the protocol hash covers)."""
    return {key: copy.deepcopy(cfg[key]) for key in SCIENTIFIC_SUBTREES if key in cfg}


# ---------------------------------------------------------------------------------------
# protocol freeze
# ---------------------------------------------------------------------------------------
def protocol_document(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The frozen scientific protocol, as hashed at preflight."""
    return {
        "phase": 8,
        "scientific_config": project_root_configization(cfg),
        "matrix": {
            "blocks": copy.deepcopy(cfg["phase8"]["blocks"]),
            "oracle": copy.deepcopy(cfg["phase8"]["oracle"]),
        },
        "evaluation": {
            "n_particles": int(cfg["phase8"]["n_particles"]),
            "dtype": str(cfg["phase8"]["dtype"]),
            "metrics": copy.deepcopy(cfg["phase8"]["metrics"]),
            "statistics": copy.deepcopy(cfg["phase8"]["statistics"]),
        },
        "spec_files": dict(SPEC_FILES),
    }


def protocol_hash(cfg: Mapping[str, Any], *, root: str | Path = ".") -> str:
    """16-hex protocol hash over the frozen config + the specification documents."""
    payload = {"document": protocol_document(cfg), "spec_sha256": spec_hashes(root)}
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------
# matrix
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RunSpec:
    """One evaluated run: a trained model (or a reference) at one ε, one L, one seed."""

    block: str
    condition: str
    task: str
    model_kind: str
    extent: float
    kappa_mode: str
    kappa: float
    epsilon: float
    seed: int
    n_particles: int

    @property
    def model_key(self) -> str:
        return (
            f"{self.task}__{self.model_kind}__L{_num(self.extent)}"
            f"__k{self.kappa_mode}__s{self.seed}"
        )

    @property
    def eval_key(self) -> str:
        return f"{self.model_key}__eps{_num(self.epsilon)}"

    @property
    def run_id(self) -> str:
        return f"{self.block}__{self.condition}__{self.eval_key}"

    def tag_dict(self) -> dict[str, Any]:
        return {
            "block": self.block,
            "condition": self.condition,
            "task": self.task,
            "model": self.model_kind,
            "L": self.extent,
            "kappa_mode": self.kappa_mode,
            "kappa": self.kappa,
            "epsilon": self.epsilon,
            "seed": self.seed,
            "n_particles": self.n_particles,
        }


@dataclass(frozen=True)
class OracleSpec:
    """One reference-sampler run (no model, no training)."""

    reference: str  # "iid" | "annealed"
    task: str
    extent: float
    seed: int
    n_particles: int
    epsilon: float | None

    @property
    def run_id(self) -> str:
        return f"oracle__{self.reference}__{self.task}__L{_num(self.extent)}__s{self.seed}"

    def tag_dict(self) -> dict[str, Any]:
        return {
            "block": "oracle",
            "reference": self.reference,
            "task": self.task,
            "L": self.extent,
            "seed": self.seed,
            "n_particles": self.n_particles,
            "epsilon": self.epsilon,
        }


def run_config(
    cfg: Mapping[str, Any],
    *,
    task: str,
    kind: str,
    extent: float,
    kappa_mode: str,
    epsilon: float,
) -> dict[str, Any]:
    """Resolved per-run configuration: only the frozen matrix axes are substituted."""
    out = copy.deepcopy(dict(cfg))
    out["data"]["task"] = str(task)
    out["model"]["kind"] = str(kind)
    out["experiment"]["kappa_mode"] = str(kappa_mode)
    out["sampling"]["epsilon"] = float(epsilon)
    if kappa_mode == "scaled":
        out["experiment"]["kappa_scaled_factor"] = float(cfg["phase8"]["scaled_factor"])
    out["experiment"]["grid_extent"] = [float(extent)]
    return out


def matrix(cfg: Mapping[str, Any]) -> list[RunSpec]:
    """Enumerate every evaluated model run of the frozen matrix."""
    specs: list[RunSpec] = []
    for block, body in cfg["phase8"]["blocks"].items():
        models = body["model"] if isinstance(body["model"], (list, tuple)) else [body["model"]]
        for condition in body["conditions"]:
            epsilon = float(condition["epsilon"])
            for extent in condition["extent"]:
                cfg_run = run_config(
                    cfg,
                    task=body["task"],
                    kind=models[0],
                    extent=float(extent),
                    kappa_mode=body["kappa_mode"],
                    epsilon=epsilon,
                )
                kappa = float(resolve_kappa(cfg_run, float(extent)))
                for kind in models:
                    for seed in condition["seeds"]:
                        specs.append(
                            RunSpec(
                                block=str(block),
                                condition=str(condition["name"]),
                                task=str(body["task"]),
                                model_kind=str(kind),
                                extent=float(extent),
                                kappa_mode=str(body["kappa_mode"]),
                                kappa=kappa,
                                epsilon=epsilon,
                                seed=int(seed),
                                n_particles=int(cfg["phase8"]["n_particles"]),
                            )
                        )
    return specs


def oracle_specs(cfg: Mapping[str, Any]) -> list[OracleSpec]:
    """Enumerate the reference-sampler runs."""
    body = cfg["phase8"]["oracle"]
    specs: list[OracleSpec] = []
    for reference in body["references"]:
        for task in body["tasks"]:
            for seed in body["seeds"]:
                specs.append(
                    OracleSpec(
                        reference=str(reference),
                        task=str(task),
                        extent=float(body["extent"]),
                        seed=int(seed),
                        n_particles=int(body["n_particles"]),
                        epsilon=None if reference == "iid" else float(body["epsilon"]),
                    )
                )
    return specs


def plan_counts(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Counts a completed Phase 8 must show (used by preflight and validation)."""
    specs = matrix(cfg)
    per_block: dict[str, dict[str, int]] = {}
    for block in sorted({spec.block for spec in specs}):
        per_block[block] = {
            "trainings": len({s.model_key for s in specs if s.block == block}),
            "evaluations": sum(1 for s in specs if s.block == block),
        }
    refs = oracle_specs(cfg)
    per_block["oracle"] = {"trainings": 0, "evaluations": len(refs)}
    return {
        "per_block": per_block,
        "total_trainings": len({spec.model_key for spec in specs}),
        "total_model_evaluations": len(specs),
        "total_reference_runs": len(refs),
        "total_runs": len(specs) + len(refs),
    }


# ---------------------------------------------------------------------------------------
# artifact layout
# ---------------------------------------------------------------------------------------
def _reuse(path: Path) -> dict[str, Any] | None:
    """Return a completed run's metrics, or None if the run has to be produced."""
    metrics = path / "metrics.json"
    status = read_json(path / "status.json")
    if metrics.exists() and status.get("status") == "complete":
        payload = read_json(metrics)
        training = payload.get("training")
        if isinstance(training, dict) and training.get("checks_passed"):
            failed = [name for name, ok in training["checks_passed"].items() if not ok]
            if failed:
                raise RuntimeError(
                    f"Artifact {path} comes from a run whose training checks failed ({failed}). "
                    "It is kept as evidence; move it aside explicitly after repairing the cause."
                )
        payload["reused"] = True
        return payload
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(
            f"Run directory {path} exists but is not complete. Refusing to overwrite evidence; "
            "inspect it and move it aside explicitly before re-running."
        )
    return None


def _begin(path: Path, run_id: str, tags: Mapping[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    write_json(path / "status.json", {"run_id": run_id, "status": "running", "tags": dict(tags), "updated_utc": _now()})


def _finish(path: Path, run_id: str, tags: Mapping[str, Any], metrics: Mapping[str, Any]) -> None:
    write_json(path / "metrics.json", metrics)
    write_json(
        path / "status.json",
        {"run_id": run_id, "status": "complete", "tags": dict(tags), "updated_utc": _now()},
    )


def _param_fingerprint(model: torch.nn.Module) -> dict[str, Any]:
    vector = torch.cat(
        [p.detach().reshape(-1).to(torch.float64).cpu() for p in model.parameters()]
    )
    return {
        "sha256_16": hashlib.sha256(vector.numpy().tobytes()).hexdigest()[:16],
        "n_parameters": int(vector.numel()),
        "l2_norm": float(vector.norm()),
    }


def _tf(value: torch.Tensor) -> dict[str, Any]:
    v = torch.as_tensor(value, dtype=torch.float64).reshape(-1)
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


# ---------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------
def train_one(
    cfg: Mapping[str, Any],
    spec: RunSpec,
    *,
    hashes: Mapping[str, str],
    protocol: str,
    device: torch.device,
    dtype: torch.dtype,
    log: Any = print,
) -> dict[str, Any]:
    """Train the single model behind ``spec`` (ε-independent) and store its checkpoint."""
    directory = Path(cfg["phase8"]["training_dir"]) / spec.model_key
    existing = _reuse(directory)
    if existing is not None:
        return existing

    cfg_run = run_config(
        cfg,
        task=spec.task,
        kind=spec.model_kind,
        extent=spec.extent,
        kappa_mode=spec.kappa_mode,
        epsilon=float(cfg["sampling"]["epsilon"]),
    )
    _begin(directory, spec.model_key, spec.tag_dict())
    save_config(cfg_run, directory / "config_resolved.yaml")

    mixture = build_mixture(cfg_run, task=spec.task, dtype=dtype)
    ladder = NoiseLadder.from_config(cfg_run["sampling"])
    model = build_model(
        cfg_run,
        extent=spec.extent,
        n_levels=ladder.n_levels,
        dtype=dtype,
        device=device,
        seed=spec.seed,
        kind=spec.model_kind,
    ).to(device)
    train_cfg = TrainConfig.from_config(cfg_run)

    log(
        f"  train {spec.model_key}: params={sum(p.numel() for p in model.parameters())} "
        f"kappa={spec.kappa:.6f} steps={train_cfg.steps} seed={spec.seed}"
    )
    trainer = Trainer(
        model,
        MixtureBatchStream(mixture, train_cfg.batch_size, spec.seed),
        ladder,
        train_cfg,
        spec.seed,
        run=None,
        probe=None,
        csv_path=directory / "loss.csv",
        checkpoint_path=None,
        logger=lambda message: None,
    )
    summary = trainer.train()

    checkpoint = directory / "checkpoint_final.pt"
    tmp = checkpoint.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "step": int(summary.end_step),
            "metadata": {
                "model_key": spec.model_key,
                "task": spec.task,
                "kind": spec.model_kind,
                "extent": float(spec.extent),
                "kappa": float(spec.kappa),
                "kappa_mode": spec.kappa_mode,
                "seed": int(spec.seed),
                "param_count": int(summary.param_count),
                "config_hash": config_hash(cfg_run),
                "protocol_hash": protocol,
            },
        },
        tmp,
    )
    os.replace(tmp, checkpoint)

    checks = {name: bool(value["passed"]) for name, value in summary.checks.items()}
    payload = {
        "phase": 8,
        "kind": "model training (frozen DSM protocol)",
        "model_key": spec.model_key,
        "run_id": spec.model_key,
        **spec.tag_dict(),
        "parameter_count": int(summary.param_count),
        "paper_parameter_count": PAPER_REFERENCE["params"].get(spec.model_kind),
        "parameters": _param_fingerprint(model),
        "model": model.describe() if hasattr(model, "describe") else {},
        "training": {
            "config": train_cfg.describe(),
            "noise_ladder": ladder.describe(),
            "initial_loss": float(summary.initial_loss),
            "final_loss": float(summary.final_loss),
            "min_loss": float(summary.min_loss),
            "seconds": float(summary.seconds),
            "checks": summary.checks,
            "checks_passed": checks,
        },
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": file_sha256(checkpoint),
            "step": int(summary.end_step),
        },
        "config_hash": config_hash(cfg_run),
        "protocol_hash": protocol,
        "spec_hashes": dict(hashes),
        "environment": environment_record(device, dtype),
        "reused": False,
    }
    _finish(directory, spec.model_key, spec.tag_dict(), payload)
    if not all(checks.values()):
        raise RuntimeError(f"training stability checks failed for {spec.model_key}: {checks}")
    return payload


# ---------------------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------------------
def evaluate_one(
    cfg: Mapping[str, Any],
    spec: RunSpec,
    *,
    hashes: Mapping[str, str],
    protocol: str,
    device: torch.device,
    dtype: torch.dtype,
    log: Any = print,
) -> dict[str, Any]:
    """Sample ``spec.n_particles`` particles from the trained model and measure the frozen metrics."""
    directory = Path(cfg["phase8"]["runs_dir"]) / spec.block / spec.eval_key
    existing = _reuse(directory)
    if existing is not None:
        return existing

    cfg_run = run_config(
        cfg,
        task=spec.task,
        kind=spec.model_kind,
        extent=spec.extent,
        kappa_mode=spec.kappa_mode,
        epsilon=spec.epsilon,
    )
    training_dir = Path(cfg["phase8"]["training_dir"]) / spec.model_key
    checkpoint = training_dir / "checkpoint_final.pt"
    if not checkpoint.exists():
        raise RuntimeError(f"model checkpoint missing for {spec.model_key}: {checkpoint}")

    _begin(directory, spec.eval_key, spec.tag_dict())
    save_config(cfg_run, directory / "config_resolved.yaml")

    mixture = build_mixture(cfg_run, task=spec.task, dtype=dtype)
    ladder = NoiseLadder.from_config(cfg_run["sampling"])
    model = build_model(
        cfg_run,
        extent=spec.extent,
        n_levels=ladder.n_levels,
        dtype=dtype,
        device=device,
        seed=spec.seed,
        kind=spec.model_kind,
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()

    sampling_cfg = LangevinConfig.from_config(cfg_run, extent=spec.extent)
    metrics_cfg = frozen_metrics(cfg)
    if abs(sampling_cfg.epsilon - spec.epsilon) > 0:
        raise RuntimeError("epsilon drift between matrix spec and resolved sampler config")
    if abs(metrics_cfg["radius"] - float(cfg["metrics"]["hit_radius"])) > 0:
        raise RuntimeError("hit radius drift between Phase 8 block and base configuration")

    sampler = LangevinSampler(
        model, ladder, sampling_cfg, spec.seed, dtype=dtype, device=device
    )
    log(
        f"  sample {spec.eval_key}: kappa={spec.kappa:.6f} eps={spec.epsilon:g} "
        f"N={spec.n_particles} seed={spec.seed}"
    )
    import time as _time  # noqa: PLC0415

    started = _time.perf_counter()
    result = sampler.run(spec.n_particles, mixture=mixture)
    wall = _time.perf_counter() - started
    write_samples(directory / "samples.npz", result)

    hit = hit_report(
        result.final,
        mixture.centers_,
        metrics_cfg["radius"],
        norm=metrics_cfg["norm"],
        inclusive=metrics_cfg["inclusive"],
        component=result.component,
    )
    escape = escape_report(
        result.final,
        extent=spec.extent,
        absolute_threshold=metrics_cfg["thresholds"][0],
        relative_fraction=metrics_cfg["relative_fraction"],
        norm="linf",
        extra_thresholds=metrics_cfg["thresholds"][1:],
    )
    final64 = result.final.to(torch.float64)
    mean, cov = empirical_moments(final64)
    score_means = torch.tensor([r["score_norm_mean"] for r in result.per_step], dtype=torch.float64)
    score_max = torch.tensor([r["score_norm_max"] for r in result.per_step], dtype=torch.float64)
    displacement = torch.tensor([r["displacement_mean"] for r in result.per_step], dtype=torch.float64)
    finite = bool(
        torch.isfinite(result.final).all()
        and torch.isfinite(result.initial).all()
        and torch.isfinite(score_means).all()
        and torch.isfinite(displacement).all()
    )

    payload = {
        "phase": 8,
        "kind": "model evaluation (frozen protocol)",
        "run_id": spec.run_id,
        "block": spec.block,
        "condition": spec.condition,
        "task": spec.task,
        "model_kind": spec.model_kind,
        "model_key": spec.model_key,
        "extent": float(spec.extent),
        "kappa": float(spec.kappa),
        "kappa_mode": spec.kappa_mode,
        "epsilon": float(spec.epsilon),
        "n_particles": int(spec.n_particles),
        "seed": int(spec.seed),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "wall_seconds": float(wall),
        "finite": finite,
        "hit": hit.as_dict(),
        "escape": escape,
        "diagnostics": {
            "final_mean": [float(v) for v in mean],
            "final_covariance": [[float(v) for v in row] for row in cov],
            "final_norm": _tf(final64.norm(dim=1)),
            "initial_mean": [float(v) for v in result.initial.to(torch.float64).mean(dim=0)],
            "initial_norm": _tf(result.initial.to(torch.float64).norm(dim=1)),
            "score_norm_mean_over_steps": _tf(score_means),
            "score_norm_max_over_steps": _tf(score_max),
            "displacement_mean_over_steps": _tf(displacement),
            "total_displacement_mean": float(
                (result.final - result.initial).norm(dim=1).mean()
            ),
            "snapshots_stored": int(result.trajectory.shape[0]),
            "clipped_total": int(result.clipped_total),
        },
        "sampler": result.config,
        "sampler_rng": result.rng,
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": file_sha256(checkpoint),
            "model_key": spec.model_key,
        },
        "config_hash": config_hash(cfg_run),
        "protocol_hash": protocol,
        "spec_hashes": dict(hashes),
        "environment": environment_record(device, dtype),
        "stored_samples": str(directory / "samples.npz"),
        "reused": False,
    }
    _finish(directory, spec.eval_key, spec.tag_dict(), payload)
    if not finite:
        raise RuntimeError(f"non-finite sampling result for {spec.eval_key}")
    return payload


# ---------------------------------------------------------------------------------------
# oracle / reference samplers
# ---------------------------------------------------------------------------------------
class _SmoothedMixtureScore:
    """Exact Gaussian-smoothed mixture score, exposed through the sampler's ``score`` API."""

    def __init__(self, mixture: Any, ladder: NoiseLadder) -> None:
        self.mixture = mixture
        self.ladder = ladder
        self._cache: dict[int, Any] = {}
        self.sigmas = ladder.sigmas(dtype=torch.float64)

    def score(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        index = int(torch.as_tensor(level).reshape(-1)[0].item())
        if index not in self._cache:
            sigma = float(self.sigmas[index].item())
            self._cache[index] = smoothed_mixture(self.mixture, sigma)
        return self._cache[index].score(x)


def run_oracle(
    cfg: Mapping[str, Any],
    spec: OracleSpec,
    *,
    hashes: Mapping[str, str],
    protocol: str,
    device: torch.device,
    dtype: torch.dtype,
    log: Any = print,
) -> dict[str, Any]:
    """Run one model-free reference sampler (iid draws or annealed exact-score Langevin)."""
    directory = Path(cfg["phase8"]["runs_dir"]) / "oracle" / spec.run_id
    existing = _reuse(directory)
    if existing is not None:
        return existing

    _begin(directory, spec.run_id, spec.tag_dict())
    cfg_run = run_config(
        cfg,
        task=spec.task,
        kind="spectral",
        extent=spec.extent,
        kappa_mode="fixed",
        epsilon=float(spec.epsilon if spec.epsilon is not None else cfg["sampling"]["epsilon"]),
    )
    save_config(cfg_run, directory / "config_resolved.yaml")

    mixture = build_mixture(cfg_run, task=spec.task, dtype=dtype)
    ladder = NoiseLadder.from_config(cfg_run["sampling"])
    metrics_cfg = frozen_metrics(cfg)
    import time as _time  # noqa: PLC0415

    started = _time.perf_counter()
    if spec.reference == "iid":
        batch = OracleSampler(mixture, spec.seed, dtype=dtype, device=device).draw(
            spec.n_particles
        )
        initial = batch.x
        final = batch.x
        component = batch.component
        sampler_info: dict[str, Any] = {
            "reference": "ORACLE REFERENCE (iid)",
            "algorithm": "component ~ Categorical(pi); x = mu_k + sigma * N(0, I)",
            "steps": 0,
            "note": "Exact draws from the data distribution; not the sampling protocol.",
        }
        rng_info = {"stream": "oracle", "base_seed": spec.seed}
        steps_rows: list[dict[str, Any]] = []
        level_rows: list[dict[str, Any]] = []
    elif spec.reference == "annealed":
        sampling_cfg = LangevinConfig.from_config(cfg_run, extent=spec.extent)
        sampler = LangevinSampler(
            _SmoothedMixtureScore(mixture, ladder),
            ladder,
            sampling_cfg,
            spec.seed,
            dtype=dtype,
            device=device,
        )
        result = sampler.run(spec.n_particles, mixture=mixture)
        initial = result.initial
        final = result.final
        component = result.component
        sampler_info = {
            "reference": "ORACLE SCORE REFERENCE (annealed Langevin)",
            "algorithm": "frozen recursion with the exact smoothed mixture score at each level",
            "config": result.config,
            "steps": int(sampling_cfg.total_steps),
            "note": "Model-free; isolates the sampling protocol from model error.",
        }
        rng_info = result.rng
        steps_rows = result.per_step
        level_rows = result.level_summaries
        write_samples(directory / "samples.npz", result)
    else:
        raise ValueError(f"Unknown oracle reference {spec.reference!r}")

    wall = _time.perf_counter() - started
    hit = hit_report(
        final,
        mixture.centers_,
        metrics_cfg["radius"],
        norm=metrics_cfg["norm"],
        inclusive=metrics_cfg["inclusive"],
        component=component,
    )
    escape = escape_report(
        final,
        extent=spec.extent,
        absolute_threshold=metrics_cfg["thresholds"][0],
        relative_fraction=metrics_cfg["relative_fraction"],
        norm="linf",
        extra_thresholds=metrics_cfg["thresholds"][1:],
    )
    final64 = final.to(torch.float64)
    mean, cov = empirical_moments(final64)
    if spec.reference == "iid":
        np.savez(
            directory / "samples.npz",
            final_positions=final.detach().cpu().numpy(),
            initial_positions=initial.detach().cpu().numpy(),
            component=component.detach().cpu().numpy(),
        )

    payload = {
        "phase": 8,
        "kind": "reference sampler (model-free)",
        "run_id": spec.run_id,
        "block": "oracle",
        "reference": spec.reference,
        "task": spec.task,
        "model_kind": "none",
        "extent": float(spec.extent),
        "kappa": None,
        "kappa_mode": None,
        "epsilon": spec.epsilon,
        "n_particles": int(spec.n_particles),
        "seed": int(spec.seed),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "wall_seconds": float(wall),
        "finite": bool(torch.isfinite(final).all()),
        "hit": hit.as_dict(),
        "escape": escape,
        "diagnostics": {
            "final_mean": [float(v) for v in mean],
            "final_covariance": [[float(v) for v in row] for row in cov],
            "final_norm": _tf(final64.norm(dim=1)),
            "initial_norm": _tf(initial.to(torch.float64).norm(dim=1)),
            "score_norm_mean_over_steps": _tf(
                torch.tensor([r["score_norm_mean"] for r in steps_rows], dtype=torch.float64)
            )
            if steps_rows
            else {"n": 0},
            "displacement_mean_over_steps": _tf(
                torch.tensor([r["displacement_mean"] for r in steps_rows], dtype=torch.float64)
            )
            if steps_rows
            else {"n": 0},
            "levels": level_rows,
        },
        "sampler": sampler_info,
        "sampler_rng": rng_info,
        "checkpoint": None,
        "config_hash": config_hash(cfg_run),
        "protocol_hash": protocol,
        "spec_hashes": dict(hashes),
        "environment": environment_record(device, dtype),
        "stored_samples": str(directory / "samples.npz"),
        "reused": False,
    }
    _finish(directory, spec.run_id, spec.tag_dict(), payload)
    return payload


# ---------------------------------------------------------------------------------------
# artifact validation
# ---------------------------------------------------------------------------------------
def validate_block(
    cfg: Mapping[str, Any],
    block: str,
    *,
    hashes: Mapping[str, str],
    protocol: str,
) -> dict[str, Any]:
    """Check a completed block: counts, seeds, duplicates, finiteness, hash drift."""
    if block == "oracle":
        expected_ids = {spec.run_id for spec in oracle_specs(cfg)}
        expected_hash: dict[str, str] = {}
    else:
        specs = [spec for spec in matrix(cfg) if spec.block == block]
        expected_ids = {spec.eval_key for spec in specs}
        expected_hash = {
            spec.eval_key: config_hash(
                run_config(
                    cfg,
                    task=spec.task,
                    kind=spec.model_kind,
                    extent=spec.extent,
                    kappa_mode=spec.kappa_mode,
                    epsilon=spec.epsilon,
                )
            )
            for spec in specs
        }

    root = Path(cfg["phase8"]["runs_dir"]) / block
    complete: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    if root.exists():
        for path in sorted(p for p in root.iterdir() if p.is_dir()):
            status = read_json(path / "status.json")
            metrics = read_json(path / "metrics.json")
            if status.get("status") == "complete" and metrics:
                if path.name in complete:
                    problems.append(f"duplicate run ID {path.name}")
                complete[path.name] = metrics
            else:
                problems.append(f"incomplete run directory {path.name}")

    missing = sorted(expected_ids - set(complete))
    unexpected = sorted(set(complete) - expected_ids)
    nonfinite = sorted(name for name, metrics in complete.items() if not metrics.get("finite", False))
    protocol_drift = sorted(
        name for name, metrics in complete.items() if metrics.get("protocol_hash") != protocol
    )
    config_drift = sorted(
        name
        for name, metrics in complete.items()
        if name in expected_hash and metrics.get("config_hash") != expected_hash[name]
    )
    seeds = sorted({int(m["seed"]) for m in complete.values() if "seed" in m})

    result = {
        "phase": 8,
        "block": block,
        "expected_runs": len(expected_ids),
        "completed_runs": len(complete),
        "missing": missing,
        "unexpected": unexpected,
        "problems": problems,
        "nonfinite": nonfinite,
        "protocol_hash_drift": protocol_drift,
        "config_hash_drift": config_drift,
        "seeds": seeds,
        "protocol_hash": protocol,
        "spec_hashes": dict(hashes),
        "passed": not (
            missing or unexpected or problems or nonfinite or protocol_drift or config_drift
        ),
        "validated_utc": _now(),
    }
    write_json(Path(cfg["phase8"]["validation_dir"]) / f"{block}.json", result)
    return result


# ---------------------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------------------
def preflight(
    cfg: Mapping[str, Any], *, root: str | Path = ".", check_paths: bool = True
) -> dict[str, Any]:
    """Verify the frozen matrix and compute the protocol hash. Runs no experiment."""
    checks: dict[str, dict[str, Any]] = {}

    def record(name: str, passed: bool, **detail: Any) -> None:
        checks[name] = {"passed": bool(passed), **detail}

    hashes = spec_hashes(root)
    record(
        "specification_documents",
        all(value != "missing" for value in hashes.values()),
        hashes=hashes,
    )

    # -- task definitions ---------------------------------------------------------------
    tasks = cfg["data"]["tasks"]
    nine = np.asarray(tasks["nine_gaussian"]["centers"], dtype=float)
    four = np.asarray(tasks["four_gaussian"]["centers"], dtype=float)
    expected_nine = {(float(x), float(y)) for x in (-2.0, 0.0, 2.0) for y in (-2.0, 0.0, 2.0)}
    expected_four = {(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)}
    record(
        "task_definitions",
        nine.shape == (9, 2)
        and {tuple(row) for row in nine.tolist()} == expected_nine
        and four.shape == (4, 2)
        and {tuple(row) for row in four.tolist()} == expected_four
        and float(tasks["nine_gaussian"]["sigma"]) == 0.15
        and float(tasks["four_gaussian"]["sigma"]) == 0.15
        and tasks["nine_gaussian"]["weights"] is None
        and tasks["four_gaussian"]["weights"] is None,
        nine_centers=nine.tolist(),
        four_centers=four.tolist(),
        sigma={"nine": tasks["nine_gaussian"]["sigma"], "four": tasks["four_gaussian"]["sigma"]},
        weights={"nine": tasks["nine_gaussian"]["weights"], "four": tasks["four_gaussian"]["weights"]},
    )

    # -- model / capacity ---------------------------------------------------------------
    ladder = NoiseLadder.from_config(cfg["sampling"])
    kinds = {"spectral": [4.0, 6.0], "rff": [6.0], "mlp": [6.0]}
    measured: dict[str, dict[str, int]] = {}
    for kind, extents in kinds.items():
        for extent in extents:
            cfg_run = run_config(
                cfg,
                task="nine_gaussian",
                kind=kind,
                extent=extent,
                kappa_mode="fixed",
                epsilon=0.005,
            )
            model = build_model(
                cfg_run,
                extent=extent,
                n_levels=ladder.n_levels,
                dtype=torch.float32,
                seed=42,
                kind=kind,
            )
            measured.setdefault(kind, {})[f"L{_num(extent)}"] = int(
                sum(p.numel() for p in model.parameters())
            )
    model_cfg = cfg["model"]
    record(
        "model_configuration",
        str(model_cfg["capacity_mode"]) == "paper_symbols"
        and int(cfg["basis"]["n_modes"]) == 30
        and int(model_cfg["rank"]) == 24
        and int(cfg["basis"]["n_nodes"]) == 64,
        capacity_mode=model_cfg["capacity_mode"],
        n_modes=cfg["basis"]["n_modes"],
        rank=model_cfg["rank"],
        n_nodes=cfg["basis"]["n_nodes"],
        param_counts_measured=measured,
        paper_param_counts=PAPER_REFERENCE["params"],
        forcing="none: architecture is fixed by the frozen config for every L",
    )

    # -- kappa resolution ---------------------------------------------------------------
    kappa_rows: list[dict[str, Any]] = []
    kappa_ok = True
    for extent in (3.0, 4.0, 5.0, 6.0, 8.0):
        cfg_fixed = run_config(
            cfg, task="nine_gaussian", kind="spectral", extent=extent,
            kappa_mode="fixed", epsilon=0.005,
        )
        cfg_scaled = run_config(
            cfg, task="nine_gaussian", kind="spectral", extent=extent,
            kappa_mode="scaled", epsilon=0.005,
        )
        fixed = float(resolve_kappa(cfg_fixed, extent))
        scaled = float(resolve_kappa(cfg_scaled, extent))
        spacing = extent / (int(cfg["basis"]["n_nodes"]) - 1)
        ok = fixed == 0.1 and scaled == 1.5 * spacing
        kappa_ok = kappa_ok and ok
        kappa_rows.append(
            {
                "L": extent,
                "spacing": spacing,
                "kappa_fixed": fixed,
                "kappa_scaled": scaled,
                "scaled_equals_1p5_spacing": bool(scaled == 1.5 * spacing),
            }
        )
    record(
        "kappa_resolution",
        kappa_ok,
        rows=kappa_rows,
        rule="kappa_scaled = 1.5 * L / (n_nodes - 1), computed in code (no rounded constants)",
    )

    # -- seeds / matrix ----------------------------------------------------------------
    specs = matrix(cfg)
    seeds_by_block = {
        block: sorted({spec.seed for spec in specs if spec.block == block})
        for block in {spec.block for spec in specs}
    }
    expected_seeds = {
        "primary": list(range(42, 52)),
        "scaled": list(range(42, 47)),
        "baselines": list(range(42, 47)),
        "task2": list(range(42, 47)),
    }
    record(
        "seeds",
        all(seeds_by_block.get(block) == seeds for block, seeds in expected_seeds.items()),
        observed=seeds_by_block,
        expected=expected_seeds,
    )

    counts = plan_counts(cfg)
    expected_counts = {
        "primary": {"trainings": 30, "evaluations": 30},
        "scaled": {"trainings": 25, "evaluations": 40},
        "baselines": {"trainings": 10, "evaluations": 10},
        "task2": {"trainings": 10, "evaluations": 10},
        "oracle": {"trainings": 0, "evaluations": 20},
    }
    record(
        "matrix_counts",
        counts["per_block"] == expected_counts
        and counts["total_trainings"] == 75
        and counts["total_model_evaluations"] == 90,
        observed=counts,
        expected=expected_counts,
    )
    run_ids = [spec.run_id for spec in specs] + [spec.run_id for spec in oracle_specs(cfg)]
    record(
        "unique_run_ids",
        len(run_ids) == len(set(run_ids)),
        n=len(run_ids),
        duplicates=sorted({rid for rid in run_ids if run_ids.count(rid) > 1}),
    )

    # -- metric freeze -----------------------------------------------------------------
    metrics_cfg = frozen_metrics(cfg)
    record(
        "metric_freeze",
        metrics_cfg["radius"] == 0.30
        and float(cfg["metrics"]["hit_radius"]) == 0.30
        and metrics_cfg["norm"] == "l2"
        and metrics_cfg["inclusive"] is True
        and metrics_cfg["thresholds"] == [2.0, 3.0]
        and metrics_cfg["relative_fraction"] == 0.5
        and int(cfg["phase8"]["n_particles"]) == 1000,
        radius=metrics_cfg["radius"],
        norm=metrics_cfg["norm"],
        inclusive=metrics_cfg["inclusive"],
        thresholds=metrics_cfg["thresholds"],
        relative_fraction=metrics_cfg["relative_fraction"],
        n_particles=cfg["phase8"]["n_particles"],
        sensitivity_grid_unused=cfg["phase8"]["metrics"]["hit_radius_sensitivity"],
    )

    # -- sampling freeze ---------------------------------------------------------------
    sampling_cfg = LangevinConfig.from_config(cfg, extent=6.0)
    record(
        "sampling_freeze",
        sampling_cfg.epsilon_convention == "half"
        and sampling_cfg.init == "data"
        and sampling_cfg.anneal is True
        and sampling_cfg.clamp_to_grid is False
        and sampling_cfg.n_levels == 15
        and sampling_cfg.steps_per_level == 50,
        recursion=sampling_cfg.recursion_string(),
        epsilon_convention=sampling_cfg.epsilon_convention,
        init=sampling_cfg.init,
        anneal=sampling_cfg.anneal,
        clamp_to_grid=sampling_cfg.clamp_to_grid,
        n_levels=sampling_cfg.n_levels,
        steps_per_level=sampling_cfg.steps_per_level,
        noise_ladder=ladder.describe(),
    )

    # -- training freeze ---------------------------------------------------------------
    train_cfg = TrainConfig.from_config(cfg)
    record(
        "training_freeze",
        train_cfg.steps == 2000
        and train_cfg.batch_size == 512
        and train_cfg.lr == 0.008
        and train_cfg.schedule == "cosine"
        and train_cfg.grad_clip is None
        and train_cfg.weight_decay == 0.0,
        config=train_cfg.describe(),
    )

    # -- statistics pre-registration ---------------------------------------------------
    stats_cfg = cfg["phase8"]["statistics"]
    record(
        "statistics",
        [[float(a), float(b)] for a, b in stats_cfg["formal_comparisons"]]
        == [[4.0, 6.0], [4.0, 8.0], [6.0, 8.0]]
        and str(stats_cfg["correction"]) == "holm"
        and float(stats_cfg["alpha"]) == 0.05,
        formal_comparisons=stats_cfg["formal_comparisons"],
        correction=stats_cfg["correction"],
        alpha=stats_cfg["alpha"],
        n_primary_seeds=len(seeds_by_block.get("primary", [])),
    )

    # -- output paths ------------------------------------------------------------------
    completed: list[str] = []
    incomplete: list[str] = []
    if check_paths:
        for spec in specs:
            target = Path(cfg["phase8"]["runs_dir"]) / spec.block / spec.eval_key
            if target.exists() and any(target.iterdir()):
                if read_json(target / "status.json").get("status") == "complete":
                    completed.append(str(target))
                else:
                    incomplete.append(str(target))
    record(
        "output_paths",
        len(incomplete) == 0,
        incomplete_paths=incomplete,
        existing_completed_paths=len(completed),
        runs_dir=str(cfg["phase8"]["runs_dir"]),
        note=(
            "a completed run directory is reused and never overwritten; an incomplete one "
            "is reported here and the runner refuses to overwrite it"
        ),
    )

    protocol = protocol_hash(cfg, root=root)
    payload = {
        "phase": 8,
        "stage": "preflight (no experiment executed)",
        "verdict": "PASS" if all(c["passed"] for c in checks.values()) else "FAIL",
        "protocol_hash": protocol,
        "config_hash": config_hash(cfg),
        "spec_hashes": hashes,
        "checks": checks,
        "plan": counts,
        "frozen_files": dict(SPEC_FILES),
        "created_utc": _now(),
    }
    write_json(Path("results/validation/phase8_preflight.json"), payload)
    return payload


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
AGGREGATE_FIELDS: tuple[str, ...] = (
    "block",
    "condition",
    "task",
    "model",
    "extent",
    "epsilon",
    "n",
    "hit_mean",
    "hit_sd",
    "unique_modes_mean",
    "esc_linf_gt2_mean",
    "esc_linf_gt2_sd",
    "esc_linf_gtL2_mean",
    "esc_linf_gtL2_sd",
    "esc_l2_gt2_mean",
    "outside_domain_mean",
    "paper_hit_mean",
    "paper_hit_sd",
    "seeds",
)

TABLE_FIELDS: tuple[str, ...] = (
    "block",
    "condition",
    "task",
    "model",
    "reference",
    "extent",
    "kappa",
    "kappa_mode",
    "epsilon",
    "seed",
    "n_particles",
    "hit_rate",
    "n_hits",
    "unique_modes",
    "occupancy",
    "esc_linf_gt2",
    "esc_linf_gt3",
    "esc_linf_gtL2",
    "esc_l2_gt2",
    "esc_l2_gt3",
    "esc_l2_gtL2",
    "outside_domain",
    "finite",
    "wall_seconds",
    "config_hash",
    "protocol_hash",
    "checkpoint_sha256",
    "run_id",
)


def load_block(cfg: Mapping[str, Any], block: str) -> list[dict[str, Any]]:
    """All completed run metrics of one block (sorted by run ID)."""
    root = Path(cfg["phase8"]["runs_dir"]) / block
    rows: list[dict[str, Any]] = []
    if root.exists():
        for path in sorted(p for p in root.iterdir() if p.is_dir()):
            metrics = read_json(path / "metrics.json")
            if metrics and read_json(path / "status.json").get("status") == "complete":
                rows.append(metrics)
    return rows


def _escape_flat(metrics: Mapping[str, Any]) -> dict[str, float | None]:
    by_norm = metrics["escape"]["by_norm"]
    return {
        "esc_linf_gt2": by_norm["linf"]["absolute"]["fraction"],
        "esc_linf_gt3": by_norm["linf"]["extra_thresholds"]["3"]["fraction"],
        "esc_linf_gtL2": by_norm["linf"]["relative_to_extent"]["fraction"],
        "esc_l2_gt2": by_norm["l2"]["absolute"]["fraction"],
        "esc_l2_gt3": by_norm["l2"]["extra_thresholds"]["3"]["fraction"],
        "esc_l2_gtL2": by_norm["l2"]["relative_to_extent"]["fraction"],
        "outside_domain": metrics["escape"]["outside_domain"]["fraction"],
    }


def _agg(values: Iterable[float | None]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def table_row(metrics: Mapping[str, Any]) -> dict[str, Any]:
    escape = _escape_flat(metrics)
    return {
        "block": metrics.get("block"),
        "condition": metrics.get("condition"),
        "task": metrics.get("task"),
        "model": metrics.get("model_kind"),
        "reference": metrics.get("reference"),
        "extent": metrics.get("extent"),
        "kappa": metrics.get("kappa"),
        "kappa_mode": metrics.get("kappa_mode"),
        "epsilon": metrics.get("epsilon"),
        "seed": metrics.get("seed"),
        "n_particles": metrics.get("n_particles"),
        "hit_rate": metrics["hit"]["hit_rate"],
        "n_hits": metrics["hit"]["n_hits"],
        "unique_modes": metrics["hit"]["unique_modes_reached"],
        "occupancy": json.dumps(metrics["hit"]["occupancy"]),
        **escape,
        "finite": metrics.get("finite"),
        "wall_seconds": metrics.get("wall_seconds"),
        "config_hash": metrics.get("config_hash"),
        "protocol_hash": metrics.get("protocol_hash"),
        "checkpoint_sha256": (metrics.get("checkpoint") or {}).get("sha256"),
        "run_id": metrics.get("run_id"),
    }


def write_csv(
    path: str | Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]
) -> Path:
    """Write a flat CSV with an explicit field list (no silent column loss)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def write_table(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write the per-run table (fixed schema)."""
    return write_csv(path, rows, TABLE_FIELDS)


def aggregate(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Group runs by (block, condition, task, model, extent, epsilon) and summarise."""
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for metrics in rows:
        key = (
            str(metrics.get("block")),
            str(metrics.get("condition")),
            str(metrics.get("task")),
            str(metrics.get("model_kind") or metrics.get("reference") or "none"),
            None if metrics.get("extent") is None else float(metrics["extent"]),
            None if metrics.get("epsilon") is None else float(metrics["epsilon"]),
        )
        groups.setdefault(key, []).append(metrics)

    out: list[dict[str, Any]] = []
    for (block, condition, task, model, extent, epsilon), members in groups.items():
        out.append(
            {
                "block": block,
                "condition": condition,
                "task": task,
                "model": model,
                "extent": extent,
                "epsilon": epsilon,
                "n": len(members),
                "seeds": sorted(int(m["seed"]) for m in members),
                "hit_rate": _agg(m["hit"]["hit_rate"] for m in members),
                "unique_modes": _agg(m["hit"]["unique_modes_reached"] for m in members),
                "esc_linf_gt2": _agg(_escape_flat(m)["esc_linf_gt2"] for m in members),
                "esc_linf_gtL2": _agg(_escape_flat(m)["esc_linf_gtL2"] for m in members),
                "esc_l2_gt2": _agg(_escape_flat(m)["esc_l2_gt2"] for m in members),
                "outside_domain": _agg(_escape_flat(m)["outside_domain"] for m in members),
            }
        )
    return out


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    values = [float(p) for p in pvalues]
    m = len(values)
    order = sorted(range(m), key=lambda i: values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def paired_stats(
    rows: Sequence[Mapping[str, Any]], from_extent: float, to_extent: float
) -> dict[str, Any] | None:
    """Seed-paired difference ``hit(to) - hit(from)`` with a t interval and Wilcoxon p."""
    from scipy import stats  # noqa: PLC0415

    table: dict[float, dict[int, float]] = {}
    for metrics in rows:
        table.setdefault(float(metrics["extent"]), {})[int(metrics["seed"])] = float(
            metrics["hit"]["hit_rate"]
        )
    common = sorted(set(table.get(float(from_extent), {})) & set(table.get(float(to_extent), {})))
    if len(common) < 2:
        return None
    x = np.asarray([table[float(from_extent)][s] for s in common], dtype=float)
    y = np.asarray([table[float(to_extent)][s] for s in common], dtype=float)
    diff = y - x
    n = int(diff.size)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    p_ttest = float(stats.ttest_rel(y, x).pvalue)
    if np.allclose(diff, 0.0):
        p_wilcoxon = None
    else:
        p_wilcoxon = float(
            stats.wilcoxon(y, x, zero_method="wilcox", alternative="two-sided").pvalue
        )
    return {
        "from": float(from_extent),
        "to": float(to_extent),
        "n": n,
        "seeds": common,
        "mean_from": float(x.mean()),
        "sd_from": float(x.std(ddof=1)),
        "mean_to": float(y.mean()),
        "sd_to": float(y.std(ddof=1)),
        "mean_diff": mean,
        "sd_diff": sd,
        "ci95": [mean - half, mean + half],
        "p_ttest": p_ttest,
        "p_wilcoxon": p_wilcoxon,
        "seeds_positive": int((diff > 0).sum()),
        "seeds_negative": int((diff < 0).sum()),
        "seeds_zero": int((diff == 0).sum()),
    }


def paper_hit(
    block: str, condition: str | None, model: str | None, extent: float | None, task: str | None
) -> tuple[float, float] | None:
    """Transcribed paper value for the corresponding cell, if one exists (class A)."""
    hit = PAPER_REFERENCE["hit"]
    if block == "primary":
        return hit["primary_eps0p005"].get(float(extent)) if extent is not None else None
    if block == "scaled":
        table = "scaled_eps0p005" if condition == "eps0p005" else "scaled_eps0p001"
        return hit[table].get(float(extent)) if extent is not None else None
    if block == "baselines":
        return hit["baselines"].get(str(model))
    if block == "task2":
        return hit["task2"].get("spectral_L4" if float(extent) == 4.0 else "spectral_L6")
    if block == "oracle":
        if task == "nine_gaussian":
            return hit["baselines"].get("oracle")
        return hit["task2"].get("oracle")
    return None


def _markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Phase 8 — tables",
        "",
        f"Protocol hash: `{summary['protocol_hash']}`  ",
        f"Config hash: `{summary['config_hash']}`",
        "",
        "## Aggregates (mean ± SD over seeds)",
        "",
        "| block | condition | task | model | L | ε | n | hit rate | Esc ℓ∞ >2 | Esc ℓ∞ >L/2 | paper hit |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in summary["aggregates"]:
        hit = row["hit_rate"]
        paper = row.get("paper_hit")
        lines.append(
            "| {block} | {cond} | {task} | {model} | {L} | {eps} | {n} | {h} | {e2} | {eL} | {p} |".format(
                block=row["block"],
                cond=row["condition"],
                task=row["task"],
                model=row["model"],
                L=row["extent"],
                eps=row["epsilon"],
                n=row["n"],
                h=(f"{hit['mean']:.3f} ± {hit['sd']:.3f}" if hit["n"] else "—"),
                e2=(
                    f"{row['esc_linf_gt2']['mean']:.3f} ± {row['esc_linf_gt2']['sd']:.3f}"
                    if row["esc_linf_gt2"]["n"]
                    else "—"
                ),
                eL=(
                    f"{row['esc_linf_gtL2']['mean']:.3f} ± {row['esc_linf_gtL2']['sd']:.3f}"
                    if row["esc_linf_gtL2"]["n"]
                    else "—"
                ),
                p=(f"{paper[0]:.3f}" if paper else "—"),
            )
        )
    lines += ["", "## Primary paired comparisons", ""]
    if summary["primary_paired"]:
        lines += [
            "| comparison | n | mean Δ | SD Δ | 95% CI | Wilcoxon p | Holm p | seeds + / − |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in summary["primary_paired"]:
            lines.append(
                "| L{0} → L{1} | {2} | {3:+.4f} | {4:.4f} | [{5:+.4f}, {6:+.4f}] | {7} | {8} | {9} / {10} |".format(
                    int(row["from"]),
                    int(row["to"]),
                    row["n"],
                    row["mean_diff"],
                    row["sd_diff"],
                    row["ci95"][0],
                    row["ci95"][1],
                    "—" if row["p_wilcoxon"] is None else f"{row['p_wilcoxon']:.4f}",
                    "—" if row["p_holm"] is None else f"{row['p_holm']:.4f}",
                    row["seeds_positive"],
                    row["seeds_negative"],
                )
            )
    else:
        lines.append("_primary block incomplete_")
    lines.append("")
    return "\n".join(lines)


def analyse(
    cfg: Mapping[str, Any],
    *,
    hashes: Mapping[str, str] | None = None,
    protocol: str | None = None,
) -> dict[str, Any]:
    """Build the machine-readable tables, the aggregates and the pre-registered statistics."""
    hashes = dict(hashes or spec_hashes())
    protocol = protocol or protocol_hash(cfg)
    blocks = ["primary", "scaled", "baselines", "task2", "oracle"]

    rows_by_block = {block: load_block(cfg, block) for block in blocks}
    all_rows = [row for block in blocks for row in rows_by_block[block]]
    validation = {
        block: validate_block(cfg, block, hashes=hashes, protocol=protocol) for block in blocks
    }

    aggregates = aggregate(all_rows)
    for row in aggregates:
        row["paper_hit"] = paper_hit(
            row["block"], row["condition"], row["model"], row["extent"], row["task"]
        )

    comparisons = [
        (float(a), float(b)) for a, b in cfg["phase8"]["statistics"]["formal_comparisons"]
    ]
    primary_rows = rows_by_block["primary"]
    primary_paired = []
    for a, b in comparisons:
        stats = paired_stats(primary_rows, a, b)
        if stats is not None:
            primary_paired.append(stats)
    raw_p = [row["p_wilcoxon"] if row["p_wilcoxon"] is not None else 1.0 for row in primary_paired]
    if primary_paired:
        adjusted = holm_adjust(raw_p)
        for row, adj in zip(primary_paired, adjusted):
            row["p_holm"] = adj
            row["significant_holm"] = bool(adj < float(cfg["phase8"]["statistics"]["alpha"]))

    scaled_descriptive = paired_stats(rows_by_block["scaled"], 4.0, 6.0)

    table_dir = Path(cfg["phase8"]["tables_dir"])
    table_dir.mkdir(parents=True, exist_ok=True)
    write_table(table_dir / "runs.csv", [table_row(row) for row in all_rows])
    for block in blocks:
        write_table(table_dir / f"{block}.csv", [table_row(row) for row in rows_by_block[block]])
    write_csv(
        table_dir / "aggregates.csv",
        [table_row_from_aggregate(row) for row in aggregates],
        AGGREGATE_FIELDS,
    )

    summary = {
        "phase": 8,
        "generated_utc": _now(),
        "protocol_hash": protocol,
        "config_hash": config_hash(cfg),
        "spec_hashes": hashes,
        "n_runs": len(all_rows),
        "n_per_block": {block: len(rows_by_block[block]) for block in blocks},
        "plan": plan_counts(cfg),
        "validation": {block: {k: v for k, v in result.items() if k != "spec_hashes"} for block, result in validation.items()},
        "aggregates": aggregates,
        "primary_paired": primary_paired,
        "scaled_descriptive_L4_to_L6": scaled_descriptive,
        "paper_reference": PAPER_REFERENCE,
        "divergence_policy": (
            "Results are reported as an independent reimplementation under documented "
            "assumptions; no paper value is treated as ground truth and no protocol value "
            "was changed after observing a result."
        ),
    }
    write_json(Path(cfg["phase8"]["results_dir"]) / "summary.json", summary)
    (table_dir / "summary.md").write_text(_markdown(summary), encoding="utf-8")
    return summary


def table_row_from_aggregate(row: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten one aggregate entry for ``aggregates.csv``."""
    hit = row["hit_rate"]
    out: dict[str, Any] = {
        "block": row["block"],
        "condition": row["condition"],
        "task": row["task"],
        "model": row["model"],
        "extent": row["extent"],
        "epsilon": row["epsilon"],
        "n": row["n"],
        "hit_mean": hit.get("mean"),
        "hit_sd": hit.get("sd"),
        "unique_modes_mean": row["unique_modes"].get("mean"),
        "esc_linf_gt2_mean": row["esc_linf_gt2"].get("mean"),
        "esc_linf_gt2_sd": row["esc_linf_gt2"].get("sd"),
        "esc_linf_gtL2_mean": row["esc_linf_gtL2"].get("mean"),
        "esc_linf_gtL2_sd": row["esc_linf_gtL2"].get("sd"),
        "esc_l2_gt2_mean": row["esc_l2_gt2"].get("mean"),
        "outside_domain_mean": row["outside_domain"].get("mean"),
        "paper_hit_mean": (row.get("paper_hit") or (None, None))[0],
        "paper_hit_sd": (row.get("paper_hit") or (None, None))[1],
        "seeds": json.dumps(row["seeds"]),
    }
    return out
