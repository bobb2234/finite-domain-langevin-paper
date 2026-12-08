"""Phase 10 — boundary-proximity mechanism experiment.

Only the position of the 3x3 mode lattice relative to a fixed domain varies. Everything else
(model, basis, training, sampler, metrics, kappa, sigma, weights, number of modes) is inherited
unchanged from the frozen Phase 8 protocol. See ``docs/PHASE10_PROTOCOL.md``.

Two families are needed because translation cannot produce ``d > 0`` at L = 4 with nine modes at
spacing 2 (the lattice already spans the domain):

* ``translate`` (primary): L = 6, spacing 2.0 fixed, whole lattice translated so the outer modes
  approach x = 3. Boundary proximity is isolated; density is fixed.
* ``scaled`` (secondary): L = 4, centred lattice, spacing ``2 - d``. Reproduces the Phase 8
  Task-1 geometry at ``d = 0`` and the interior control at ``d = 4 sigma``; d and spacing co-vary.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from src.config import canonical_json, config_hash, load_config, save_config
from src.data.datasets import MixtureBatchStream
from src.experiment.phase8 import read_json, write_json
from src.metrics import escape_report, hit_report
from src.sampling import LangevinConfig, LangevinSampler, write_samples
from src.training.protocol import build_mixture, build_model
from src.training.score_matching import NoiseLadder, smoothed_mixture
from src.training.trainer import TrainConfig, Trainer

SPEC_FILES = {
    "protocol": "docs/PHASE10_PROTOCOL.md",
    "metric": "docs/METRIC_SPEC.md",
    "sampling": "docs/SAMPLING_SPEC.md",
    "training": "docs/TRAINING_SPEC.md",
    "assumptions": "ASSUMPTIONS.md",
}

#: Score reference floor for cosine / relative error (documented in METRIC_SPEC/MATHEMATICAL_SPEC).
REF_FLOOR = 1.0e-3


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def spec_hashes(root: str | Path = ".") -> dict[str, str]:
    root = Path(root)
    return {
        name: (_sha256_file(root / rel) if (root / rel).exists() else "missing")
        for name, rel in SPEC_FILES.items()
    }


# ---------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Condition:
    """One point of the mode-position family."""

    family: str
    label: str
    d: float
    d_over_sigma: float
    extent: float
    spacing: float
    axis: tuple[float, ...]
    seeds: tuple[int, ...]
    sigma: float = 0.15

    @property
    def half_extent(self) -> float:
        return self.extent / 2.0

    @property
    def centers(self) -> list[list[float]]:
        return [[float(x), float(y)] for x in self.axis for y in self.axis]

    @property
    def nearest_corner(self) -> tuple[float, float]:
        high = max(self.axis)
        return (high, high)

    @property
    def task_name(self) -> str:
        return f"phase10_{self.family}_d{self.label}"

    @property
    def key(self) -> str:
        return f"{self.family}__d{self.label}"

    def describe(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "label": self.label,
            "d": self.d,
            "d_over_sigma": self.d_over_sigma,
            "extent": self.extent,
            "spacing": self.spacing,
            "half_extent": self.half_extent,
            "axis": list(self.axis),
            "centers": self.centers,
            "nearest_corner": list(self.nearest_corner),
            "sigma": self.sigma,
            "seeds": list(self.seeds),
            "task_name": self.task_name,
            "achieved_min_distance": min(
                min(abs(c[0] - self.half_extent), abs(c[1] - self.half_extent)) for c in self.centers
            ),
        }


def _label(d: float) -> str:
    return f"{d:g}".replace(".", "p")


def conditions(cfg: Mapping[str, Any]) -> list[Condition]:
    """The frozen family: six distances x two families."""
    phase = cfg["phase10"]
    sigma = float(phase["sigma"])
    out: list[Condition] = []
    for ratio in phase["d_over_sigma"]:
        d = float(ratio) * sigma
        body = phase["translate"]
        spacing = float(body["spacing"])
        extent = float(body["extent"])
        # axis = [-1-d, 1-d, 3-d]; the outermost mode is d inside x = extent/2 = 3.
        axis = (round(-1.0 - d, 12), round(1.0 - d, 12), round(3.0 - d, 12))
        out.append(
            Condition(
                family="translate",
                label=_label(d),
                d=d,
                d_over_sigma=float(ratio),
                extent=extent,
                spacing=spacing,
                axis=axis,
                seeds=tuple(int(s) for s in body["seeds"]),
                sigma=sigma,
            )
        )
    for ratio in phase["d_over_sigma"]:
        d = float(ratio) * sigma
        body = phase["scaled"]
        extent = float(body["extent"])
        spacing = round(extent / 2.0 - d, 12)  # 2 - d
        axis = (-spacing, 0.0, spacing)
        out.append(
            Condition(
                family="scaled",
                label=_label(d),
                d=d,
                d_over_sigma=float(ratio),
                extent=extent,
                spacing=spacing,
                axis=axis,
                seeds=tuple(int(s) for s in body["seeds"]),
                sigma=sigma,
            )
        )
    return out


def verify_geometry(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse to run unless every generated geometry matches the frozen protocol table."""
    rows = []
    for condition in conditions(cfg):
        desc = condition.describe()
        achieved = float(desc["achieved_min_distance"])
        if abs(achieved - condition.d) > 1e-9:
            raise RuntimeError(
                f"{condition.key}: achieved boundary distance {achieved} != requested {condition.d}"
            )
        half = condition.half_extent
        for x, y in condition.centers:
            if abs(x) > half + 1e-12 or abs(y) > half + 1e-12:
                raise RuntimeError(f"{condition.key}: centre ({x},{y}) lies outside |x| <= {half}")
        gaps = np.diff(np.asarray(condition.axis, dtype=float))
        if not np.allclose(gaps, condition.spacing, atol=1e-12, rtol=0.0):
            raise RuntimeError(f"{condition.key}: lattice spacing is not uniform ({gaps})")
        if condition.family == "translate" and abs(condition.spacing - 2.0) > 1e-12:
            raise RuntimeError(f"{condition.key}: primary family spacing must stay 2.0")
        if condition.family == "scaled" and abs(condition.spacing - (2.0 - condition.d)) > 1e-12:
            raise RuntimeError(f"{condition.key}: scaled family spacing must be 2 - d")
        desc["gaps"] = [float(g) for g in gaps]
        desc["all_inside_closed_domain"] = True
        rows.append(desc)
    return {"ok": True, "conditions": rows}


def run_config(cfg: Mapping[str, Any], condition: Condition) -> dict[str, Any]:
    """Resolved per-condition configuration, including the exact generated mixture."""
    out = copy.deepcopy(dict(cfg))
    out["data"]["task"] = condition.task_name
    out["data"]["tasks"][condition.task_name] = {
        "centers": condition.centers,
        "weights": None,
        "cov": "isotropic",
        "sigma": condition.sigma,
        "truncate": False,
    }
    out["experiment"]["kappa_mode"] = "fixed"
    out["experiment"]["kappa"] = float(cfg["phase10"]["kappa"])
    out["sampling"]["epsilon"] = float(cfg["phase10"]["epsilon"])
    out["sampling"]["epsilon_convention"] = "half"
    out["sampling"]["init"] = "data"
    out["sampling"]["anneal"] = True
    out["sampling"]["clamp_to_grid"] = False
    out["metrics"]["hit_radius"] = float(cfg["phase10"]["metrics"]["hit_radius"])
    out["experiment"]["grid_extent"] = [condition.extent]
    return out


def protocol_document(cfg: Mapping[str, Any]) -> dict[str, Any]:
    geometry = [condition.describe() for condition in conditions(cfg)]
    return {
        "phase": 10,
        "question": "does boundary proximity degrade score quality and sampling success?",
        "scientific_config": {
            key: copy.deepcopy(cfg[key])
            for key in ("data", "basis", "rbf", "model", "training", "sampling", "metrics")
        },
        "phase10": copy.deepcopy(cfg["phase10"]),
        "geometry": geometry,
        "spec_files": dict(SPEC_FILES),
    }


def protocol_hash(cfg: Mapping[str, Any], root: str | Path = ".") -> str:
    payload = {"document": protocol_document(cfg), "spec_sha256": spec_hashes(root)}
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()[:16]


def plan_counts(cfg: Mapping[str, Any]) -> dict[str, Any]:
    specs = conditions(cfg)
    return {
        "conditions": len(specs),
        "trainings": sum(len(c.seeds) for c in specs),
        "evaluations": sum(len(c.seeds) for c in specs),
        "per_family": {
            family: {
                "conditions": sum(1 for c in specs if c.family == family),
                "runs": sum(len(c.seeds) for c in specs if c.family == family),
            }
            for family in sorted({c.family for c in specs})
        },
    }


# ---------------------------------------------------------------------------------------
# run layout
# ---------------------------------------------------------------------------------------
def _reuse(path: Path) -> dict[str, Any] | None:
    metrics = path / "metrics.json"
    status = read_json(path / "status.json")
    if metrics.exists() and status.get("status") == "complete":
        payload = read_json(metrics)
        training = payload.get("training")
        if isinstance(training, dict) and training.get("checks_passed"):
            failed = [name for name, ok in training["checks_passed"].items() if not ok]
            if failed:
                raise RuntimeError(f"{path} training checks failed ({failed}); inspect before reuse")
        payload["reused"] = True
        return payload
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"{path} exists but is incomplete; refusing to overwrite evidence")
    return None


def environment(device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    import platform

    return {
        "created_utc": now(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
    }


# ---------------------------------------------------------------------------------------
# score diagnostics
# ---------------------------------------------------------------------------------------
def _model_score(model: torch.nn.Module, x: torch.Tensor, level: int) -> torch.Tensor:
    """``s = -grad E`` at integer ``level`` for a fixed point set, in float64."""
    points = torch.as_tensor(x, dtype=torch.float32).detach().clone().requires_grad_(True)
    levels = torch.full((points.shape[0],), int(level), dtype=torch.long)
    with torch.enable_grad():
        score = model.score(points, levels)
    return score.detach().to(torch.float64)


def _compare(pred: torch.Tensor, ref: torch.Tensor, labels: Sequence[str]) -> dict[str, Any]:
    pred = torch.as_tensor(pred, dtype=torch.float64)
    ref = torch.as_tensor(ref, dtype=torch.float64)
    delta = pred - ref
    mae = delta.norm(dim=1)
    pred_norm = pred.norm(dim=1)
    ref_norm = ref.norm(dim=1)
    cosine = torch.full((pred.shape[0],), float("nan"), dtype=torch.float64)
    usable = (pred_norm > REF_FLOOR) & (ref_norm > REF_FLOOR)
    if usable.any():
        cosine[usable] = (pred[usable] * ref[usable]).sum(dim=1) / (
            pred_norm[usable] * ref_norm[usable]
        )
    relative = torch.full((pred.shape[0],), float("nan"), dtype=torch.float64)
    relative[ref_norm > REF_FLOOR] = mae[ref_norm > REF_FLOOR] / ref_norm[ref_norm > REF_FLOOR]
    rows = []
    for index, label in enumerate(labels):
        rows.append(
            {
                "point": label,
                "pred_norm": float(pred_norm[index]),
                "ref_norm": float(ref_norm[index]),
                "mae": float(mae[index]),
                "cosine": None if not bool(usable[index]) else float(cosine[index]),
                "relative": None if not bool(ref_norm[index] > REF_FLOOR) else float(relative[index]),
            }
        )
    valid_cos = cosine[usable]
    return {
        "points": rows,
        "mean_mae": float(mae.mean()),
        "mean_cosine": None if valid_cos.numel() == 0 else float(valid_cos.mean()),
        "mean_pred_norm": float(pred_norm.mean()),
        "mean_ref_norm": float(ref_norm.mean()),
        "n_points": int(pred.shape[0]),
        "n_cosine_defined": int(valid_cos.numel()),
    }


def _probe_points(
    condition: Condition, cfg: Mapping[str, Any]
) -> tuple[list[tuple[str, float, float, float]], int]:
    """Boundary-normal probe points ``(label, offset, x, y)``, excluding points outside the
    closed domain (``offset`` is the signed displacement along +x from the corner mode)."""
    sigma = float(condition.sigma)
    x0, y0 = condition.nearest_corner
    half = condition.half_extent
    offsets: list[tuple[str, float]] = []
    for value in cfg["phase10"]["probe"]["offsets_sigma"]:
        offsets.append((f"{float(value):+g}sigma", float(value) * sigma))
    for fraction in cfg["phase10"]["probe"]["include_fraction_of_d"]:
        offsets.append((f"{float(fraction):g}d", float(fraction) * condition.d))
    points: list[tuple[str, float, float, float]] = []
    seen: set[float] = set()
    skipped = 0
    for label, offset in offsets:
        key = round(offset, 12)
        if key in seen:
            continue
        seen.add(key)
        x = x0 + offset
        if x > half + 1e-12 or x < -half - 1e-12:
            skipped += 1
            continue
        points.append((label, float(offset), float(min(x, half)), float(y0)))
    return points, skipped


def score_diagnostics(
    model: torch.nn.Module,
    condition: Condition,
    cfg_run: Mapping[str, Any],
    ladder: NoiseLadder,
) -> dict[str, Any]:
    """Centre and boundary-normal score quality against the exact smoothed / exact score."""
    level = ladder.level_for_sigma(float(cfg_run["phase10"]["sigma_level_for_score"]))
    sigma_level = float(ladder.sigmas(dtype=torch.float64)[level].item())
    mixture64 = build_mixture(cfg_run, task=condition.task_name, dtype=torch.float64)
    smoothed = smoothed_mixture(mixture64, sigma_level)

    centers = torch.tensor(condition.centers, dtype=torch.float64)
    labels = [f"({x:g},{y:g})" for x, y in condition.centers]
    model_centers = _model_score(model, centers.float(), level)
    ref_centers = smoothed.score(centers)
    raw_centers = mixture64.score(centers)

    probe_points, skipped = _probe_points(condition, cfg_run)
    probe_tensor = torch.tensor([[x, y] for _, _, x, y in probe_points], dtype=torch.float64)
    probe_labels = [label for label, _, _, _ in probe_points]
    model_probe = _model_score(model, probe_tensor.float(), level)
    ref_probe = smoothed.score(probe_tensor)
    probe_comparison = _compare(model_probe, ref_probe, probe_labels)
    for row, (label, offset, _, _) in zip(probe_comparison["points"], probe_points):
        row["offset"] = float(offset)
        row["offset_sigma"] = float(offset) / float(condition.sigma)
        # Fixed sigma offsets are comparable across conditions; "d/2" and "d" are not.
        row["kind"] = "sigma" if label.endswith("sigma") else "d_fraction"

    return {
        "level": int(level),
        "sigma_level": sigma_level,
        "centers_vs_smoothed": _compare(model_centers, ref_centers, labels),
        "centers_vs_unsmoothed": _compare(model_centers, raw_centers, labels),
        "boundary_probe": {
            "corner": [float(condition.nearest_corner[0]), float(condition.nearest_corner[1])],
            "normal": [1.0, 0.0],
            "skipped_points": int(skipped),
            "points": probe_comparison["points"],
            "mean_mae": float((model_probe - ref_probe).norm(dim=1).mean()),
            "mean_cosine": probe_comparison["mean_cosine"],
            "n_points": len(probe_points),
        },
    }


# ---------------------------------------------------------------------------------------
# training + evaluation
# ---------------------------------------------------------------------------------------
def train_one(
    cfg: Mapping[str, Any],
    condition: Condition,
    seed: int,
    *,
    hashes: Mapping[str, str],
    protocol: str,
    device: torch.device,
    dtype: torch.dtype,
    log: Any = print,
) -> dict[str, Any]:
    directory = Path(cfg["phase10"]["training_dir"]) / f"{condition.key}__s{seed}"
    existing = _reuse(directory)
    if existing is not None:
        return existing

    cfg_run = run_config(cfg, condition)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(
        directory / "status.json",
        {"run_id": directory.name, "status": "running", "updated_utc": now()},
    )
    save_config(cfg_run, directory / "config_resolved.yaml")

    mixture = build_mixture(cfg_run, task=condition.task_name, dtype=dtype)
    ladder = NoiseLadder.from_config(cfg_run["sampling"])
    model = build_model(
        cfg_run,
        extent=condition.extent,
        n_levels=ladder.n_levels,
        dtype=dtype,
        device=device,
        seed=seed,
        kind="spectral",
    ).to(device)
    train_cfg = TrainConfig.from_config(cfg_run)

    log(
        f"  train {condition.family} d/sigma={condition.d_over_sigma:g} seed={seed} "
        f"L={condition.extent:g} spacing={condition.spacing:.4f} params={sum(p.numel() for p in model.parameters())}"
    )
    started = time.perf_counter()
    trainer = Trainer(
        model,
        MixtureBatchStream(mixture, train_cfg.batch_size, seed),
        ladder,
        train_cfg,
        seed,
        probe=None,
        csv_path=directory / "loss.csv",
        checkpoint_path=None,
        logger=lambda message: None,
    )
    summary = trainer.train()
    seconds = time.perf_counter() - started

    checkpoint = directory / "checkpoint_final.pt"
    tmp = checkpoint.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "step": int(summary.end_step),
            "metadata": {
                "family": condition.family,
                "d": condition.d,
                "seed": seed,
                "extent": condition.extent,
                "spacing": condition.spacing,
                "config_hash": config_hash(cfg_run),
                "protocol_hash": protocol,
            },
        },
        tmp,
    )
    import os

    os.replace(tmp, checkpoint)

    checks = {name: bool(value["passed"]) for name, value in summary.checks.items()}
    payload = {
        "phase": 10,
        "kind": "boundary-proximity training",
        "run_id": directory.name,
        "family": condition.family,
        "condition": condition.label,
        "d": condition.d,
        "d_over_sigma": condition.d_over_sigma,
        "extent": condition.extent,
        "spacing": condition.spacing,
        "seed": seed,
        "task_name": condition.task_name,
        "centers": condition.centers,
        "parameter_count": int(summary.param_count),
        "training": {
            "config": train_cfg.describe(),
            "initial_loss": float(summary.initial_loss),
            "min_loss": float(summary.min_loss),
            "final_loss": float(summary.final_loss),
            "seconds": float(seconds),
            "checks": summary.checks,
            "checks_passed": checks,
        },
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": _sha256_file(checkpoint),
            "step": int(summary.end_step),
        },
        "protocol_hash": protocol,
        "spec_hashes": dict(hashes),
        "config_hash": config_hash(cfg_run),
        "environment": environment(device, dtype),
        "reused": False,
    }
    write_json(directory / "metrics.json", payload)
    write_json(
        directory / "status.json",
        {"run_id": directory.name, "status": "complete", "updated_utc": now()},
    )
    if not all(checks.values()):
        raise RuntimeError(f"training checks failed for {directory.name}: {checks}")
    return payload


def evaluate_one(
    cfg: Mapping[str, Any],
    condition: Condition,
    seed: int,
    *,
    hashes: Mapping[str, str],
    protocol: str,
    device: torch.device,
    dtype: torch.dtype,
    log: Any = print,
) -> dict[str, Any]:
    directory = Path(cfg["phase10"]["runs_dir"]) / f"{condition.key}__s{seed}"
    existing = _reuse(directory)
    if existing is not None:
        return existing

    cfg_run = run_config(cfg, condition)
    training_dir = Path(cfg["phase10"]["training_dir"]) / f"{condition.key}__s{seed}"
    checkpoint = training_dir / "checkpoint_final.pt"
    if not checkpoint.exists():
        raise RuntimeError(f"missing checkpoint {checkpoint}")

    directory.mkdir(parents=True, exist_ok=True)
    write_json(
        directory / "status.json",
        {"run_id": directory.name, "status": "running", "updated_utc": now()},
    )
    save_config(cfg_run, directory / "config_resolved.yaml")

    mixture = build_mixture(cfg_run, task=condition.task_name, dtype=dtype)
    ladder = NoiseLadder.from_config(cfg_run["sampling"])
    model = build_model(
        cfg_run,
        extent=condition.extent,
        n_levels=ladder.n_levels,
        dtype=dtype,
        device=device,
        seed=seed,
        kind="spectral",
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()

    sampling_cfg = LangevinConfig.from_config(cfg_run, extent=condition.extent)
    sampler = LangevinSampler(model, ladder, sampling_cfg, seed, dtype=dtype, device=device)
    particles = int(cfg["phase10"]["n_particles"])
    log(
        f"  sample {condition.family} d/sigma={condition.d_over_sigma:g} seed={seed} "
        f"N={particles} eps={sampling_cfg.epsilon:g}"
    )
    started = time.perf_counter()
    result = sampler.run(particles, mixture=mixture)
    wall = time.perf_counter() - started
    write_samples(directory / "samples.npz", result)

    metrics_cfg = cfg["phase10"]["metrics"]
    radius = float(metrics_cfg["hit_radius"])
    hit = hit_report(
        result.final,
        mixture.centers_,
        radius,
        norm=str(metrics_cfg["hit_norm"]),
        inclusive=bool(metrics_cfg["hit_inclusive"]),
        component=result.component,
    )
    escape = escape_report(
        result.final,
        extent=condition.extent,
        absolute_threshold=float(metrics_cfg["escape_thresholds"][0]),
        relative_fraction=float(metrics_cfg["relative_fraction"]),
        norm="linf",
        extra_thresholds=metrics_cfg["escape_thresholds"][1:],
    )
    radii = {
        f"{r:g}": float(
            hit_report(
                result.final,
                mixture.centers_,
                r,
                norm=str(metrics_cfg["hit_norm"]),
                inclusive=bool(metrics_cfg["hit_inclusive"]),
            ).hit_rate
        )
        for r in metrics_cfg["radius_sensitivity"]
    }

    final64 = result.final.to(torch.float64)
    mean = final64.mean(dim=0)
    centered = final64 - mean
    cov = centered.T @ centered / max(final64.shape[0] - 1, 1)
    score_means = torch.tensor([row["score_norm_mean"] for row in result.per_step], dtype=torch.float64)
    displacement = torch.tensor([row["displacement_mean"] for row in result.per_step], dtype=torch.float64)

    payload = {
        "phase": 10,
        "kind": "boundary-proximity evaluation",
        "run_id": directory.name,
        "family": condition.family,
        "condition": condition.label,
        "d": condition.d,
        "d_over_sigma": condition.d_over_sigma,
        "extent": condition.extent,
        "spacing": condition.spacing,
        "task_name": condition.task_name,
        "centers": condition.centers,
        "nearest_corner": list(condition.nearest_corner),
        "seed": int(seed),
        "n_particles": particles,
        "epsilon": float(sampling_cfg.epsilon),
        "kappa": float(cfg["phase10"]["kappa"]),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "wall_seconds": float(wall),
        "finite": bool(torch.isfinite(result.final).all()),
        "hit": hit.as_dict(),
        "escape": escape,
        "radii": radii,
        "diagnostics": {
            "final_mean": [float(v) for v in mean],
            "final_covariance": [[float(v) for v in row] for row in cov],
            "initial_mean": [float(v) for v in result.initial.to(torch.float64).mean(dim=0)],
            "final_norm_mean": float(final64.norm(dim=1).mean()),
            "initial_norm_mean": float(result.initial.to(torch.float64).norm(dim=1).mean()),
            "total_displacement_mean": float((result.final - result.initial).norm(dim=1).mean()),
            "score_norm_mean_over_steps": float(score_means.mean()),
            "displacement_per_step_mean": float(displacement.mean()),
            "outside_domain": escape["outside_domain"]["fraction"],
            "esc_linf_gt2": escape["by_norm"]["linf"]["absolute"]["fraction"],
            "esc_linf_gtL2": escape["by_norm"]["linf"]["relative_to_extent"]["fraction"],
            "esc_l2_gt2": escape["by_norm"]["l2"]["absolute"]["fraction"],
        },
        "score": score_diagnostics(model, condition, cfg_run, ladder),
        "sampler": result.config,
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": _sha256_file(checkpoint),
        },
        "protocol_hash": protocol,
        "spec_hashes": dict(hashes),
        "config_hash": config_hash(cfg_run),
        "environment": environment(device, dtype),
        "reused": False,
    }
    write_json(directory / "metrics.json", payload)
    write_json(
        directory / "status.json",
        {"run_id": directory.name, "status": "complete", "updated_utc": now()},
    )
    if not payload["finite"]:
        raise RuntimeError(f"non-finite samples for {directory.name}")
    return payload


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def load_runs(cfg: Mapping[str, Any], family: str | None = None) -> list[dict[str, Any]]:
    root = Path(cfg["phase10"]["runs_dir"])
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    for path in sorted(p for p in root.iterdir() if p.is_dir()):
        metrics = read_json(path / "metrics.json")
        if not metrics or read_json(path / "status.json").get("status") != "complete":
            continue
        if family is not None and metrics.get("family") != family:
            continue
        rows.append(metrics)
    return rows


def _mean_sd(values: Iterable[float | None]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def aggregate(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, float], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["family"]), float(row["d_over_sigma"])), []).append(row)
    out: list[dict[str, Any]] = []
    for (family, ratio), members in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        out.append(
            {
                "family": family,
                "d_over_sigma": ratio,
                "d": float(members[0]["d"]),
                "extent": float(members[0]["extent"]),
                "spacing": float(members[0]["spacing"]),
                "n": len(members),
                "hit_rate": _mean_sd(m["hit"]["hit_rate"] for m in members),
                "unique_modes": _mean_sd(m["hit"]["unique_modes_reached"] for m in members),
                "esc_linf_gt2": _mean_sd(m["diagnostics"]["esc_linf_gt2"] for m in members),
                "esc_linf_gtL2": _mean_sd(m["diagnostics"]["esc_linf_gtL2"] for m in members),
                "outside_domain": _mean_sd(m["diagnostics"]["outside_domain"] for m in members),
                "center_mae": _mean_sd(m["score"]["centers_vs_smoothed"]["mean_mae"] for m in members),
                "center_cosine": _mean_sd(
                    m["score"]["centers_vs_smoothed"]["mean_cosine"] for m in members
                ),
                "center_pred_norm": _mean_sd(
                    m["score"]["centers_vs_smoothed"]["mean_pred_norm"] for m in members
                ),
                "inward_cosine": _mean_sd(_inward_cosine(m) for m in members),
                "inward_mae": _mean_sd(_inward_mae(m) for m in members),
                "boundary_mae": _mean_sd(_boundary_mae(m) for m in members),
                "boundary_cosine": _mean_sd(_boundary_cosine(m) for m in members),
                "final_norm_mean": _mean_sd(m["diagnostics"]["final_norm_mean"] for m in members),
                "total_displacement": _mean_sd(
                    m["diagnostics"]["total_displacement_mean"] for m in members
                ),
                "displacement_per_step": _mean_sd(
                    m["diagnostics"]["displacement_per_step_mean"] for m in members
                ),
                "score_norm": _mean_sd(m["diagnostics"]["score_norm_mean_over_steps"] for m in members),
            }
        )
    return out


def _boundary_rows(metrics: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Probe rows other than the mode centre itself (inward and outward offsets)."""
    return [
        p for p in metrics["score"]["boundary_probe"]["points"] if abs(float(p["offset"])) > 1e-12
    ]


def _boundary_mae(metrics: Mapping[str, Any]) -> float | None:
    rows = _boundary_rows(metrics)
    if not rows:
        return None
    return float(np.mean([p["mae"] for p in rows]))


def _boundary_cosine(metrics: Mapping[str, Any]) -> float | None:
    rows = [p for p in _boundary_rows(metrics) if p["cosine"] is not None]
    if not rows:
        return None
    return float(np.mean([p["cosine"] for p in rows]))


def _inward_rows(metrics: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Fixed-sigma probe points inside the domain side of the mode (same locations per
    condition relative to the corner mode, so the endpoint is comparable across d)."""
    return [
        p
        for p in metrics["score"]["boundary_probe"]["points"]
        if p.get("kind") == "sigma" and float(p["offset"]) < -1e-12
    ]


def _inward_cosine(metrics: Mapping[str, Any]) -> float | None:
    rows = [p for p in _inward_rows(metrics) if p["cosine"] is not None]
    return None if not rows else float(np.mean([p["cosine"] for p in rows]))


def _inward_mae(metrics: Mapping[str, Any]) -> float | None:
    rows = _inward_rows(metrics)
    return None if not rows else float(np.mean([p["mae"] for p in rows]))


def trends(rows: Sequence[Mapping[str, Any]], aggregate_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Spearman on condition means + OLS on seed-level observations, per family and endpoint."""
    from scipy import stats

    endpoints = {
        "hit_rate": lambda m: float(m["hit"]["hit_rate"]),
        "center_cosine": lambda m: m["score"]["centers_vs_smoothed"]["mean_cosine"],
        "center_mae": lambda m: m["score"]["centers_vs_smoothed"]["mean_mae"],
        "center_pred_norm": lambda m: m["score"]["centers_vs_smoothed"]["mean_pred_norm"],
        "inward_cosine": _inward_cosine,
        "inward_mae": _inward_mae,
        "boundary_mae": _boundary_mae,
        "boundary_cosine": _boundary_cosine,
        "esc_linf_gt2": lambda m: m["diagnostics"]["esc_linf_gt2"],
        "outside_domain": lambda m: m["diagnostics"]["outside_domain"],
    }
    out: dict[str, Any] = {}
    for family in sorted({str(row["family"]) for row in rows}):
        family_rows = [row for row in rows if str(row["family"]) == family]
        family_aggs = [row for row in aggregate_rows if row["family"] == family]
        out[family] = {}
        for name, fn in endpoints.items():
            x_means, y_means = [], []
            for agg in family_aggs:
                value = _aggregate_value(agg, name)
                if value is None:
                    continue
                x_means.append(float(agg["d_over_sigma"]))
                y_means.append(float(value))
            spearman = None
            if len(x_means) >= 3:
                rho = stats.spearmanr(x_means, y_means)
                spearman = {"rho": float(rho.statistic), "p": float(rho.pvalue), "n_conditions": len(x_means)}
            xs, ys = [], []
            for row in family_rows:
                value = fn(row)
                if value is None:
                    continue
                xs.append(float(row["d_over_sigma"]))
                ys.append(float(value))
            regression = None
            if len(xs) >= 3 and np.std(ys) > 0:
                fit = stats.linregress(xs, ys)
                regression = {
                    "slope_per_sigma_unit": float(fit.slope),
                    "intercept": float(fit.intercept),
                    "r_squared": float(fit.rvalue**2),
                    "p": float(fit.pvalue),
                    "stderr": float(fit.stderr),
                    "n_observations": len(xs),
                }
            out[family][name] = {
                "condition_means": [{"d_over_sigma": x, "value": y} for x, y in zip(x_means, y_means)],
                "spearman": spearman,
                "ols": regression,
            }
    return out


def _aggregate_value(agg: Mapping[str, Any], name: str) -> float | None:
    key = {
        "hit_rate": "hit_rate",
        "center_cosine": "center_cosine",
        "center_mae": "center_mae",
        "center_pred_norm": "center_pred_norm",
        "inward_cosine": "inward_cosine",
        "inward_mae": "inward_mae",
        "boundary_mae": "boundary_mae",
        "boundary_cosine": "boundary_cosine",
        "esc_linf_gt2": "esc_linf_gt2",
        "outside_domain": "outside_domain",
    }[name]
    entry = agg.get(key, {})
    return None if not entry.get("n") else float(entry["mean"])


def write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> Path:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def plot_all(cfg: Mapping[str, Any], aggregate_rows: Sequence[Mapping[str, Any]]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(cfg["phase10"]["plots_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {"translate": "C0", "scaled": "C1"}
    labels = {"translate": "L=6, spacing fixed (translation)",
              "scaled": "L=4, spacing 2-d (coarse guard)"}
    specs = [
        ("hit_rate", "hit rate (r=0.30)", "plot1_hit_vs_boundary.png"),
        ("center_cosine", "centre score cosine", "plot2_center_cosine.png"),
        ("center_mae", "centre score MAE", "plot3_center_mae.png"),
        ("boundary_mae", "boundary-normal score MAE", "plot4_boundary_mae.png"),
        ("esc_linf_gt2", "escape |h|>2 (linf)", "plot5_escape.png"),
    ]
    written: list[str] = []
    for key, ylabel, filename in specs:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for family in ("translate", "scaled"):
            entries = [row for row in aggregate_rows if row["family"] == family]
            xs, ys, es = [], [], []
            for row in entries:
                entry = row.get(key, {})
                if not entry.get("n"):
                    continue
                xs.append(float(row["d_over_sigma"]))
                ys.append(float(entry["mean"]))
                es.append(float(entry["sd"]))
            if xs:
                ax.errorbar(
                    xs, ys, yerr=es, marker="o", capsize=3, color=colors[family],
                    label=labels[family],
                )
        ax.set_xlabel(r"$d_{\mathrm{boundary}}/\sigma$")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs boundary proximity")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.text(0.01, 0.01, "Control A: d=0; Control B: d=4σ", transform=ax.transAxes, fontsize=7)
        fig.tight_layout()
        path = out_dir / filename
        fig.savefig(path, dpi=140)
        plt.close(fig)
        written.append(str(path))
    return written


def analyse(cfg: Mapping[str, Any], *, hashes: Mapping[str, str] | None = None, protocol: str | None = None) -> dict[str, Any]:
    hashes = dict(hashes or spec_hashes())
    protocol = protocol or protocol_hash(cfg)
    rows = load_runs(cfg)
    aggs = aggregate(rows)
    trend = trends(rows, aggs)
    table_dir = Path(cfg["phase10"]["tables_dir"])
    table_dir.mkdir(parents=True, exist_ok=True)

    run_fields = [
        "family", "condition", "d", "d_over_sigma", "extent", "spacing", "seed", "n_particles",
        "hit_rate", "n_hits", "unique_modes", "esc_linf_gt2", "esc_linf_gtL2", "esc_l2_gt2",
        "outside_domain", "center_mae", "center_cosine", "center_pred_norm", "inward_mae",
        "inward_cosine", "boundary_mae",
        "final_norm_mean", "total_displacement_mean", "score_norm_mean_over_steps",
        "displacement_per_step_mean", "config_hash", "protocol_hash", "run_id",
    ]
    run_rows = []
    for row in rows:
        run_rows.append(
            {
                "family": row["family"], "condition": row["condition"], "d": row["d"],
                "d_over_sigma": row["d_over_sigma"], "extent": row["extent"],
                "spacing": row["spacing"], "seed": row["seed"], "n_particles": row["n_particles"],
                "hit_rate": row["hit"]["hit_rate"], "n_hits": row["hit"]["n_hits"],
                "unique_modes": row["hit"]["unique_modes_reached"],
                "esc_linf_gt2": row["diagnostics"]["esc_linf_gt2"],
                "esc_linf_gtL2": row["diagnostics"]["esc_linf_gtL2"],
                "esc_l2_gt2": row["diagnostics"]["esc_l2_gt2"],
                "outside_domain": row["diagnostics"]["outside_domain"],
                "center_mae": row["score"]["centers_vs_smoothed"]["mean_mae"],
                "center_cosine": row["score"]["centers_vs_smoothed"]["mean_cosine"],
                "center_pred_norm": row["score"]["centers_vs_smoothed"]["mean_pred_norm"],
                "inward_mae": _inward_mae(row),
                "inward_cosine": _inward_cosine(row),
                "boundary_mae": _boundary_mae(row),
                "final_norm_mean": row["diagnostics"]["final_norm_mean"],
                "total_displacement_mean": row["diagnostics"]["total_displacement_mean"],
                "score_norm_mean_over_steps": row["diagnostics"]["score_norm_mean_over_steps"],
                "displacement_per_step_mean": row["diagnostics"]["displacement_per_step_mean"],
                "config_hash": row["config_hash"], "protocol_hash": row["protocol_hash"],
                "run_id": row["run_id"],
            }
        )
    write_csv(table_dir / "runs.csv", run_rows, run_fields)

    agg_fields = [
        "family", "d_over_sigma", "d", "extent", "spacing", "n", "hit_rate", "esc_linf_gt2",
        "esc_linf_gtL2", "outside_domain", "center_mae", "center_cosine", "center_pred_norm",
        "inward_mae", "inward_cosine", "boundary_mae", "boundary_cosine", "final_norm_mean",
        "total_displacement",
        "displacement_per_step", "score_norm",
    ]
    agg_rows = []
    for row in aggs:
        flat = {key: row[key] for key in ("family", "d_over_sigma", "d", "extent", "spacing", "n")}
        for key in agg_fields[6:]:
            entry = row.get(key, {})
            flat[key] = entry.get("mean")
        agg_rows.append(flat)
    write_csv(table_dir / "conditions.csv", agg_rows, agg_fields)

    radius_rows = []
    for row in rows:
        for radius, value in row["radii"].items():
            radius_rows.append(
                {
                    "family": row["family"], "d_over_sigma": row["d_over_sigma"],
                    "seed": row["seed"], "radius": float(radius), "hit_rate": value,
                    "extent": row["extent"], "spacing": row["spacing"],
                }
            )
    write_csv(table_dir / "radius_grid.csv", radius_rows,
              ["family", "d_over_sigma", "extent", "spacing", "seed", "radius", "hit_rate"])

    offset_rows = []
    for row in rows:
        for point in row["score"]["boundary_probe"]["points"]:
            offset_rows.append(
                {
                    "family": row["family"],
                    "d_over_sigma": row["d_over_sigma"],
                    "extent": row["extent"],
                    "seed": row["seed"],
                    "point": point["point"],
                    "kind": point["kind"],
                    "offset_sigma": point["offset_sigma"],
                    "mae": point["mae"],
                    "relative": point["relative"],
                    "cosine": point["cosine"],
                    "pred_norm": point["pred_norm"],
                    "ref_norm": point["ref_norm"],
                }
            )
    write_csv(
        table_dir / "probe_offsets.csv",
        offset_rows,
        ["family", "d_over_sigma", "extent", "seed", "point", "kind", "offset_sigma", "mae",
         "relative", "cosine", "pred_norm", "ref_norm"],
    )

    plots = plot_all(cfg, aggs)

    controls = {}
    for family in ("translate", "scaled"):
        a = next((x for x in aggs if x["family"] == family and x["d_over_sigma"] == 0.0), None)
        b = next((x for x in aggs if x["family"] == family and x["d_over_sigma"] == 4.0), None)
        controls[family] = {
            "control_A_d0": a["hit_rate"] if a else None,
            "control_B_d4": b["hit_rate"] if b else None,
            "control_A_center_cosine": a["center_cosine"] if a else None,
            "control_B_center_cosine": b["center_cosine"] if b else None,
        }

    summary = {
        "phase": 10,
        "generated_utc": now(),
        "kind": "boundary-proximity mechanism experiment",
        "protocol_hash": protocol,
        "config_hash": config_hash(cfg),
        "spec_hashes": hashes,
        "n_runs": len(rows),
        "plan": plan_counts(cfg),
        "conditions": [condition.describe() for condition in conditions(cfg)],
        "aggregates": aggs,
        "trends": trend,
        "controls": controls,
        "plots": plots,
    }
    write_json(Path(cfg["phase10"]["results_dir"]) / "summary.json", summary)
    return summary
