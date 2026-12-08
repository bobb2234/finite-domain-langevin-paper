"""Phase 11 — dimensionless boundary-layer validation.

Executes the frozen protocol in ``docs/PHASE11_PROTOCOL.md``. The validated model, basis, RBF,
DSM objective, optimizer, training schedule, sampler, metrics, seeds and score convention are
reused unchanged from Phase 8/10. Only geometry, sigma and additional *measurements* are new.

Four geometry families produce overlapping values of rho = d/sigma while changing extent L,
absolute distance d, lattice spacing, global translation and Gaussian width sigma:

* A — fixed target (axis [-2,0,2], sigma .15), varying L = 4 + 2d;
* B — fixed L=6 and spacing 2, translated lattice (extends Phase 10 Family T);
* C — whole geometry scaled by q=sigma/0.15 (L=6q, spacing=2q), sigma in {.10,.20,.30};
* D — fixed L=6, centred lattice with spacing s = 3-d (secondary compression control).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from scipy import stats
from scipy.optimize import curve_fit
from scipy.special import ndtr

from src.config import canonical_json, config_hash, save_config
from src.data.datasets import MixtureBatchStream
from src.experiment.phase10 import _compare, _model_score, _reuse
from src.experiment.phase8 import read_json, write_json
from src.metrics import escape_report, hit_report
from src.sampling import LangevinConfig, LangevinSampler, write_samples
from src.training.protocol import build_mixture, build_model
from src.training.score_matching import NoiseLadder, smoothed_mixture
from src.training.trainer import TrainConfig, Trainer

SPEC_FILES = {
    "protocol_phase11": "docs/PHASE11_PROTOCOL.md",
    "protocol_phase10": "docs/PHASE10_PROTOCOL.md",
    "metric": "docs/METRIC_SPEC.md",
    "sampling": "docs/SAMPLING_SPEC.md",
    "training": "docs/TRAINING_SPEC.md",
    "assumptions": "ASSUMPTIONS.md",
}
CODE_FILES = (
    "configs/phase11.yaml",
    "src/experiment/phase11.py",
    "scripts/08_phase11.py",
)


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


def code_hashes(root: str | Path = ".") -> dict[str, str]:
    root = Path(root)
    return {rel: _sha256_file(root / rel) for rel in CODE_FILES if (root / rel).exists()}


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


def _label(value: float) -> str:
    return f"{float(value):g}".replace(".", "p").replace("-", "m")


# ---------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Condition:
    """One frozen geometry configuration; all nine modes are a coherent 3x3 lattice."""

    family: str
    rho: float
    d: float
    sigma: float
    extent: float
    spacing: float
    layout: str
    axis: tuple[float, ...]
    seeds: tuple[int, ...]
    sigma_label: str = ""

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
        base = f"phase11_{self.family}_rho{_label(self.rho)}"
        return f"{base}_{self.sigma_label}" if self.sigma_label else base

    @property
    def key(self) -> str:
        base = f"{self.family}__r{_label(self.rho)}"
        return f"{base}__{self.sigma_label}" if self.sigma_label else base

    def describe(self) -> dict[str, Any]:
        payload = {
            "family": self.family,
            "layout": self.layout,
            "rho": float(self.rho),
            "d": float(self.d),
            "sigma": float(self.sigma),
            "extent": float(self.extent),
            "half_extent": float(self.half_extent),
            "spacing": float(self.spacing),
            "axis": list(self.axis),
            "centers": self.centers,
            "nearest_corner": list(self.nearest_corner),
            "n_modes": 9,
            "weights": "uniform",
            "covariance": "isotropic, untruncated",
            "seeds": list(self.seeds),
            "task_name": self.task_name,
            "key": self.key,
            "analytic_mass": analytic_mass(self),
        }
        if self.sigma_label:
            payload["sigma_label"] = self.sigma_label
        return payload


def analytic_mass(condition: Condition) -> dict[str, Any]:
    """Exact mixture mass outside [-L/2,L/2]^2, from the normal CDF (Mechanism A)."""
    half = condition.half_extent
    sigma = float(condition.sigma)
    inside: list[float] = []
    contacts: list[int] = []
    for cx, cy in condition.centers:
        px = float(ndtr((half - cx) / sigma) - ndtr((-half - cx) / sigma))
        py = float(ndtr((half - cy) / sigma) - ndtr((-half - cy) / sigma))
        inside.append(px * py)
        contacts.append(
            int(abs(abs(cx) - half) <= 1e-9) + int(abs(abs(cy) - half) <= 1e-9)
        )
    mass_in = float(np.mean(inside))
    return {
        "mass_in": mass_in,
        "mass_out": 1.0 - mass_in,
        "per_component_mass_in": inside,
        "wall_contacts_per_component": contacts,
        "n_components_touching_wall": int(sum(c > 0 for c in contacts)),
        "n_wall_contacts": int(sum(contacts)),
        "definition": (
            "1 - (1/9) sum_k [Phi((L/2-mu_kx)/sigma)-Phi((-L/2-mu_kx)/sigma)] "
            "* [same for y]; exact for untruncated isotropic components"
        ),
    }


def _seeds_for(cfg: Mapping[str, Any], rho: float, *, secondary: bool = False) -> tuple[int, ...]:
    phase = cfg["phase11"]
    core = {float(v) for v in phase["core_rho"]}
    if secondary or float(rho) not in core:
        return tuple(int(s) for s in phase["seeds_secondary"])
    return tuple(int(s) for s in phase["seeds_core"])


def conditions(cfg: Mapping[str, Any]) -> list[Condition]:
    """Generate the 27 frozen configurations in a fixed order."""
    phase = cfg["phase11"]
    families = phase["families"]
    out: list[Condition] = []

    # A: fixed target, varying domain extent.
    body = families["A_varying_L"]
    sigma = float(body["sigma"])
    spacing = float(body["spacing"])
    axis = (round(-spacing, 12), 0.0, round(spacing, 12))
    for ratio in phase["rho_values"]:
        rho = float(ratio)
        d = rho * sigma
        out.append(
            Condition(
                family="A_varying_L", rho=rho, d=d, sigma=sigma,
                extent=2.0 * (spacing + d), spacing=spacing, layout="centred",
                axis=axis, seeds=_seeds_for(cfg, rho),
            )
        )

    # B: fixed L=6, spacing 2, translated lattice.
    body = families["B_translate"]
    sigma = float(body["sigma"])
    extent = float(body["extent"])
    spacing = float(body["spacing"])
    base = tuple(float(v) for v in body["core_offset"])
    for ratio in phase["rho_values"]:
        rho = float(ratio)
        d = rho * sigma
        out.append(
            Condition(
                family="B_translate", rho=rho, d=d, sigma=sigma, extent=extent,
                spacing=spacing, layout="translated",
                axis=tuple(round(v - d, 12) for v in base),
                seeds=_seeds_for(cfg, rho),
            )
        )

    # C: vary sigma by scaling the whole geometry with q = sigma/baseline_sigma.
    # This keeps L/sigma and spacing/sigma fixed across scales so that rho is the only
    # dimensionless boundary variable by construction. A pre-execution geometry check
    # showed that fixed-L sigma=0.30, rho=4 would place the lattice closer to the opposite
    # wall than to the intended wall; the scaled design removes that confound.
    body = families["C_vary_sigma"]
    base_extent = float(body["baseline_extent"])
    base_spacing = float(body["baseline_spacing"])
    base_sigma = float(body["baseline_sigma"])
    base = tuple(float(v) for v in body["baseline_offset"])
    for raw_sigma in body["sigmas"]:
        sigma = float(raw_sigma)
        q = sigma / base_sigma
        extent = base_extent * q
        spacing = base_spacing * q
        sigma_label = f"s{int(round(sigma * 100.0)):03d}"
        for ratio in body["rhos"]:
            rho = float(ratio)
            d = rho * sigma
            out.append(
                Condition(
                    family="C_vary_sigma", rho=rho, d=d, sigma=sigma, extent=extent,
                    spacing=spacing, layout="translated",
                    axis=tuple(round(q * v - d, 12) for v in base),
                    seeds=_seeds_for(cfg, rho, secondary=True), sigma_label=sigma_label,
                )
            )

    # D: centred, spacing co-varies with d; explicit secondary compression control.
    body = families["D_vary_spacing"]
    sigma = float(body["sigma"])
    half = float(body["half_extent"])
    for ratio in phase["rho_values"]:
        rho = float(ratio)
        d = rho * sigma
        spacing = round(half - d, 12)
        out.append(
            Condition(
                family="D_vary_spacing", rho=rho, d=d, sigma=sigma, extent=2.0 * half,
                spacing=spacing, layout="centred_compressed",
                axis=(round(-spacing, 12), 0.0, round(spacing, 12)),
                seeds=_seeds_for(cfg, rho, secondary=True),
            )
        )
    return out


def verify_geometry(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse to run unless every generated geometry matches the frozen protocol."""
    rows: list[dict[str, Any]] = []
    for condition in conditions(cfg):
        desc = condition.describe()
        achieved = min(
            condition.half_extent - max(abs(cx), abs(cy)) for cx, cy in condition.centers
        )
        if abs(achieved - condition.d) > 1e-9:
            raise RuntimeError(
                f"{condition.key}: achieved boundary distance {achieved} != requested {condition.d}"
            )
        if abs(float(condition.d) / float(condition.sigma) - float(condition.rho)) > 1e-9:
            raise RuntimeError(f"{condition.key}: d/sigma does not equal rho")
        for x, y in condition.centers:
            if abs(x) > condition.half_extent + 1e-12 or abs(y) > condition.half_extent + 1e-12:
                raise RuntimeError(f"{condition.key}: centre ({x},{y}) outside closed domain")
        gaps = np.diff(np.asarray(condition.axis, dtype=float))
        if not np.allclose(gaps, condition.spacing, atol=1e-12, rtol=0.0):
            raise RuntimeError(f"{condition.key}: non-uniform lattice spacing {gaps}")
        if condition.family == "A_varying_L":
            if abs(condition.extent - (4.0 + 2.0 * condition.d)) > 1e-12:
                raise RuntimeError(f"{condition.key}: extent formula mismatch")
        elif condition.family == "D_vary_spacing":
            if abs(condition.spacing - (3.0 - condition.d)) > 1e-12:
                raise RuntimeError(f"{condition.key}: spacing formula mismatch")
        elif condition.family == "B_translate":
            if abs(condition.extent - 6.0) > 1e-12 or abs(condition.spacing - 2.0) > 1e-12:
                raise RuntimeError(f"{condition.key}: B must keep L=6 and spacing=2")
        elif condition.family == "C_vary_sigma":
            body = cfg["phase11"]["families"]["C_vary_sigma"]
            q = condition.sigma / float(body["baseline_sigma"])
            if abs(condition.extent - float(body["baseline_extent"]) * q) > 1e-12:
                raise RuntimeError(f"{condition.key}: C extent must scale with sigma")
            if abs(condition.spacing - float(body["baseline_spacing"]) * q) > 1e-12:
                raise RuntimeError(f"{condition.key}: C spacing must scale with sigma")
        mass = float(desc["analytic_mass"]["mass_out"])
        if not (0.0 <= mass < 1.0):
            raise RuntimeError(f"{condition.key}: invalid analytic mass {mass}")
        desc["achieved_min_distance"] = float(achieved)
        desc["achieved_rho"] = float(achieved / condition.sigma)
        desc["all_inside_closed_domain"] = True
        rows.append(desc)
    return {"ok": True, "conditions": rows}


def run_config(cfg: Mapping[str, Any], condition: Condition) -> dict[str, Any]:
    """Resolved per-condition configuration; no training/sampler settings are changed."""
    out = copy.deepcopy(dict(cfg))
    out["data"]["task"] = condition.task_name
    out["data"]["tasks"][condition.task_name] = {
        "centers": condition.centers,
        "weights": None,
        "cov": "isotropic",
        "sigma": float(condition.sigma),
        "truncate": False,
    }
    out["experiment"]["kappa_mode"] = "fixed"
    out["experiment"]["kappa"] = float(cfg["phase11"]["kappa"])
    out["sampling"]["epsilon"] = float(cfg["phase11"]["epsilon"])
    out["sampling"]["epsilon_convention"] = "half"
    out["sampling"]["init"] = "data"
    out["sampling"]["anneal"] = True
    out["sampling"]["clamp_to_grid"] = False
    out["metrics"]["hit_radius"] = float(cfg["phase11"]["hit_radius"])
    out["experiment"]["grid_extent"] = [float(condition.extent)]
    return out


def protocol_document(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "phase": 11,
        "question": (
            "does rho = d/sigma predict boundary-induced degradation across changed extent, "
            "distance, spacing, translation and sigma?"
        ),
        "scientific_config": {
            key: copy.deepcopy(cfg[key])
            for key in ("data", "basis", "rbf", "model", "training", "sampling", "metrics")
        },
        "phase11": copy.deepcopy(cfg["phase11"]),
        "geometry": [condition.describe() for condition in conditions(cfg)],
        "spec_files": dict(SPEC_FILES),
        "code_files": list(CODE_FILES),
        "frozen_rules": {
            "score_reference": "ladder level nearest each condition's target sigma",
            "boundary_probes": "0.25/0.5/1/2 sigma inward from nearest corner along +x",
            "primary_hit_radius": 0.30,
            "seeds": "core 42..51 at rho in {0,1,2,4}; 42..46 otherwise",
        },
    }


def protocol_hash(cfg: Mapping[str, Any], root: str | Path = ".") -> str:
    payload = {
        "document": protocol_document(cfg),
        "spec_sha256": spec_hashes(root),
        "code_sha256": code_hashes(root),
    }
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
# score diagnostics
# ---------------------------------------------------------------------------------------
def _mean_or_none(values: Iterable[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else None


def _probe_points(condition: Condition, cfg: Mapping[str, Any]) -> tuple[list[tuple[str, float, float, float, str]], int]:
    """Fixed-sigma probe points (label, offset, x, y, kind); out-of-domain points are skipped."""
    probe = cfg["phase11"]["probe"]
    sigma = float(condition.sigma)
    x0, y0 = condition.nearest_corner
    half = condition.half_extent
    offsets: list[tuple[str, float, str]] = []
    for value in probe["inward_offsets_sigma"]:
        value = float(value)
        offsets.append((f"-{value:g}sigma", -value * sigma, "inward_fixed_sigma"))
    for value in probe["outward_offsets_sigma"]:
        value = float(value)
        offsets.append((f"+{value:g}sigma", value * sigma, "outward_fixed_sigma"))
    points: list[tuple[str, float, float, float, str]] = []
    seen: set[float] = set()
    skipped = 0
    for label, offset, kind in offsets:
        key = round(offset, 12)
        if key in seen:
            continue
        seen.add(key)
        x = x0 + offset
        if x > half + 1e-12 or x < -half - 1e-12:
            skipped += 1
            continue
        points.append((label, float(offset), float(min(x, half)), float(y0), kind))
    return points, skipped


def score_diagnostics(
    model: torch.nn.Module,
    condition: Condition,
    cfg_run: Mapping[str, Any],
    ladder: NoiseLadder,
) -> dict[str, Any]:
    """Exact-score comparisons at centres, fixed-sigma boundary probes and a domain grid."""
    level = ladder.level_for_sigma(float(condition.sigma))
    sigma_level = float(ladder.sigmas(dtype=torch.float64)[level])
    mixture64 = build_mixture(cfg_run, task=condition.task_name, dtype=torch.float64)
    smoothed = smoothed_mixture(mixture64, sigma_level)

    centers = torch.tensor(condition.centers, dtype=torch.float64)
    center_labels = [f"({x:g},{y:g})" for x, y in condition.centers]
    model_centers = _model_score(model, centers.float(), level)
    ref_centers = smoothed.score(centers)
    raw_centers = mixture64.score(centers)
    center_cmp = _compare(model_centers, ref_centers, center_labels)
    center_raw_cmp = _compare(model_centers, raw_centers, center_labels)

    probe_points, skipped = _probe_points(condition, cfg_run)
    probe_tensor = torch.tensor([[x, y] for _, _, x, y, _ in probe_points], dtype=torch.float64)
    model_probe = _model_score(model, probe_tensor.float(), level)
    ref_probe = smoothed.score(probe_tensor)
    probe_cmp = _compare(model_probe, ref_probe, [p[0] for p in probe_points])
    probe_rows: list[dict[str, Any]] = []
    for row, (label, offset, _, _, kind) in zip(probe_cmp["points"], probe_points):
        row.update(
            {
                "offset": float(offset),
                "offset_sigma": float(offset) / float(condition.sigma),
                "kind": kind,
            }
        )
        probe_rows.append(row)

    inward = [p for p in probe_rows if p["kind"] == "inward_fixed_sigma"]
    outward = [p for p in probe_rows if p["kind"] == "outward_fixed_sigma"]
    grid_n = int(cfg_run["phase11"]["probe"]["grid_n"])
    half = condition.half_extent
    axis = torch.linspace(-half, half, grid_n, dtype=torch.float64)
    gx, gy = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    model_grid = _model_score(model, grid.float(), level)
    ref_grid = smoothed.score(grid)
    grid_cmp = _compare(model_grid, ref_grid, [f"g{i}" for i in range(grid.shape[0])])
    grid_relative = _mean_or_none(p["relative"] for p in grid_cmp["points"])

    summary = {
        "inward_cosine": _mean_or_none(p["cosine"] for p in inward),
        "inward_relative": _mean_or_none(p["relative"] for p in inward),
        "inward_mae": _mean_or_none(p["mae"] for p in inward),
        "inward_mae_norm": None if not inward else float(np.mean([p["mae"] for p in inward]) * condition.sigma),
        "outward_cosine": _mean_or_none(p["cosine"] for p in outward),
        "outward_relative": _mean_or_none(p["relative"] for p in outward),
        "boundary_mae_norm": float(probe_cmp["mean_mae"] * condition.sigma) if probe_rows else None,
        "n_inward_points": len(inward),
        "n_outward_points": len(outward),
    }
    return {
        "level": int(level),
        "reference_sigma": sigma_level,
        "reference_definition": "exact smoothed mixture at ladder level nearest target sigma",
        "centers_vs_smoothed": center_cmp,
        "centers_vs_unsmoothed": center_raw_cmp,
        "boundary_probe": {
            "corner": [float(v) for v in condition.nearest_corner],
            "normal": [1.0, 0.0],
            "normal_direction": "towards the nearest +x boundary",
            "skipped_points": int(skipped),
            "points": probe_rows,
            "summary": summary,
        },
        "grid": {
            "n_points": int(grid.shape[0]),
            "mean_mae": float(grid_cmp["mean_mae"]),
            "mean_mae_norm": float(grid_cmp["mean_mae"] * condition.sigma),
            "mean_relative": grid_relative,
            "mean_cosine": grid_cmp["mean_cosine"],
            "n_cosine_defined": int(grid_cmp["n_cosine_defined"]),
        },
    }


# ---------------------------------------------------------------------------------------
# training and evaluation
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
    directory = Path(cfg["phase11"]["training_dir"]) / f"{condition.key}__s{seed}"
    existing = _reuse(directory)
    if existing is not None:
        return existing

    cfg_run = run_config(cfg, condition)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "status.json", {"run_id": directory.name, "status": "running", "updated_utc": now()})
    save_config(cfg_run, directory / "config_resolved.yaml")

    mixture = build_mixture(cfg_run, task=condition.task_name, dtype=dtype)
    ladder = NoiseLadder.from_config(cfg_run["sampling"])
    model = build_model(
        cfg_run, extent=condition.extent, n_levels=ladder.n_levels, dtype=dtype,
        device=device, seed=seed, kind="spectral",
    ).to(device)
    train_cfg = TrainConfig.from_config(cfg_run)
    log(
        f"  train {condition.family} rho={condition.rho:g} sigma={condition.sigma:g} seed={seed} "
        f"L={condition.extent:g} spacing={condition.spacing:.4f} "
        f"params={sum(p.numel() for p in model.parameters())}"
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
                "rho": condition.rho,
                "d": condition.d,
                "sigma": condition.sigma,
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
        "phase": 11,
        "kind": "dimensionless-boundary training",
        "run_id": directory.name,
        "condition": condition.describe(),
        "seed": int(seed),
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
        "checkpoint": {"path": str(checkpoint), "sha256": _sha256_file(checkpoint), "step": int(summary.end_step)},
        "protocol_hash": protocol,
        "spec_hashes": {k: v for k, v in hashes.items() if k != "code"},
        "code_hashes": dict(hashes.get("code", {})),
        "config_hash": config_hash(cfg_run),
        "environment": environment(device, dtype),
        "reused": False,
    }
    write_json(directory / "metrics.json", payload)
    write_json(directory / "status.json", {"run_id": directory.name, "status": "complete", "updated_utc": now()})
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
    directory = Path(cfg["phase11"]["runs_dir"]) / f"{condition.key}__s{seed}"
    existing = _reuse(directory)
    if existing is not None:
        return existing

    cfg_run = run_config(cfg, condition)
    checkpoint = Path(cfg["phase11"]["training_dir"]) / f"{condition.key}__s{seed}" / "checkpoint_final.pt"
    if not checkpoint.exists():
        raise RuntimeError(f"missing checkpoint {checkpoint}")
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "status.json", {"run_id": directory.name, "status": "running", "updated_utc": now()})
    save_config(cfg_run, directory / "config_resolved.yaml")

    mixture = build_mixture(cfg_run, task=condition.task_name, dtype=dtype)
    ladder = NoiseLadder.from_config(cfg_run["sampling"])
    model = build_model(
        cfg_run, extent=condition.extent, n_levels=ladder.n_levels, dtype=dtype,
        device=device, seed=seed, kind="spectral",
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()

    sampling_cfg = LangevinConfig.from_config(cfg_run, extent=condition.extent)
    sampler = LangevinSampler(model, ladder, sampling_cfg, seed, dtype=dtype, device=device)
    particles = int(cfg["phase11"]["n_particles"])
    log(f"  sample {condition.family} rho={condition.rho:g} sigma={condition.sigma:g} seed={seed} N={particles}")
    started = time.perf_counter()
    result = sampler.run(particles, mixture=mixture)
    wall = time.perf_counter() - started
    write_samples(directory / "samples.npz", result)

    metrics_cfg = cfg["phase11"]
    radius = float(metrics_cfg["hit_radius"])
    hit = hit_report(
        result.final, mixture.centers_, radius,
        norm=str(metrics_cfg["hit_norm"]), inclusive=bool(metrics_cfg["hit_inclusive"]),
        component=result.component,
    )
    escape = escape_report(
        result.final, extent=condition.extent,
        absolute_threshold=float(metrics_cfg["escape_thresholds"][0]),
        relative_fraction=float(metrics_cfg["relative_fraction"]),
        norm="linf", extra_thresholds=metrics_cfg["escape_thresholds"][1:],
    )
    radii = {}
    for multiplier in metrics_cfg["radii_in_sigma"]:
        value = float(multiplier)
        radii[f"r{_label(value)}sigma"] = float(
            hit_report(
                result.final, mixture.centers_, value * condition.sigma,
                norm=str(metrics_cfg["hit_norm"]), inclusive=bool(metrics_cfg["hit_inclusive"]),
            ).hit_rate
        )

    final64 = result.final.to(torch.float64)
    mean = final64.mean(dim=0)
    centered = final64 - mean
    cov = centered.T @ centered / max(final64.shape[0] - 1, 1)
    score_means = torch.tensor([row["score_norm_mean"] for row in result.per_step], dtype=torch.float64)
    displacement = torch.tensor([row["displacement_mean"] for row in result.per_step], dtype=torch.float64)

    payload = {
        "phase": 11,
        "kind": "dimensionless-boundary evaluation",
        "run_id": directory.name,
        "condition": condition.describe(),
        "seed": int(seed),
        "n_particles": particles,
        "epsilon": float(sampling_cfg.epsilon),
        "kappa": float(cfg_run["experiment"]["kappa"]),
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
        "checkpoint": {"path": str(checkpoint), "sha256": _sha256_file(checkpoint)},
        "protocol_hash": protocol,
        "spec_hashes": {k: v for k, v in hashes.items() if k != "code"},
        "code_hashes": dict(hashes.get("code", {})),
        "config_hash": config_hash(cfg_run),
        "environment": environment(device, dtype),
        "reused": False,
    }
    write_json(directory / "metrics.json", payload)
    write_json(directory / "status.json", {"run_id": directory.name, "status": "complete", "updated_utc": now()})
    if not payload["finite"]:
        raise RuntimeError(f"non-finite samples for {directory.name}")
    return payload


# ---------------------------------------------------------------------------------------
# analysis helpers
# ---------------------------------------------------------------------------------------
ENDPOINTS: dict[str, Any] = {
    "hit_rate": lambda m: m["hit"]["hit_rate"],
    "hit_2sigma": lambda m: m["radii"].get("r2sigma"),
    "outside_domain": lambda m: m["diagnostics"]["outside_domain"],
    "esc_linf_gt2": lambda m: m["diagnostics"]["esc_linf_gt2"],
    "esc_l2_gt2": lambda m: m["diagnostics"]["esc_l2_gt2"],
    "probe_inward_cosine": lambda m: m["score"]["boundary_probe"]["summary"]["inward_cosine"],
    "probe_inward_relative": lambda m: m["score"]["boundary_probe"]["summary"]["inward_relative"],
    "probe_inward_mae_norm": lambda m: m["score"]["boundary_probe"]["summary"]["inward_mae_norm"],
    "boundary_mae_norm": lambda m: m["score"]["boundary_probe"]["summary"]["boundary_mae_norm"],
    "grid_mae_norm": lambda m: m["score"]["grid"]["mean_mae_norm"],
    "grid_relative": lambda m: m["score"]["grid"]["mean_relative"],
    "center_mae": lambda m: m["score"]["centers_vs_smoothed"]["mean_mae"],
    "analytic_mass_out": lambda m: m["condition"]["analytic_mass"]["mass_out"],
}
AGG_KEYS = tuple(ENDPOINTS.keys())


def load_runs(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    root = Path(cfg["phase11"]["runs_dir"])
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows
    for path in sorted(p for p in root.iterdir() if p.is_dir()):
        metrics = read_json(path / "metrics.json")
        if not metrics or read_json(path / "status.json").get("status") != "complete":
            continue
        rows.append(metrics)
    return rows


def _mean_sd(values: Iterable[float | None]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def flat_row(metrics: Mapping[str, Any]) -> dict[str, Any]:
    condition = metrics["condition"]
    row: dict[str, Any] = {
        "run_id": metrics["run_id"],
        "family": condition["family"],
        "rho": float(condition["rho"]),
        "d": float(condition["d"]),
        "sigma": float(condition["sigma"]),
        "extent": float(condition["extent"]),
        "spacing": float(condition["spacing"]),
        "layout": condition["layout"],
        "sigma_label": condition.get("sigma_label", ""),
        "seed": int(metrics["seed"]),
        "n_particles": int(metrics["n_particles"]),
        "unique_modes": int(metrics["hit"]["unique_modes_reached"]),
        "occupancy": list(metrics["hit"]["occupancy"]),
        "final_covariance": metrics["diagnostics"]["final_covariance"],
        "final_mean": metrics["diagnostics"]["final_mean"],
        "config_hash": metrics["config_hash"],
        "protocol_hash": metrics["protocol_hash"],
        "checkpoint_sha256": metrics["checkpoint"]["sha256"],
        "score_level": int(metrics["score"]["level"]),
        "reference_sigma": float(metrics["score"]["reference_sigma"]),
        "skipped_probe_points": int(metrics["score"]["boundary_probe"]["skipped_points"]),
        "wall_contacts": int(condition["analytic_mass"]["n_wall_contacts"]),
        "components_touching_wall": int(condition["analytic_mass"]["n_components_touching_wall"]),
    }
    for name, fn in ENDPOINTS.items():
        row[name] = fn(metrics)
    row["radius_2sigma"] = 2.0 * float(condition["sigma"])
    return row


def aggregate(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        flat = flat_row(row)
        key = (str(flat["family"]), float(flat["sigma"]), float(flat["rho"]))
        groups[key].append(flat)
    out: list[dict[str, Any]] = []
    for (family, sigma, rho), members in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        first = members[0]
        entry: dict[str, Any] = {
            "family": family, "sigma": sigma, "rho": rho,
            "d": float(first["d"]), "extent": float(first["extent"]),
            "spacing": float(first["spacing"]), "layout": first["layout"],
            "wall_contacts": int(first["wall_contacts"]),
            "components_touching_wall": int(first["components_touching_wall"]),
            "n": len(members),
        }
        for name in AGG_KEYS:
            entry[name] = _mean_sd(m[name] for m in members)
        out.append(entry)
    return out


def _group_key(agg: Mapping[str, Any], key: str) -> float:
    if key == "rho":
        return round(float(agg["rho"]), 10)
    if key == "d":
        return round(float(agg["d"]), 10)
    if key == "extent":
        return round(float(agg["extent"]), 10)
    if key == "sigma":
        return round(float(agg["sigma"]), 10)
    if key == "spacing":
        return round(float(agg["spacing"]), 10)
    if key == "analytic_mass_out":
        return round(float(agg["analytic_mass_out"]["mean"]), 6)
    raise ValueError(f"unknown grouping key {key!r}")


def collapse_one(aggs: Sequence[Mapping[str, Any]], key: str, endpoint: str) -> dict[str, Any]:
    """Same-x disagreement, within-x variance and normalised residual dispersion."""
    xs = [_group_key(a, key) for a in aggs]
    ys = [float(a[endpoint]["mean"]) for a in aggs]
    n = len(ys)
    overall = float(np.mean(ys))
    sst = float(np.sum((np.asarray(ys) - overall) ** 2))
    groups: dict[float, list[float]] = defaultdict(list)
    group_labels: dict[float, list[str]] = defaultdict(list)
    for x, y, agg in zip(xs, ys, aggs):
        groups[x].append(y)
        group_labels[x].append(f"{agg['family']}/s{agg['sigma']:g}")
    ssw = sum(float(np.sum((np.asarray(vals) - np.mean(vals)) ** 2)) for vals in groups.values())
    dof = max(n - len(groups), 1)
    resid_sd = math.sqrt(ssw / dof)
    overall_sd = float(np.std(ys, ddof=1)) if n > 1 else 0.0
    pairwise: list[float] = []
    transfer_pairwise: list[float] = []
    transfer_examples: list[dict[str, Any]] = []
    for index, a in enumerate(aggs):
        for other in aggs[index + 1:]:
            if abs(xs[index] - _group_key(other, key)) > 1e-12:
                continue
            delta = abs(ys[index] - float(other[endpoint]["mean"]))
            pairwise.append(delta)
            different_rho = abs(float(a["rho"]) - float(other["rho"])) > 1e-12
            if key != "rho" and different_rho:
                transfer_pairwise.append(delta)
                transfer_examples.append(
                    {
                        "a": f"{a['family']}/s{a['sigma']:g}/rho{a['rho']:g}",
                        "b": f"{other['family']}/s{other['sigma']:g}/rho{other['rho']:g}",
                        "delta": delta,
                    }
                )
            elif key == "rho":
                transfer_pairwise.append(delta)
                transfer_examples.append(
                    {
                        "a": f"{a['family']}/s{a['sigma']:g}/rho{a['rho']:g}",
                        "b": f"{other['family']}/s{other['sigma']:g}/rho{other['rho']:g}",
                        "delta": delta,
                    }
                )
    result = {
        "endpoint": endpoint,
        "key": key,
        "n_conditions": n,
        "n_groups": len(groups),
        "overall_mean": overall,
        "overall_sd": overall_sd,
        "ssw": ssw,
        "sst": sst,
        "explained_fraction": (1.0 - ssw / sst) if sst > 0 else None,
        "residual_sd": resid_sd,
        "residual_sd_normalised": (resid_sd / overall_sd) if overall_sd > 0 else None,
        "within_group_variance": (ssw / n) if n else None,
        "n_matched_pairs": len(pairwise),
        "matched_pair_mean_abs_delta": float(np.mean(pairwise)) if pairwise else None,
        "matched_pair_median_abs_delta": float(np.median(pairwise)) if pairwise else None,
        "matched_pair_max_abs_delta": float(np.max(pairwise)) if pairwise else None,
        "n_transfer_pairs": len(transfer_pairwise),
        "transfer_pair_mean_abs_delta": float(np.mean(transfer_pairwise)) if transfer_pairwise else None,
        "transfer_pair_median_abs_delta": float(np.median(transfer_pairwise)) if transfer_pairwise else None,
        "transfer_pair_max_abs_delta": float(np.max(transfer_pairwise)) if transfer_pairwise else None,
        "groups": {
            str(x): {"n": len(vals), "members": group_labels[x], "mean": float(np.mean(vals)), "values": vals}
            for x, vals in sorted(groups.items())
        },
        "transfer_examples": sorted(transfer_examples, key=lambda item: -item["delta"])[:12],
    }
    return result


def collapse_analysis(aggs: Sequence[Mapping[str, Any]], endpoints: Sequence[str]) -> dict[str, Any]:
    keys = ("rho", "d", "extent")
    out: dict[str, Any] = {
        "endpoint_list": list(endpoints),
        "by_endpoint": {
            endpoint: {key: collapse_one(aggs, key, endpoint) for key in keys}
            for endpoint in endpoints
        },
        "improvement": {},
    }
    for endpoint in endpoints:
        rho = out["by_endpoint"][endpoint]["rho"]
        for key in ("d", "extent"):
            other = out["by_endpoint"][endpoint][key]
            r_rho = rho["residual_sd_normalised"]
            r_other = other["residual_sd_normalised"]
            out["improvement"][f"{endpoint}__rho_vs_{key}"] = {
                "rho_residual_sd_normalised": r_rho,
                "raw_residual_sd_normalised": r_other,
                "improvement_fraction": (1.0 - r_rho / r_other) if r_rho is not None and r_other not in (None, 0.0) else None,
                "rho_transfer_pair_mean_abs_delta": rho["transfer_pair_mean_abs_delta"],
                "raw_transfer_pair_mean_abs_delta": other["transfer_pair_mean_abs_delta"],
            }
    return out


def critical_comparison(aggs: Sequence[Mapping[str, Any]], endpoints: Sequence[str]) -> dict[str, Any]:
    by_rho: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
    for agg in aggs:
        by_rho[round(float(agg["rho"]), 10)].append(agg)
    groups: list[dict[str, Any]] = []
    for rho, members in sorted(by_rho.items()):
        entry: dict[str, Any] = {
            "rho": rho,
            "configurations": [
                {
                    "family": m["family"], "L": m["extent"], "d": m["d"], "sigma": m["sigma"],
                    "spacing": m["spacing"], "seeds": m["n"],
                    **{name: m[name]["mean"] for name in endpoints},
                }
                for m in sorted(members, key=lambda row: (row["family"], row["sigma"], row["extent"]))
            ],
            "dispersion": {},
        }
        for name in endpoints:
            values = [float(m[name]["mean"]) for m in members if m[name]["mean"] is not None]
            mean = float(np.mean(values)) if values else None
            entry["dispersion"][name] = {
                "n": len(values), "mean": mean,
                "range": (float(np.max(values) - np.min(values))) if values else None,
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "cv": (float(np.std(values, ddof=1) / mean)) if len(values) > 1 and mean not in (None, 0.0) else None,
            }
        groups.append(entry)

    # Explicit rho-matched sigma pairs: Family B (.15) vs Family C (.30), and C .10 vs .20/.30.
    lookup = {(a["family"], round(float(a["sigma"]), 4), round(float(a["rho"]), 10)): a for a in aggs}
    sigma_pairs: list[dict[str, Any]] = []
    for rho in (0.0, 1.0, 2.0, 4.0):
        pairs = [
            ("B_translate", 0.15, "C_vary_sigma", 0.30),
            ("C_vary_sigma", 0.10, "C_vary_sigma", 0.20),
            ("C_vary_sigma", 0.10, "C_vary_sigma", 0.30),
            ("A_varying_L", 0.15, "C_vary_sigma", 0.30),
        ]
        for fam_a, sig_a, fam_b, sig_b in pairs:
            left = lookup.get((fam_a, round(sig_a, 4), rho))
            right = lookup.get((fam_b, round(sig_b, 4), rho))
            if left is None or right is None:
                continue
            sigma_pairs.append(
                {
                    "rho": rho,
                    "left": f"{fam_a}/sigma{sig_a:g}/L{left['extent']:g}/d{left['d']:g}",
                    "right": f"{fam_b}/sigma{sig_b:g}/L{right['extent']:g}/d{right['d']:g}",
                    "deltas": {
                        name: float(left[name]["mean"] - right[name]["mean"])
                        for name in endpoints
                        if left[name]["mean"] is not None and right[name]["mean"] is not None
                    },
                }
            )
    return {"rho_groups": groups, "matched_sigma_pairs": sigma_pairs}


def rank_analysis(aggs: Sequence[Mapping[str, Any]], endpoints: Sequence[str]) -> dict[str, Any]:
    covariates = ("rho", "d", "extent", "spacing", "sigma", "analytic_mass_out", "wall_contacts")
    out: dict[str, Any] = {}
    for endpoint in endpoints:
        values = [float(a[endpoint]["mean"]) for a in aggs if a[endpoint]["mean"] is not None]
        rows = [a for a in aggs if a[endpoint]["mean"] is not None]
        out[endpoint] = {}
        for covariate in covariates:
            xs = [
                float(a[covariate]["mean"]) if covariate in ("analytic_mass_out",) and isinstance(a[covariate], dict)
                else float(a[covariate])
                for a in rows
            ]
            result = stats.spearmanr(xs, values)
            out[endpoint][covariate] = {
                "rho": float(result.statistic), "p": float(result.pvalue), "n": len(values)
            }
    return out


def _design_matrix(aggs: Sequence[Mapping[str, Any]], features: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Intercept + requested numeric covariates (+ family dummies when requested)."""
    columns: list[np.ndarray] = [np.ones(len(aggs))]
    names = ["intercept"]
    for feature in features:
        if feature == "family":
            families = sorted({a["family"] for a in aggs})
            for family in families[1:]:
                columns.append(np.array([1.0 if a["family"] == family else 0.0 for a in aggs]))
                names.append(f"family={family}")
        else:
            columns.append(np.array([float(a[feature]) for a in aggs]))
            names.append(feature)
    return np.column_stack(columns), names


def _ols(aggs: Sequence[Mapping[str, Any]], endpoint: str, features: Sequence[str]) -> dict[str, Any]:
    rows = [a for a in aggs if a[endpoint]["mean"] is not None]
    y = np.array([float(a[endpoint]["mean"]) for a in rows], dtype=float)
    X, names = _design_matrix(rows, features)
    if X.shape[0] <= X.shape[1]:
        return {"n": len(rows), "r_squared": None, "residual_rms": None, "coefficients": {}}
    coefficients, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    prediction = X @ coefficients
    residual = y - prediction
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residual**2)) / sst if sst > 0 else None
    return {
        "n": len(rows),
        "features": list(features),
        "rank": int(rank),
        "r_squared": r2,
        "residual_rms": float(np.sqrt(np.mean(residual**2))),
        "coefficients": dict(zip(names, [float(v) for v in coefficients])),
    }


def regression_analysis(aggs: Sequence[Mapping[str, Any]], endpoints: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for endpoint in endpoints:
        simple = {key: _ols(aggs, endpoint, [key]) for key in ("rho", "d", "extent")}
        rho_family = _ols(aggs, endpoint, ["rho", "family"])
        extent_family = _ols(aggs, endpoint, ["extent", "family"])
        extent_rho = _ols(aggs, endpoint, ["extent", "rho"])
        out[endpoint] = {
            "single_predictor": simple,
            "rho_plus_family": rho_family,
            "extent_plus_family": extent_family,
            "extent_plus_rho": extent_rho,
            "delta_r2_family_after_rho": (
                rho_family["r_squared"] - simple["rho"]["r_squared"]
                if rho_family["r_squared"] is not None and simple["rho"]["r_squared"] is not None else None
            ),
            "delta_r2_rho_after_extent": (
                extent_rho["r_squared"] - simple["extent"]["r_squared"]
                if extent_rho["r_squared"] is not None and simple["extent"]["r_squared"] is not None else None
            ),
        }
    return out


def _logistic(rho: np.ndarray, lo: float, hi: float, rho50: float, width: float) -> np.ndarray:
    return lo + (hi - lo) / (1.0 + np.exp(-(rho - rho50) / max(width, 1e-9)))


def regime_analysis(aggs: Sequence[Mapping[str, Any]], endpoints: Sequence[str], tolerance_sd: float) -> dict[str, Any]:
    out: dict[str, Any] = {"candidate_regimes": {"I": "rho<1", "II": "1<=rho<2", "III": "rho>=2"}}
    for endpoint in endpoints:
        rows = [a for a in aggs if a[endpoint]["mean"] is not None]
        xs = np.array([float(a["rho"]) for a in rows], dtype=float)
        ys = np.array([float(a[endpoint]["mean"]) for a in rows], dtype=float)
        spread = float(np.max(ys) - np.min(ys)) if len(ys) else 0.0
        entry: dict[str, Any] = {"n_conditions": len(rows)}
        fit_info: dict[str, Any] = {}
        if len(rows) >= 5 and spread > 0:
            bounds = (
                [float(np.min(ys)) - 0.25 * spread, float(np.min(ys)) - 0.25 * spread, -2.0, 0.02],
                [float(np.max(ys)) + 0.25 * spread, float(np.max(ys)) + 0.25 * spread, 10.0, 10.0],
            )
            try:
                params, _ = curve_fit(
                    _logistic, xs, ys,
                    p0=[float(np.min(ys)), float(np.max(ys)), 1.0, 0.5],
                    bounds=bounds, maxfev=20000,
                )
                lo, hi, rho50, width = [float(v) for v in params]
                fit_info = {
                    "lo": lo, "hi": hi, "rho50": rho50, "width": width,
                    "rho10": rho50 - width * math.log(9.0),
                    "rho90": rho50 + width * math.log(9.0),
                    "transition_width_10_90": 2.0 * width * math.log(9.0),
                    "residual_rms": float(np.sqrt(np.mean((ys - _logistic(xs, *params)) ** 2))),
                }
            except Exception as exc:
                fit_info = {"error": f"{type(exc).__name__}: {exc}"}
        entry["logistic"] = fit_info

        plateau_rows = [a for a in rows if abs(float(a["rho"]) - 4.0) < 1e-12]
        plateau = float(np.mean([float(a[endpoint]["mean"]) for a in plateau_rows])) if plateau_rows else None
        seed_sd = _mean_or_none(a[endpoint]["sd"] for a in rows) or 0.0
        labels = []
        for a in sorted(rows, key=lambda row: float(row["rho"])):
            value = float(a[endpoint]["mean"])
            labels.append(
                {
                    "rho": float(a["rho"]),
                    "value": value,
                    "plateau_like": bool(plateau is not None and abs(value - plateau) <= tolerance_sd * seed_sd),
                }
            )
        distinct = sorted({item["rho"] for item in labels})
        first_plateau = None
        for rho in distinct:
            if all(item["plateau_like"] for item in labels if item["rho"] >= rho - 1e-12):
                first_plateau = rho
                break
        last_bad = max((item["rho"] for item in labels if not item["plateau_like"]), default=None)
        entry["plateau_rule"] = {
            "plateau_definition": "mean of rho=4 condition means",
            "plateau_value": plateau,
            "pooled_seed_sd": seed_sd,
            "tolerance_seed_sd": tolerance_sd,
            "first_rho_where_all_higher_are_plateau_like": first_plateau,
            "last_non_plateau_rho": last_bad,
            "per_rho": labels,
        }
        entry["regime_means"] = {}
        for regime, predicate in (
            ("I_rho_lt_1", lambda rho: rho < 1.0),
            ("II_1_le_rho_lt_2", lambda rho: 1.0 <= rho < 2.0),
            ("III_rho_ge_2", lambda rho: rho >= 2.0),
        ):
            values = [float(a[endpoint]["mean"]) for a in rows if predicate(float(a["rho"]))]
            entry["regime_means"][regime] = {"n": len(values), "mean": float(np.mean(values)) if values else None}
        out[endpoint] = entry
    return out


def _ols_arrays(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, float]:
    coefficients, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    prediction = X @ coefficients
    residual = y - prediction
    rms = float(np.sqrt(np.mean(residual**2)))
    return residual, rms


def mechanism_analysis(
    aggs: Sequence[Mapping[str, Any]],
    *,
    rms_reduction: float,
    partial_rho: float,
    low_rho_cutoff: float,
) -> dict[str, Any]:
    """Mechanism A (analytic mass loss) vs B (fixed-sigma score distortion), descriptively."""
    endpoints = ("hit_rate", "outside_domain", "esc_linf_gt2")
    out: dict[str, Any] = {"A_mass_models": {}, "pair_correlations": {}, "B_increment": {}, "verdict_rule": {
        "independent_if_rms_reduction_at_least": rms_reduction,
        "independent_if_partial_spearman_abs_at_least": partial_rho,
        "low_rho_cutoff": low_rho_cutoff,
    }}

    for endpoint in endpoints:
        rows = [a for a in aggs if a[endpoint]["mean"] is not None]
        y = np.array([float(a[endpoint]["mean"]) for a in rows])
        mass = np.array([float(a["analytic_mass_out"]["mean"]) for a in rows])
        rho = np.array([float(a["rho"]) for a in rows])
        X = np.column_stack([np.ones(len(rows)), mass])
        residual, rms = _ols_arrays(y, X)
        sst = float(np.sum((y - y.mean()) ** 2))
        rho_fit = _ols(aggs, endpoint, ["rho"])
        out["A_mass_models"][endpoint] = {
            "n": len(rows),
            "slope": float(np.linalg.lstsq(X, y, rcond=None)[0][1]),
            "r_squared": 1.0 - float(np.sum(residual**2)) / sst if sst > 0 else None,
            "residual_rms": rms,
            "rho_model_residual_rms": rho_fit["residual_rms"],
        }

    # Same-rho transfer pairs: does the change in hit rate track A, B, or neither?
    hit_rows = [a for a in aggs if a["hit_rate"]["mean"] is not None]
    delta_hit: list[float] = []
    delta_mass: list[float] = []
    delta_bad: list[float] = []
    delta_cos: list[float] = []
    pair_examples: list[dict[str, Any]] = []
    for index, left in enumerate(hit_rows):
        for right in hit_rows[index + 1:]:
            if abs(float(left["rho"]) - float(right["rho"])) > 1e-12:
                continue
            cos_l = left["probe_inward_cosine"]["mean"]
            cos_r = right["probe_inward_cosine"]["mean"]
            if cos_l is None or cos_r is None:
                continue
            dh = float(left["hit_rate"]["mean"]) - float(right["hit_rate"]["mean"])
            dm = float(left["analytic_mass_out"]["mean"]) - float(right["analytic_mass_out"]["mean"])
            db = (1.0 - float(cos_l)) - (1.0 - float(cos_r))
            delta_hit.append(dh)
            delta_mass.append(dm)
            delta_bad.append(db)
            delta_cos.append(float(cos_l) - float(cos_r))
            pair_examples.append(
                {
                    "left": f"{left['family']}/s{left['sigma']:g}/L{left['extent']:g}",
                    "right": f"{right['family']}/s{right['sigma']:g}/L{right['extent']:g}",
                    "rho": float(left["rho"]), "delta_hit": dh, "delta_mass_out": dm,
                    "delta_1_minus_probe_cosine": db,
                }
            )
    for label, xs in (("delta_mass_out", delta_mass), ("delta_1_minus_probe_cosine", delta_bad)):
        result = stats.spearmanr(xs, delta_hit)
        out["pair_correlations"][label] = {
            "rho": float(result.statistic), "p": float(result.pvalue), "n_pairs": len(delta_hit)
        }
    out["pair_correlations"]["examples"] = sorted(pair_examples, key=lambda row: -abs(row["delta_hit"]))[:12]

    for score_name in ("probe_inward_cosine", "probe_inward_relative"):
        rows = [
            a for a in aggs
            if a["hit_rate"]["mean"] is not None and a[score_name]["mean"] is not None
        ]
        y = np.array([float(a["hit_rate"]["mean"]) for a in rows])
        mass = np.array([float(a["analytic_mass_out"]["mean"]) for a in rows])
        rho = np.array([float(a["rho"]) for a in rows])
        if score_name == "probe_inward_cosine":
            score_bad = 1.0 - np.array([float(a[score_name]["mean"]) for a in rows])
        else:
            score_bad = np.array([float(a[score_name]["mean"]) for a in rows])
        base_X = np.column_stack([np.ones(len(rows)), mass])
        full_X = np.column_stack([base_X, score_bad])
        _, base_rms = _ols_arrays(y, base_X)
        _, full_rms = _ols_arrays(y, full_X)
        y_res, _ = _ols_arrays(y, base_X)
        s_res, _ = _ols_arrays(score_bad, base_X)
        partial = stats.spearmanr(y_res, s_res)
        reduction = (base_rms - full_rms) / base_rms if base_rms > 0 else None
        subsets: dict[str, Any] = {}
        for label, mask in (
            (f"rho_lt_{low_rho_cutoff:g}", rho < low_rho_cutoff),
            (f"rho_ge_{low_rho_cutoff:g}", rho >= low_rho_cutoff),
        ):
            if int(mask.sum()) >= 5:
                _, b_rms = _ols_arrays(y[mask], base_X[mask])
                _, f_rms = _ols_arrays(y[mask], full_X[mask])
                subsets[label] = {
                    "n": int(mask.sum()),
                    "base_rms": b_rms,
                    "full_rms": f_rms,
                    "reduction": (b_rms - f_rms) / b_rms if b_rms > 0 else None,
                }
        independent = bool(
            reduction is not None and reduction >= rms_reduction
            and abs(float(partial.statistic)) >= partial_rho
        )
        low_only = bool(
            independent
            and subsets.get(f"rho_lt_{low_rho_cutoff:g}", {}).get("reduction") is not None
            and subsets[f"rho_lt_{low_rho_cutoff:g}"]["reduction"] >= rms_reduction
            and (
                subsets.get(f"rho_ge_{low_rho_cutoff:g}", {}).get("reduction") is None
                or subsets[f"rho_ge_{low_rho_cutoff:g}"]["reduction"] < rms_reduction
            )
        )
        out["B_increment"][score_name] = {
            "n": len(rows),
            "base_rms_A_only": base_rms,
            "full_rms_A_plus_B": full_rms,
            "rms_reduction": reduction,
            "partial_spearman_rho": float(partial.statistic),
            "partial_spearman_p": float(partial.pvalue),
            "subsets": subsets,
            "meets_independent_rule": independent,
            "low_rho_only": low_only,
        }
    out["verdict"] = (
        "B_independent"
        if any(v["meets_independent_rule"] for v in out["B_increment"].values())
        else "A_dominant_by_pre-registered_rule"
    )
    return out


def write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> Path:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean = {}
            for key, value in row.items():
                if isinstance(value, (list, dict)):
                    clean[key] = json.dumps(value, sort_keys=True)
                else:
                    clean[key] = value
            writer.writerow(clean)
    return path


def plot_all(cfg: Mapping[str, Any], aggs: Sequence[Mapping[str, Any]]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(cfg["phase11"]["plots_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "A_varying_L": "C0", "B_translate": "C1",
        "C_vary_sigma": "C2", "D_vary_spacing": "C3",
    }
    labels = {
        "A_varying_L": "A: fixed target, L=4+2d",
        "B_translate": "B: L=6, translated",
        "D_vary_spacing": "D: L=6, spacing 3-d",
    }
    # Family C changes sigma, so each scale is drawn as its own series; otherwise three
    # different scale conditions with the same rho would be joined into one misleading line.
    styles = ("-", "--", ":")
    series: list[tuple[str, str, str, str]] = [
        (family, labels[family], colors[family], "-")
        for family in ("A_varying_L", "B_translate")
    ]
    for index, sigma in enumerate(sorted({round(float(a["sigma"]), 4) for a in aggs if a["family"] == "C_vary_sigma"})):
        members = [
            a for a in aggs
            if a["family"] == "C_vary_sigma" and round(float(a["sigma"]), 4) == sigma
        ]
        if members:
            series.append(
                (
                    f"C_vary_sigma__{sigma:g}",
                    f"C: sigma={sigma:g}",
                    colors["C_vary_sigma"],
                    styles[index % len(styles)],
                )
            )
    series.append(("D_vary_spacing", labels["D_vary_spacing"], colors["D_vary_spacing"], "-"))
    specs = [
        ("hit_rate", "hit rate (r=0.30)", "hit_rate"),
        ("outside_domain", "out-of-domain fraction", "out_domain"),
        ("probe_inward_cosine", "fixed-sigma inward probe cosine", "probe_cosine"),
        ("probe_inward_relative", "fixed-sigma inward probe relative error", "probe_relative"),
        ("esc_linf_gt2", r"escape $|h|_\infty>2$", "escape"),
    ]
    written: list[str] = []
    for x_key, xlabel, xname in (("rho", r"$\rho=d_{\mathrm{boundary}}/\sigma$", "rho"), ("d", r"raw $d$", "raw_d")):
        for endpoint, ylabel, name in specs:
            fig, ax = plt.subplots(figsize=(7.0, 4.8))
            for series_id, series_label, color, linestyle in series:
                if series_id.startswith("C_vary_sigma__"):
                    sigma = float(series_id.split("__", 1)[1])
                    entries = [
                        a for a in aggs
                        if a["family"] == "C_vary_sigma" and round(float(a["sigma"]), 4) == sigma
                    ]
                else:
                    entries = [a for a in aggs if a["family"] == series_id]
                xs, ys, es = [], [], []
                for entry in entries:
                    value = entry[endpoint]
                    if not value.get("n"):
                        continue
                    xs.append(float(entry[x_key]))
                    ys.append(float(value["mean"]))
                    es.append(float(value["sd"] or 0.0))
                if not xs:
                    continue
                order = np.argsort(xs)
                ax.errorbar(
                    np.asarray(xs)[order], np.asarray(ys)[order], yerr=np.asarray(es)[order],
                    marker="o", capsize=3, color=color, linestyle=linestyle,
                    label=series_label,
                )
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel} vs {xname}")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            fig.tight_layout()
            path = out_dir / f"plot_{name}_vs_{xname}.png"
            fig.savefig(path, dpi=140)
            plt.close(fig)
            written.append(str(path))
    return written


def analyse(
    cfg: Mapping[str, Any],
    *,
    hashes: Mapping[str, str] | None = None,
    protocol: str | None = None,
    code_hashes_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    all_hashes = dict(hashes if hashes is not None else spec_hashes())
    hashes = {key: value for key, value in all_hashes.items() if key != "code"}
    protocol = protocol or protocol_hash(cfg)
    code_map = dict(code_hashes_map or all_hashes.get("code", code_hashes()))
    rows = load_runs(cfg)
    aggs = aggregate(rows)
    phase = cfg["phase11"]
    endpoints = tuple(str(v) for v in phase["analysis"]["collapse_endpoints"])
    collapse = collapse_analysis(aggs, endpoints)
    critical = critical_comparison(aggs, endpoints)
    ranks = rank_analysis(aggs, endpoints)
    regressions = regression_analysis(aggs, endpoints)
    regimes = regime_analysis(aggs, endpoints, float(phase["analysis"]["plateau_tolerance_seed_sd"]))
    mechanism = mechanism_analysis(
        aggs,
        rms_reduction=float(phase["analysis"]["independent_mechanism_rms_reduction"]),
        partial_rho=float(phase["analysis"]["independent_mechanism_partial_rho"]),
        low_rho_cutoff=float(phase["analysis"]["low_rho_cutoff"]),
    )
    tables_dir = Path(phase["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    flat = [flat_row(row) for row in rows]
    run_fields = [
        "run_id", "family", "rho", "d", "sigma", "extent", "spacing", "layout", "sigma_label",
        "seed", "n_particles", "unique_modes", "occupancy", "final_covariance", "final_mean",
        "config_hash", "protocol_hash", "checkpoint_sha256", "score_level", "reference_sigma",
        "skipped_probe_points", "wall_contacts", "components_touching_wall",
        *endpoints, "radius_2sigma",
    ]
    write_csv(tables_dir / "runs.csv", flat, run_fields)
    agg_flat = []
    for agg in aggs:
        entry = {k: agg[k] for k in ("family", "sigma", "rho", "d", "extent", "spacing", "layout", "n")}
        for name in endpoints:
            entry[f"{name}__mean"] = agg[name]["mean"]
            entry[f"{name}__sd"] = agg[name]["sd"]
        agg_flat.append(entry)
    write_csv(tables_dir / "conditions.csv", agg_flat, list(agg_flat[0].keys()) if agg_flat else ["family"])
    probe_rows = []
    for row in rows:
        condition = row["condition"]
        for point in row["score"]["boundary_probe"]["points"]:
            probe_rows.append(
                {
                    "family": condition["family"], "rho": condition["rho"], "sigma": condition["sigma"],
                    "seed": row["seed"], "point": point["point"], "kind": point["kind"],
                    "offset": point["offset"], "offset_sigma": point["offset_sigma"],
                    "mae": point["mae"], "relative": point["relative"], "cosine": point["cosine"],
                    "pred_norm": point["pred_norm"], "ref_norm": point["ref_norm"],
                }
            )
    write_csv(
        tables_dir / "probe_offsets.csv", probe_rows,
        ["family", "rho", "sigma", "seed", "point", "kind", "offset", "offset_sigma",
         "mae", "relative", "cosine", "pred_norm", "ref_norm"],
    )
    radius_rows = []
    multipliers = {
        f"r{_label(float(value))}sigma": float(value)
        for value in phase["radii_in_sigma"]
    }
    for row in rows:
        condition = row["condition"]
        for key, value in row["radii"].items():
            multiplier = multipliers.get(key)
            radius_rows.append({
                "family": condition["family"], "rho": condition["rho"], "sigma": condition["sigma"],
                "seed": row["seed"], "radius_key": key,
                "radius": (multiplier * float(condition["sigma"])) if multiplier is not None else None,
                "hit_rate": value,
            })
    write_csv(tables_dir / "radii.csv", radius_rows,
              ["family", "rho", "sigma", "seed", "radius_key", "radius", "hit_rate"])
    collapse_rows = []
    for endpoint, by_key in collapse["by_endpoint"].items():
        for key, payload in by_key.items():
            collapse_rows.append({
                "endpoint": endpoint, "key": key, "n_conditions": payload["n_conditions"],
                "n_groups": payload["n_groups"], "explained_fraction": payload["explained_fraction"],
                "residual_sd": payload["residual_sd"],
                "residual_sd_normalised": payload["residual_sd_normalised"],
                "transfer_pair_mean_abs_delta": payload["transfer_pair_mean_abs_delta"],
                "transfer_pair_median_abs_delta": payload["transfer_pair_median_abs_delta"],
            })
    write_csv(tables_dir / "collapse.csv", collapse_rows,
              ["endpoint", "key", "n_conditions", "n_groups", "explained_fraction", "residual_sd",
               "residual_sd_normalised", "transfer_pair_mean_abs_delta", "transfer_pair_median_abs_delta"])

    plots = plot_all(cfg, aggs)
    expected = plan_counts(cfg)
    summary = {
        "phase": 11,
        "generated_utc": now(),
        "kind": "dimensionless boundary-layer validation",
        "protocol_hash": protocol,
        "config_hash": config_hash(cfg),
        "spec_hashes": hashes,
        "code_hashes": code_map,
        "n_runs": len(rows),
        "expected": expected,
        "complete": len(rows) == expected["evaluations"],
        "plan": verify_geometry(cfg),
        "conditions": [condition.describe() for condition in conditions(cfg)],
        "aggregates": aggs,
        "collapse": collapse,
        "critical_comparison": critical,
        "rank_correlations": ranks,
        "regressions": regressions,
        "regimes": regimes,
        "mechanism": mechanism,
        "plots": plots,
    }
    write_json(Path(phase["results_dir"]) / "summary.json", summary)
    write_json(
        Path(phase["results_dir"]) / "raw_summary.json",
        {
            "phase": 11,
            "generated_utc": now(),
            "protocol_hash": protocol,
            "config_hash": config_hash(cfg),
            "n_rows": len(flat),
            "rows": flat,
        },
    )
    return summary
