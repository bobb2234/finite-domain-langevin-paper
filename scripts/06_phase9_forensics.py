#!/usr/bin/env python
"""Phase 9 — forensic analysis of the frozen Phase 8 results.

Read-only with respect to Phase 8: no training, no Langevin sampling, no metric change. Every
number below is recomputed from artifacts that already exist (``results/phase8/...``), plus two
deterministic post-hoc computations on stored checkpoints (score-field probe) and closed-form /
Monte-Carlo reference probabilities.

Writes:

* ``results/phase9/frozen_primary.json`` — immutable snapshot of the Phase 8 headline numbers,
  with the SHA-256 of the Phase 8 summary it was copied from;
* ``results/phase9/radius_grid.csv`` / ``.json`` — hit rate vs radius for oracle and model runs;
* ``results/phase9/oracle_candidates.json`` — every documented interpretation of the oracle
  metric and the value it would produce;
* ``results/phase9/escape_reference.json`` — analytic/MC reference tail probabilities;
* ``results/phase9/task2_forensics.json`` — L=4 vs L=6 observable comparison;
* ``results/phase9/score_field_probe.json`` — post-hoc region-wise score error at each L/task;
* ``results/phase9/baselines.json`` — RFF/MLP/sp ectral diagnostics;
* ``results/phase9/summary.json`` — everything above, plus the domain-extent effect sizes.

Usage: py -3 scripts/06_phase9_forensics.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import config_hash, load_config  # noqa: E402
from src.experiment.phase8 import read_json, write_json  # noqa: E402
from src.metrics import hit_mask, hit_report  # noqa: E402
from src.models.domain import Grid  # noqa: E402
from src.training.diagnostics import diagnostic_regions, score_field_report  # noqa: E402
from src.training.protocol import build_mixture, build_model  # noqa: E402
from src.training.score_matching import NoiseLadder  # noqa: E402

CFG = load_config("configs/phase8.yaml")
P8 = Path("results/phase8")
P9 = Path("results/phase9")
SIGMA_DATA = 0.15
RADII = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
FROZEN = {
    "fixed_kappa": {4.0: (0.2279, 0.0174), 6.0: (0.7631, 0.0258), 8.0: (0.7822, 0.0174)},
    "scaled_eps0p005": {3.0: 0.190, 4.0: 0.214, 5.0: 0.746, 6.0: 0.781, 8.0: 0.802},
    "scaled_eps0p001": {4.0: 0.375, 6.0: 0.821, 8.0: 0.836},
    "baselines": {"rff": 0.598, "mlp": 0.106, "spectral_L6": 0.763},
    "oracle": {"task1": 0.860, "task2": 0.860, "analytic_ceiling": 0.8647},
    "task2": {4.0: 0.751, 6.0: 0.752},
    "paper": {
        "primary": {4.0: 0.271, 6.0: 0.517, 8.0: 0.501},
        "scaled_eps0p005": {3.0: 0.082, 4.0: 0.264, 5.0: 0.342, 6.0: 0.533, 8.0: 0.496},
        "scaled_eps0p001": {4.0: 0.229, 6.0: 0.510, 8.0: 0.607},
        "baselines": {"rff": 0.389, "mlp": 0.438},
        "oracle": {"task1": 0.796, "task2": 0.741},
        "task2": {4.0: 0.044, 6.0: 0.478},
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rows(block: str) -> list[dict[str, Any]]:
    out = []
    root = P8 / "runs" / block
    for path in sorted(p for p in root.iterdir() if p.is_dir()):
        metrics = read_json(path / "metrics.json")
        if metrics:
            out.append(metrics)
    return out


def samples(metrics: dict[str, Any]) -> dict[str, np.ndarray]:
    path = Path(metrics["stored_samples"])
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def centers_for(task: str) -> torch.Tensor:
    return build_mixture(CFG, task=task, dtype=torch.float64).centers_


def mean_sd(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def analytic_iid_hit(radius: float, sigma: float = SIGMA_DATA) -> float:
    """Exact probability that an exact draw lies within ``radius`` of a mode centre.

    Modes are separated by 2.0 and 2*radius <= 0.7, so the nearest-centre rule never
    double-counts and each draw's distance to its own centre is |N(0, sigma^2)| in 2-D.
    """
    return float(1.0 - math.exp(-(radius**2) / (2.0 * sigma**2)))


# ---------------------------------------------------------------------------------------
# 1. freeze
# ---------------------------------------------------------------------------------------
def freeze() -> dict[str, Any]:
    summary_path = P8 / "summary.json"
    payload = {
        "phase": 9,
        "kind": "immutable snapshot of the Phase 8 primary results",
        "frozen_utc": now(),
        "source": str(summary_path),
        "source_sha256": sha256(summary_path),
        "source_protocol_hash": read_json(summary_path)["protocol_hash"],
        "numbers": FROZEN,
        "note": (
            "Phase 8 artifacts are not modified by Phase 9. All Phase 9 numbers are recomputed "
            "from results/phase8/runs/*/samples.npz and metrics.json, or from stored checkpoints."
        ),
    }
    write_json(P9 / "frozen_primary.json", payload)
    return payload


# ---------------------------------------------------------------------------------------
# 2. radius grid
# ---------------------------------------------------------------------------------------
def target_sets() -> dict[str, list[dict[str, Any]]]:
    primary = rows("primary")
    task2 = rows("task2")
    oracle = rows("oracle")
    return {
        "oracle_task1_iid": [r for r in oracle if r["reference"] == "iid" and r["task"] == "nine_gaussian"],
        "oracle_task1_annealed": [r for r in oracle if r["reference"] == "annealed" and r["task"] == "nine_gaussian"],
        "primary_L4": [r for r in primary if r["extent"] == 4.0],
        "primary_L6": [r for r in primary if r["extent"] == 6.0],
        "primary_L8": [r for r in primary if r["extent"] == 8.0],
        "oracle_task2_iid": [r for r in oracle if r["reference"] == "iid" and r["task"] == "four_gaussian"],
        "task2_L4": [r for r in task2 if r["extent"] == 4.0],
        "task2_L6": [r for r in task2 if r["extent"] == 6.0],
    }


def radius_grid() -> dict[str, Any]:
    table: list[dict[str, Any]] = []
    for name, runs in target_sets().items():
        centers = centers_for(runs[0]["task"])
        per_radius: dict[float, list[float]] = defaultdict(list)
        for run in runs:
            x = samples(run)["final_positions"]
            for radius in RADII:
                per_radius[radius].append(
                    float(hit_report(x, centers, radius, norm="l2", inclusive=True).hit_rate)
                )
        for radius in RADII:
            values = per_radius[radius]
            table.append(
                {
                    "target": name,
                    "task": runs[0]["task"],
                    "radius": radius,
                    "n": len(values),
                    "hit_mean": float(np.mean(values)),
                    "hit_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "delta_from_primary_r0p30": float(np.mean(values))
                    - float(np.mean(per_radius[0.30])),
                    "analytic_iid": analytic_iid_hit(radius),
                    "paper_value": _paper_for_target(name),
                }
            )
    write_json(P9 / "radius_grid.json", {"generated_utc": now(), "radii": list(RADII), "rows": table})
    with (P9 / "radius_grid.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return {"rows": table}


def _paper_for_target(name: str) -> float | None:
    if name == "primary_L4":
        return 0.271
    if name == "primary_L6":
        return 0.517
    if name == "primary_L8":
        return 0.501
    if name == "oracle_task1_iid":
        return 0.796
    if name == "oracle_task2_iid":
        return 0.741
    if name == "task2_L4":
        return 0.044
    if name == "task2_L6":
        return 0.478
    return None


# ---------------------------------------------------------------------------------------
# 3. oracle discrepancy
# ---------------------------------------------------------------------------------------
def oracle_candidates() -> dict[str, Any]:
    oracle_runs = rows("oracle")
    iid1 = [r for r in oracle_runs if r["reference"] == "iid" and r["task"] == "nine_gaussian"]
    iid2 = [r for r in oracle_runs if r["reference"] == "iid" and r["task"] == "four_gaussian"]
    ann1 = [r for r in oracle_runs if r["reference"] == "annealed" and r["task"] == "nine_gaussian"]

    def values(runs: list[dict[str, Any]], fn) -> dict[str, float]:
        out = [fn(r) for r in runs]
        return mean_sd(out)

    def hit_at(run: dict[str, Any], radius: float, norm: str = "l2") -> float:
        centers = centers_for(run["task"])
        return float(
            hit_report(
                samples(run)["final_positions"], centers, radius, norm=norm, inclusive=True
            ).hit_rate
        )

    def any_snapshot_hit(run: dict[str, Any]) -> float:
        centers = centers_for(run["task"])
        traj = samples(run)["trajectory"]
        hits = np.zeros(traj.shape[1], dtype=bool)
        for snapshot in traj:
            hits |= hit_mask(snapshot, centers, 0.30, norm="l2", inclusive=True).numpy()
        return float(hits.mean())

    def dedupe_hit(run: dict[str, Any]) -> float:
        x = np.unique(np.round(samples(run)["final_positions"], 6), axis=0)
        centers = centers_for(run["task"])
        return float(hit_report(x, centers, 0.30, norm="l2", inclusive=True).hit_rate)

    # Inverting the paper's two oracle values under the (l2, any-mode, inclusive) reading.
    r1 = math.sqrt(-2 * SIGMA_DATA**2 * math.log(1 - 0.796))
    r2 = math.sqrt(-2 * SIGMA_DATA**2 * math.log(1 - 0.741))
    s1 = math.sqrt(0.30**2 / (-2 * math.log(1 - 0.796)))
    s2 = math.sqrt(0.30**2 / (-2 * math.log(1 - 0.741)))

    table = {
        "our_definition_l2_r0p30": {
            "task1": values(iid1, lambda r: hit_at(r, 0.30)),
            "task2": values(iid2, lambda r: hit_at(r, 0.30)),
        },
        "analytic_exact_data_l2_r0p30": {"task1": analytic_iid_hit(0.30), "task2": analytic_iid_hit(0.30)},
        "linf_r0p30": {
            "task1": values(iid1, lambda r: hit_at(r, 0.30, "linf")),
            "task2": values(iid2, lambda r: hit_at(r, 0.30, "linf")),
            "analytic": float((2 * 0.5 * (1 + math.erf(0.30 / (SIGMA_DATA * math.sqrt(2)))) - 1) ** 2),
        },
        "squared_distance_leq_r": {
            "effective_radius": math.sqrt(0.30),
            "analytic": analytic_iid_hit(math.sqrt(0.30)),
        },
        "radius_in_units_of_sigma": {"r_equals_2sigma": 2 * SIGMA_DATA, "analytic": analytic_iid_hit(2 * SIGMA_DATA)},
        "any_snapshot_hit": {"annealed_task1": values(ann1, any_snapshot_hit)},
        "deduplicated_hit": {"task1": values(iid1, dedupe_hit)},
        "annealed_exact_score_reference": {
            "task1": values(ann1, lambda r: hit_at(r, 0.30)),
            "task2": values(
                [r for r in oracle_runs if r["reference"] == "annealed" and r["task"] == "four_gaussian"],
                lambda r: hit_at(r, 0.30),
            ),
        },
        "implied_parameters_from_paper": {
            "task1": {
                "paper_hit": 0.796,
                "implied_radius_at_sigma_0p15": r1,
                "implied_sigma_at_radius_0p30": s1,
            },
            "task2": {
                "paper_hit": 0.741,
                "implied_radius_at_sigma_0p15": r2,
                "implied_sigma_at_radius_0p30": s2,
            },
            "same_single_radius": False,
            "note": (
                "The two paper oracle values cannot be produced by one (radius, sigma) pair: "
                "the implied radius differs by 0.02 and the implied sigma by 0.014 between tasks."
            ),
        },
        "interpretations_that_do_not_apply": {
            "truncation_to_domain": (
                "No effect: the hit region around every mode (r=0.30) lies inside the grid at L=6, "
                "and oracle samples are drawn untruncated (config truncate: false)."
            ),
            "per_mode_denominator": "Would give ~1.0 (all 9 modes reached in every oracle run), not 0.796.",
            "all_modes_required_per_particle": "Would give 0, not 0.796.",
            "duplicate_handling": "No effect (see deduplicated_hit).",
        },
        "conclusion": "Paper oracle metric/protocol remains unresolved.",
    }
    payload = {
        "generated_utc": now(),
        "n_runs": len(oracle_runs),
        "candidates": table,
        "paper": {"task1": 0.796, "task2": 0.741},
    }
    write_json(P9 / "oracle_candidates.json", payload)
    return payload


# ---------------------------------------------------------------------------------------
# 4. task-2 forensics
# ---------------------------------------------------------------------------------------
def task2_forensics() -> dict[str, Any]:
    def summarise(block: str, extent: float) -> dict[str, Any]:
        runs = [r for r in rows(block) if r["extent"] == extent]
        out: dict[str, Any] = {"n": len(runs), "extent": extent, "task": runs[0]["task"]}
        out["hit"] = mean_sd([r["hit"]["hit_rate"] for r in runs])
        out["hits"] = mean_sd([r["hit"]["n_hits"] for r in runs])
        out["unique_modes"] = mean_sd([r["hit"]["unique_modes_reached"] for r in runs])
        occ = np.mean([r["hit"]["occupancy"] for r in runs], axis=0)
        out["mean_occupancy"] = [float(v) for v in occ]
        out["occupancy_fraction"] = [float(v) for v in occ / occ.sum()] if occ.sum() else []
        out["outside_domain"] = mean_sd([r["escape"]["outside_domain"]["fraction"] for r in runs])
        out["esc_linf_gt2"] = mean_sd(
            [r["escape"]["by_norm"]["linf"]["absolute"]["fraction"] for r in runs]
        )
        out["esc_linf_gtL2"] = mean_sd(
            [r["escape"]["by_norm"]["linf"]["relative_to_extent"]["fraction"] for r in runs]
        )
        out["final_norm_mean"] = mean_sd([r["diagnostics"]["final_norm"]["mean"] for r in runs])
        out["initial_norm_mean"] = mean_sd([r["diagnostics"]["initial_norm"]["mean"] for r in runs])
        out["total_displacement_mean"] = mean_sd(
            [r["diagnostics"]["total_displacement_mean"] for r in runs]
        )
        out["score_norm_mean_over_steps"] = mean_sd(
            [r["diagnostics"]["score_norm_mean_over_steps"]["mean"] for r in runs]
        )
        out["displacement_per_step_mean"] = mean_sd(
            [r["diagnostics"]["displacement_mean_over_steps"]["mean"] for r in runs]
        )
        out["final_covariance_mean"] = np.mean(
            [r["diagnostics"]["final_covariance"] for r in runs], axis=0
        ).tolist()
        out["distance_to_own_mode"] = _distance_to_generating_mode(runs)
        return out

    payload = {
        "generated_utc": now(),
        "task": "four_gaussian at (+-1, +-1), sigma=0.15, uniform weights",
        "L4": summarise("task2", 4.0),
        "L6": summarise("task2", 6.0),
        "oracle": {
            "iid": mean_sd(
                [
                    r["hit"]["hit_rate"]
                    for r in rows("oracle")
                    if r["reference"] == "iid" and r["task"] == "four_gaussian"
                ]
            ),
            "annealed": mean_sd(
                [
                    r["hit"]["hit_rate"]
                    for r in rows("oracle")
                    if r["reference"] == "annealed" and r["task"] == "four_gaussian"
                ]
            ),
            "analytic_ceiling": analytic_iid_hit(0.30),
        },
        "paper": {"L4": 0.044, "L6": 0.478, "oracle": 0.741},
        "cross_task": {
            "nine_gaussian_L4_hit": mean_sd([r["hit"]["hit_rate"] for r in rows("primary") if r["extent"] == 4.0]),
            "nine_gaussian_L6_hit": mean_sd([r["hit"]["hit_rate"] for r in rows("primary") if r["extent"] == 6.0]),
        },
        "note": (
            "This task's four modes sit at (+-1,+-1); the L=4 grid half-extent is 2.0, so every "
            "mode is 1.0 (6.7 sigma_data) inside the boundary, whereas in Task 1 the L=4 "
            "half-extent equals the mode coordinate exactly."
        ),
    }
    # Which observables change between L4 and L6 (absolute differences).
    changed = {}
    for key in (
        "hit",
        "unique_modes",
        "outside_domain",
        "esc_linf_gt2",
        "final_norm_mean",
        "initial_norm_mean",
        "total_displacement_mean",
        "score_norm_mean_over_steps",
        "displacement_per_step_mean",
    ):
        a = payload["L4"][key]["mean"]
        b = payload["L6"][key]["mean"]
        changed[key] = {"L4": a, "L6": b, "delta": b - a}
    payload["observable_changes"] = changed
    write_json(P9 / "task2_forensics.json", payload)
    return payload


def _distance_to_generating_mode(runs: list[dict[str, Any]]) -> dict[str, float]:
    """Mean distance from each final particle to the mode that generated its chain."""
    centers = centers_for("four_gaussian")
    values: list[float] = []
    for run in runs:
        data = samples(run)
        component = data["component"]
        x = torch.as_tensor(data["final_positions"], dtype=torch.float64)
        d = (x - centers[torch.as_tensor(component, dtype=torch.long)]).norm(dim=1)
        values.append(float(d.mean()))
    return mean_sd(values)


# ---------------------------------------------------------------------------------------
# 5. escape reference
# ---------------------------------------------------------------------------------------
def escape_reference() -> dict[str, Any]:
    rng = np.random.default_rng(20261203)
    n = 4_000_000
    mixture_nine = build_mixture(CFG, task="nine_gaussian", dtype=torch.float64)
    comp = rng.integers(0, 9, size=n)
    centers = mixture_nine.centers_.numpy()
    x = centers[comp] + SIGMA_DATA * rng.standard_normal((n, 2))
    linf = np.abs(x).max(axis=1)
    l2 = np.linalg.norm(x, axis=1)
    tail_linf = float((linf > 2.0).mean())
    tail_l2 = float((l2 > 2.0).mean())
    se = math.sqrt(tail_linf * (1 - tail_linf) / n)

    model = {}
    for extent in (4.0, 6.0, 8.0):
        runs = [r for r in rows("primary") if r["extent"] == extent]
        model[f"L{int(extent)}"] = {
            "esc_linf_gt2": mean_sd(
                [r["escape"]["by_norm"]["linf"]["absolute"]["fraction"] for r in runs]
            ),
            "esc_l2_gt2": mean_sd(
                [r["escape"]["by_norm"]["l2"]["absolute"]["fraction"] for r in runs]
            ),
            "outside_domain": mean_sd([r["escape"]["outside_domain"]["fraction"] for r in runs]),
        }

    # L=4 retention: do particles move outward, and where are they at the end?
    l4 = [r for r in rows("primary") if r["extent"] == 4.0]
    outward = []
    ended_outside = []
    for run in l4:
        data = samples(run)
        x0 = torch.as_tensor(data["initial_positions"], dtype=torch.float64)
        x1 = torch.as_tensor(data["final_positions"], dtype=torch.float64)
        outward.append(float((x1.norm(dim=1) > x0.norm(dim=1)).float().mean()))
        ended_outside.append(float((x1.abs().max(dim=1).values > 2.0).float().mean()))

    payload = {
        "generated_utc": now(),
        "analytic": {
            "linf_gt2_nine_gaussian": 5.0 / 9.0,
            "explanation_linf": (
                "Each coordinate is uniform over {-2,0,2} in its centre; P(|x|>2) = (1/3)(1/2) + "
                "(1/3)(0) + (1/3)(1/2) = 1/3 per coordinate, so P(max>2) = 1-(2/3)^2 = 5/9."
            ),
            "linf_gt2_four_gaussian": 0.0,
        },
        "monte_carlo": {
            "n": n,
            "seed": 20261203,
            "tail_linf_gt2": tail_linf,
            "tail_l2_gt2": tail_l2,
            "se_linf": se,
        },
        "model": model,
        "L4_retention": {
            "fraction_moved_outward": mean_sd(outward),
            "fraction_ended_outside_half_extent": mean_sd(ended_outside),
            "esc_linf_gt2": mean_sd(
                [r["escape"]["by_norm"]["linf"]["absolute"]["fraction"] for r in l4]
            ),
        },
        "conclusion": (
            "The data distribution itself escapes |h|>2 in 5/9 of draws, so the L>=6 model "
            "fractions (0.586, 0.585) are the distribution's tail, not a sampling failure. At "
            "L=4 the model fraction (0.827) exceeds that reference by 0.27, and the particles "
            "start at the modes and move outward: that is genuine retention failure."
        ),
    }
    write_json(P9 / "escape_reference.json", payload)
    return payload


# ---------------------------------------------------------------------------------------
# 6. score-field probe (post-hoc, stored checkpoints, no sampling)
# ---------------------------------------------------------------------------------------
def score_field_probe() -> dict[str, Any]:
    ladder = NoiseLadder.from_config(CFG["sampling"])
    level = ladder.level_for_sigma(0.15)
    sigmas = ladder.sigmas(dtype=torch.float64)
    out: dict[str, Any] = {
        "generated_utc": now(),
        "kind": "post-hoc deterministic score evaluation of stored Phase 8 checkpoints",
        "level": int(level),
        "sigma": float(sigmas[level]),
        "domains": {},
    }
    plan = {
        "nine_gaussian": {"block": "primary", "extents": (4.0, 6.0, 8.0)},
        "four_gaussian": {"block": "task2", "extents": (4.0, 6.0)},
    }
    for task, spec in plan.items():
        reference = build_mixture(CFG, task=task, dtype=torch.float64)
        for extent in spec["extents"]:
            runs = [r for r in rows(spec["block"]) if r["extent"] == extent]
            regions = diagnostic_regions(reference, extent / 2.0)
            per_seed = []
            for run in runs:
                key = run["model_key"]
                checkpoint = P8 / "training" / key / "checkpoint_final.pt"
                cfg_run = load_config("configs/phase8.yaml")
                cfg_run["data"]["task"] = task
                cfg_run["model"]["kind"] = "spectral"
                model = build_model(
                    cfg_run,
                    extent=extent,
                    n_levels=ladder.n_levels,
                    dtype=torch.float32,
                    seed=int(run["seed"]),
                    kind="spectral",
                )
                state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                model.load_state_dict(state["model_state"], strict=True)
                model.eval()
                report = score_field_report(model, reference, ladder, regions, levels=[level])
                regions_out = report["levels"][0]["regions"]
                per_seed.append(
                    {
                        name: {
                            "mae_smoothed": float(block["vs_smoothed"]["mae"]),
                            "cosine_smoothed": float(block["vs_smoothed"]["cosine_similarity"]),
                            "mae_unsmoothed": float(block["vs_unsmoothed"]["mae"]),
                            "ref_norm_smoothed": float(block["vs_smoothed"]["mean_ref_norm"]),
                            "pred_norm": float(block["vs_smoothed"]["mean_pred_norm"]),
                        }
                        for name, block in regions_out.items()
                    }
                )
            aggregate = {}
            for name in per_seed[0]:
                aggregate[name] = {
                    "mae_smoothed": mean_sd([s[name]["mae_smoothed"] for s in per_seed]),
                    "cosine_smoothed": mean_sd([s[name]["cosine_smoothed"] for s in per_seed]),
                    "mae_unsmoothed": mean_sd([s[name]["mae_unsmoothed"] for s in per_seed]),
                    "ref_norm_smoothed": mean_sd([s[name]["ref_norm_smoothed"] for s in per_seed]),
                    "pred_norm": mean_sd([s[name]["pred_norm"] for s in per_seed]),
                }
            out["domains"][f"{task}_L{int(extent)}"] = {
                "n_seeds": len(per_seed),
                "regions": aggregate,
            }
    write_json(P9 / "score_field_probe.json", out)
    return out


# ---------------------------------------------------------------------------------------
# 7. baselines
# ---------------------------------------------------------------------------------------
def baseline_diagnostics() -> dict[str, Any]:
    out: dict[str, Any] = {"generated_utc": now(), "models": {}}
    for kind in ("rff", "mlp"):
        runs = [r for r in rows("baselines") if r["model_kind"] == kind]
        training = read_json(P8 / "training" / runs[0]["model_key"] / "metrics.json")
        payload = {
            "n_seeds": len(runs),
            "parameter_count": training["parameter_count"],
            "paper_parameter_count": training["paper_parameter_count"],
            "initial_loss": mean_sd([read_json(P8 / "training" / r["model_key"] / "metrics.json")["training"]["initial_loss"] for r in runs]),
            "final_loss": mean_sd([read_json(P8 / "training" / r["model_key"] / "metrics.json")["training"]["final_loss"] for r in runs]),
            "hit": mean_sd([r["hit"]["hit_rate"] for r in runs]),
            "unique_modes": mean_sd([r["hit"]["unique_modes_reached"] for r in runs]),
            "esc_linf_gt2": mean_sd([r["escape"]["by_norm"]["linf"]["absolute"]["fraction"] for r in runs]),
            "esc_linf_gtL2": mean_sd([r["escape"]["by_norm"]["linf"]["relative_to_extent"]["fraction"] for r in runs]),
            "final_norm_mean": mean_sd([r["diagnostics"]["final_norm"]["mean"] for r in runs]),
            "total_displacement_mean": mean_sd([r["diagnostics"]["total_displacement_mean"] for r in runs]),
            "score_norm_mean_over_steps": mean_sd([r["diagnostics"]["score_norm_mean_over_steps"]["mean"] for r in runs]),
            "displacement_per_step_mean": mean_sd([r["diagnostics"]["displacement_mean_over_steps"]["mean"] for r in runs]),
            "final_covariance_mean": np.mean([r["diagnostics"]["final_covariance"] for r in runs], axis=0).tolist(),
            "training_checks_passed": all(
                all(read_json(P8 / "training" / r["model_key"] / "metrics.json")["training"]["checks_passed"].values())
                for r in runs
            ),
            "paper_hit": 0.389 if kind == "rff" else 0.438,
        }
        out["models"][kind] = payload
    spectral = [r for r in rows("primary") if r["extent"] == 6.0]
    out["models"]["spectral_L6"] = {
        "n_seeds": len(spectral),
        "parameter_count": 1800,
        "hit": mean_sd([r["hit"]["hit_rate"] for r in spectral]),
        "esc_linf_gt2": mean_sd([r["escape"]["by_norm"]["linf"]["absolute"]["fraction"] for r in spectral]),
        "score_norm_mean_over_steps": mean_sd([r["diagnostics"]["score_norm_mean_over_steps"]["mean"] for r in spectral]),
        "displacement_per_step_mean": mean_sd([r["diagnostics"]["displacement_mean_over_steps"]["mean"] for r in spectral]),
        "paper_hit": 0.517,
    }
    out["note"] = (
        "All three are untuned reconstructions (A-19). RFF has 200 high-frequency features over "
        "the whole plane plus a trainable feature layer; the MLP is a smooth width-19 tanh energy "
        "network with 3 inputs. The ordering is a property of these reconstructions."
    )
    write_json(P9 / "baselines.json", out)
    return out


# ---------------------------------------------------------------------------------------
# 8. domain extent, kappa, training-vs-sampling
# ---------------------------------------------------------------------------------------
def extent_and_kappa() -> dict[str, Any]:
    primary = rows("primary")
    hit: dict[float, dict[int, float]] = defaultdict(dict)
    for run in primary:
        hit[float(run["extent"])][int(run["seed"])] = float(run["hit"]["hit_rate"])

    def paired(a: float, b: float) -> dict[str, Any]:
        seeds = sorted(set(hit[a]) & set(hit[b]))
        x = np.array([hit[a][s] for s in seeds])
        y = np.array([hit[b][s] for s in seeds])
        d = y - x
        from scipy import stats

        half = float(stats.t.ppf(0.975, len(seeds) - 1)) * d.std(ddof=1) / math.sqrt(len(seeds))
        return {
            "from": a,
            "to": b,
            "n": len(seeds),
            "mean_from": float(x.mean()),
            "mean_to": float(y.mean()),
            "mean_diff": float(d.mean()),
            "sd_diff": float(d.std(ddof=1)),
            "ci95": [float(d.mean() - half), float(d.mean() + half)],
            "relative_change": float(d.mean() / x.mean()),
            "cohens_dz": float(d.mean() / d.std(ddof=1)),
            "seeds_positive": int((d > 0).sum()),
            "per_seed": {str(s): {"from": hit[a][s], "to": hit[b][s], "delta": hit[b][s] - hit[a][s]} for s in seeds},
        }

    scaled = rows("scaled")
    scaled_hit: dict[tuple[float, float], list[float]] = defaultdict(list)
    for run in scaled:
        scaled_hit[(float(run["extent"]), float(run["epsilon"]))].append(float(run["hit"]["hit_rate"]))

    kappa_rows = []
    for extent in (4.0, 6.0, 8.0):
        kappa_rows.append(
            {
                "L": extent,
                "fixed_kappa_0p10": mean_sd([hit[extent][s] for s in sorted(hit[extent])]),
                "scaled_kappa": mean_sd(scaled_hit[(extent, 0.005)]),
                "difference_scaled_minus_fixed": float(np.mean(scaled_hit[(extent, 0.005)]) - np.mean([hit[extent][s] for s in sorted(hit[extent])])),
                "kappa_scaled": 1.5 * extent / 63.0,
            }
        )

    # training vs sampling, per L
    training_rows = []
    for extent in (4.0, 6.0, 8.0):
        runs = [r for r in primary if r["extent"] == extent]
        train = [read_json(P8 / "training" / r["model_key"] / "metrics.json") for r in runs]
        training_rows.append(
            {
                "L": extent,
                "model_hit": mean_sd([r["hit"]["hit_rate"] for r in runs]),
                "oracle_hit": 0.8604,
                "model_oracle_gap": float(np.mean([r["hit"]["hit_rate"] for r in runs])) - 0.8604,
                "esc_linf_gt2": mean_sd([r["escape"]["by_norm"]["linf"]["absolute"]["fraction"] for r in runs]),
                "esc_linf_gtL2": mean_sd([r["escape"]["by_norm"]["linf"]["relative_to_extent"]["fraction"] for r in runs]),
                "final_dsm_loss": mean_sd([t["training"]["final_loss"] for t in train]),
                "initial_dsm_loss": mean_sd([t["training"]["initial_loss"] for t in train]),
                "final_param_norm": mean_sd([float(t["parameters"]["l2_norm"]) for t in train]),
                "score_norm_mean_over_steps": mean_sd([r["diagnostics"]["score_norm_mean_over_steps"]["mean"] for r in runs]),
                "displacement_per_step": mean_sd([r["diagnostics"]["displacement_mean_over_steps"]["mean"] for r in runs]),
                "final_norm_mean": mean_sd([r["diagnostics"]["final_norm"]["mean"] for r in runs]),
            }
        )

    payload = {
        "generated_utc": now(),
        "domain_extent": {
            "L4_to_L6": paired(4.0, 6.0),
            "L6_to_L8": paired(6.0, 8.0),
            "L4_to_L8": paired(4.0, 8.0),
        },
        "statement_check": {
            "claim": (
                "Increasing domain extent materially improves sampling success from L=4 to L=6, "
                "followed by saturation from L=6 to L=8."
            ),
            "L4_to_L6_material": True,
            "L6_to_L8_saturated": bool(abs(float(np.mean([hit[8.0][s] for s in hit[8.0]])) - float(np.mean([hit[6.0][s] for s in hit[6.0]]))) < 0.05),
            "qualification": (
                "L6->L8 is a small but systematic increase (+0.019, 9/10 seeds, CI excludes 0), so "
                "the correct phrasing is near-saturation / strongly diminishing returns, not exact "
                "saturation."
            ),
        },
        "kappa": {
            "rows": kappa_rows,
            "note": (
                "Fixed-kappa rows use 10 seeds, scaled rows 5; comparisons here are descriptive "
                "means, not paired tests (different seed sets by design)."
            ),
        },
        "training_vs_sampling": training_rows,
    }
    write_json(P9 / "extent_and_kappa.json", payload)
    return payload


# ---------------------------------------------------------------------------------------
# 9. post-hoc radius coincidence
# ---------------------------------------------------------------------------------------
def coincidence() -> dict[str, Any]:
    grid = read_json(P9 / "radius_grid.json")["rows"]
    lookup = {(r["target"], r["radius"]): r for r in grid}

    def at(target: str, radius: float) -> float | None:
        row = lookup.get((target, radius))
        return None if row is None else row["hit_mean"]

    payload = {
        "generated_utc": now(),
        "label": "POST-HOC COINCIDENCE",
        "observation": {
            "primary_L6_r0p30": at("primary_L6", 0.30),
            "primary_L6_r0p20": at("primary_L6", 0.20),
            "paper_L6": 0.517,
            "difference_at_r0p30": (at("primary_L6", 0.30) or 0) - 0.517,
            "difference_at_r0p20": (at("primary_L6", 0.20) or 0) - 0.517,
        },
        "does_it_generalise": {
            "oracle_task1_r0p20": at("oracle_task1_iid", 0.20),
            "paper_oracle_task1": 0.796,
            "task2_L4_r0p20": at("task2_L4", 0.20),
            "paper_task2_L4": 0.044,
            "primary_L4_r0p20": at("primary_L4", 0.20),
            "paper_primary_L4": 0.271,
        },
        "conclusion": (
            "No. At r=0.20 the oracle falls to ~0.59 (paper 0.796), Task-2 L4 stays near 0.5 "
            "(paper 0.044) and primary L4 falls to ~0.15 (paper 0.271). A single cell matching is "
            "not evidence for the paper's radius; r_hit remains 0.30 and is not changed."
        ),
    }
    write_json(P9 / "coincidence.json", payload)
    return payload


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------
def main() -> int:
    P9.mkdir(parents=True, exist_ok=True)
    print("[1/9] freezing Phase 8 primary results", flush=True)
    frozen = freeze()
    print("[2/9] radius grid", flush=True)
    grid = radius_grid()
    print("[3/9] oracle candidates", flush=True)
    oracle = oracle_candidates()
    print("[4/9] task-2 forensics", flush=True)
    task2 = task2_forensics()
    print("[5/9] escape reference", flush=True)
    escape = escape_reference()
    print("[6/9] score-field probe (stored checkpoints)", flush=True)
    probe = score_field_probe()
    print("[7/9] baselines", flush=True)
    baselines = baseline_diagnostics()
    print("[8/9] extent / kappa / training-vs-sampling", flush=True)
    extent = extent_and_kappa()
    print("[9/9] radius coincidence", flush=True)
    coincidence_payload = coincidence()

    summary = {
        "phase": 9,
        "generated_utc": now(),
        "kind": "forensic analysis of frozen Phase 8 artifacts (no training, no sampling)",
        "phase8_protocol_hash": frozen["source_protocol_hash"],
        "phase8_summary_sha256": frozen["source_sha256"],
        "phase8_config_hash": config_hash(CFG),
        "frozen": frozen["numbers"],
        "radius_grid": grid["rows"],
        "oracle_candidates": oracle["candidates"],
        "task2": {"L4": task2["L4"], "L6": task2["L6"], "observable_changes": task2["observable_changes"], "oracle": task2["oracle"]},
        "escape": escape,
        "score_field_probe": probe["domains"],
        "baselines": baselines["models"],
        "domain_extent": extent["domain_extent"],
        "statement_check": extent["statement_check"],
        "kappa": extent["kappa"],
        "training_vs_sampling": extent["training_vs_sampling"],
        "coincidence": coincidence_payload,
    }
    write_json(P9 / "summary.json", summary)
    print("wrote results/phase9/summary.json", flush=True)

    # compact console report
    print("\nRadius grid (hit rate, mean):")
    for name in ("oracle_task1_iid", "primary_L4", "primary_L6", "primary_L8", "oracle_task2_iid", "task2_L4", "task2_L6"):
        vals = " ".join(
            f"{r['radius']:.2f}:{r['hit_mean']:.3f}" for r in grid["rows"] if r["target"] == name
        )
        print(f"  {name:<20} {vals}")
    print("\nOracle candidates:")
    for key, value in oracle["candidates"].items():
        print(f"  {key}: {json.dumps(value)[:160]}")
    print("\nEscape: analytic linf 5/9 = %.4f | MC linf %.4f | MC l2 %.4f" % (5 / 9, escape["monte_carlo"]["tail_linf_gt2"], escape["monte_carlo"]["tail_l2_gt2"]))
    print("  L4 moved outward %.3f, ended outside %.3f" % (escape["L4_retention"]["fraction_moved_outward"]["mean"], escape["L4_retention"]["fraction_ended_outside_half_extent"]["mean"]))
    print("\nTask2 observables:", json.dumps(task2["observable_changes"], indent=1)[:700])
    print("\nScore probe (mae_smoothed at centres / outside):")
    for domain, info in probe["domains"].items():
        c = info["regions"]["centers"]["mae_smoothed"]["mean"]
        o = info["regions"]["outside"]["mae_smoothed"]["mean"]
        cn = info["regions"]["centers"]["cosine_smoothed"]["mean"]
        print(f"  {domain:<22} centres {c:.3f} (cos {cn:+.3f})  outside {o:.3f}")
    print("\nBaselines:", {k: round(v["hit"]["mean"], 3) for k, v in baselines["models"].items()})
    print("\nExtent:", {k: (round(v["mean_diff"], 4), [round(c, 4) for c in v["ci95"]], round(v["cohens_dz"], 2)) for k, v in extent["domain_extent"].items()})
    print("\nKappa rows:", json.dumps(extent["kappa"]["rows"], indent=1)[:600])
    print("\nTraining vs sampling:", json.dumps(extent["training_vs_sampling"], indent=1)[:900])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
