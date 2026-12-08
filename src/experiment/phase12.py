"""Phase 12 — measurement-resolution reanalysis of frozen Phase 11 final positions.

This module is purely retrospective. It reads Phase 11 ``metrics.json`` and ``samples.npz``
read-only and recomputes:

* fixed-radius vs sigma-normalised hit (Question A);
* absolute vs sigma-normalised escape (Question B);
* contact-geometry descriptors and their explanatory power at ``rho = 0`` (Question C);
* a descriptive A/B/C mechanism decomposition.

No model is trained, no sampler is run, no Phase 8/9/10/11 artifact is written. All choices are
fixed in ``docs/PHASE12_PROTOCOL.md`` and ``configs/phase12.yaml`` before execution.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats
from scipy.stats import norm

from src.config import config_hash, load_config
from src.experiment.phase8 import read_json, write_json

PHASE_ROOT = Path("results/phase12")
FROZEN_DIRS = (
    "results/phase8",
    "results/phase9",
    "results/phase10",
    "results/phase11",
)
FROZEN_DOC_GLOBS = (
    "docs/PHASE8_PROTOCOL.md", "docs/PHASE8_RESULTS.md", "docs/PHASE8_DEFECT_BASELINES.md",
    "docs/PHASE9_PROTOCOL.md", "docs/PHASE9_RESULTS.md", "docs/PHASE9_FORENSICS.md",
    "docs/PHASE10_PROTOCOL.md", "docs/PHASE10_RESULTS.md",
    "docs/PHASE11_PROTOCOL.md", "docs/PHASE11_RESULTS.md",
    "configs/phase8.yaml", "configs/phase9.yaml", "configs/phase10.yaml", "configs/phase11.yaml",
    "src/experiment/phase8.py", "src/experiment/phase9.py", "src/experiment/phase10.py",
    "src/experiment/phase11.py", "scripts/05_phase8.py", "scripts/06_phase9_forensics.py",
    "scripts/07_phase10.py", "scripts/08_phase11.py",
)


# ---------------------------------------------------------------------------------------
# provenance / inventory
# ---------------------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(root: str | Path = ".") -> dict[str, Any]:
    """Byte hashes of all frozen Phase 8-11 artifacts (read-only)."""
    root = Path(root)
    files: dict[str, Any] = {}
    seen: set[str] = set()
    for rel_dir in FROZEN_DIRS:
        base = root / rel_dir
        if not base.exists():
            continue
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            rel = str(path.relative_to(root)).replace("\\", "/")
            files[rel] = {"sha256": sha256_file(path), "size": path.stat().st_size}
            seen.add(rel)
    for rel in FROZEN_DOC_GLOBS:
        path = root / rel
        if path.exists():
            key = str(path.relative_to(root)).replace("\\", "/")
            files[key] = {"sha256": sha256_file(path), "size": path.stat().st_size}
            seen.add(key)
    return {"n_files": len(files), "files": files}


def _diff_inventory(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    b = before["files"]
    a = after["files"]
    added = sorted(set(a) - set(b))
    removed = sorted(set(b) - set(a))
    changed = sorted(k for k in set(a) & set(b) if a[k]["sha256"] != b[k]["sha256"])
    return {
        "unchanged": not added and not removed and not changed,
        "added": added,
        "removed": removed,
        "changed": changed,
        "n_before": before["n_files"],
        "n_after": after["n_files"],
    }


# ---------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------
def contact_descriptors(cond: Mapping[str, Any]) -> dict[str, Any]:
    """Contact-geometry descriptors computable from the frozen geometry alone."""
    half = float(cond["half_extent"])
    sigma = float(cond["sigma"])
    centers = [(float(x), float(y)) for x, y in cond["centers"]]
    clear = [half - max(abs(x), abs(y)) for x, y in centers]

    def band_mass(width_sigma: float) -> float:
        b = width_sigma * sigma
        per_mode = []
        for mx, my in centers:
            px = (1.0 - norm.cdf((half - b - mx) / sigma)) + norm.cdf((-(half - b) - mx) / sigma)
            py = (1.0 - norm.cdf((half - b - my) / sigma)) + norm.cdf((-(half - b) - my) / sigma)
            per_mode.append(px + py - px * py)
        return float(np.mean(per_mode))

    analytic = cond.get("analytic_mass", {})
    n_wall = int(analytic.get("n_wall_contacts", 0))
    n_comp = int(analytic.get("n_components_touching_wall", 0))
    return {
        "n_wall_contacts": n_wall,
        "n_components_touching_wall": n_comp,
        "contact_incidence": n_wall / 18.0,
        "frac_modes_touching_wall": n_comp / 9.0,
        "min_clearance_sigma": float(min(clear) / sigma),
        "mean_clearance_sigma": float(np.mean(clear) / sigma),
        "band_mass_1sigma": band_mass(1.0),
        "band_mass_2sigma": band_mass(2.0),
    }


# ---------------------------------------------------------------------------------------
# metrics recomputation from stored final positions
# ---------------------------------------------------------------------------------------
def nearest_mode_distance(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    delta = points[:, None, :] - centers[None, :, :]
    return np.sqrt((delta ** 2).sum(axis=-1)).min(axis=1)


def hit_fraction(points: np.ndarray, centers: np.ndarray, radius: float, inclusive: bool = True) -> float:
    dist = nearest_mode_distance(points, centers)
    mask = dist <= radius if inclusive else dist < radius
    return float(mask.mean())


def linf(points: np.ndarray) -> np.ndarray:
    return np.abs(points).max(axis=1)


def escape_fraction(points: np.ndarray, threshold: float) -> float:
    return float((linf(points) > float(threshold)).mean())


def outside_fraction(points: np.ndarray, extent: float) -> float:
    half = float(extent) / 2.0
    return float((np.abs(points) > half).any(axis=1).mean())


def run_row(metrics: Mapping[str, Any], samples_path: Path, cfg: Mapping[str, Any]) -> dict[str, Any]:
    cond = metrics["condition"]
    sigma = float(cond["sigma"])
    extent = float(cond["extent"])
    centers = np.asarray(cond["centers"], dtype=np.float64)
    final = np.load(samples_path)["final_positions"].astype(np.float64)

    nh = cfg["phase12"]["normalized_hit"]
    ne = cfg["phase12"]["normalized_escape"]
    c = float(nh["c"])
    inclusive = bool(nh["inclusive"])

    fixed_hit = hit_fraction(final, centers, float(cfg.get("_fixed_radius", 0.30)), inclusive=bool(cfg.get("_inclusive", True)))
    hit_norm = hit_fraction(final, centers, c * sigma, inclusive=inclusive)
    robustness = {
        f"c{_label(mult)}": hit_fraction(final, centers, float(mult) * sigma, inclusive=inclusive)
        for mult in nh["robustness_c"]
    }

    abs2 = escape_fraction(final, float(ne["absolute_thresholds"][0]))
    abs3 = escape_fraction(final, float(ne["absolute_thresholds"][1]))
    norm_vals = linf(final) / sigma
    esc_q1 = float((norm_vals > float(ne["q1"])).mean())
    esc_q2 = float((norm_vals > float(ne["q2"])).mean())
    outside = outside_fraction(final, extent)
    analytic_out = float(cond["analytic_mass"]["mass_out"])

    stored_hit = metrics.get("hit", {}).get("hit_rate")
    stored_abs2 = metrics.get("diagnostics", {}).get("esc_linf_gt2")
    stored_outside = metrics.get("diagnostics", {}).get("outside_domain")

    contact = contact_descriptors(cond)
    score = metrics.get("score", {}).get("boundary_probe", {}).get("summary", {})

    return {
        "run_id": metrics["run_id"],
        "condition_key": cond["key"],
        "family": cond["family"],
        "rho": float(cond["rho"]),
        "d": float(cond["d"]),
        "sigma": sigma,
        "extent": extent,
        "spacing": float(cond["spacing"]),
        "layout": cond["layout"],
        "seed": int(metrics["seed"]),
        "n_particles": int(metrics["n_particles"]),
        # recomputed endpoints
        "hit_fixed": fixed_hit,
        "hit_norm_c2": hit_norm,
        "hit_norm_robustness": robustness,
        "escape_abs_2": abs2,
        "escape_abs_3": abs3,
        "escape_norm_q1": esc_q1,
        "escape_norm_q2": esc_q2,
        "outside_domain": outside,
        "analytic_mass_out": analytic_out,
        "mass_out_empirical": outside,
        # stored endpoints for agreement checks
        "stored_hit_rate": stored_hit,
        "stored_escape_abs_2": stored_abs2,
        "stored_outside_domain": stored_outside,
        "hit_recompute_absdiff": abs(fixed_hit - float(stored_hit)) if stored_hit is not None else None,
        "escape_recompute_absdiff": abs(abs2 - float(stored_abs2)) if stored_abs2 is not None else None,
        "outside_recompute_absdiff": abs(outside - float(stored_outside)) if stored_outside is not None else None,
        # score distortion
        "probe_inward_cosine": _num(score.get("inward_cosine")),
        "probe_inward_relative": _num(score.get("inward_relative")),
        "probe_inward_mae_norm": _num(score.get("inward_mae_norm")),
        "boundary_mae_norm": _num(score.get("boundary_mae_norm")),
        "reference_sigma": _num(metrics.get("score", {}).get("reference_sigma")),
        # contact geometry
        **contact,
        # provenance
        "protocol_hash": metrics.get("protocol_hash"),
        "config_hash": metrics.get("config_hash"),
        "checkpoint_sha256": metrics.get("checkpoint", {}).get("sha256"),
        "source_metrics": f"results/phase11/runs/{metrics['run_id']}/metrics.json",
        "source_samples": f"results/phase11/runs/{metrics['run_id']}/samples.npz",
    }


def _label(value: float) -> str:
    return f"{float(value):g}".replace(".", "p").replace("-", "m")


def _num(value: Any) -> float | None:
    return None if value is None else float(value)


# ---------------------------------------------------------------------------------------
# statistics helpers
# ---------------------------------------------------------------------------------------
def ols(y: np.ndarray, X: np.ndarray) -> dict[str, Any]:
    """OLS with an intercept. X is (n, p) without intercept column."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    design = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ beta
    resid = y - fitted
    tss = float(((y - y.mean()) ** 2).sum())
    rss = float((resid ** 2).sum())
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")
    p = X.shape[1]
    adj = 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1) if n - p - 1 > 0 else float("nan")
    return {
        "n": n,
        "p": p,
        "r2": float(r2),
        "adj_r2": float(adj),
        "rss": rss,
        "residual_rms": float(math.sqrt(rss / n)),
        "coefficients": [float(b) for b in beta],
    }


def vif_of(target: np.ndarray, others: np.ndarray) -> float:
    target = np.asarray(target, dtype=np.float64)
    others = np.asarray(others, dtype=np.float64)
    if others.ndim == 1:
        others = others[:, None]
    if others.shape[1] == 0:
        return 1.0
    fit = ols(target, others)
    r2 = fit["r2"]
    return float(1.0 / (1.0 - r2)) if r2 < 1.0 else float("inf")


def paired_stats(a: Sequence[float], b: Sequence[float], *, seed: int, n_resamples: int, ci: float) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    out: dict[str, Any] = {"n": int(n), "mean_delta": float(diff.mean()), "sd_delta": float(diff.std(ddof=1)) if n > 1 else 0.0}
    if n > 1 and np.any(diff != 0):
        t, p_t = stats.ttest_rel(a, b)
        out["paired_t"] = float(t)
        out["paired_t_p"] = float(p_t)
        try:
            w, p_w = stats.wilcoxon(a, b, zero_method="wilcox")
            out["wilcoxon_stat"] = float(w)
            out["wilcoxon_p"] = float(p_w)
        except ValueError:
            out["wilcoxon_stat"] = None
            out["wilcoxon_p"] = None
        sd = diff.std(ddof=1)
        out["cohen_dz"] = float(diff.mean() / sd) if sd > 0 else float("inf")
        rng = np.random.default_rng(seed)
        boot = rng.choice(diff, size=(n_resamples, n), replace=True).mean(axis=1)
        lo = float(np.percentile(boot, 100 * (1 - ci) / 2))
        hi = float(np.percentile(boot, 100 * (1 + ci) / 2))
        out["bootstrap_ci"] = [lo, hi]
    else:
        out.update({"paired_t": None, "paired_t_p": None, "wilcoxon_stat": None, "wilcoxon_p": None,
                    "cohen_dz": None, "bootstrap_ci": None})
    return out


def collapse_stats(y: Sequence[float], groups: Sequence[Any]) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.float64)
    groups = list(groups)
    n = len(y)
    tss = float(((y - y.mean()) ** 2).sum())
    buckets: dict[Any, list[float]] = {}
    for value, key in zip(y, groups):
        buckets.setdefault(key, []).append(float(value))
    ss_within = sum(sum((v - np.mean(vals)) ** 2 for v in vals) for vals in buckets.values())
    k = len(buckets)
    dof = n - k
    resid_sd = float(math.sqrt(ss_within / dof)) if dof > 0 else float("nan")
    overall_sd = float(y.std(ddof=1))
    pairs: list[float] = []
    for vals in buckets.values():
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                pairs.append(abs(vals[i] - vals[j]))
    return {
        "n": n,
        "n_groups": k,
        "residual_sd": resid_sd,
        "residual_sd_norm": float(resid_sd / overall_sd) if overall_sd > 0 else float("nan"),
        "overall_sd": overall_sd,
        "explained": float(1.0 - ss_within / tss) if tss > 0 else float("nan"),
        "match_diff": float(np.mean(pairs)) if pairs else None,
        "n_pairs": len(pairs),
    }


def same_rho_dispersion(aggs: Sequence[Mapping[str, Any]], endpoint: str) -> list[dict[str, Any]]:
    by_rho: dict[float, list[float]] = {}
    for a in aggs:
        val = a[endpoint]
        if val is None:
            continue
        by_rho.setdefault(float(a["rho"]), []).append(float(val))
    rows = []
    for rho in sorted(by_rho):
        vals = np.asarray(by_rho[rho], dtype=np.float64)
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append({
            "rho": rho,
            "n": len(vals),
            "mean": mean,
            "sd": sd,
            "cv": float(sd / mean) if mean != 0 else None,
            "range": float(vals.max() - vals.min()),
        })
    return rows


# ---------------------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------------------
ENDPOINTS = (
    "hit_fixed", "hit_norm_c2", "escape_abs_2", "escape_abs_3",
    "escape_norm_q1", "escape_norm_q2", "outside_domain", "analytic_mass_out",
    "probe_inward_cosine", "probe_inward_relative", "probe_inward_mae_norm", "boundary_mae_norm",
)


def aggregate(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_cond: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_cond.setdefault(row["condition_key"], []).append(row)
    out = []
    for key, members in by_cond.items():
        first = members[0]
        agg: dict[str, Any] = {
            "condition_key": key,
            "family": first["family"],
            "rho": first["rho"],
            "d": first["d"],
            "sigma": first["sigma"],
            "extent": first["extent"],
            "spacing": first["spacing"],
            "layout": first["layout"],
            "n_seeds": len(members),
        }
        for name in ENDPOINTS:
            vals = [float(m[name]) for m in members if m[name] is not None]
            agg[name] = float(np.mean(vals)) if vals else None
            agg[f"{name}__sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        for name in ("n_wall_contacts", "n_components_touching_wall", "contact_incidence",
                     "frac_modes_touching_wall", "min_clearance_sigma", "mean_clearance_sigma",
                     "band_mass_1sigma", "band_mass_2sigma"):
            agg[name] = float(first[name])
        out.append(agg)
    out.sort(key=lambda a: (a["family"], a["sigma"], a["rho"]))
    return out


# ---------------------------------------------------------------------------------------
# analysis blocks
# ---------------------------------------------------------------------------------------
def collapse_block(aggs: Sequence[Mapping[str, Any]], endpoints: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ep in endpoints:
        y = [float(a[ep]) for a in aggs]
        rho_groups = [round(float(a["rho"]), 9) for a in aggs]
        d_groups = [round(float(a["d"]), 9) for a in aggs]
        L_groups = [round(float(a["extent"]), 9) for a in aggs]
        stats_rho = collapse_stats(y, rho_groups)
        stats_d = collapse_stats(y, d_groups)
        stats_L = collapse_stats(y, L_groups)
        r2_rho = ols(y, [[a["rho"]] for a in aggs])["r2"]
        r2_d = ols(y, [[a["d"]] for a in aggs])["r2"]
        r2_L = ols(y, [[a["extent"]] for a in aggs])["r2"]
        def improvement(base: Mapping[str, Any]) -> float:
            if not base["residual_sd"] or not stats_rho["residual_sd"]:
                return float("nan")
            return float(1.0 - stats_rho["residual_sd"] / base["residual_sd"])
        out[ep] = {
            "rho": stats_rho, "raw_d": stats_d, "raw_L": stats_L,
            "r2_rho": r2_rho, "r2_d": r2_d, "r2_L": r2_L,
            "improvement_vs_d": improvement(stats_d),
            "improvement_vs_L": improvement(stats_L),
            "same_rho": same_rho_dispersion(aggs, ep),
        }
    return out


def contact_block(aggs: Sequence[Mapping[str, Any]], endpoints: Sequence[str], cfg: Mapping[str, Any]) -> dict[str, Any]:
    acfg = cfg["phase12"]["analysis"]
    rho = np.array([float(a["rho"]) for a in aggs])
    zero = [a for a in aggs if abs(float(a["rho"])) < 1e-12]
    out: dict[str, Any] = {"incremental": {}, "rho0_subset": {}, "collinearity": {}, "descriptors": {}}
    for contact in ("n_components_touching_wall", "band_mass_1sigma", "contact_incidence", "mean_clearance_sigma"):
        cvals = np.array([float(a[contact]) for a in aggs])
        out["descriptors"][contact] = {
            "min": float(cvals.min()), "max": float(cvals.max()), "mean": float(cvals.mean()),
            "sd": float(cvals.std(ddof=1)),
            "corr_rho": float(np.corrcoef(cvals, rho)[0, 1]) if cvals.std() > 0 else None,
            "corr_L": float(np.corrcoef(cvals, [float(a["extent"]) for a in aggs])[0, 1]) if cvals.std() > 0 else None,
            "corr_spacing": float(np.corrcoef(cvals, [float(a["spacing"]) for a in aggs])[0, 1]) if cvals.std() > 0 else None,
        }
    for ep in endpoints:
        y = np.array([float(a[ep]) for a in aggs])
        base = ols(y, rho[:, None])
        entry = {"base_r2": base["r2"], "base_adj_r2": base["adj_r2"], "per_descriptor": {}}
        for contact in ("n_components_touching_wall", "band_mass_1sigma"):
            cvals = np.array([float(a[contact]) for a in aggs])
            full = ols(y, np.column_stack([rho, cvals]))
            vif = vif_of(cvals, rho[:, None])
            entry["per_descriptor"][contact] = {
                "r2": full["r2"], "adj_r2": full["adj_r2"],
                "delta_r2": float(full["r2"] - base["r2"]),
                "rho_coef_before": base["coefficients"][1],
                "rho_coef_after": full["coefficients"][1],
                "contact_coef": full["coefficients"][2],
                "vif_contact": vif,
            }
        # rho = 0 subset
        y0 = np.array([float(a[ep]) for a in zero])
        sub: dict[str, Any] = {"n": len(zero)}
        for contact in ("n_components_touching_wall", "band_mass_1sigma"):
            c0 = np.array([float(a[contact]) for a in zero])
            if c0.std() > 0:
                fit = ols(y0, c0[:, None])
                sub[contact] = {"r2": fit["r2"], "adj_r2": fit["adj_r2"], "slope": fit["coefficients"][1]}
            else:
                sub[contact] = {"r2": None, "adj_r2": None, "slope": None, "note": "constant within rho=0"}
        entry["rho0_subset"] = sub
        out["incremental"][ep] = entry
    # summary of design separability at rho=0
    out["rho0_design"] = [
        {
            "condition_key": a["condition_key"], "family": a["family"], "sigma": a["sigma"],
            "extent": a["extent"], "spacing": a["spacing"],
            "n_components_touching_wall": a["n_components_touching_wall"],
            "band_mass_1sigma": a["band_mass_1sigma"],
        }
        for a in zero
    ]
    # decision inputs
    dR2_max = -1.0
    rho0_max = -1.0
    vif_all_high = True
    for ep in endpoints:
        e = out["incremental"][ep]
        for contact, payload in e["per_descriptor"].items():
            dR2_max = max(dR2_max, float(payload["delta_r2"]))
            if float(payload["vif_contact"]) <= acfg["vif_identifiability"]:
                vif_all_high = False
        for contact, payload in e["rho0_subset"].items():
            if isinstance(payload, dict) and payload.get("r2") is not None:
                rho0_max = max(rho0_max, float(payload["r2"]))
    out["decision_inputs"] = {
        "delta_r2_max": dR2_max, "rho0_explained_max": rho0_max, "all_vif_above_threshold": vif_all_high,
    }
    return out


def mechanism_block(aggs: Sequence[Mapping[str, Any]], endpoints: Sequence[str], cfg: Mapping[str, Any]) -> dict[str, Any]:
    acfg = cfg["phase12"]["analysis"]
    predictors = {
        "A_mass": lambda a: float(a["analytic_mass_out"]),
        "B_cos": lambda a: float(a["probe_inward_cosine"]),
        "B_rel": lambda a: float(a["probe_inward_relative"]),
        "contact": lambda a: float(a["contact_incidence"]),
        "clearance": lambda a: float(a["mean_clearance_sigma"]),
        "rho": lambda a: float(a["rho"]),
    }
    out: dict[str, Any] = {"models": {}, "identifiability": {}}
    for ep in endpoints:
        y = np.array([float(a[ep]) for a in aggs])
        cols = {k: np.array([f(a) for a in aggs]) for k, f in predictors.items()}
        def fit(names: Sequence[str]) -> dict[str, Any]:
            X = np.column_stack([cols[n] for n in names]) if names else np.zeros((len(y), 0))
            return ols(y, X)
        m0 = fit([])
        mA = fit(["A_mass"])
        mAB = fit(["A_mass", "B_cos", "B_rel"])
        mABG = fit(["A_mass", "B_cos", "B_rel", "contact", "clearance"])
        mALL = fit(["A_mass", "B_cos", "B_rel", "contact", "clearance", "rho"])
        unique = {}
        for name in predictors:
            reduced = [n for n in predictors if n != name]
            unique[name] = float(mALL["r2"] - fit(reduced)["r2"])
        out["models"][ep] = {
            "M0": m0, "MA": mA, "MAB": mAB, "MABG": mABG, "MALL": mALL,
            "sequential": {
                "A": float(mA["r2"] - m0["r2"]),
                "B_given_A": float(mAB["r2"] - mA["r2"]),
                "geometry_given_AB": float(mABG["r2"] - mAB["r2"]),
                "rho_given_ABG": float(mALL["r2"] - mABG["r2"]),
            },
            "unique": unique,
            "residual_fraction": float(1.0 - mALL["r2"]),
            "residual_rms": mALL["residual_rms"],
        }
    # global collinearity diagnostic
    names = list(predictors)
    matrix = np.column_stack([[predictors[n](a) for a in aggs] for n in names])
    corr = np.corrcoef(matrix, rowvar=False)
    high_pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = float(corr[i, j])
            if abs(r) > acfg["corr_identifiability"]:
                high_pairs.append({"pair": [names[i], names[j]], "pearson_r": r})
    vifs = {}
    for i, n in enumerate(names):
        others = np.delete(matrix, i, axis=1)
        vifs[n] = vif_of(matrix[:, i], others)
    out["identifiability"] = {
        "predictors": names,
        "correlation": [[float(x) for x in row] for row in corr],
        "high_correlation_pairs": high_pairs,
        "vif": vifs,
        "non_identifiable": bool(high_pairs) or any(v > acfg["vif_identifiability"] for v in vifs.values()),
    }
    return out


def _decision_normalized_hit(collapse: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    acfg = cfg["phase12"]["analysis"]
    entry = collapse["hit_norm_c2"]
    I_norm = float(entry["improvement_vs_L"])
    r2_rho = float(entry["r2_rho"])
    r2_L = float(entry["r2_L"])
    cvs = [row["cv"] for row in entry["same_rho"] if row["cv"] is not None]
    cv_max = max(cvs) if cvs else float("nan")
    reasons = []
    if I_norm >= acfg["hit_improvement_supported"] and r2_rho >= r2_L and cv_max >= acfg["hit_collapse_cv_present"]:
        verdict = "SUPPORTED"
        reasons.append("rho retains >=10% residual-SD advantage over L and the cross-family collapse remains weak")
    elif I_norm <= 0.0 and r2_rho < r2_L:
        verdict = "REFUTED"
        reasons.append("rho is no longer better than raw L under normalisation")
    elif (I_norm < acfg["hit_improvement_supported"]) or (cv_max < acfg["hit_collapse_cv_strong"]):
        verdict = "WEAKENED"
        reasons.append("normalisation changes one of the two qualitative Phase 11 conclusions")
    else:
        verdict = "UNRESOLVED"
        reasons.append("statistics do not satisfy any pre-registered condition")
    return {
        "verdict": verdict,
        "inputs": {"I_norm_vs_L": I_norm, "r2_rho": r2_rho, "r2_L": r2_L, "same_rho_cv_max": cv_max},
        "thresholds": {
            "improvement_supported": acfg["hit_improvement_supported"],
            "collapse_cv_present": acfg["hit_collapse_cv_present"],
            "collapse_cv_strong": acfg["hit_collapse_cv_strong"],
        },
        "reasons": reasons,
    }


def _decision_normalized_escape(collapse: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    acfg = cfg["phase12"]["analysis"]
    entry = collapse["escape_norm_q1"]
    r2_rho = float(entry["r2_rho"])
    r2_L = float(entry["r2_L"])
    I_esc = float(entry["improvement_vs_L"])
    gap = r2_L - r2_rho
    if r2_L > r2_rho and I_esc <= 0.0:
        verdict = "SUPPORTED"
        reason = "raw L still explains normalised escape better than rho"
    elif (r2_rho - r2_L) > acfg["escape_refuted_r2_gap"]:
        verdict = "REFUTED"
        reason = "rho now clearly better than raw L for normalised escape"
    elif abs(gap) < acfg["escape_weakened_r2_gap"] or I_esc > 0.0:
        verdict = "WEAKENED"
        reason = "L advantage shrinks or rho advantage appears, without a decisive rho win"
    else:
        verdict = "UNRESOLVED"
        reason = "no pre-registered condition satisfied"
    return {
        "verdict": verdict,
        "inputs": {"r2_rho": r2_rho, "r2_L": r2_L, "r2_gap_L_minus_rho": gap, "I_esc_vs_L": I_esc},
        "thresholds": {"refuted_gap": acfg["escape_refuted_r2_gap"], "weakened_gap": acfg["escape_weakened_r2_gap"]},
        "reasons": [reason],
    }


def _decision_contact(contact: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    acfg = cfg["phase12"]["analysis"]
    di = contact["decision_inputs"]
    dR2 = float(di["delta_r2_max"])
    rho0 = float(di["rho0_explained_max"])
    if di["all_vif_above_threshold"]:
        verdict = "UNRESOLVED"
        reason = "all primary contact descriptors are collinear with rho/design (VIF above threshold)"
    elif dR2 >= acfg["contact_dr2_refuted"] or rho0 >= acfg["contact_rho0_resid_refuted"]:
        verdict = "REFUTED"
        reason = "contact geometry carries material information beyond rho"
    elif dR2 < acfg["contact_dr2_supported"] and rho0 < acfg["contact_rho0_resid_supported"]:
        verdict = "SUPPORTED"
        reason = "contact descriptors add little beyond rho and explain little of the rho=0 residual"
    else:
        verdict = "WEAKENED"
        reason = "contact descriptors add a modest amount beyond rho"
    return {
        "verdict": verdict,
        "inputs": {"delta_r2_max": dR2, "rho0_explained_max": rho0, "all_vif_above_threshold": di["all_vif_above_threshold"]},
        "thresholds": {
            "dr2_refuted": acfg["contact_dr2_refuted"], "dr2_supported": acfg["contact_dr2_supported"],
            "rho0_refuted": acfg["contact_rho0_resid_refuted"], "rho0_supported": acfg["contact_rho0_resid_supported"],
        },
        "reasons": [reason],
    }


def _decision_method(Q121: Mapping[str, Any], Q122: Mapping[str, Any], Q123: Mapping[str, Any],
                     mechanism: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    gate = cfg["phase12"]["analysis"]["mechanism_r2_gate"]
    mab_hit = float(mechanism["models"]["hit_norm_c2"]["MAB"]["r2"])
    if Q121["verdict"] == "SUPPORTED" and Q122["verdict"] == "SUPPORTED" and Q123["verdict"] == "SUPPORTED" and mab_hit >= gate:
        verdict = "YES"
        reason = "all of Q12.1-Q12.3 supported and A+B explains the primary endpoint above the gate"
    elif Q121["verdict"] == "REFUTED" or Q123["verdict"] == "REFUTED":
        verdict = "NO"
        reason = "a primary measurement or geometry conclusion is refuted"
    else:
        verdict = "UNRESOLVED"
        reason = "evidence is not strong enough to justify method design"
    return {"verdict": verdict, "inputs": {"MAB_r2_hit_norm_c2": mab_hit, "gate": gate}, "reasons": [reason]}


# ---------------------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------------------
def plot_all(cfg: Mapping[str, Any], aggs: Sequence[Mapping[str, Any]]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = PHASE_ROOT / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {"A_varying_L": "C0", "B_translate": "C1", "C_vary_sigma": "C2", "D_vary_spacing": "C3"}
    markers = {"A_varying_L": "o", "B_translate": "s", "C_vary_sigma": "^", "D_vary_spacing": "D"}
    written = []

    def series_for(family: str, sigma: float | None):
        return [a for a in aggs if a["family"] == family and (sigma is None or round(float(a["sigma"]), 6) == round(sigma, 6))]

    def draw(ax, endpoint: str, x_key: str):
        for family in ("A_varying_L", "B_translate", "D_vary_spacing"):
            entries = series_for(family, None)
            xs = [float(a[x_key]) for a in entries]
            ys = [float(a[endpoint]) for a in entries]
            ax.plot(xs, ys, marker=markers[family], color=colors[family], label=family, linestyle="-")
        for sigma in sorted({round(float(a["sigma"]), 6) for a in aggs if a["family"] == "C_vary_sigma"}):
            entries = series_for("C_vary_sigma", sigma)
            xs = [float(a[x_key]) for a in entries]
            ys = [float(a[endpoint]) for a in entries]
            ax.plot(xs, ys, marker="^", color=colors["C_vary_sigma"], linestyle="--", label=f"C sigma={sigma:g}")
        ax.set_xlabel(x_key)
        ax.set_ylabel(endpoint)

    specs = [
        ("hit_fixed", "hit_fixed_vs_rho"),
        ("hit_norm_c2", "hit_norm_vs_rho"),
        ("escape_abs_2", "escape_abs_vs_rho"),
        ("escape_norm_q1", "escape_norm_vs_rho"),
        ("outside_domain", "outside_vs_rho"),
    ]
    for endpoint, name in specs:
        fig, ax = plt.subplots(figsize=(7.0, 4.8))
        draw(ax, endpoint, "rho")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_title(f"{endpoint} vs rho")
        fig.tight_layout()
        path = out_dir / f"plot_{name}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        written.append(str(path))

    # paired fixed vs normalised, condition means
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for family in ("A_varying_L", "B_translate", "C_vary_sigma", "D_vary_spacing"):
        entries = series_for(family, None)
        ax.scatter([a["hit_fixed"] for a in entries], [a["hit_norm_c2"] for a in entries],
                   color=colors[family], marker=markers[family], label=family)
    lims = [0, 1]
    ax.plot(lims, lims, color="k", linestyle=":", linewidth=1)
    ax.set_xlabel("fixed hit (r=0.30)")
    ax.set_ylabel("normalised hit (r=2 sigma)")
    ax.set_title("fixed vs sigma-normalised hit (condition means)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = out_dir / "plot_hit_fixed_vs_normalized.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(str(path))

    # contact residual at rho=0
    zero = [a for a in aggs if abs(float(a["rho"])) < 1e-12]
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for family in ("A_varying_L", "B_translate", "C_vary_sigma", "D_vary_spacing"):
        entries = [a for a in zero if a["family"] == family]
        if not entries:
            continue
        ax.scatter([a["n_components_touching_wall"] for a in entries], [a["hit_norm_c2"] for a in entries],
                   color=colors[family], marker=markers[family], label=family, s=70)
    ax.set_xlabel("components touching wall (rho=0)")
    ax.set_ylabel("normalised hit (r=2 sigma)")
    ax.set_title("rho=0 contact geometry vs normalised hit")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = out_dir / "plot_contact_rho0.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(str(path))
    return written


# ---------------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------------
def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    import csv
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


def discover_run_dirs(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.iterdir() if p.is_dir())


def analyse(cfg: Mapping[str, Any]) -> dict[str, Any]:
    PHASE_ROOT.mkdir(parents=True, exist_ok=True)
    before = inventory(".")
    write_json(PHASE_ROOT / "inventory_before.json", before)

    # Hash the frozen config *before* injecting internal helper keys, so the recorded hash matches
    # the config hash logged by the driver and the on-disk configs/phase12.yaml provenance.
    frozen_config_hash = config_hash(cfg)

    # fixed radius / inclusive come from the frozen Phase 11 config (base.yaml metrics)
    cfg = dict(cfg)
    cfg["_fixed_radius"] = float(cfg["metrics"]["hit_radius"])
    cfg["_inclusive"] = bool(cfg.get("metrics", {}).get("hit", {}).get("inclusive", True))

    run_dirs = discover_run_dirs(cfg["phase12"]["source_runs_dir"])
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for directory in run_dirs:
        metrics_path = directory / "metrics.json"
        samples_path = directory / "samples.npz"
        if not metrics_path.exists() or not samples_path.exists():
            skipped.append(directory.name)
            continue
        metrics = read_json(metrics_path)
        rows.append(run_row(metrics, samples_path, cfg))

    aggs = aggregate(rows)
    endpoints = (
        "hit_fixed", "hit_norm_c2", "outside_domain",
        "escape_abs_2", "escape_abs_3", "escape_norm_q1", "escape_norm_q2",
    )
    collapse = collapse_block(aggs, endpoints)
    contact = contact_block(aggs, ("hit_norm_c2", "outside_domain", "escape_norm_q1"), cfg)
    mechanism = mechanism_block(aggs, ("hit_norm_c2", "outside_domain", "escape_norm_q1"), cfg)

    # paired comparisons (run level and condition level)
    hit_paired_runs = paired_stats(
        [r["hit_norm_c2"] for r in rows], [r["hit_fixed"] for r in rows],
        seed=int(cfg["phase12"]["bootstrap"]["seed"]), n_resamples=int(cfg["phase12"]["bootstrap"]["n_resamples"]),
        ci=float(cfg["phase12"]["bootstrap"]["ci"]),
    )
    esc_paired_runs = paired_stats(
        [r["escape_norm_q1"] for r in rows], [r["escape_abs_2"] for r in rows],
        seed=int(cfg["phase12"]["bootstrap"]["seed"]) + 1,
        n_resamples=int(cfg["phase12"]["bootstrap"]["n_resamples"]), ci=float(cfg["phase12"]["bootstrap"]["ci"]),
    )
    hit_paired_cond = paired_stats(
        [a["hit_norm_c2"] for a in aggs], [a["hit_fixed"] for a in aggs],
        seed=int(cfg["phase12"]["bootstrap"]["seed"]) + 2,
        n_resamples=int(cfg["phase12"]["bootstrap"]["n_resamples"]), ci=float(cfg["phase12"]["bootstrap"]["ci"]),
    )
    esc_paired_cond = paired_stats(
        [a["escape_norm_q1"] for a in aggs], [a["escape_abs_2"] for a in aggs],
        seed=int(cfg["phase12"]["bootstrap"]["seed"]) + 3,
        n_resamples=int(cfg["phase12"]["bootstrap"]["n_resamples"]), ci=float(cfg["phase12"]["bootstrap"]["ci"]),
    )
    esc_q2_paired_runs = paired_stats(
        [r["escape_norm_q2"] for r in rows], [r["escape_abs_3"] for r in rows],
        seed=int(cfg["phase12"]["bootstrap"]["seed"]) + 4,
        n_resamples=int(cfg["phase12"]["bootstrap"]["n_resamples"]), ci=float(cfg["phase12"]["bootstrap"]["ci"]),
    )
    esc_q2_paired_cond = paired_stats(
        [a["escape_norm_q2"] for a in aggs], [a["escape_abs_3"] for a in aggs],
        seed=int(cfg["phase12"]["bootstrap"]["seed"]) + 5,
        n_resamples=int(cfg["phase12"]["bootstrap"]["n_resamples"]), ci=float(cfg["phase12"]["bootstrap"]["ci"]),
    )

    # per-family paired deltas
    by_family: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_family.setdefault(row["family"], []).append(row)
    family_deltas = {}
    for family, members in by_family.items():
        family_deltas[family] = {
            "n": len(members),
            "hit_norm_minus_fixed_mean": float(np.mean([m["hit_norm_c2"] - m["hit_fixed"] for m in members])),
            "escape_norm_minus_abs_mean": float(np.mean([m["escape_norm_q1"] - m["escape_abs_2"] for m in members])),
        }

    # signed agreement checks between recomputation and stored values
    max_hit_diff = max((r["hit_recompute_absdiff"] for r in rows if r["hit_recompute_absdiff"] is not None), default=None)
    max_esc_diff = max((r["escape_recompute_absdiff"] for r in rows if r["escape_recompute_absdiff"] is not None), default=None)
    max_out_diff = max((r["outside_recompute_absdiff"] for r in rows if r["outside_recompute_absdiff"] is not None), default=None)

    q121 = _decision_normalized_hit(collapse, cfg)
    q122 = _decision_normalized_escape(collapse, cfg)
    q123 = _decision_contact(contact, cfg)
    q127 = _decision_method(q121, q122, q123, mechanism, cfg)

    # mechanism numeric answers for primary endpoint
    mech_hit = mechanism["models"]["hit_norm_c2"]
    non_id = mechanism["identifiability"]["non_identifiable"]
    mech_verdict = "UNRESOLVED / NON-IDENTIFIABLE" if non_id else "QUANTIFIED"
    q124 = {"endpoint": "hit_norm_c2", "verdict": mech_verdict,
            "A_r2": mech_hit["MA"]["r2"], "A_sequential": mech_hit["sequential"]["A"],
            "A_unique": mech_hit["unique"]["A_mass"], "non_identifiable": non_id}
    q125 = {"endpoint": "hit_norm_c2", "verdict": mech_verdict,
            "B_incremental_over_A": mech_hit["sequential"]["B_given_A"],
            "B_unique_cos": mech_hit["unique"]["B_cos"], "B_unique_rel": mech_hit["unique"]["B_rel"],
            "non_identifiable": non_id}
    q126 = {"endpoint": "hit_norm_c2", "verdict": mech_verdict,
            "residual_fraction": mech_hit["residual_fraction"],
            "residual_rms": mech_hit["residual_rms"], "full_r2": mech_hit["MALL"]["r2"],
            "non_identifiable": non_id}

    after = inventory(".")
    write_json(PHASE_ROOT / "inventory_after.json", after)
    frozen_diff = _diff_inventory(before, after)

    plots = plot_all(cfg, aggs)

    summary = {
        "phase": 12,
        "kind": "measurement-resolution retrospective reanalysis",
        "retrospective": True,
        "new_data_generated": False,
        "source": "results/phase11/runs/*/{metrics.json,samples.npz}",
        "config_hash": frozen_config_hash,
        "n_runs": len(rows),
        "n_conditions": len(aggs),
        "skipped_runs": skipped,
        "expected": {"runs": 175, "conditions": 27},
        "complete": len(rows) == 175 and len(aggs) == 27,
        "agreement": {
            "max_abs_hit_diff": max_hit_diff,
            "max_abs_escape_diff": max_esc_diff,
            "max_abs_outside_diff": max_out_diff,
        },
        "normalized_hit": {"c": float(cfg["phase12"]["normalized_hit"]["c"]),
                           "definition": "1[min_k ||x-mu_k||_2 <= c*sigma], inclusive, per-particle"},
        "normalized_escape": {"q1": float(cfg["phase12"]["normalized_escape"]["q1"]),
                              "q2": float(cfg["phase12"]["normalized_escape"]["q2"]),
                              "definition": "1[||x||_inf / sigma > q], strict"},
        "paired": {
            "hit_norm_minus_fixed_runs": hit_paired_runs,
            "hit_norm_minus_fixed_conditions": hit_paired_cond,
            "escape_norm_minus_abs_runs": esc_paired_runs,
            "escape_norm_minus_abs_conditions": esc_paired_cond,
            "escape_q2_norm_minus_abs_runs": esc_q2_paired_runs,
            "escape_q2_norm_minus_abs_conditions": esc_q2_paired_cond,
            "by_family": family_deltas,
        },
        "aggregates": aggs,
        "collapse": collapse,
        "contact": contact,
        "mechanism": mechanism,
        "decisions": {"Q12.1": q121, "Q12.2": q122, "Q12.3": q123,
                      "Q12.4": q124, "Q12.5": q125, "Q12.6": q126, "Q12.7": q127},
        "frozen_record_check": frozen_diff,
        "plots": plots,
        "provenance": {
            "phase11_summary_sha256": sha256_file(cfg["phase12"]["source_summary"]),
            "phase11_raw_summary_sha256": sha256_file(cfg["phase12"]["source_raw_summary"]),
            "phase12_config_sha256": sha256_file("configs/phase12.yaml"),
            "phase12_protocol_sha256": sha256_file("docs/PHASE12_PROTOCOL.md"),
            "code_sha256": {
                "src/experiment/phase12.py": sha256_file("src/experiment/phase12.py"),
                "scripts/09_phase12.py": sha256_file("scripts/09_phase12.py"),
            },
        },
    }
    write_json(PHASE_ROOT / "summary.json", summary)
    write_json(PHASE_ROOT / "raw_summary.json", {
        "phase": 12, "retrospective": True, "new_data_generated": False,
        "n_runs": len(rows), "rows": rows,
    })

    # tables
    table_fields = [
        "run_id", "condition_key", "family", "rho", "d", "sigma", "extent", "spacing", "layout", "seed",
        "n_particles", "hit_fixed", "hit_norm_c2", "escape_abs_2", "escape_abs_3",
        "escape_norm_q1", "escape_norm_q2", "outside_domain", "analytic_mass_out",
        "probe_inward_cosine", "probe_inward_relative", "probe_inward_mae_norm", "boundary_mae_norm",
        "n_wall_contacts", "n_components_touching_wall", "contact_incidence",
        "frac_modes_touching_wall", "min_clearance_sigma", "mean_clearance_sigma",
        "band_mass_1sigma", "band_mass_2sigma", "hit_recompute_absdiff", "escape_recompute_absdiff",
        "outside_recompute_absdiff", "protocol_hash", "config_hash", "checkpoint_sha256",
    ]
    _write_csv(PHASE_ROOT / "tables" / "runs.csv", rows, table_fields)

    agg_fields = ["condition_key", "family", "rho", "d", "sigma", "extent", "spacing", "layout", "n_seeds",
                  "hit_fixed", "hit_norm_c2", "escape_abs_2", "escape_abs_3", "escape_norm_q1", "escape_norm_q2",
                  "outside_domain", "analytic_mass_out", "probe_inward_cosine", "probe_inward_relative",
                  "n_wall_contacts", "n_components_touching_wall", "contact_incidence", "mean_clearance_sigma",
                  "band_mass_1sigma", "band_mass_2sigma"]
    _write_csv(PHASE_ROOT / "tables" / "conditions.csv", aggs, agg_fields)

    hit_rows = [{"condition_key": a["condition_key"], "family": a["family"], "rho": a["rho"], "sigma": a["sigma"],
                 "hit_fixed": a["hit_fixed"], "hit_norm_c2": a["hit_norm_c2"],
                 "delta": a["hit_norm_c2"] - a["hit_fixed"]} for a in aggs]
    _write_csv(PHASE_ROOT / "tables" / "hit_comparison.csv", hit_rows,
               ["condition_key", "family", "rho", "sigma", "hit_fixed", "hit_norm_c2", "delta"])

    esc_rows = [{"condition_key": a["condition_key"], "family": a["family"], "rho": a["rho"], "sigma": a["sigma"],
                 "escape_abs_2": a["escape_abs_2"], "escape_norm_q1": a["escape_norm_q1"],
                 "delta": a["escape_norm_q1"] - a["escape_abs_2"]} for a in aggs]
    _write_csv(PHASE_ROOT / "tables" / "escape_comparison.csv", esc_rows,
               ["condition_key", "family", "rho", "sigma", "escape_abs_2", "escape_norm_q1", "delta"])

    collapse_rows = []
    for ep, payload in collapse.items():
        collapse_rows.append({
            "endpoint": ep,
            "rho_residual_sd_norm": payload["rho"]["residual_sd_norm"],
            "d_residual_sd_norm": payload["raw_d"]["residual_sd_norm"],
            "L_residual_sd_norm": payload["raw_L"]["residual_sd_norm"],
            "rho_explained": payload["rho"]["explained"],
            "d_explained": payload["raw_d"]["explained"],
            "L_explained": payload["raw_L"]["explained"],
            "r2_rho": payload["r2_rho"], "r2_d": payload["r2_d"], "r2_L": payload["r2_L"],
            "improvement_vs_d": payload["improvement_vs_d"], "improvement_vs_L": payload["improvement_vs_L"],
        })
    _write_csv(PHASE_ROOT / "tables" / "collapse.csv", collapse_rows,
               list(collapse_rows[0].keys()) if collapse_rows else ["endpoint"])

    contact_rows = []
    for ep, entry in contact["incremental"].items():
        for desc, payload in entry["per_descriptor"].items():
            contact_rows.append({
                "endpoint": ep, "descriptor": desc, "base_r2": entry["base_r2"],
                "full_r2": payload["r2"], "delta_r2": payload["delta_r2"],
                "rho_coef_before": payload["rho_coef_before"], "rho_coef_after": payload["rho_coef_after"],
                "vif_contact": payload["vif_contact"],
                "rho0_r2": (entry["rho0_subset"][desc] or {}).get("r2") if isinstance(entry["rho0_subset"].get(desc), dict) else None,
            })
    _write_csv(PHASE_ROOT / "tables" / "contact_geometry.csv", contact_rows,
               ["endpoint", "descriptor", "base_r2", "full_r2", "delta_r2", "rho_coef_before",
                "rho_coef_after", "vif_contact", "rho0_r2"])

    mech_rows = []
    for ep, models in mechanism["models"].items():
        mech_rows.append({
            "endpoint": ep,
            "r2_M0": models["M0"]["r2"], "r2_MA": models["MA"]["r2"], "r2_MAB": models["MAB"]["r2"],
            "r2_MABG": models["MABG"]["r2"], "r2_MALL": models["MALL"]["r2"],
            "seq_A": models["sequential"]["A"], "seq_B_given_A": models["sequential"]["B_given_A"],
            "seq_geometry_given_AB": models["sequential"]["geometry_given_AB"],
            "seq_rho_given_ABG": models["sequential"]["rho_given_ABG"],
            "unique_A": models["unique"]["A_mass"], "unique_B_cos": models["unique"]["B_cos"],
            "unique_B_rel": models["unique"]["B_rel"], "unique_contact": models["unique"]["contact"],
            "unique_clearance": models["unique"]["clearance"], "unique_rho": models["unique"]["rho"],
            "residual_fraction": models["residual_fraction"],
        })
    _write_csv(PHASE_ROOT / "tables" / "mechanism.csv", mech_rows,
               list(mech_rows[0].keys()) if mech_rows else ["endpoint"])

    return summary


def main() -> int:  # pragma: no cover - thin CLI
    cfg = load_config("configs/phase12.yaml")
    summary = analyse(cfg)
    print(json.dumps({
        "n_runs": summary["n_runs"], "n_conditions": summary["n_conditions"],
        "complete": summary["complete"], "frozen_record_unchanged": summary["frozen_record_check"]["unchanged"],
        "decisions": {k: v["verdict"] for k, v in summary["decisions"].items()},
    }, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
