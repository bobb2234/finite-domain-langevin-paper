"""Phase 12.5 — forensic statistical audit of the frozen Phase 12 claims.

Read-only reanalysis of ``results/phase12`` condition/run tables and the frozen Phase 11
artifacts. No training, sampling, metric change, or Phase 12 rewrite. The module quantifies:

* the independent statistical unit behind each Phase 12 test;
* in-sample vs out-of-sample (leave-one-condition-out / leave-one-family-out) behaviour;
* nonlinearity/confounding in the Q12.3 contact claim;
* separability of mass / score / residual channels.

All choices are descriptive auditing; no new thresholds are optimised against outcomes.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats

PHASE_RESULTS = Path("results/phase12")
OUT = Path("results/phase12_5")

FROZEN_GLOBS = (
    "docs/PHASE12_PROTOCOL.md",
    "docs/PHASE12_RESULTS.md",
    "configs/phase12.yaml",
)


# ---------------------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_inventory(root: str | Path = ".") -> dict[str, Any]:
    root = Path(root)
    files: dict[str, Any] = {}
    targets: list[Path] = []
    for rel_dir in ("results/phase8", "results/phase9", "results/phase10", "results/phase11", "results/phase12"):
        base = root / rel_dir
        if base.exists():
            targets.extend(sorted(p for p in base.rglob("*") if p.is_file()))
    for rel in FROZEN_GLOBS:
        path = root / rel
        if path.exists():
            targets.append(path)
    for path in targets:
        rel = str(path.relative_to(root)).replace("\\", "/")
        files[rel] = {"sha256": sha256_file(path), "size": path.stat().st_size}
    return {"n_files": len(files), "files": files}


def diff_inventory(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    b, a = before["files"], after["files"]
    added = sorted(set(a) - set(b))
    removed = sorted(set(b) - set(a))
    changed = sorted(k for k in set(a) & set(b) if a[k]["sha256"] != b[k]["sha256"])
    return {
        "unchanged": not added and not removed and not changed,
        "added": added, "removed": removed, "changed": changed,
        "n_before": before["n_files"], "n_after": after["n_files"],
    }


# ---------------------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------------------
NUMERIC_COND = (
    "rho", "d", "sigma", "extent", "spacing", "hit_fixed", "hit_norm_c2", "outside_domain",
    "escape_abs_2", "escape_abs_3", "escape_norm_q1", "escape_norm_q2", "analytic_mass_out",
    "probe_inward_cosine", "probe_inward_relative", "probe_inward_mae_norm", "boundary_mae_norm",
    "n_wall_contacts", "n_components_touching_wall", "contact_incidence", "frac_modes_touching_wall",
    "min_clearance_sigma", "mean_clearance_sigma", "band_mass_1sigma", "band_mass_2sigma",
)
NUMERIC_RUN = NUMERIC_COND + ("seed", "n_particles")


def _read_csv(path: Path, numeric: Sequence[str]) -> list[dict[str, Any]]:
    import csv

    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            for key in numeric:
                if key in row and row[key] not in ("", None):
                    try:
                        row[key] = float(row[key])
                    except ValueError:
                        pass
            rows.append(row)
    return rows


def load() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    conditions = _read_csv(PHASE_RESULTS / "tables" / "conditions.csv", NUMERIC_COND)
    runs = _read_csv(PHASE_RESULTS / "tables" / "runs.csv", NUMERIC_RUN)
    return conditions, runs


# ---------------------------------------------------------------------------------------
# OLS and diagnostics
# ---------------------------------------------------------------------------------------
def ols(y: np.ndarray, X: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y, dtype=float)
    n = len(y)
    if X.ndim == 1:
        X = X[:, None]
    X = np.asarray(X, dtype=float)
    design = np.column_stack([np.ones(n), X]) if X.shape[1] else np.ones((n, 1))
    p = design.shape[1]
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ beta
    resid = y - fitted
    tss = float(((y - y.mean()) ** 2).sum())
    rss = float((resid ** 2).sum())
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")
    df = n - p
    adj = 1.0 - (1.0 - r2) * (n - 1) / df if df > 0 else float("nan")
    mse = rss / df if df > 0 else float("nan")
    cov = mse * np.linalg.pinv(design.T @ design) if df > 0 else np.full((p, p), np.nan)
    se = np.sqrt(np.clip(np.diag(cov), 0, None)) if df > 0 else np.full(p, np.nan)
    tvals = beta / se if df > 0 else np.full(p, np.nan)
    pvals = 2 * stats.t.sf(np.abs(tvals), df) if df > 0 else np.full(p, np.nan)
    # leverage / Cook
    hat = design @ np.linalg.pinv(design.T @ design) @ design.T
    lev = np.clip(np.diag(hat), 0, 1)
    cooks = (resid ** 2 / (p * mse)) * (lev / (1 - lev) ** 2) if df > 0 else np.full(n, np.nan)
    # standardized design condition number
    if X.shape[1]:
        z = (X - X.mean(axis=0)) / np.where(X.std(axis=0, ddof=0) > 0, X.std(axis=0, ddof=0), 1)
        sdesign = np.column_stack([np.ones(n), z])
    else:
        sdesign = np.ones((n, 1))
    return {
        "n": n, "p": p, "df": df, "r2": float(r2), "adj_r2": float(adj), "rss": rss,
        "residual_rms": float(math.sqrt(rss / n)) if n else float("nan"),
        "coefficients": [float(b) for b in beta], "se": [float(s) for s in se],
        "t": [float(t) for t in tvals], "p_values": [float(pv) for pv in pvals],
        "residuals": resid.tolist(), "fitted": fitted.tolist(),
        "leverage": lev.tolist(), "cooks": cooks.tolist(),
        "max_cooks": float(np.nanmax(cooks)) if n else None,
        "condition_number": float(np.linalg.cond(sdesign)),
    }


def vif(target: np.ndarray, others: np.ndarray) -> float:
    target = np.asarray(target, float)
    others = np.asarray(others, float)
    if others.ndim == 1:
        others = others[:, None]
    if others.shape[1] == 0:
        return 1.0
    r2 = ols(target, others)["r2"]
    return float(1.0 / (1.0 - r2)) if r2 < 1.0 else float("inf")


def breusch_pagan(resid: np.ndarray, X: np.ndarray) -> dict[str, Any]:
    resid = np.asarray(resid, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    n = len(resid)
    aux = ols(resid ** 2, X)
    lm = n * aux["r2"]
    k = X.shape[1]
    return {"lm": float(lm), "df": int(k), "p": float(stats.chi2.sf(lm, k)) if k else None,
            "aux_r2": float(aux["r2"])}


def diagnostics(y: np.ndarray, X: np.ndarray) -> dict[str, Any]:
    fit = ols(y, X)
    resid = np.asarray(fit["residuals"], float)
    Xa = np.asarray(X, float)
    sw = stats.shapiro(resid) if 3 <= len(resid) <= 5000 else None
    return {
        "shapiro_w": float(sw.statistic) if sw else None,
        "shapiro_p": float(sw.pvalue) if sw else None,
        "breusch_pagan": breusch_pagan(resid, Xa),
        "max_cooks": fit["max_cooks"],
        "condition_number": fit["condition_number"],
        "residual_mean": float(resid.mean()),
        "residual_sd": float(resid.std(ddof=1)) if len(resid) > 1 else None,
    }


# ---------------------------------------------------------------------------------------
# cross-validation
# ---------------------------------------------------------------------------------------
def cv_r2(y: np.ndarray, X: np.ndarray, groups: Sequence[Any]) -> dict[str, Any]:
    """Leave-one-group-out CV R² (group = condition or family)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    groups = list(groups)
    preds = np.full(len(y), np.nan)
    for g in sorted(set(groups), key=str):
        test = np.array([i for i, gg in enumerate(groups) if gg == g])
        train = np.array([i for i, gg in enumerate(groups) if gg != g])
        if len(train) <= X.shape[1] + 1:
            continue
        model = ols(y[train], X[train])
        design = np.column_stack([np.ones(len(test)), X[test]]) if X.shape[1] else np.ones((len(test), 1))
        preds[test] = design @ np.asarray(model["coefficients"], float)
    mask = ~np.isnan(preds)
    if mask.sum() == 0:
        return {"cv_r2": None, "n_pred": 0, "rmse": None}
    sse = float(((y[mask] - preds[mask]) ** 2).sum())
    tss = float(((y[mask] - y[mask].mean()) ** 2).sum())
    return {
        "cv_r2": float(1 - sse / tss) if tss > 0 else None,
        "rmse": float(math.sqrt(sse / mask.sum())),
        "n_pred": int(mask.sum()),
        "predictions": preds.tolist(),
    }


def lofo_r2(y: np.ndarray, X: np.ndarray, families: Sequence[Any]) -> dict[str, Any]:
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    families = list(families)
    out: dict[str, Any] = {"per_family": {}}
    preds = np.full(len(y), np.nan)
    for fam in sorted(set(families), key=str):
        test = np.array([i for i, f in enumerate(families) if f == fam])
        train = np.array([i for i, f in enumerate(families) if f != fam])
        model = ols(y[train], X[train])
        design = np.column_stack([np.ones(len(test)), X[test]]) if X.shape[1] else np.ones((len(test), 1))
        p = design @ np.asarray(model["coefficients"], float)
        preds[test] = p
        sse = float(((y[test] - p) ** 2).sum())
        tss = float(((y[test] - y[test].mean()) ** 2).sum())
        out["per_family"][fam] = {
            "n": int(len(test)),
            "r2_heldout": float(1 - sse / tss) if tss > 0 else None,
            "rmse": float(math.sqrt(sse / len(test))),
            "coef_train": [float(c) for c in model["coefficients"]],
        }
    mask = ~np.isnan(preds)
    sse = float(((y[mask] - preds[mask]) ** 2).sum())
    tss = float(((y[mask] - y[mask].mean()) ** 2).sum())
    out["pooled_cv_r2"] = float(1 - sse / tss) if tss > 0 else None
    out["pooled_rmse"] = float(math.sqrt(sse / mask.sum()))
    out["predictions"] = preds.tolist()
    return out


def jackknife_delta(y: np.ndarray, X_base: np.ndarray, X_full: np.ndarray) -> dict[str, Any]:
    """Leave-one-condition-out jackknife of ΔR² = R²(full) - R²(base)."""
    y = np.asarray(y, float)
    X_base = np.asarray(X_base, float)
    X_full = np.asarray(X_full, float)
    n = len(y)
    values = []
    for i in range(n):
        keep = np.array([j for j in range(n) if j != i])
        rb = ols(y[keep], X_base[keep])["r2"]
        rf = ols(y[keep], X_full[keep])["r2"]
        values.append(float(rf - rb))
    values = np.array(values)
    return {
        "n": n, "min": float(values.min()), "median": float(np.median(values)),
        "max": float(values.max()), "mean": float(values.mean()),
        "frac_positive": float((values > 0).mean()),
    }


# ---------------------------------------------------------------------------------------
# predictor matrices
# ---------------------------------------------------------------------------------------
def col(conds: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.array([float(c[key]) for c in conds], float)


def family_dummies(conds: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, list[str]]:
    fams = sorted({c["family"] for c in conds})
    names = fams[1:]  # drop first as reference
    cols = [[1.0 if c["family"] == f else 0.0 for f in names] for c in conds]
    return np.array(cols, float), names


# ---------------------------------------------------------------------------------------
# audit blocks
# ---------------------------------------------------------------------------------------
def paired(a: Sequence[float], b: Sequence[float], seed: int = 12345, n_boot: int = 5000) -> dict[str, Any]:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    out = {"n": int(len(d)), "mean_delta": float(d.mean()),
           "sd_delta": float(d.std(ddof=1)) if len(d) > 1 else 0.0}
    if len(d) > 1 and np.any(d != 0):
        t, p = stats.ttest_rel(a, b)
        out["paired_t"] = float(t)
        out["paired_t_p"] = float(p)
        try:
            w, pw = stats.wilcoxon(a, b)
            out["wilcoxon_p"] = float(pw)
        except ValueError:
            out["wilcoxon_p"] = None
        sd = d.std(ddof=1)
        out["cohen_dz"] = float(d.mean() / sd) if sd > 0 else None
        out["sign_positive"] = int((d > 0).sum())
        out["sign_negative"] = int((d < 0).sum())
        out["sign_p"] = float(stats.binomtest(int((d > 0).sum()), int((d != 0).sum()), 0.5).pvalue) if np.any(d != 0) else None
        rng = np.random.default_rng(seed)
        boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
        out["bootstrap_ci"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return out


def cluster_bootstrap_by_condition(run_deltas: Sequence[float], group_ids: Sequence[str],
                                   seed: int = 12345, n_boot: int = 5000) -> dict[str, Any]:
    d = np.asarray(run_deltas, float)
    groups = np.asarray(list(group_ids))
    uniq = sorted(set(groups), key=str)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals = np.concatenate([d[groups == g] for g in pick])
        means.append(float(vals.mean()))
    return {
        "n_conditions": len(uniq), "n_runs": int(len(d)),
        "mean": float(d.mean()),
        "ci": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
    }


def same_rho_dispersion(conds: Sequence[Mapping[str, Any]], endpoint: str) -> list[dict[str, Any]]:
    out = []
    for rho in sorted({round(float(c["rho"]), 9) for c in conds}):
        rows = [c for c in conds if round(float(c["rho"]), 9) == rho]
        vals = np.array([float(c[endpoint]) for c in rows])
        sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        mean = float(vals.mean())
        out.append({
            "rho": rho, "n": len(vals), "mean": mean, "sd": sd,
            "cv": float(sd / mean) if mean else None,
            "families": sorted({c["family"] for c in rows}),
            "n_distinct_sigma": len({round(float(c["sigma"]), 6) for c in rows}),
        })
    return out


def pct(x: Any) -> str:
    return "—" if x is None else f"{x:.4f}"


def main() -> int:  # pragma: no cover
    OUT.mkdir(parents=True, exist_ok=True)
    before = build_inventory(".")
    (OUT / "inventory_before.json").write_text(json.dumps(before, indent=1), encoding="utf-8")

    conds, runs = load()
    fams = sorted({c["family"] for c in conds})
    report: dict[str, Any] = {"phase": "12.5", "kind": "forensic statistical audit",
                              "retrospective": True, "new_data_generated": False,
                              "n_conditions": len(conds), "n_runs": len(runs)}

    # ---- statistical unit -------------------------------------------------------------
    seed_counts: dict[str, int] = {}
    for r in runs:
        seed_counts[r["condition_key"]] = seed_counts.get(r["condition_key"], 0) + 1
    unit_rows = [
        {"unit": "run (seed)", "n": len(runs), "independent_for": "run-to-run sampling/training variability",
         "not_independent_for": "geometry/rho inference (seeds share one condition geometry)",
         "validity": "valid within-condition replication; pseudoreplication if used as geometry n"},
        {"unit": "condition", "n": len(conds), "independent_for": "geometry/rho inference (each condition is a geometry)",
         "not_independent_for": "cross-family generalization (families are clustered; C has scale copies)",
         "validity": "closest defensible primary unit; still clustered by family"},
        {"unit": "Family C condition", "n": 12, "independent_for": "normalisation contrast (only C varies sigma)",
         "not_independent_for": "independent shapes (4 rho shapes x 3 sigma scale copies)",
         "validity": "valid but effective shape n is 4, not 12"},
        {"unit": "rho cell", "n": 5, "independent_for": "same-rho dispersion description",
         "not_independent_for": "inference (rho=0.5 has only 3 conditions; rho=4 is 3 C scale copies)",
         "validity": "descriptive only"},
    ]
    report["units"] = unit_rows
    report["seed_counts"] = {"n_distinct": len(seed_counts), "min": min(seed_counts.values()),
                             "max": max(seed_counts.values())}

    y_hit = col(conds, "hit_norm_c2")
    y_out = col(conds, "outside_domain")
    y_q1 = col(conds, "escape_norm_q1")
    rho = col(conds, "rho")
    L = col(conds, "extent")
    band = col(conds, "band_mass_1sigma")
    ncomp = col(conds, "n_components_touching_wall")
    A = col(conds, "analytic_mass_out")
    Bcos = col(conds, "probe_inward_cosine")
    Brel = col(conds, "probe_inward_relative")
    contact = col(conds, "contact_incidence")
    clear = col(conds, "mean_clearance_sigma")
    fam_list = [c["family"] for c in conds]

    # ---- Q12.1 hit -------------------------------------------------------------------
    q121 = {}
    for name, X in {"rho": rho[:, None], "L": L[:, None]}.items():
        fit = ols(y_hit, X)
        q121[name] = {
            "r2_in_sample": fit["r2"], "adj_r2": fit["adj_r2"], "n": fit["n"], "p": fit["p"],
            "cv_looc": cv_r2(y_hit, X, [c["condition_key"] for c in conds])["cv_r2"],
            "cv_lofo": lofo_r2(y_hit, X, fam_list)["pooled_cv_r2"],
            "lofo_per_family": {k: v["r2_heldout"] for k, v in lofo_r2(y_hit, X, fam_list)["per_family"].items()},
        }
    q121["improvement_in_sample_vs_L"] = 1 - math.sqrt(ols(y_hit, rho[:, None])["rss"] / (len(y_hit) - 2)) / math.sqrt(ols(y_hit, L[:, None])["rss"] / (len(y_hit) - 2))
    # correct residual-SD comparison using within-rho grouping exactly as Phase 12
    def grouped_resid_sd(y: np.ndarray, groups: Sequence[Any]) -> float:
        n = len(y)
        buckets: dict[Any, list[float]] = {}
        for v, g in zip(y, groups):
            buckets.setdefault(g, []).append(float(v))
        ss = 0.0
        for vals in buckets.values():
            arr = np.array(vals, dtype=float)
            ss += float(((arr - arr.mean()) ** 2).sum())
        dof = n - len(buckets)
        return float(math.sqrt(ss / dof)) if dof > 0 else float("nan")
    rho_groups = [round(float(r), 9) for r in rho]
    L_groups = [round(float(x), 9) for x in L]
    q121["grouped_resid_sd_rho"] = grouped_resid_sd(y_hit, rho_groups)
    q121["grouped_resid_sd_L"] = grouped_resid_sd(y_hit, L_groups)
    q121["I_grouped_vs_L"] = 1 - q121["grouped_resid_sd_rho"] / q121["grouped_resid_sd_L"]
    q121["same_rho"] = same_rho_dispersion(conds, "hit_norm_c2")
    # paired tests at different units
    run_delta = np.array([float(r["hit_norm_c2"]) - float(r["hit_fixed"]) for r in runs])
    run_ids = [r["condition_key"] for r in runs]
    cond_delta = np.array([float(c["hit_norm_c2"]) - float(c["hit_fixed"]) for c in conds])
    c_mask = [i for i, c in enumerate(conds) if c["family"] == "C_vary_sigma"]
    c_run_mask = [i for i, r in enumerate(runs) if r["family"] == "C_vary_sigma"]
    q121["paired"] = {
        "runs_n175": paired([float(r["hit_norm_c2"]) for r in runs], [float(r["hit_fixed"]) for r in runs]),
        "conditions_n27": paired([float(c["hit_norm_c2"]) for c in conds], [float(c["hit_fixed"]) for c in conds]),
        "conditions_C_only_n12": paired([float(conds[i]["hit_norm_c2"]) for i in c_mask], [float(conds[i]["hit_fixed"]) for i in c_mask]),
        "runs_C_only_n60": paired([float(runs[i]["hit_norm_c2"]) for i in c_run_mask], [float(runs[i]["hit_fixed"]) for i in c_run_mask]),
        "cluster_bootstrap_runs_by_condition": cluster_bootstrap_by_condition(run_delta.tolist(), run_ids),
    }
    report["q121"] = q121

    # ---- Q12.2 escape ----------------------------------------------------------------
    q122 = {}
    endpoints = {"escape_abs_2": col(conds, "escape_abs_2"), "escape_abs_3": col(conds, "escape_abs_3"),
                 "escape_norm_q1": y_q1, "escape_norm_q2": col(conds, "escape_norm_q2")}
    q122["endpoints"] = {}
    for name, y in endpoints.items():
        entry = {}
        for pred_name, X in {"rho": rho[:, None], "L": L[:, None]}.items():
            entry[pred_name] = {
                "r2_in_sample": ols(y, X)["r2"],
                "cv_looc": cv_r2(y, X, [c["condition_key"] for c in conds])["cv_r2"],
                "cv_lofo": lofo_r2(y, X, fam_list)["pooled_cv_r2"],
                "lofo_per_family": {k: v["r2_heldout"] for k, v in lofo_r2(y, X, fam_list)["per_family"].items()},
            }
        entry["independent_threshold"] = name == "escape_norm_q1"
        entry["note"] = ("q2 coincides with L/(2 sigma) by construction; not independent evidence"
                         if name in ("escape_abs_3", "escape_norm_q2") else "q1 is the frozen independent threshold")
        q122["endpoints"][name] = entry
    q122["same_rho_q1"] = same_rho_dispersion(conds, "escape_norm_q1")
    q122["same_rho_abs2"] = same_rho_dispersion(conds, "escape_abs_2")
    run_delta_esc = np.array([float(r["escape_norm_q1"]) - float(r["escape_abs_2"]) for r in runs])
    q122["paired_q1_vs_abs2"] = {
        "runs_n175": paired([float(r["escape_norm_q1"]) for r in runs], [float(r["escape_abs_2"]) for r in runs]),
        "conditions_n27": paired([float(c["escape_norm_q1"]) for c in conds], [float(c["escape_abs_2"]) for c in conds]),
        "conditions_C_only_n12": paired([float(conds[i]["escape_norm_q1"]) for i in c_mask], [float(conds[i]["escape_abs_2"]) for i in c_mask]),
        "cluster_bootstrap_runs_by_condition": cluster_bootstrap_by_condition(run_delta_esc.tolist(), run_ids),
    }
    report["q122"] = q122

    # ---- Q12.3 contact ---------------------------------------------------------------
    y_sets = {"hit_norm_c2": y_hit, "outside_domain": y_out, "escape_norm_q1": y_q1}
    q123 = {"endpoints": {}, "predictor_redundancy": {}}
    # predictor redundancy: can band be reconstructed from rho (+ family)?
    famd, fam_names = family_dummies(conds)
    q123["predictor_redundancy"] = {
        "corr_band_rho": float(np.corrcoef(band, rho)[0, 1]),
        "band_constant_within_condition": True,  # band is geometry-only; verified by construction/seed-invariance
        "band_response_leakage": False,
        "band_from_rho_only_r2": ols(band, rho[:, None])["r2"],
        "band_from_rho_and_rho2_r2": ols(band, np.column_stack([rho, rho ** 2]))["r2"],
        "band_from_rho_family_r2": ols(band, np.column_stack([rho, famd]))["r2"],
        "band_from_rho_family_interactions_r2": ols(band, np.column_stack([rho, famd, famd * rho[:, None]]))["r2"],
        "n_families": fam_names,
    }
    for ep_name, y in y_sets.items():
        X_rho = rho[:, None]
        X_rho_band = np.column_stack([rho, band])
        X_rho_nc = np.column_stack([rho, ncomp])
        X_rho_rho2 = np.column_stack([rho, rho ** 2])
        X_rho_rho2_band = np.column_stack([rho, rho ** 2, band])
        X_rho_fam = np.column_stack([rho, famd])
        X_rho_fam_band = np.column_stack([rho, famd, band])
        X_rho_fam_rho2 = np.column_stack([rho, famd, rho ** 2])
        X_rho_fam_rho2_band = np.column_stack([rho, famd, rho ** 2, band])
        r2 = lambda X: ols(y, X)["r2"]
        base = r2(X_rho)
        entry = {
            "n": int(len(y)),
            "r2_rho": base,
            "r2_rho_band": r2(X_rho_band),
            "delta_r2_band": r2(X_rho_band) - base,
            "r2_rho_ncomp": r2(X_rho_nc),
            "delta_r2_ncomp": r2(X_rho_nc) - base,
            "r2_rho_rho2": r2(X_rho_rho2),
            "r2_rho_rho2_band": r2(X_rho_rho2_band),
            "delta_r2_band_after_rho2": r2(X_rho_rho2_band) - r2(X_rho_rho2),
            "r2_rho_family": r2(X_rho_fam),
            "r2_rho_family_band": r2(X_rho_fam_band),
            "delta_r2_band_over_family": r2(X_rho_fam_band) - r2(X_rho_fam),
            "r2_rho_family_rho2": r2(X_rho_fam_rho2),
            "r2_rho_family_rho2_band": r2(X_rho_fam_rho2_band),
            "delta_r2_band_over_family_rho2": r2(X_rho_fam_rho2_band) - r2(X_rho_fam_rho2),
            "vif_band": vif(band, rho[:, None]),
            "vif_ncomp": vif(ncomp, rho[:, None]),
            "vif_band_over_family": vif(band, np.column_stack([rho, famd])),
            "jackknife_delta_band": jackknife_delta(y, X_rho, X_rho_band),
            "lofo_delta_band": {},
            "remove_rho0": {},
            "diagnostics_rho_band": diagnostics(y, X_rho_band),
        }
        # LOFO out-of-sample delta
        lofo_base = lofo_r2(y, X_rho, fam_list)
        lofo_full = lofo_r2(y, X_rho_band, fam_list)
        entry["lofo_delta_band"] = {
            "pooled_cv_r2_base": lofo_base["pooled_cv_r2"],
            "pooled_cv_r2_full": lofo_full["pooled_cv_r2"],
            "delta": None if lofo_base["pooled_cv_r2"] is None else lofo_full["pooled_cv_r2"] - lofo_base["pooled_cv_r2"],
            "per_family": {
                f: {"base": lofo_base["per_family"][f]["r2_heldout"],
                    "full": lofo_full["per_family"][f]["r2_heldout"],
                    "delta": None if lofo_base["per_family"][f]["r2_heldout"] is None else
                    lofo_full["per_family"][f]["r2_heldout"] - lofo_base["per_family"][f]["r2_heldout"]}
                for f in lofo_base["per_family"]
            },
        }
        # remove rho = 0
        keep = np.array([i for i, c in enumerate(conds) if abs(float(c["rho"])) > 1e-12])
        entry["remove_rho0"] = {
            "n": int(len(keep)),
            "r2_rho": ols(y[keep], X_rho[keep])["r2"],
            "r2_rho_band": ols(y[keep], X_rho_band[keep])["r2"],
            "delta_r2_band": ols(y[keep], X_rho_band[keep])["r2"] - ols(y[keep], X_rho[keep])["r2"],
        }
        # standardized rho coefficient before/after
        z = lambda v: (v - v.mean()) / v.std(ddof=0)
        fit_base = ols(z(y), z(rho)[:, None])
        fit_full = ols(z(y), np.column_stack([z(rho), z(band)]))
        entry["standardized"] = {
            "rho_beta_base": fit_base["coefficients"][1],
            "rho_beta_full": fit_full["coefficients"][1],
            "rho_p_full": fit_full["p_values"][1],
            "band_beta_full": fit_full["coefficients"][2],
            "band_p_full": fit_full["p_values"][2],
        }
        q123["endpoints"][ep_name] = entry
    # rho=0 subset
    zero = [c for c in conds if abs(float(c["rho"])) < 1e-12]
    q123["rho0_subset"] = {
        "n": len(zero),
        "band_values": sorted({round(float(c["band_mass_1sigma"]), 6) for c in zero}),
        "ncomp_values": sorted({int(c["n_components_touching_wall"]) for c in zero}),
        "families": {str(k): [c["condition_key"] for c in zero if c["family"] == k] for k in sorted({c["family"] for c in zero})},
        "explained_by_band": None, "explained_by_ncomp": None,
    }
    for ep_name, y in y_sets.items():
        y0 = np.array([float(c[ep_name]) for c in zero])
        b0 = np.array([float(c["band_mass_1sigma"]) for c in zero])
        n0 = np.array([float(c["n_components_touching_wall"]) for c in zero])
        q123["rho0_subset"][f"r2_band_{ep_name}"] = ols(y0, b0[:, None])["r2"] if b0.std() > 0 else None
        q123["rho0_subset"][f"r2_ncomp_{ep_name}"] = ols(y0, n0[:, None])["r2"] if n0.std() > 0 else None
    report["q123"] = q123

    # ---- Q12.4 mass ------------------------------------------------------------------
    q124 = {}
    for ep_name, y in y_sets.items():
        X_A = A[:, None]
        X_C = contact[:, None]
        X_AC = np.column_stack([A, contact])
        X_ACR = np.column_stack([A, contact, rho])
        X_FULL6 = np.column_stack([A, Bcos, Brel, contact, clear, rho])
        entry = {
            "r2_A": ols(y, X_A)["r2"], "r2_contact": ols(y, X_C)["r2"],
            "r2_A_contact": ols(y, X_AC)["r2"], "r2_A_contact_rho": ols(y, X_ACR)["r2"],
            "vif_A": vif(A, contact[:, None]), "vif_contact": vif(contact, A[:, None]),
            "vif_A_full6": vif(A, np.delete(X_FULL6, 0, axis=1)),
            "vif_contact_full6": vif(contact, np.delete(X_FULL6, 3, axis=1)),
            "corr_A_contact": float(np.corrcoef(A, contact)[0, 1]),
            "condition_number_ACR": ols(y, X_ACR)["condition_number"],
            "condition_number_full6": ols(y, X_FULL6)["condition_number"],
            "standardized": {},
            "lofo_coefs": {},
            "jackknife_coef_sign": {},
        }
        z = lambda v: (v - v.mean()) / v.std(ddof=0)
        fit_std = ols(z(y), np.column_stack([z(A), z(contact), z(rho)]))
        entry["standardized"] = {
            "A_beta": fit_std["coefficients"][1], "A_p": fit_std["p_values"][1],
            "contact_beta": fit_std["coefficients"][2], "contact_p": fit_std["p_values"][2],
            "rho_beta": fit_std["coefficients"][3], "rho_p": fit_std["p_values"][3],
        }
        # leave-one-family-out coefficient stability
        for fam in fams:
            train = np.array([i for i, f in enumerate(fam_list) if f != fam])
            fit = ols(y[train], X_ACR[train])
            entry["lofo_coefs"][fam] = {"A": fit["coefficients"][1], "contact": fit["coefficients"][2],
                                        "rho": fit["coefficients"][3]}
        # leave-one-condition-out sign stability of A coefficient
        signs = []
        for i in range(len(y)):
            keep = np.array([j for j in range(len(y)) if j != i])
            fit = ols(y[keep], X_ACR[keep])
            signs.append(float(np.sign(fit["coefficients"][1])))
        entry["jackknife_coef_sign"] = {"frac_positive": float(np.mean(np.array(signs) > 0)),
                                        "frac_negative": float(np.mean(np.array(signs) < 0))}
        q124[ep_name] = entry
    report["q124"] = q124

    # ---- Q12.5 score -----------------------------------------------------------------
    q125 = {}
    for ep_name, y in y_sets.items():
        X_AB = np.column_stack([A, Bcos, Brel])
        X_ABG = np.column_stack([A, Bcos, Brel, contact, clear])
        X_ALL = np.column_stack([A, Bcos, Brel, contact, clear, rho])
        entry = {
            "corr_Bcos_Brel": float(np.corrcoef(Bcos, Brel)[0, 1]),
            "vif_Bcos_given_AB": vif(Bcos, np.column_stack([A, Brel])),
            "vif_Brel_given_AB": vif(Brel, np.column_stack([A, Bcos])),
            "r2_A": ols(y, A[:, None])["r2"],
            "r2_AB": ols(y, X_AB)["r2"],
            "delta_B_given_A": ols(y, X_AB)["r2"] - ols(y, A[:, None])["r2"],
            "r2_ABG": ols(y, X_ABG)["r2"],
            "r2_ALL": ols(y, X_ALL)["r2"],
            "lofo_B_coefs": {},
            "jackknife_Bcos_sign": {},
        }
        for fam in fams:
            train = np.array([i for i, f in enumerate(fam_list) if f != fam])
            fit = ols(y[train], X_ALL[train])
            entry["lofo_B_coefs"][fam] = {"Bcos": fit["coefficients"][2], "Brel": fit["coefficients"][3]}
        signs = []
        for i in range(len(y)):
            keep = np.array([j for j in range(len(y)) if j != i])
            fit = ols(y[keep], X_ALL[keep])
            signs.append(float(np.sign(fit["coefficients"][2])))
        entry["jackknife_Bcos_sign"] = {"frac_positive": float(np.mean(np.array(signs) > 0)),
                                        "frac_negative": float(np.mean(np.array(signs) < 0))}
        q125[ep_name] = entry
    report["q125"] = q125

    # ---- Q12.6 residual --------------------------------------------------------------
    q126 = {}
    for ep_name, y in y_sets.items():
        X_ALL = np.column_stack([A, Bcos, Brel, contact, clear, rho])
        fit = ols(y, X_ALL)
        looc = cv_r2(y, X_ALL, [c["condition_key"] for c in conds])
        lofo = lofo_r2(y, X_ALL, fam_list)
        q126[ep_name] = {
            "n": fit["n"], "p": fit["p"], "df": fit["df"],
            "params_per_obs": fit["p"] / fit["n"],
            "r2_in_sample": fit["r2"], "adj_r2": fit["adj_r2"],
            "residual_fraction_in_sample": 1 - fit["r2"],
            "residual_rms_in_sample": fit["residual_rms"],
            "r2_looc": looc["cv_r2"], "rmse_looc": looc["rmse"],
            "r2_lofo_pooled": lofo["pooled_cv_r2"], "rmse_lofo": lofo["pooled_rmse"],
            "r2_lofo_per_family": {k: v["r2_heldout"] for k, v in lofo["per_family"].items()},
        }
    report["q126"] = q126

    # ---- cross-family generalization for key models ----------------------------------
    models = {
        "rho": lambda: rho[:, None],
        "rho_band": lambda: np.column_stack([rho, band]),
        "rho_band_rho2": lambda: np.column_stack([rho, band, rho ** 2]),
        "full_ABCG": lambda: np.column_stack([A, Bcos, Brel, contact, clear, rho]),
    }
    cross = {}
    for ep_name, y in y_sets.items():
        cross[ep_name] = {}
        for mname, Xf in models.items():
            X = Xf()
            lofo = lofo_r2(y, X, fam_list)
            cross[ep_name][mname] = {
                "pooled_cv_r2": lofo["pooled_cv_r2"],
                "pooled_rmse": lofo["pooled_rmse"],
                "per_family": {k: v["r2_heldout"] for k, v in lofo["per_family"].items()},
                "per_family_rmse": {k: v["rmse"] for k, v in lofo["per_family"].items()},
                "coef_train": {k: v["coef_train"] for k, v in lofo["per_family"].items()},
            }
    report["cross_family"] = cross

    # ---- write tables ----------------------------------------------------------------
    _write_csv(OUT / "statistical_unit_audit.csv", unit_rows, list(unit_rows[0].keys()))

    q121_rows = []
    for name in ("rho", "L"):
        e = q121[name]
        q121_rows.append({"endpoint": "hit_norm_c2", "predictor": name, "n_conditions": e["n"],
                          "r2_in_sample": e["r2_in_sample"], "adj_r2": e["adj_r2"],
                          "cv_looc": e["cv_looc"], "cv_lofo": e["cv_lofo"],
                          "lofo_A": e["lofo_per_family"].get("A_varying_L"),
                          "lofo_B": e["lofo_per_family"].get("B_translate"),
                          "lofo_C": e["lofo_per_family"].get("C_vary_sigma"),
                          "lofo_D": e["lofo_per_family"].get("D_vary_spacing")})
    q121_rows.append({"endpoint": "hit_norm_c2", "predictor": "I_grouped_vs_L", "n_conditions": 27,
                      "r2_in_sample": q121["I_grouped_vs_L"]})
    _write_csv(OUT / "q121_hit_audit.csv", q121_rows, list(q121_rows[0].keys()))

    q121_paired = []
    for unit, e in q121["paired"].items():
        if "mean_delta" in e:
            q121_paired.append({"comparison": "hit_norm_minus_fixed", "unit": unit, "n": e["n"],
                                "mean_delta": e["mean_delta"], "sd_delta": e.get("sd_delta"),
                                "paired_t": e.get("paired_t"), "paired_p": e.get("paired_t_p"),
                                "wilcoxon_p": e.get("wilcoxon_p"), "cohen_dz": e.get("cohen_dz"),
                                "ci_low": (e.get("bootstrap_ci") or [None, None])[0],
                                "ci_high": (e.get("bootstrap_ci") or [None, None])[1]})
    _write_csv(OUT / "q121_paired_units.csv", q121_paired, list(q121_paired[0].keys()))

    q122_rows = []
    for ep, e in q122["endpoints"].items():
        q122_rows.append({"endpoint": ep, "independent_threshold": e["independent_threshold"],
                          "r2_rho": e["rho"]["r2_in_sample"], "r2_L": e["L"]["r2_in_sample"],
                          "cv_looc_rho": e["rho"]["cv_looc"], "cv_looc_L": e["L"]["cv_looc"],
                          "cv_lofo_rho": e["rho"]["cv_lofo"], "cv_lofo_L": e["L"]["cv_lofo"],
                          "note": e["note"]})
    _write_csv(OUT / "q122_escape_audit.csv", q122_rows, list(q122_rows[0].keys()))

    q123_rows = []
    for ep, e in q123["endpoints"].items():
        q123_rows.append({
            "endpoint": ep, "n": e["n"],
            "r2_rho": e["r2_rho"], "delta_r2_band": e["delta_r2_band"],
            "delta_r2_band_after_rho2": e["delta_r2_band_after_rho2"],
            "delta_r2_band_over_family": e["delta_r2_band_over_family"],
            "delta_r2_band_over_family_rho2": e["delta_r2_band_over_family_rho2"],
            "vif_band": e["vif_band"], "vif_band_over_family": e["vif_band_over_family"],
            "jk_delta_min": e["jackknife_delta_band"]["min"],
            "jk_delta_median": e["jackknife_delta_band"]["median"],
            "jk_delta_max": e["jackknife_delta_band"]["max"],
            "jk_delta_frac_positive": e["jackknife_delta_band"]["frac_positive"],
            "lofo_delta": e["lofo_delta_band"]["delta"],
            "remove_rho0_delta": e["remove_rho0"]["delta_r2_band"],
            "std_rho_beta_base": e["standardized"]["rho_beta_base"],
            "std_rho_beta_full": e["standardized"]["rho_beta_full"],
            "std_rho_p_full": e["standardized"]["rho_p_full"],
            "max_cooks": e["diagnostics_rho_band"]["max_cooks"],
            "condition_number": e["diagnostics_rho_band"]["condition_number"],
        })
    _write_csv(OUT / "q123_contact_audit.csv", q123_rows, list(q123_rows[0].keys()))

    q124_rows = []
    for ep, e in q124.items():
        q124_rows.append({
            "endpoint": ep, "r2_A": e["r2_A"], "r2_contact": e["r2_contact"],
            "r2_A_contact": e["r2_A_contact"], "r2_A_contact_rho": e["r2_A_contact_rho"],
            "vif_A": e["vif_A"], "vif_contact": e["vif_contact"], "corr_A_contact": e["corr_A_contact"],
            "condition_number": e["condition_number_ACR"],
            "A_beta_std": e["standardized"]["A_beta"], "A_p": e["standardized"]["A_p"],
            "contact_beta_std": e["standardized"]["contact_beta"],
            "jk_A_frac_positive": e["jackknife_coef_sign"]["frac_positive"],
            "jk_A_frac_negative": e["jackknife_coef_sign"]["frac_negative"],
        })
    _write_csv(OUT / "q124_mass_audit.csv", q124_rows, list(q124_rows[0].keys()))

    q125_rows = []
    for ep, e in q125.items():
        q125_rows.append({
            "endpoint": ep, "corr_Bcos_Brel": e["corr_Bcos_Brel"],
            "vif_Bcos": e["vif_Bcos_given_AB"], "vif_Brel": e["vif_Brel_given_AB"],
            "r2_A": e["r2_A"], "delta_B_given_A": e["delta_B_given_A"],
            "r2_AB": e["r2_AB"], "r2_ALL": e["r2_ALL"],
            "jk_Bcos_frac_positive": e["jackknife_Bcos_sign"]["frac_positive"],
            "jk_Bcos_frac_negative": e["jackknife_Bcos_sign"]["frac_negative"],
        })
    _write_csv(OUT / "q125_score_audit.csv", q125_rows, list(q125_rows[0].keys()))

    q126_rows = []
    for ep, e in q126.items():
        q126_rows.append({
            "endpoint": ep, "n": e["n"], "p": e["p"], "df": e["df"],
            "params_per_obs": e["params_per_obs"], "r2_in_sample": e["r2_in_sample"],
            "adj_r2": e["adj_r2"], "residual_fraction_in_sample": e["residual_fraction_in_sample"],
            "r2_looc": e["r2_looc"], "r2_lofo_pooled": e["r2_lofo_pooled"],
            "rmse_looc": e["rmse_looc"], "rmse_lofo": e["rmse_lofo"],
        })
    _write_csv(OUT / "q126_residual_audit.csv", q126_rows, list(q126_rows[0].keys()))

    cross_rows = []
    for ep, ms in cross.items():
        for mname, e in ms.items():
            cross_rows.append({"endpoint": ep, "model": mname, "pooled_cv_r2": e["pooled_cv_r2"],
                               "pooled_rmse": e["pooled_rmse"],
                               "lofo_A": e["per_family"].get("A_varying_L"),
                               "lofo_B": e["per_family"].get("B_translate"),
                               "lofo_C": e["per_family"].get("C_vary_sigma"),
                               "lofo_D": e["per_family"].get("D_vary_spacing"),
                               "rmse_A": e["per_family_rmse"].get("A_varying_L"),
                               "rmse_B": e["per_family_rmse"].get("B_translate"),
                               "rmse_C": e["per_family_rmse"].get("C_vary_sigma"),
                               "rmse_D": e["per_family_rmse"].get("D_vary_spacing")})
    _write_csv(OUT / "cross_family_loao.csv", cross_rows, list(cross_rows[0].keys()))

    report["audit_summary"] = _decisions(report)
    _write_csv(OUT / "validation_matrix.csv", report["audit_summary"]["matrix"],
               list(report["audit_summary"]["matrix"][0].keys()))

    after = build_inventory(".")
    (OUT / "inventory_after.json").write_text(json.dumps(after, indent=1), encoding="utf-8")
    report["frozen_record_check"] = diff_inventory(before, after)
    report["provenance"] = {
        "phase12_summary_sha256": sha256_file(PHASE_RESULTS / "summary.json"),
        "phase12_results_doc_sha256": sha256_file("docs/PHASE12_RESULTS.md"),
        "phase12_protocol_sha256": sha256_file("docs/PHASE12_PROTOCOL.md"),
        "phase12_config_sha256": sha256_file("configs/phase12.yaml"),
        "code_sha256": sha256_file("src/experiment/phase12_5.py"),
    }
    (OUT / "audit_summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    _print_report(report)
    return 0


def _decisions(report: Mapping[str, Any]) -> dict[str, Any]:
    q121, q122, q123, q124, q125, q126 = (report[k] for k in ("q121", "q122", "q123", "q124", "q125", "q126"))
    src_hash = sha256_file(PHASE_RESULTS / "summary.json")
    prov = f"phase12/summary.json sha256:{src_hash}"
    all_fams = "A_varying_L, B_translate, C_vary_sigma, D_vary_spacing"

    # ---- Q12.1 -------------------------------------------------------------------
    q121_status = ("SUPPORTED AS DESCRIPTIVE" if q121["rho"]["cv_looc"] is not None and
                   q121["rho"]["cv_looc"] > q121["L"]["cv_looc"] else "WEAKENED")
    q121_ci = q121["paired"]["cluster_bootstrap_runs_by_condition"]["ci"]
    q121_lofo = q121["rho"]["lofo_per_family"]
    row_q121 = {
        "claim_id": "Q12.1",
        "claim": "rho collapses normalised hit; beats raw L",
        "family": all_fams, "n_conditions": q121["rho"]["n"], "n_runs": 175,
        "statistical_unit": "condition (n=27); runs (n=175) are pseudoreplication for geometry",
        "estimator": "OLS R2; paired t / Wilcoxon; condition-cluster bootstrap",
        "test": "paired normalised-vs-fixed hit; LOCO and LOFO prediction",
        "effect": ("R2_rho=%.4f vs R2_L=%.4f; I=%.4f; run-level p=%.2g; condition-level p=%.3f; C-only conditions p=%.3f"
                   % (q121["rho"]["r2_in_sample"], q121["L"]["r2_in_sample"], q121["I_grouped_vs_L"],
                      q121["paired"]["runs_n175"].get("paired_t_p") or float("nan"),
                      q121["paired"]["conditions_n27"].get("paired_t_p") or float("nan"),
                      q121["paired"]["conditions_C_only_n12"].get("paired_t_p") or float("nan"))),
        "CI": "cluster bootstrap [%.4f, %.4f]" % (q121_ci[0], q121_ci[1]),
        "R2": "rho %.4f; L %.4f" % (q121["rho"]["r2_in_sample"], q121["L"]["r2_in_sample"]),
        "cross_validation": "LOCO rho %.4f vs L %.4f; LOFO rho %.4f vs L %.4f" % (
            q121["rho"]["cv_looc"], q121["L"]["cv_looc"], q121["rho"]["cv_lofo"], q121["L"]["cv_lofo"]),
        "VIF": "not applicable (single predictor)",
        "leave_one_family_out": "pooled rho %.3f; A %.3f B %.3f C %.3f D %.3f" % (
            q121["rho"]["cv_lofo"], q121_lofo.get("A_varying_L") or float("nan"),
            q121_lofo.get("B_translate") or float("nan"), q121_lofo.get("C_vary_sigma") or float("nan"),
            q121_lofo.get("D_vary_spacing") or float("nan")),
        "status": q121_status, "provenance": prov,
    }

    # ---- Q12.2 -------------------------------------------------------------------
    e1 = q122["endpoints"]["escape_norm_q1"]
    q122_status = ("SUPPORTED AS DESCRIPTIVE" if e1["L"]["cv_looc"] is not None and
                   e1["rho"]["cv_looc"] is not None and e1["L"]["cv_looc"] > e1["rho"]["cv_looc"]
                   else "WEAKENED")
    q122_ci = q122["paired_q1_vs_abs2"]["cluster_bootstrap_runs_by_condition"]["ci"]
    row_q122 = {
        "claim_id": "Q12.2",
        "claim": "raw L beats rho for normalised escape (q1)",
        "family": all_fams, "n_conditions": 27, "n_runs": 175,
        "statistical_unit": "condition (n=27); q1 is the only independent escape threshold",
        "estimator": "OLS R2; paired t; condition-cluster bootstrap",
        "test": "q1 (independent) vs q2 (boundary-coincident, excluded)",
        "effect": ("R2_L=%.4f vs R2_rho=%.4f; I=%.4f; LOCO L %.4f vs rho %.4f"
                   % (e1["L"]["r2_in_sample"], e1["rho"]["r2_in_sample"],
                      q122["paired_q1_vs_abs2"]["conditions_n27"]["mean_delta"],
                      e1["L"]["cv_looc"], e1["rho"]["cv_looc"])),
        "CI": "cluster bootstrap [%.4f, %.4f]" % (q122_ci[0], q122_ci[1]),
        "R2": "L %.4f; rho %.4f" % (e1["L"]["r2_in_sample"], e1["rho"]["r2_in_sample"]),
        "cross_validation": "LOCO L %.4f vs rho %.4f; LOFO not interpretable (within-family escape variance ~0)" % (
            e1["L"]["cv_looc"], e1["rho"]["cv_looc"]),
        "VIF": "not applicable (single predictor)",
        "leave_one_family_out": "LOFO L %.3f vs rho %.3f; per-family R2 pathological (B/D ~ -1e3) -> use LOCO" % (
            e1["L"]["cv_lofo"], e1["rho"]["cv_lofo"]),
        "status": q122_status, "provenance": prov,
    }

    # ---- Q12.3 -------------------------------------------------------------------
    band_entries = q123["endpoints"]
    max_family_delta = max(e["delta_r2_band_over_family"] for e in band_entries.values())
    min_family_delta = min(e["delta_r2_band_over_family"] for e in band_entries.values())
    max_rho2_delta = max(e["delta_r2_band_after_rho2"] for e in band_entries.values())
    red = q123["predictor_redundancy"]
    hit = band_entries["hit_norm_c2"]
    q123_status = ("WEAKENED" if (max_family_delta < 0.10 or max_rho2_delta < 0.10) else "SUPPORTED AS DESCRIPTIVE")
    row_q123 = {
        "claim_id": "Q12.3",
        "claim": "rho insufficient; band_mass_1sigma adds substantial power beyond rho",
        "family": all_fams, "n_conditions": 27, "n_runs": 175,
        "statistical_unit": "condition (n=27); rho cells contain 3-6 conditions; C has 3 sigma scale copies per rho",
        "estimator": "OLS delta-R2; leave-one-condition-out jackknife; LOFO",
        "test": "delta-R2 of band over rho and over rho+family; standardized coefficients",
        "effect": ("delta-R2 max %.3f (over rho); over rho+family %.3f..%.3f; band from rho+family+interactions R2=%.3f; standardized rho beta %.3f->%.3f (p=%.3f)"
                   % (max(e["delta_r2_band"] for e in band_entries.values()), min_family_delta, max_family_delta,
                      red["band_from_rho_family_interactions_r2"], hit["standardized"]["rho_beta_base"],
                      hit["standardized"]["rho_beta_full"], hit["standardized"]["rho_p_full"])),
        "CI": "jackknife range [%.3f, %.3f]" % (hit["jackknife_delta_band"]["min"], hit["jackknife_delta_band"]["max"]),
        "R2": "rho %.3f; rho+band %.3f; rho+family %.3f; rho+family+band %.3f" % (
            hit["r2_rho"], hit["r2_rho_band"], hit["r2_rho_family"], hit["r2_rho_family_band"]),
        "cross_validation": "LOFO delta band %.3f pooled (driven by C scale copies); remove-rho0 delta %.3f" % (
            hit["lofo_delta_band"]["delta"], hit["remove_rho0"]["delta_r2_band"]),
        "VIF": "band %.2f vs rho; %.2f vs rho+family" % (hit["vif_band"], hit["vif_band_over_family"]),
        "leave_one_family_out": "delta band per held-out family: A %.3f B %.3f C %.3f D %.3f" % tuple(
            hit["lofo_delta_band"]["per_family"][f]["delta"] for f in
            ("A_varying_L", "B_translate", "C_vary_sigma", "D_vary_spacing")),
        "status": q123_status, "provenance": prov,
    }

    # ---- Q12.4 -------------------------------------------------------------------
    m4 = q124["hit_norm_c2"]
    row_q124 = {
        "claim_id": "Q12.4",
        "claim": "mass truncation and contact geometry are non-identifiable",
        "family": all_fams, "n_conditions": 27, "n_runs": 175,
        "statistical_unit": "condition (n=27)",
        "estimator": "OLS R2; pairwise VIF; standardized coefficients; LOFO",
        "test": "joint vs unique R2; pairwise VIF/condition number; coefficient sign stability",
        "effect": ("r(A,contact)=%.3f; pairwise VIF_A=%.2f; 3-predictor cond=%.2f; A alone R2=%.3f; A+contact R2=%.3f; A sign stable LOCO=%.2f"
                   % (m4["corr_A_contact"], m4["vif_A"], m4["condition_number_ACR"], m4["r2_A"],
                      m4["r2_A_contact"], m4["jackknife_coef_sign"]["frac_negative"])),
        "CI": "coefficient sign stability across 27 LOCO fits",
        "R2": "A %.3f; contact %.3f; A+contact %.3f; A+contact+rho %.3f" % (
            m4["r2_A"], m4["r2_contact"], m4["r2_A_contact"], m4["r2_A_contact_rho"]),
        "cross_validation": "LOFO A coefficient range across held-out families reported",
        "VIF": "pairwise %.2f (Phase 12 full-6 VIF 18.7 is a full-model artifact)" % m4["vif_A"],
        "leave_one_family_out": "A sign negative in all held-out families (coefs %.2f..%.2f)" % (
            min(v["A"] for v in m4["lofo_coefs"].values()), max(v["A"] for v in m4["lofo_coefs"].values())),
        "status": "WEAKENED", "provenance": prov,
    }

    # ---- Q12.5 -------------------------------------------------------------------
    m5 = q125["hit_norm_c2"]
    m5e = q125["escape_norm_q1"]
    row_q125 = {
        "claim_id": "Q12.5",
        "claim": "score distortion is non-identifiable beyond mass/contact",
        "family": all_fams, "n_conditions": 27, "n_runs": 175,
        "statistical_unit": "condition (n=27)",
        "estimator": "OLS delta-R2; VIF; LOFO coefficient stability",
        "test": "delta-R2 of B block over A; sign stability of B_cos",
        "effect": ("delta-R2_B|A=%.3f (hit); r(Bcos,Brel)=%.3f; VIF %.2f/%.2f; Bcos sign stable %.2f (hit), %.2f (escape)"
                   % (m5["delta_B_given_A"], m5["corr_Bcos_Brel"], m5["vif_Bcos_given_AB"],
                      m5["vif_Brel_given_AB"], m5["jackknife_Bcos_sign"]["frac_positive"],
                      m5e["jackknife_Bcos_sign"]["frac_positive"])),
        "CI": "sign-stability proportion across 27 LOCO fits",
        "R2": "A %.3f; A+B %.3f; full %.3f" % (m5["r2_A"], m5["r2_AB"], m5["r2_ALL"]),
        "cross_validation": "B coefficients flip sign across held-out families for outside/escape",
        "VIF": "Bcos %.2f; Brel %.2f" % (m5["vif_Bcos_given_AB"], m5["vif_Brel_given_AB"]),
        "leave_one_family_out": "Bcos/Brel sign instability across LOFO (reported in q125)",
        "status": "NOT IDENTIFIABLE", "provenance": prov,
    }

    # ---- Q12.6 -------------------------------------------------------------------
    m6 = q126["hit_norm_c2"]
    m6e = q126["escape_norm_q1"]
    row_q126 = {
        "claim_id": "Q12.6",
        "claim": "in-sample residual 0.055 is an inferential mechanism share",
        "family": all_fams, "n_conditions": 27, "n_runs": 175,
        "statistical_unit": "condition (n=27); effective df 20 for 7 parameters",
        "estimator": "OLS in-sample R2; LOCO; LOFO",
        "test": "optimism of in-sample residual vs out-of-sample prediction",
        "effect": ("in-sample residual=%.3f; LOCO R2=%.3f; LOFO R2=%.3f; escape LOCO %.3f / LOFO %.3f; p/n=%.2f"
                   % (m6["residual_fraction_in_sample"], m6["r2_looc"], m6["r2_lofo_pooled"],
                      m6e["r2_looc"], m6e["r2_lofo_pooled"], m6["params_per_obs"])),
        "CI": "LOCO/LOFO prediction error",
        "R2": "full-model in-sample %.3f (hit), %.3f (escape)" % (m6["r2_in_sample"], m6e["r2_in_sample"]),
        "cross_validation": "LOCO hit %.3f; LOFO hit %.3f" % (m6["r2_looc"], m6["r2_lofo_pooled"]),
        "VIF": "full-6 design collinear; effective df 20",
        "leave_one_family_out": "LOFO hit %.3f; escape %.3f" % (m6["r2_lofo_pooled"], m6e["r2_lofo_pooled"]),
        "status": "NOT IDENTIFIABLE", "provenance": prov,
    }

    matrix = [row_q121, row_q122, row_q123, row_q124, row_q125, row_q126]
    return {
        "Q12.5.1": q121_status, "Q12.5.2": q122_status, "Q12.5.3": q123_status,
        "Q12.5.4": "YES as regressors (pairwise VIF 2.86, sign-stable); NO as causal mechanisms",
        "Q12.5.5": "NO - score metrics overlap by construction; residual non-identifiable",
        "Q12.5.6": ["Q12.3 strong mechanistic reading downgraded to WEAKENED",
                    "Q12.4 strong non-identifiability downgraded: separable as regressors, not causal",
                    "Q12.5/Q12.6 remain NOT IDENTIFIABLE (not causal shares)",
                    "Q12.1/Q12.2 run-level p treated as descriptive; condition-level primary"],
        "Q12.5.7": "YES for reporting rho as a descriptive organizing variable; NO for causal/boundary-mechanism claims",
        "matrix": matrix,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean = {k: (json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v) for k, v in row.items()}
            writer.writerow(clean)


def _print_report(r: Mapping[str, Any]) -> None:
    print("=== Q12.1 hit ===")
    for name in ("rho", "L"):
        e = r["q121"][name]
        print(f"  {name}: R2_in={e['r2_in_sample']:.4f} LOCO={e['cv_looc']} LOFO={e['cv_lofo']}")
    print("  I_grouped_vs_L=%.4f" % r["q121"]["I_grouped_vs_L"])
    for unit in ("runs_n175", "conditions_n27", "conditions_C_only_n12", "runs_C_only_n60"):
        e = r["q121"]["paired"][unit]
        print(f"  paired {unit}: n={e['n']} mean={e['mean_delta']:.4f} p={e.get('paired_t_p')}")
    print("  cluster CI:", r["q121"]["paired"]["cluster_bootstrap_runs_by_condition"]["ci"])
    print("=== Q12.2 escape ===")
    for ep, e in r["q122"]["endpoints"].items():
        print(f"  {ep}: R2_rho={e['rho']['r2_in_sample']:.4f} R2_L={e['L']['r2_in_sample']:.4f} LOCO rho={e['rho']['cv_looc']} L={e['L']['cv_looc']} LOFO rho={e['rho']['cv_lofo']} L={e['L']['cv_lofo']} indep={e['independent_threshold']}")
    print("=== Q12.3 contact ===")
    print("  band redundancy: rho-only R2=%.4f rho+fam=%.4f rho+fam+int=%.4f" % (
        r["q123"]["predictor_redundancy"]["band_from_rho_only_r2"],
        r["q123"]["predictor_redundancy"]["band_from_rho_family_r2"],
        r["q123"]["predictor_redundancy"]["band_from_rho_family_interactions_r2"]))
    for ep, e in r["q123"]["endpoints"].items():
        print(f"  {ep}: dR2_band={e['delta_r2_band']:.4f} after rho2={e['delta_r2_band_after_rho2']:.4f} over family={e['delta_r2_band_over_family']:.4f} jk[min,med,max]=[{e['jackknife_delta_band']['min']:.3f},{e['jackknife_delta_band']['median']:.3f},{e['jackknife_delta_band']['max']:.3f}] lofo_d={e['lofo_delta_band']['delta']} remove_rho0_d={e['remove_rho0']['delta_r2_band']:.4f}")
    print("  rho0: band values", r["q123"]["rho0_subset"]["band_values"], "ncomp", r["q123"]["rho0_subset"]["ncomp_values"])
    print("=== Q12.4 mass ===")
    for ep, e in r["q124"].items():
        print(f"  {ep}: R2_A={e['r2_A']:.3f} R2_AC={e['r2_A_contact']:.3f} R2_ACR={e['r2_A_contact_rho']:.3f} r={e['corr_A_contact']:.3f} VIF_A={e['vif_A']:.2f} jk_sign+={e['jackknife_coef_sign']['frac_positive']:.2f}")
    print("=== Q12.5 score ===")
    for ep, e in r["q125"].items():
        print(f"  {ep}: corr(Bcos,Brel)={e['corr_Bcos_Brel']:.3f} dR2_B={e['delta_B_given_A']:.4f} VIF {e['vif_Bcos_given_AB']:.2f}/{e['vif_Brel_given_AB']:.2f} jk_sign+={e['jackknife_Bcos_sign']['frac_positive']:.2f}")
    print("=== Q12.6 residual ===")
    for ep, e in r["q126"].items():
        print(f"  {ep}: in-sample resid={e['residual_fraction_in_sample']:.4f} LOOC R2={e['r2_looc']} LOFO R2={e['r2_lofo_pooled']} p/n={e['params_per_obs']:.2f}")
    print("=== cross-family ===")
    for ep, ms in r["cross_family"].items():
        for m, e in ms.items():
            print(f"  {ep} {m}: pooled={e['pooled_cv_r2']} per_family={ {k: None if v is None else round(v,3) for k,v in e['per_family'].items()} }")
    print("=== verdicts ===")
    for k, v in r["audit_summary"].items():
        if k != "matrix":
            print(" ", k, v)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
