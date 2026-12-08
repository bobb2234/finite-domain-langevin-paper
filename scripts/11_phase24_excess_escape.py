#!/usr/bin/env python
"""Phase 24 - Independent excess-over-ideal escape reanalysis.

Read-only with respect to frozen inputs/manuscript. Computes condition-specific
ideal target escape probabilities for abs2 and q1, excess escape (observed-ideal),
wall-coincidence audit, and raw-vs-excess rho/L model comparisons (OLS R2, LOCO,
LOFO). Writes only results/phase24/* and docs report is written separately by hand
from the emitted summary.

Usage:
    py -3 scripts/11_phase24_excess_escape.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase24"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------- geometry reconstruction (authoritative: src/experiment/phase11.py + configs/phase11.yaml) ----------

def build_geometry(row: dict) -> dict:
    family = row["family"]
    rho = float(row["rho"])
    d = float(row["d"])
    sigma = float(row["sigma"])
    extent = float(row["extent"])
    spacing = float(row["spacing"])
    layout = row["layout"]
    if family == "A_varying_L":
        axis = (-spacing, 0.0, spacing)
    elif family == "B_translate":
        base = (-1.0, 1.0, 3.0)
        axis = tuple(round(v - d, 12) for v in base)
    elif family == "C_vary_sigma":
        base_offset = (-1.0, 1.0, 3.0)
        baseline_sigma = 0.15
        q = sigma / baseline_sigma
        axis = tuple(round(q * v - d, 12) for v in base_offset)
    elif family == "D_vary_spacing":
        axis = (round(-spacing, 12), 0.0, round(spacing, 12))
    else:
        raise ValueError(f"unknown family: {family}")
    centers = [(float(x), float(y)) for x in axis for y in axis]
    return {
        "family": family,
        "rho": rho,
        "d": d,
        "sigma": sigma,
        "extent": extent,
        "spacing": spacing,
        "layout": layout,
        "axis": axis,
        "centers": centers,
        "half_extent": extent / 2.0,
    }


# ---------- ideal escape ----------
# Target: p(x)=sum_j w_j N(x; mu_j, sigma^2 I), w_j=1/9, isotropic.
# P(||X||_inf <= T | j) = P(|Xx-mux|<=T? no) = P(-T <= Xx <= T)*P(-T <= Xy <= T)
#   = [Phi((T-mux)/sigma) - Phi((-T-mux)/sigma)] * [Phi((T-muy)/sigma) - Phi((-T-muy)/sigma)]
# P(||X||_inf > T) = 1 - sum_j w_j P(||X||_inf <= T | j)
# Escape metric uses strict > (src/metrics/escape.py: linf > threshold).

def ideal_escape_prob(centers: list[tuple[float, float]], sigma: float, T: float) -> tuple[float, list[float]]:
    k = len(centers)
    inside_total = 0.0
    per = []
    for (mx, my) in centers:
        px = float(ndtr((T - mx) / sigma) - ndtr((-T - mx) / sigma))
        py = float(ndtr((T - my) / sigma) - ndtr((-T - my) / sigma))
        pij = px * py
        per.append(pij)
        inside_total += pij
    return 1.0 - inside_total / k, per


def ideal_escape_prob_mpmath(centers: list[tuple[float, float]], sigma: float, T: float):
    import mpmath as mp

    k = len(centers)
    inside_total = mp.mpf("0")
    sigma_m = mp.mpf(str(sigma))
    T_m = mp.mpf(str(T))
    for (mx, my) in centers:
        mx_m = mp.mpf(str(mx))
        my_m = mp.mpf(str(my))
        px = mp.ncdf((T_m - mx_m) / sigma_m) - mp.ncdf((-T_m - mx_m) / sigma_m)
        py = mp.ncdf((T_m - my_m) / sigma_m) - mp.ncdf((-T_m - my_m) / sigma_m)
        inside_total += px * py
    return 1 - inside_total / mp.mpf(k)


# ---------- OLS / LOCO / LOFO (same conventions as src/experiment/phase12_5.py) ----------

def ols(y: np.ndarray, X: np.ndarray) -> dict:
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
    return {"n": n, "p": p, "r2": float(r2), "rss": rss, "tss": tss, "beta": [float(b) for b in beta]}


def cv_r2(y: np.ndarray, X: np.ndarray, groups: list[str]) -> dict:
    # Leave-one-group-out. Here groups are condition keys => one row per group (LOCO).
    # Predictions for held-out group use OLS fitted on remaining groups (intercept + X).
    # Pooled CV R2 = 1 - SSE(pred)/TSS(y) over all predicted points, TSS centered on global mean.
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    groups = list(groups)
    preds = np.full(len(y), np.nan)
    for g in sorted(set(groups), key=str):
        test = np.array([i for i, gg in enumerate(groups) if gg == g], dtype=int)
        train = np.array([i for i, gg in enumerate(groups) if gg != g], dtype=int)
        if len(train) <= X.shape[1] + 1:
            continue
        model = ols(y[train], X[train])
        design = np.column_stack([np.ones(len(test)), X[test]]) if X.shape[1] else np.ones((len(test), 1))
        preds[test] = design @ np.asarray(model["beta"], dtype=float)
    mask = ~np.isnan(preds)
    if mask.sum() == 0:
        return {"cv_r2": None, "n_pred": 0, "rmse": None, "predictions": preds.tolist()}
    sse = float(((y[mask] - preds[mask]) ** 2).sum())
    tss = float(((y[mask] - y[mask].mean()) ** 2).sum())
    return {
        "cv_r2": float(1 - sse / tss) if tss > 0 else None,
        "rmse": float(math.sqrt(sse / mask.sum())),
        "n_pred": int(mask.sum()),
        "predictions": preds.tolist(),
    }


def lofo_r2(y: np.ndarray, X: np.ndarray, families: list[str]) -> dict:
    # Leave-one-family-out. Fit on all other families, predict held-out family.
    # Per-family held-out R2 uses that family's own mean as denominator (can be pathological
    # when within-family variance is ~0). Pooled R2 uses global mean over all predictions.
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    families = list(families)
    out: dict = {"per_family": {}}
    preds = np.full(len(y), np.nan)
    for fam in sorted(set(families), key=str):
        test = np.array([i for i, f in enumerate(families) if f == fam], dtype=int)
        train = np.array([i for i, f in enumerate(families) if f != fam], dtype=int)
        model = ols(y[train], X[train])
        design = np.column_stack([np.ones(len(test)), X[test]]) if X.shape[1] else np.ones((len(test), 1))
        p = design @ np.asarray(model["beta"], dtype=float)
        preds[test] = p
        sse = float(((y[test] - p) ** 2).sum())
        tss = float(((y[test] - y[test].mean()) ** 2).sum())
        out["per_family"][fam] = {
            "n": int(len(test)),
            "r2_heldout": float(1 - sse / tss) if tss > 0 else None,
            "rmse": float(math.sqrt(sse / len(test))),
            "sse": sse,
            "tss_family_mean": tss,
            "train_intercept": model["beta"][0],
            "train_slope": model["beta"][1] if len(model["beta"]) > 1 else None,
            "mean_y_test": float(y[test].mean()),
            "var_y_test_ddof0": float(y[test].var(ddof=0)),
        }
    mask = ~np.isnan(preds)
    sse = float(((y[mask] - preds[mask]) ** 2).sum())
    tss = float(((y[mask] - y[mask].mean()) ** 2).sum())
    out["pooled_cv_r2"] = float(1 - sse / tss) if tss > 0 else None
    out["pooled_rmse"] = float(math.sqrt(sse / mask.sum()))
    out["predictions"] = preds.tolist()
    return out


def eval_endpoint(y: np.ndarray, rho: np.ndarray, L: np.ndarray, cond_keys: list[str], families: list[str]) -> dict:
    res = {}
    for pred_name, X in [("rho", rho[:, None]), ("L", L[:, None])]:
        fit = ols(y, X)
        loco = cv_r2(y, X, cond_keys)
        lofo = lofo_r2(y, X, families)
        res[pred_name] = {
            "r2_insample": fit["r2"],
            "beta_intercept": fit["beta"][0],
            "beta_slope": fit["beta"][1],
            "rss": fit["rss"],
            "tss": fit["tss"],
            "loco_r2": loco["cv_r2"],
            "loco_rmse": loco["rmse"],
            "loco_predictions": loco["predictions"],
            "lofo_pooled_r2": lofo["pooled_cv_r2"],
            "lofo_pooled_rmse": lofo["pooled_rmse"],
            "lofo_per_family": lofo["per_family"],
            "lofo_predictions": lofo["predictions"],
        }
    res["delta_r2_rho_minus_L"] = res["rho"]["r2_insample"] - res["L"]["r2_insample"]
    res["delta_loco_rho_minus_L"] = (
        res["rho"]["loco_r2"] - res["L"]["loco_r2"]
        if (res["rho"]["loco_r2"] is not None and res["L"]["loco_r2"] is not None)
        else None
    )
    res["delta_lofo_rho_minus_L"] = (
        res["rho"]["lofo_pooled_r2"] - res["L"]["lofo_pooled_r2"]
        if (res["rho"]["lofo_pooled_r2"] is not None and res["L"]["lofo_pooled_r2"] is not None)
        else None
    )
    return res


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    inputs = {
        "conditions": "results/phase12/tables/conditions.csv",
        "escape_comparison": "results/phase12/tables/escape_comparison.csv",
        "collapse": "results/phase12/tables/collapse.csv",
        "manuscript_03": "paper/manuscript/03_problem_setup.md",
        "manuscript_04": "paper/manuscript/04_experimental_design.md",
        "metric_escape": "src/metrics/escape.py",
        "gaussian_mixture": "src/data/gaussian_mixture.py",
        "extraction": "src/metrics/extraction.py",
        "phase12_py": "src/experiment/phase12.py",
        "phase11_py": "src/experiment/phase11.py",
        "phase11_yaml": "configs/phase11.yaml",
        "assumptions": "ASSUMPTIONS.md",
        "phase12_results": "docs/PHASE12_RESULTS.md",
        "phase12_5_results": "docs/PHASE12_5_RESULTS.md",
    }
    hashes = {k: sha256(ROOT / v) for k, v in inputs.items()}

    conditions = read_csv(ROOT / inputs["conditions"])
    esc = read_csv(ROOT / inputs["escape_comparison"])
    esc_by_key = {r["condition_key"]: r for r in esc}

    # Verify escape_comparison matches conditions
    for row in conditions:
        e = esc_by_key[row["condition_key"]]
        for field in ("escape_abs_2", "escape_norm_q1"):
            if not math.isclose(float(row[field]), float(e[field]), rel_tol=0, abs_tol=1e-12):
                raise SystemExit(f"mismatch {row['condition_key']} {field}")

    # Geometry verification (reconstruct from formula and compare analytic_mass_out)
    mass_check = []
    for row in conditions:
        g = build_geometry(row)
        half = g["half_extent"]
        sigma = g["sigma"]
        inside = []
        for (mx, my) in g["centers"]:
            px = float(ndtr((half - mx) / sigma) - ndtr((-half - mx) / sigma))
            py = float(ndtr((half - my) / sigma) - ndtr((-half - my) / sigma))
            inside.append(px * py)
        mass_out = 1.0 - float(np.mean(inside))
        ref = float(row["analytic_mass_out"])
        mass_check.append({"condition_key": row["condition_key"], "mass_out_recomputed": mass_out, "mass_out_csv": ref, "absdiff": abs(mass_out - ref)})
        if not math.isclose(mass_out, ref, rel_tol=0, abs_tol=1e-9):
            raise SystemExit(f"analytic mass mismatch {row['condition_key']}: {mass_out} vs {ref}")

    # Ideal escape per condition
    rows_out = []
    for row in conditions:
        g = build_geometry(row)
        sigma = g["sigma"]
        centers = g["centers"]
        half = g["half_extent"]
        T_abs = 2.0
        q1 = 2.0 / 0.15  # = 13.333...
        T_q1 = q1 * sigma
        p_abs, _ = ideal_escape_prob(centers, sigma, T_abs)
        p_q1, _ = ideal_escape_prob(centers, sigma, T_q1)
        p_out, _ = ideal_escape_prob(centers, sigma, half)
        obs_abs = float(row["escape_abs_2"])
        obs_q1 = float(row["escape_norm_q1"])
        rows_out.append({
            "condition_key": row["condition_key"],
            "family": row["family"],
            "rho": float(row["rho"]),
            "d": float(row["d"]),
            "sigma": sigma,
            "extent": float(row["extent"]),
            "half_extent": half,
            "layout": g["layout"],
            "axis": json.dumps(list(g["axis"])),
            "n_components": len(centers),
            "T_abs_2": T_abs,
            "q1": q1,
            "T_q1": T_q1,
            "observed_escape_abs_2": obs_abs,
            "ideal_escape_abs_2": p_abs,
            "excess_escape_abs_2": obs_abs - p_abs,
            "observed_escape_norm_q1": obs_q1,
            "ideal_escape_norm_q1": p_q1,
            "excess_escape_norm_q1": obs_q1 - p_q1,
            "ideal_outside_domain_halfextent": p_out,
            "analytic_mass_out_csv": float(row["analytic_mass_out"]),
        })

    # Numerical validation with mpmath
    validation = []
    mpmath_status = "not_available"
    try:
        import mpmath as mp  # type: ignore

        mp.mp.dps = 80
        mpmath_status = "ok_dps80"
        check_keys = [r["condition_key"] for r in rows_out]
        for k in check_keys:
            r = next(x for x in rows_out if x["condition_key"] == k)
            g = build_geometry(next(c for c in conditions if c["condition_key"] == k))
            mp_abs = float(ideal_escape_prob_mpmath(g["centers"], g["sigma"], 2.0))
            mp_q1 = float(ideal_escape_prob_mpmath(g["centers"], g["sigma"], (2.0 / 0.15) * g["sigma"]))
            validation.append({
                "condition_key": k,
                "abs_scipy_ndtr": r["ideal_escape_abs_2"],
                "abs_mpmath_dps80": mp_abs,
                "abs_absdiff": abs(r["ideal_escape_abs_2"] - mp_abs),
                "q1_scipy_ndtr": r["ideal_escape_norm_q1"],
                "q1_mpmath_dps80": mp_q1,
                "q1_absdiff": abs(r["ideal_escape_norm_q1"] - mp_q1),
            })
    except Exception as e:
        validation.append({"condition_key": "ALL", "note": f"mpmath unavailable: {e}", "abs_absdiff": None, "q1_absdiff": None})

    # Wall-coincidence audit
    wall_rows = []
    for r in rows_out:
        half = r["half_extent"]
        T_abs = r["T_abs_2"]
        T_q1 = r["T_q1"]
        abs_eq_half = math.isclose(T_abs, half, rel_tol=0, abs_tol=1e-12)
        q1_eq_half = math.isclose(T_q1, half, rel_tol=0, abs_tol=1e-12)
        abs_relation = "coincides_with_domain_boundary" if abs_eq_half else ("inside_domain" if T_abs < half else "outside_domain")
        q1_relation = "coincides_with_domain_boundary" if q1_eq_half else ("inside_domain" if T_q1 < half else "outside_domain")
        wall_rows.append({
            "condition_key": r["condition_key"],
            "family": r["family"],
            "rho": r["rho"],
            "sigma": r["sigma"],
            "extent": r["extent"],
            "half_extent": half,
            "T_abs_2": T_abs,
            "T_q1": T_q1,
            "abs_threshold_equals_half_extent": abs_eq_half,
            "q1_threshold_equals_half_extent": q1_eq_half,
            "abs_relation_to_domain_boundary": abs_relation,
            "q1_relation_to_domain_boundary": q1_relation,
            "abs_threshold_minus_half_extent": T_abs - half,
            "q1_threshold_minus_half_extent": T_q1 - half,
            "abs_is_independent_of_outside_domain_metric": (not abs_eq_half),
            "q1_is_independent_of_outside_domain_metric": (not q1_eq_half),
        })

    reported_abs_coincident = {
        "A_varying_L__r0",
        "C_vary_sigma__r0__s010",
        "C_vary_sigma__r1__s010",
        "C_vary_sigma__r2__s010",
        "C_vary_sigma__r4__s010",
    }
    actual_abs_coincident = {r["condition_key"] for r in wall_rows if r["abs_threshold_equals_half_extent"]}
    q1_coincident = {r["condition_key"] for r in wall_rows if r["q1_threshold_equals_half_extent"]}

    # Model comparisons
    cond_keys = [r["condition_key"] for r in rows_out]
    families = [r["family"] for r in rows_out]
    rho = np.array([r["rho"] for r in rows_out], dtype=float)
    L = np.array([r["extent"] for r in rows_out], dtype=float)
    endpoints = {
        "escape_abs_2_raw": np.array([r["observed_escape_abs_2"] for r in rows_out], dtype=float),
        "escape_abs_2_excess": np.array([r["excess_escape_abs_2"] for r in rows_out], dtype=float),
        "escape_norm_q1_raw": np.array([r["observed_escape_norm_q1"] for r in rows_out], dtype=float),
        "escape_norm_q1_excess": np.array([r["excess_escape_norm_q1"] for r in rows_out], dtype=float),
    }
    results_by_endpoint = {name: eval_endpoint(y, rho, L, cond_keys, families) for name, y in endpoints.items()}

    # Write outputs
    ideal_fields = ["condition_key","family","rho","d","sigma","extent","half_extent","layout","axis","n_components","T_abs_2","q1","T_q1","observed_escape_abs_2","ideal_escape_abs_2","excess_escape_abs_2","observed_escape_norm_q1","ideal_escape_norm_q1","excess_escape_norm_q1","ideal_outside_domain_halfextent","analytic_mass_out_csv"]
    write_csv(OUT / "ideal_escape_by_condition.csv", rows_out, ideal_fields)

    excess_fields = ["condition_key","family","rho","d","sigma","extent","half_extent","layout","observed_escape_abs_2","ideal_escape_abs_2","excess_escape_abs_2","observed_escape_norm_q1","ideal_escape_norm_q1","excess_escape_norm_q1"]
    write_csv(OUT / "excess_escape_by_condition.csv", [{k: r[k] for k in excess_fields} for r in rows_out], excess_fields)

    write_csv(OUT / "wall_coincidence_audit.csv", wall_rows)

    comp_rows = []
    for ep_name, res in results_by_endpoint.items():
        for pred in ("rho", "L"):
            rr = res[pred]
            comp_rows.append({
                "endpoint": ep_name, "predictor": pred,
                "r2_insample": rr["r2_insample"], "beta_intercept": rr["beta_intercept"], "beta_slope": rr["beta_slope"],
                "loco_r2": rr["loco_r2"], "loco_rmse": rr["loco_rmse"],
                "lofo_pooled_r2": rr["lofo_pooled_r2"], "lofo_pooled_rmse": rr["lofo_pooled_rmse"],
            })
        comp_rows.append({
            "endpoint": ep_name, "predictor": "rho_minus_L",
            "r2_insample": res["delta_r2_rho_minus_L"], "beta_intercept": None, "beta_slope": None,
            "loco_r2": res["delta_loco_rho_minus_L"], "loco_rmse": None,
            "lofo_pooled_r2": res["delta_lofo_rho_minus_L"], "lofo_pooled_rmse": None,
        })
    write_csv(OUT / "raw_vs_excess_model_comparison.csv", comp_rows)

    loco_rows = []
    for ep_name, res in results_by_endpoint.items():
        for pred in ("rho", "L"):
            preds = res[pred]["loco_predictions"]
            for i, r in enumerate(rows_out):
                loco_rows.append({
                    "endpoint": ep_name, "predictor": pred,
                    "condition_key": r["condition_key"], "family": r["family"], "rho": r["rho"], "extent": r["extent"],
                    "observed_y": float(endpoints[ep_name][i]),
                    "predicted_y_loco": preds[i],
                    "residual_observed_minus_pred": float(endpoints[ep_name][i] - preds[i]) if preds[i] is not None else None,
                })
    write_csv(OUT / "loco_predictions.csv", loco_rows)

    lofo_rows = []
    for ep_name, res in results_by_endpoint.items():
        for pred in ("rho", "L"):
            preds = res[pred]["lofo_predictions"]
            for i, r in enumerate(rows_out):
                lofo_rows.append({
                    "endpoint": ep_name, "predictor": pred,
                    "condition_key": r["condition_key"], "family": r["family"], "rho": r["rho"], "extent": r["extent"],
                    "observed_y": float(endpoints[ep_name][i]),
                    "predicted_y_lofo": preds[i],
                    "residual_observed_minus_pred": float(endpoints[ep_name][i] - preds[i]) if preds[i] is not None else None,
                })
    write_csv(OUT / "lofo_predictions.csv", lofo_rows)

    # Sensitivity analysis
    sens_rows = []

    def add_sens(label: str, mask: np.ndarray, note: str = "") -> None:
        idx = np.where(mask)[0]
        if len(idx) < 4:
            sens_rows.append({"analysis": label, "n": int(len(idx)), "note": "too few rows", "endpoint": None, "predictor": None, "r2_insample": None, "loco_r2": None, "lofo_pooled_r2": None})
            return
        sub_keys = [rows_out[i]["condition_key"] for i in idx]
        sub_fams = [rows_out[i]["family"] for i in idx]
        rho_s = rho[idx]
        L_s = L[idx]
        for ep_name in endpoints:
            y = endpoints[ep_name][idx]
            for pred_name, X in [("rho", rho_s[:, None]), ("L", L_s[:, None])]:
                fit = ols(y, X)
                loco = cv_r2(y, X, sub_keys)
                # LOFO only meaningful when >1 family present
                lofo = lofo_r2(y, X, sub_fams) if len(set(sub_fams)) > 1 else {"pooled_cv_r2": None}
                sens_rows.append({
                    "analysis": label, "n": int(len(idx)), "endpoint": ep_name, "predictor": pred_name,
                    "r2_insample": fit["r2"], "loco_r2": loco["cv_r2"], "lofo_pooled_r2": lofo["pooled_cv_r2"], "note": note,
                })
            fit_r = ols(y, rho_s[:, None])
            fit_l = ols(y, L_s[:, None])
            sens_rows.append({
                "analysis": label, "n": int(len(idx)), "endpoint": ep_name, "predictor": "rho_minus_L",
                "r2_insample": fit_r["r2"] - fit_l["r2"], "loco_r2": None, "lofo_pooled_r2": None, "note": note,
            })

    add_sens("all_27", np.ones(len(rows_out), dtype=bool), "baseline (all conditions)")
    add_sens("exclude_abs_wall_coincident_5", np.array([r["condition_key"] not in actual_abs_coincident for r in rows_out], dtype=bool), f"excluded {sorted(actual_abs_coincident)}")
    add_sens("exclude_rho0", np.array([abs(r["rho"]) > 1e-12 for r in rows_out], dtype=bool), "excluded all rho==0 conditions (5)")
    add_sens("exclude_A_r0_only", np.array([r["condition_key"] != "A_varying_L__r0" for r in rows_out], dtype=bool), "exclude only A_varying_L__r0")
    for fam in sorted(set(families)):
        add_sens(f"family_only_{fam}", np.array([r["family"] == fam for r in rows_out], dtype=bool), "within-family only; LOFO not meaningful")

    sens_fields = ["analysis", "n", "endpoint", "predictor", "r2_insample", "loco_r2", "lofo_pooled_r2", "note"]
    write_csv(OUT / "sensitivity_analysis.csv", sens_rows, sens_fields)

    # Summary JSON
    neg_abs = [(r["condition_key"], r["excess_escape_abs_2"]) for r in rows_out if r["excess_escape_abs_2"] < -1e-15]
    neg_q1 = [(r["condition_key"], r["excess_escape_norm_q1"]) for r in rows_out if r["excess_escape_norm_q1"] < -1e-15]

    def fam_stats(key):
        d = defaultdict(list)
        for r in rows_out:
            d[r["family"]].append(float(r[key]))
        return {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "min": float(np.min(v)), "max": float(np.max(v))} for k, v in d.items()}

    summary = {
        "input_hashes": hashes,
        "mpmath_status": mpmath_status,
        "validation_mpmath": validation,
        "mass_check_max_absdiff": max(x["absdiff"] for x in mass_check),
        "mass_check": mass_check,
        "reported_abs_coincident": sorted(reported_abs_coincident),
        "actual_abs_coincident": sorted(actual_abs_coincident),
        "q1_coincident": sorted(q1_coincident),
        "n_abs_coincident": len(actual_abs_coincident),
        "n_q1_coincident": len(q1_coincident),
        "negative_excess_abs": neg_abs,
        "negative_excess_q1": neg_q1,
        "family_stats": {k: fam_stats(k) for k in ["observed_escape_abs_2", "ideal_escape_abs_2", "excess_escape_abs_2", "observed_escape_norm_q1", "ideal_escape_norm_q1", "excess_escape_norm_q1"]},
        "endpoints": {},
        "rows": rows_out,
    }
    for ep_name, res in results_by_endpoint.items():
        summary["endpoints"][ep_name] = {}
        for pred in ("rho", "L"):
            rr = res[pred]
            summary["endpoints"][ep_name][pred] = {
                "r2_insample": rr["r2_insample"], "beta_intercept": rr["beta_intercept"], "beta_slope": rr["beta_slope"],
                "loco_r2": rr["loco_r2"], "loco_rmse": rr["loco_rmse"],
                "lofo_pooled_r2": rr["lofo_pooled_r2"], "lofo_pooled_rmse": rr["lofo_pooled_rmse"],
                "lofo_per_family": {k: {kk: vv for kk, vv in v.items() if kk not in ("train_intercept", "train_slope")} for k, v in rr["lofo_per_family"].items()},
                "lofo_per_family_coefs": {k: {"intercept": v["train_intercept"], "slope": v["train_slope"]} for k, v in rr["lofo_per_family"].items()},
            }
        summary["endpoints"][ep_name]["delta_r2_rho_minus_L"] = res["delta_r2_rho_minus_L"]
        summary["endpoints"][ep_name]["delta_loco_rho_minus_L"] = res["delta_loco_rho_minus_L"]
        summary["endpoints"][ep_name]["delta_lofo_rho_minus_L"] = res["delta_lofo_rho_minus_L"]

    (OUT / "phase24_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # console
    print("WROTE", OUT)
    print("mass_check_max_absdiff", summary["mass_check_max_absdiff"])
    print("abs_coincident", summary["actual_abs_coincident"])
    print("q1_coincident", summary["q1_coincident"])
    print("negative_excess_abs", neg_abs)
    print("negative_excess_q1", neg_q1)
    print("mpmath_status", mpmath_status)
    if validation and "abs_absdiff" in validation[0] and validation[0]["abs_absdiff"] is not None:
        print("max_mpmath_absdiff_abs", max(v["abs_absdiff"] for v in validation))
        print("max_mpmath_absdiff_q1", max(v["q1_absdiff"] for v in validation))
    for ep_name in endpoints:
        s = summary["endpoints"][ep_name]
        print("===", ep_name)
        print("  rho R2", s["rho"]["r2_insample"], "L R2", s["L"]["r2_insample"], "delta", s["delta_r2_rho_minus_L"])
        print("  rho LOCO", s["rho"]["loco_r2"], "L LOCO", s["L"]["loco_r2"], "delta", s["delta_loco_rho_minus_L"])
        print("  rho LOFO", s["rho"]["lofo_pooled_r2"], "L LOFO", s["L"]["lofo_pooled_r2"], "delta", s["delta_lofo_rho_minus_L"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
