#!/usr/bin/env python
"""Phase 10 driver — boundary-proximity mechanism experiment.

Protocol: ``docs/PHASE10_PROTOCOL.md`` (frozen before execution) and ``configs/phase10.yaml``.
This script only executes it. Phase 8 / Phase 9 artifacts are never written.

Usage
-----
    py -3 scripts/07_phase10.py --stage plan        # geometry check + protocol hash record
    py -3 scripts/07_phase10.py --stage train       # 90 trainings
    py -3 scripts/07_phase10.py --stage eval        # 90 evaluations + score diagnostics
    py -3 scripts/07_phase10.py --stage analyse     # tables, plots, summary, trends
    py -3 scripts/07_phase10.py --stage all
    py -3 scripts/07_phase10.py --stage eval --family translate --limit 2   # smoke test

Every stage is resumable: a completed run directory is reused and never overwritten.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.config import config_hash, load_config  # noqa: E402
from src.experiment.phase10 import (  # noqa: E402
    analyse,
    conditions,
    environment,
    evaluate_one,
    plan_counts,
    protocol_hash,
    read_json,
    spec_hashes,
    train_one,
    verify_geometry,
    write_json,
)
from src.utils.device import select_device  # noqa: E402
from src.utils.env import torch_dtype  # noqa: E402
from src.utils.seeds import set_global_seeds  # noqa: E402

CONFIG_PATH = "configs/phase10.yaml"
PLAN_PATH = Path("results/phase10/protocol_plan.json")
RUNS_ROOT = Path("results/phase10")


def _timestamp() -> str:
    return time.strftime("%H:%M:%S")


def log(message: str) -> None:
    print(f"[{_timestamp()}] {message}", flush=True)


def run_plan(cfg, *, hashes, protocol) -> dict:
    geometry = verify_geometry(cfg)
    plan = {
        "phase": 10,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_hash": protocol,
        "config_hash": config_hash(cfg),
        "spec_hashes": dict(hashes),
        "protocol_document": "docs/PHASE10_PROTOCOL.md",
        "counts": plan_counts(cfg),
        "geometry": geometry,
        "seeds": {
            "translate": [s for s in cfg["phase10"]["translate"]["seeds"]],
            "scaled": [s for s in cfg["phase10"]["scaled"]["seeds"]],
        },
        "environment": environment(torch.device("cpu"), torch.float32),
        "verdict": "PASS",
    }
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(PLAN_PATH, plan)
    log(f"geometry PASS: {plan['counts']}")
    log(f"protocol hash {protocol}  config hash {plan['config_hash']}")
    for row in geometry["conditions"]:
        log(
            f"  {row['family']:9s} d={row['d']:.3f} d/sigma={row['d_over_sigma']:g} "
            f"L={row['extent']:g} spacing={row['spacing']:.4f} axis={row['axis']} "
            f"achieved={row['achieved_min_distance']:.4f}"
        )
    return plan


def require_plan(protocol: str) -> dict:
    plan = read_json(PLAN_PATH)
    if not plan or plan.get("verdict") != "PASS":
        raise SystemExit("No geometry plan; run `--stage plan` first.")
    if plan.get("protocol_hash") != protocol:
        raise SystemExit(
            f"Protocol hash drift: plan={plan.get('protocol_hash')} current={protocol}. "
            "A frozen value changed; stop and investigate."
        )
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--stage",
        required=True,
        choices=("plan", "train", "eval", "analyse", "all"),
    )
    parser.add_argument("--family", default=None, choices=("translate", "scaled"))
    parser.add_argument("--limit", type=int, default=None, help="first N conditions (smoke test)")
    parser.add_argument("--max-runs", type=int, default=None, help="cap the number of runs (smoke test)")
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    device_spec = select_device(str(cfg["project"]["device"]))
    device = device_spec.torch_device
    dtype = torch_dtype(str(cfg["phase10"]["dtype"]))
    hashes = spec_hashes()
    protocol = protocol_hash(cfg)
    set_global_seeds(int(cfg["project"]["seed"]), deterministic=True)
    log(f"device={device} dtype={dtype} protocol={protocol}")

    if args.stage in ("plan", "all"):
        run_plan(cfg, hashes=hashes, protocol=protocol)
    if args.stage in ("train", "eval", "all"):
        require_plan(protocol)

    specs = [c for c in conditions(cfg) if args.family in (None, c.family)]
    if args.limit is not None:
        specs = specs[: args.limit]

    if args.stage in ("train", "all"):
        jobs = [(c, seed) for c in specs for seed in c.seeds]
        if args.max_runs is not None:
            jobs = jobs[: args.max_runs]
        log(f"train: {len(jobs)} runs")
        for index, (condition, seed) in enumerate(jobs, start=1):
            train_one(
                cfg,
                condition,
                seed,
                hashes=hashes,
                protocol=protocol,
                device=device,
                dtype=dtype,
                log=log,
            )
            log(f"train {index}/{len(jobs)} complete [{condition.key} seed={seed}]")

    if args.stage in ("eval", "all"):
        jobs = [(c, seed) for c in specs for seed in c.seeds]
        if args.max_runs is not None:
            jobs = jobs[: args.max_runs]
        log(f"eval: {len(jobs)} runs")
        for index, (condition, seed) in enumerate(jobs, start=1):
            evaluate_one(
                cfg,
                condition,
                seed,
                hashes=hashes,
                protocol=protocol,
                device=device,
                dtype=dtype,
                log=log,
            )
            log(f"eval {index}/{len(jobs)} complete [{condition.key} seed={seed}]")

    if args.stage in ("analyse", "all"):
        summary = analyse(cfg, hashes=hashes, protocol=protocol)
        log(f"analyse: {summary['n_runs']} runs -> results/phase10/summary.json")
        for family, entries in summary["trends"].items():
            for endpoint, payload in entries.items():
                sp = payload["spearman"]
                ols = payload["ols"]
                if sp is None:
                    continue
                log(
                    f"  {family}/{endpoint}: spearman rho={sp['rho']:+.3f} p={sp['p']:.4f} "
                    f"(n={sp['n_conditions']}); OLS slope={ols['slope_per_sigma_unit']:+.4f} "
                    f"R2={ols['r_squared']:.3f} p={ols['p']:.4f} (n={ols['n_observations']})"
                    if ols
                    else f"  {family}/{endpoint}: spearman rho={sp['rho']:+.3f}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
