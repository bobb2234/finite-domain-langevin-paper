#!/usr/bin/env python
"""Phase 11 driver — dimensionless boundary-layer validation.

Executes the frozen protocol in ``docs/PHASE11_PROTOCOL.md`` and ``configs/phase11.yaml``.
Phase 8/9/10 artifacts are never written. Stages are resumable; complete runs are reused.

Usage
-----
    py -3 scripts/08_phase11.py --stage plan
    py -3 scripts/08_phase11.py --stage train
    py -3 scripts/08_phase11.py --stage eval
    py -3 scripts/08_phase11.py --stage analyse
    py -3 scripts/08_phase11.py --stage all
    py -3 scripts/08_phase11.py --stage eval --family C_vary_sigma --limit 2  # smoke
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.config import config_hash, load_config  # noqa: E402
from src.experiment.phase11 import (  # noqa: E402
    analyse,
    code_hashes,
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

CONFIG_PATH = "configs/phase11.yaml"
ROOT = Path("results/phase11")
PLAN_PATH = ROOT / "protocol_plan.json"
LOG_PATH = ROOT / "run.log"
FAMILIES = ("A_varying_L", "B_translate", "C_vary_sigma", "D_vary_spacing")


def _timestamp() -> str:
    return time.strftime("%H:%M:%S")


def make_logger() -> Any:
    ROOT.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        line = f"[{_timestamp()}] {message}"
        print(line, flush=True)
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    return log


def run_plan(cfg, *, hashes, protocol, log) -> dict:
    geometry = verify_geometry(cfg)
    plan = {
        "phase": 11,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_document": "docs/PHASE11_PROTOCOL.md",
        "protocol_hash": protocol,
        "config_hash": config_hash(cfg),
        "spec_hashes": dict(hashes["spec"]),
        "code_hashes": dict(hashes["code"]),
        "counts": plan_counts(cfg),
        "geometry": geometry,
        "seeds": {
            "core": [int(s) for s in cfg["phase11"]["seeds_core"]],
            "secondary": [int(s) for s in cfg["phase11"]["seeds_secondary"]],
        },
        "environment": environment(torch.device("cpu"), torch.float32),
        "verdict": "PASS",
    }
    write_json(PLAN_PATH, plan)
    log(f"geometry PASS: {plan['counts']}")
    log(f"protocol hash {protocol}  config hash {plan['config_hash']}")
    for row in geometry["conditions"]:
        log(
            f"  {row['family']:14s} rho={row['rho']:g} d={row['d']:.4f} sigma={row['sigma']:.3f} "
            f"L={row['extent']:.4f} spacing={row['spacing']:.4f} achieved={row['achieved_min_distance']:.4f} "
            f"mass_out={row['analytic_mass']['mass_out']:.4f}"
        )
    return plan


def require_plan(protocol: str, hashes: Mapping[str, Any], log: Any) -> dict:
    plan = read_json(PLAN_PATH)
    if not plan or plan.get("verdict") != "PASS":
        raise SystemExit("No geometry plan; run `--stage plan` first.")
    if plan.get("protocol_hash") != protocol:
        raise SystemExit(
            f"Protocol hash drift: plan={plan.get('protocol_hash')} current={protocol}. "
            "Stop and investigate; do not retune."
        )
    if plan.get("code_hashes") != dict(hashes["code"]):
        raise SystemExit("Code hash drift since plan; stop and investigate.")
    log("plan verified (protocol/code hashes stable)")
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stage", required=True, choices=("plan", "train", "eval", "analyse", "all"))
    parser.add_argument("--family", default=None, choices=FAMILIES)
    parser.add_argument("--limit", type=int, default=None, help="first N conditions (smoke test)")
    parser.add_argument("--max-runs", type=int, default=None, help="cap the number of runs (smoke test)")
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    log = make_logger()
    device_spec = select_device(str(cfg["project"]["device"]))
    device = device_spec.torch_device
    dtype = torch_dtype(str(cfg["phase11"]["dtype"]))
    hashes = {"spec": spec_hashes(), "code": code_hashes()}
    combined = {**hashes["spec"], "code": hashes["code"]}
    protocol = protocol_hash(cfg)
    set_global_seeds(int(cfg["project"]["seed"]), deterministic=True)
    log(f"device={device} dtype={dtype} protocol={protocol} config={config_hash(cfg)}")

    if args.stage in ("plan", "all"):
        run_plan(cfg, hashes=hashes, protocol=protocol, log=log)
    if args.stage in ("train", "eval", "all"):
        require_plan(protocol, hashes, log)

    specs = [condition for condition in conditions(cfg) if args.family in (None, condition.family)]
    if args.limit is not None:
        specs = specs[: args.limit]
    jobs = [(condition, seed) for condition in specs for seed in condition.seeds]
    if args.max_runs is not None:
        jobs = jobs[: args.max_runs]

    if args.stage in ("train", "all"):
        log(f"train: {len(jobs)} runs")
        for index, (condition, seed) in enumerate(jobs, start=1):
            train_one(
                cfg, condition, seed, hashes=combined, protocol=protocol,
                device=device, dtype=dtype, log=log,
            )
            log(f"train {index}/{len(jobs)} complete [{condition.key} seed={seed}]")

    if args.stage in ("eval", "all"):
        log(f"eval: {len(jobs)} runs")
        for index, (condition, seed) in enumerate(jobs, start=1):
            evaluate_one(
                cfg, condition, seed, hashes=combined, protocol=protocol,
                device=device, dtype=dtype, log=log,
            )
            log(f"eval {index}/{len(jobs)} complete [{condition.key} seed={seed}]")

    if args.stage in ("analyse", "all"):
        summary = analyse(cfg, hashes=combined, protocol=protocol, code_hashes_map=hashes["code"])
        log(
            f"analyse: {summary['n_runs']}/{summary['expected']['evaluations']} runs -> "
            "results/phase11/summary.json"
        )
        improvement = summary["collapse"]["improvement"]
        for name, payload in improvement.items():
            log(
                f"  {name}: residual SD improvement={payload['improvement_fraction']} "
                f"rho_pair_diff={payload['rho_transfer_pair_mean_abs_delta']} "
                f"raw_pair_diff={payload['raw_transfer_pair_mean_abs_delta']}"
            )
        log(f"mechanism verdict: {summary['mechanism']['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
