#!/usr/bin/env python
"""Phase 8 driver — frozen matrix execution, validation and analysis.

The scientific protocol is frozen in ``docs/PHASE8_PROTOCOL.md`` and
``configs/phase8.yaml``. This script only executes it, in the pre-registered order.

Usage
-----
    py -3 scripts/05_phase8.py --stage preflight
    py -3 scripts/05_phase8.py --stage primary      # 30 trainings + 30 evaluations
    py -3 scripts/05_phase8.py --stage scaled       # 25 trainings + 40 evaluations
    py -3 scripts/05_phase8.py --stage baselines    # 10 trainings + 10 evaluations
    py -3 scripts/05_phase8.py --stage oracle       # 20 model-free reference runs
    py -3 scripts/05_phase8.py --stage task2        # 10 trainings + 10 evaluations
    py -3 scripts/05_phase8.py --stage validate --block primary
    py -3 scripts/05_phase8.py --stage analyse
    py -3 scripts/05_phase8.py --stage all          # preflight, then every block in order

Every stage is resumable: a completed run directory is reused and never overwritten; a block
refuses to start unless ``results/validation/phase8_preflight.json`` says PASS and its protocol
hash matches the current one.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.config import config_hash, load_config  # noqa: E402
from src.experiment.phase8 import (  # noqa: E402
    analyse,
    evaluate_one,
    matrix,
    oracle_specs,
    plan_counts,
    preflight,
    protocol_hash,
    read_json,
    run_oracle,
    spec_hashes,
    train_one,
    validate_block,
    write_json,
)
from src.utils.device import select_device  # noqa: E402
from src.utils.env import torch_dtype  # noqa: E402
from src.utils.seeds import set_global_seeds  # noqa: E402

CONFIG_PATH = "configs/phase8.yaml"
PREFLIGHT_PATH = Path("results/validation/phase8_preflight.json")
BLOCKS = ("primary", "scaled", "baselines", "task2", "oracle")
PROGRESS_DIR = Path("results/phase8/status")


def _timestamp() -> str:
    return time.strftime("%H:%M:%S")


def log(message: str) -> None:
    print(f"[{_timestamp()}] {message}", flush=True)


def _progress(block: str, completed: int, expected: int) -> None:
    write_json(
        PROGRESS_DIR / f"{block}.json",
        {"block": block, "completed": completed, "expected": expected, "updated": _timestamp()},
    )


def _require_preflight(cfg, protocol: str) -> dict:
    """Refuse to run any scientific stage without a matching PASS preflight."""
    payload = read_json(PREFLIGHT_PATH)
    if not payload:
        raise SystemExit(
            "No preflight record. Run `--stage preflight` first; scientific stages are blocked."
        )
    if payload.get("verdict") != "PASS":
        raise SystemExit(f"Preflight verdict is {payload.get('verdict')!r}; refusing to run.")
    if payload.get("protocol_hash") != protocol:
        raise SystemExit(
            "Protocol hash drift since preflight: "
            f"preflight={payload.get('protocol_hash')} current={protocol}. "
            "A frozen protocol value changed; stop and investigate (stop condition 4)."
        )
    return payload


def run_block(cfg, block: str, *, hashes, protocol, device, dtype) -> dict:
    specs = [spec for spec in matrix(cfg) if spec.block == block]
    log(f"block {block}: {len(specs)} evaluations, "
        f"{len({s.model_key for s in specs})} distinct models")
    expected = len(specs)
    for index, spec in enumerate(specs, start=1):
        train_one(cfg, spec, hashes=hashes, protocol=protocol, device=device, dtype=dtype, log=log)
        evaluate_one(cfg, spec, hashes=hashes, protocol=protocol, device=device, dtype=dtype, log=log)
        _progress(block, index, expected)
        log(f"block {block}: {index}/{expected} complete")
    return validate_block(cfg, block, hashes=hashes, protocol=protocol)


def run_references(cfg, *, hashes, protocol, device, dtype) -> dict:
    specs = oracle_specs(cfg)
    log(f"block oracle: {len(specs)} model-free reference runs")
    for index, spec in enumerate(specs, start=1):
        run_oracle(cfg, spec, hashes=hashes, protocol=protocol, device=device, dtype=dtype, log=log)
        _progress("oracle", index, len(specs))
        log(f"block oracle: {index}/{len(specs)} complete [{spec.run_id}]")
    return validate_block(cfg, "oracle", hashes=hashes, protocol=protocol)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "preflight",
            "primary",
            "scaled",
            "baselines",
            "task2",
            "oracle",
            "validate",
            "analyse",
            "all",
        ),
    )
    parser.add_argument("--block", default=None, help="block name for --stage validate (or 'all')")
    args = parser.parse_args(argv)

    cfg = load_config(CONFIG_PATH)
    device = select_device(str(cfg["phase8"]["device"]))
    dtype = torch_dtype(str(cfg["phase8"]["dtype"]))
    seed_report = set_global_seeds(
        int(cfg["project"]["seed"]), device, deterministic=bool(cfg["project"]["deterministic"])
    )
    log(
        f"Phase 8 | config {config_hash(cfg)} | device {device.label} | dtype {dtype} | "
        f"seeding {seed_report.get('mode', seed_report)}"
    )
    hashes = spec_hashes()
    protocol = protocol_hash(cfg)

    if args.stage == "preflight":
        payload = preflight(cfg)
        log(f"preflight verdict: {payload['verdict']} | protocol hash {payload['protocol_hash']}")
        for name, check in payload["checks"].items():
            log(f"  {'PASS' if check['passed'] else 'FAIL'}  {name}")
        log(f"plan: {payload['plan']}")
        return 0 if payload["verdict"] == "PASS" else 1

    if args.stage == "analyse":
        summary = analyse(cfg, hashes=hashes, protocol=protocol)
        log(
            f"analysis: {summary['n_runs']} runs | protocol {summary['protocol_hash']} | "
            f"per block {summary['n_per_block']}"
        )
        for row in summary["aggregates"]:
            hit = row["hit_rate"]
            if hit["n"]:
                log(
                    f"  {row['block']:<9} {row['condition']:<8} {row['task']:<14} "
                    f"{row['model']:<8} L={row['extent']} eps={row['epsilon']} "
                    f"n={row['n']} hit={hit['mean']:.4f}±{hit['sd']:.4f}"
                )
        for row in summary["primary_paired"]:
            log(
                f"  paired L{int(row['from'])}->L{int(row['to'])}: "
                f"d={row['mean_diff']:+.4f} CI[{row['ci95'][0]:+.4f},{row['ci95'][1]:+.4f}] "
                f"p_wilcoxon={row['p_wilcoxon']} p_holm={row['p_holm']}"
            )
        return 0

    if args.stage == "validate":
        targets = BLOCKS if args.block in (None, "all") else [args.block]
        failed = []
        for block in targets:
            result = validate_block(cfg, block, hashes=hashes, protocol=protocol)
            log(
                f"validate {block}: {'PASS' if result['passed'] else 'FAIL'} "
                f"({result['completed_runs']}/{result['expected_runs']}) "
                f"missing={result['missing']} problems={result['problems']}"
            )
            if not result["passed"]:
                failed.append(block)
        return 0 if not failed else 1

    _require_preflight(cfg, protocol)

    if args.stage == "all":
        order = ("primary", "scaled", "baselines", "oracle", "task2")
        for block in order:
            result = (
                run_references(cfg, hashes=hashes, protocol=protocol, device=device.torch_device, dtype=dtype)
                if block == "oracle"
                else run_block(
                    cfg, block, hashes=hashes, protocol=protocol, device=device.torch_device, dtype=dtype
                )
            )
            if not result["passed"]:
                log(f"STOP: block {block} failed validation: {result}")
                return 1
        summary = analyse(cfg, hashes=hashes, protocol=protocol)
        log(f"analysis written: {summary['n_runs']} runs")
        return 0

    if args.stage == "oracle":
        result = run_references(
            cfg, hashes=hashes, protocol=protocol, device=device.torch_device, dtype=dtype
        )
    else:
        result = run_block(
            cfg, args.stage, hashes=hashes, protocol=protocol,
            device=device.torch_device, dtype=dtype,
        )
    log(
        f"validate {args.stage}: {'PASS' if result['passed'] else 'FAIL'} "
        f"({result['completed_runs']}/{result['expected_runs']})"
    )
    if not result["passed"]:
        log(f"details: {result}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
