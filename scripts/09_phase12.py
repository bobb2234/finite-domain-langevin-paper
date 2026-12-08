#!/usr/bin/env python
"""Phase 12 driver — measurement-resolution retrospective reanalysis.

Reads frozen Phase 11 artifacts read-only, recomputes fixed/normalised metrics, and writes
``results/phase12/`` and ``docs/PHASE12_RESULTS.md`` inputs. No training or sampling is run.

Usage
-----
    py -3 scripts/09_phase12.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import config_hash, load_config  # noqa: E402
from src.experiment.phase12 import analyse  # noqa: E402

CONFIG_PATH = "configs/phase12.yaml"
LOG_PATH = Path("results/phase12") / "run.log"


def _timestamp() -> str:
    return time.strftime("%H:%M:%S")


def make_logger():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        line = f"[{_timestamp()}] {message}"
        print(line, flush=True)
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    return log


def main(argv: list[str] | None = None) -> int:
    log = make_logger()
    cfg = load_config(CONFIG_PATH)
    log(f"phase12 start config={config_hash(cfg)} retrospective=True")
    summary = analyse(cfg)
    log(
        f"runs={summary['n_runs']} conditions={summary['n_conditions']} complete={summary['complete']} "
        f"frozen_unchanged={summary['frozen_record_check']['unchanged']}"
    )
    log(
        "agreement max_abs_diff hit=%.3g escape=%.3g outside=%.3g"
        % (
            summary["agreement"]["max_abs_hit_diff"],
            summary["agreement"]["max_abs_escape_diff"],
            summary["agreement"]["max_abs_outside_diff"],
        )
    )
    for question, payload in summary["decisions"].items():
        if "verdict" in payload:
            log(f"{question}: {payload['verdict']}")
        else:
            log(f"{question}: {payload}")
    log("phase12 complete -> results/phase12/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
