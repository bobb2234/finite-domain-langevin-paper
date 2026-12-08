#!/usr/bin/env python
"""Phase 12.5 driver — forensic statistical audit (analysis only).

Reads frozen Phase 12 / Phase 11 artifacts read-only and writes ``results/phase12_5``.
No training, sampling, metric change, or Phase 12 rewrite.

Usage
-----
    py -3 scripts/10_phase12_5.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment.phase12_5 import OUT, main  # noqa: E402

LOG_PATH = OUT / "run.log"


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


if __name__ == "__main__":
    log = make_logger()
    log("phase12.5 forensic audit start retrospective=True analysis_only=True")
    code = main()
    log("phase12.5 audit complete -> results/phase12_5/audit_summary.json")
    raise SystemExit(code)
