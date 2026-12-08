"""Logging helpers: console+file logger, per-step CSV, append-only JSONL.

The project never relies on captured stdout for results; every number that matters is
written to a file by one of these helpers.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%dT%H:%M:%S"
_CONFIGURED: set[str] = set()


def get_logger(name: str, logfile: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Return a logger writing to stderr and, if given, to ``logfile``."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    fmt = logging.Formatter(_FORMAT, datefmt=_DATEFMT)

    if f"{name}:stderr" not in _CONFIGURED:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        _CONFIGURED.add(f"{name}:stderr")

    if logfile is not None:
        key = f"{name}:file:{logfile}"
        if key not in _CONFIGURED:
            logfile.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(logfile, encoding="utf-8")
            file_handler.setFormatter(fmt)
            logger.addHandler(file_handler)
            _CONFIGURED.add(key)

    return logger


class CsvLogger:
    """Append-only CSV writer with a fixed schema (used for loss/gradient curves)."""

    def __init__(self, path: Path, fields: Iterable[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fields = list(fields)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.fields, extrasaction="ignore")
        self._writer.writeheader()
        self._t0 = time.perf_counter()
        self._closed = False

    def log(self, row: Mapping[str, Any]) -> None:
        """Write one row; unknown keys are ignored, missing keys are blank."""
        payload = dict(row)
        payload.setdefault("elapsed_s", time.perf_counter() - self._t0)
        self._writer.writerow(payload)
        self._fh.flush()

    def close(self) -> None:
        if not self._closed:
            self._fh.close()
            self._closed = True

    def __enter__(self) -> CsvLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class JsonlLogger:
    """Append-only JSON-lines writer (used for per-level sampler diagnostics)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        self._closed = False

    def log(self, record: Mapping[str, Any]) -> None:
        self._fh.write(json.dumps(dict(record), default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._closed:
            self._fh.close()
            self._closed = True

    def __enter__(self) -> JsonlLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Pretty-printed JSON with atomic replace, so a crash cannot leave a torn file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
