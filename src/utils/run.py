"""Run directories, identifiers and lifecycle bookkeeping.

Guarantees required by the brief:

* a run never overwrites an existing run (``exist_ok=False`` on directory creation);
* every run stores its resolved config, environment record (including the selected
  device), per-seed metrics and a status file that distinguishes
  ``running`` / ``complete`` / ``failed``;
* ``status.json`` is written atomically so an interrupted run is detectable.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from src.config import config_hash, save_config

_STATUS_VALUES = ("created", "running", "complete", "failed", "skipped")


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text)).strip("-")
    return slug or "run"


def _fmt_num(value: Any) -> str:
    """Compact numeric tag, e.g. 0.005 -> '0.005', 4 -> '4'."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return _slugify(value)
    if f == int(f):
        return str(int(f))
    return f"{f:g}".replace(".", "p")


@dataclass
class RunContext:
    """Filesystem handle + bookkeeping for a single experimental run."""

    experiment: str
    directory: Path
    run_id: str
    seed: int
    tags: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    _status: str = "created"

    # -- construction ------------------------------------------------------------------
    @classmethod
    def create(
        cls,
        root: str | Path,
        experiment: str,
        seed: int,
        tags: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> "RunContext":
        """Create a unique run directory. Raises ``FileExistsError`` on collision."""
        tags = dict(tags or {})
        parts = [_slugify(experiment), f"seed{int(seed)}"]
        for key in sorted(tags):
            parts.append(f"{_slugify(key)}{_fmt_num(tags[key])}")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")[:-3]
        base_id = "__".join(parts + [stamp])

        # Two runs can start inside the same millisecond. Resolve such a collision with a
        # suffix instead of failing, but never by reusing an existing directory.
        for attempt in range(8):
            run_id = base_id if attempt == 0 else f"{base_id}-r{attempt + 1}"
            directory = Path(root) / _slugify(experiment) / run_id
            try:
                directory.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                continue
            break
        else:  # pragma: no cover - unreachable in practice
            raise FileExistsError(f"Could not allocate a fresh run directory under {root}")

        ctx = cls(
            experiment=experiment,
            directory=directory,
            run_id=run_id,
            seed=int(seed),
            tags=tags,
            config=dict(config or {}),
        )
        ctx.write_status("created")
        return ctx

    # -- paths -------------------------------------------------------------------------
    def path(self, name: str) -> Path:
        """Path inside the run directory (parent created lazily by writers)."""
        return self.directory / name

    @property
    def exists(self) -> bool:
        return self.directory.exists()

    # -- status ------------------------------------------------------------------------
    def write_status(self, status: str, **extra: Any) -> None:
        """Record lifecycle state atomically."""
        if status not in _STATUS_VALUES:
            raise ValueError(f"Unknown status {status!r}; expected one of {_STATUS_VALUES}")
        self._status = status
        payload = {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "seed": self.seed,
            "tags": self.tags,
            "status": status,
            "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **extra,
        }
        self._atomic_write_json(self.path("status.json"), payload)

    @property
    def status(self) -> str:
        return self._status

    @staticmethod
    def read_status(directory: str | Path) -> dict[str, Any] | None:
        """Read a run's status file, or None if absent/corrupt."""
        path = Path(directory) / "status.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    # -- metadata ----------------------------------------------------------------------
    def write_config(self, config: Mapping[str, Any]) -> Path:
        """Persist the fully resolved configuration."""
        self.config = dict(config)
        return save_config(self.config, self.path("config_resolved.yaml"))

    def write_env(self, env_record: Mapping[str, Any]) -> Path:
        """Persist the environment/device record."""
        return self._atomic_write_json(self.path("env.json"), dict(env_record))

    def write_metrics(self, metrics: Mapping[str, Any]) -> Path:
        """Persist this run's per-seed metrics."""
        payload = {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "seed": self.seed,
            "tags": self.tags,
            "config_hash": config_hash(self.config) if self.config else None,
            **dict(metrics),
        }
        return self._atomic_write_json(self.path("metrics.json"), payload)

    def write_metadata(self, extra: Mapping[str, Any]) -> Path:
        """Merge additional metadata into the run's ``metadata.json``."""
        path = self.path("metadata.json")
        existing: dict[str, Any] = {}
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing = {}
        existing.update(dict(extra))
        return self._atomic_write_json(path, existing)

    # -- helpers -----------------------------------------------------------------------
    def _atomic_write_json(self, path: Path, payload: Mapping[str, Any]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(dict(payload), indent=2, default=str), encoding="utf-8")
        os.replace(tmp, path)
        return path


def iter_runs(root: str | Path, experiment: str | None = None) -> list[Path]:
    """All run directories under ``root`` (optionally filtered by experiment)."""
    root = Path(root)
    if not root.exists():
        return []
    if experiment is not None:
        root = root / _slugify(experiment)
        if not root.exists():
            return []

    found: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "status.json").exists():
            found.append(child)  # run directory directly under root
            continue
        found.extend(sorted(p for p in child.iterdir() if p.is_dir() and (p / "status.json").exists()))
    return found
