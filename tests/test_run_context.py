"""Run directories: uniqueness, no silent overwrite, metadata capture."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.utils.device import select_device
from src.utils.env import build_env_record
from src.utils.run import RunContext, iter_runs


def test_run_ids_are_unique_and_directories_are_fresh(tmp_path: Path) -> None:
    a = RunContext.create(tmp_path, "smoke", 42, {"L": 6, "kappa": 0.1})
    b = RunContext.create(tmp_path, "smoke", 42, {"L": 6, "kappa": 0.1})
    assert a.directory != b.directory
    assert a.directory.exists() and b.directory.exists()
    assert "seed42" in a.run_id
    assert "L6" in a.run_id
    assert "kappa0p1" in a.run_id  # 0.1 -> '0p1'


def test_identical_timestamps_do_not_overwrite(tmp_path: Path, monkeypatch) -> None:
    """Two runs starting in the same millisecond must get separate directories."""
    import src.utils.run as run_module

    class FixedDatetime(run_module.datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: D102 - test double
            return run_module.datetime(2026, 1, 1, 12, 0, 0, 123000, tzinfo=run_module.timezone.utc)

    monkeypatch.setattr(run_module, "datetime", FixedDatetime)
    a = RunContext.create(tmp_path, "smoke", 42)
    b = RunContext.create(tmp_path, "smoke", 42)
    assert a.directory != b.directory
    assert a.directory.exists() and b.directory.exists()
    assert (a.directory / "status.json").exists() and (b.directory / "status.json").exists()


def test_status_lifecycle_is_recorded(tmp_path: Path) -> None:
    ctx = RunContext.create(tmp_path, "smoke", 42)
    assert ctx.status == "created"
    ctx.write_status("running")
    ctx.write_status("complete", runtime_s=1.5)
    record = RunContext.read_status(ctx.directory)
    assert record is not None
    assert record["status"] == "complete"
    assert record["runtime_s"] == 1.5
    assert record["seed"] == 42


def test_invalid_status_rejected(tmp_path: Path) -> None:
    ctx = RunContext.create(tmp_path, "smoke", 42)
    with pytest.raises(ValueError):
        ctx.write_status("finished")


def test_metadata_records_the_selected_device(tmp_path: Path) -> None:
    spec = select_device("auto")
    env = build_env_record(spec, dtype="float32", validation_dtype="float64")

    ctx = RunContext.create(tmp_path, "smoke", 42, config={"project": {"seed": 42}})
    ctx.write_env(env)
    ctx.write_metrics({"hit_rate": 0.123})
    ctx.write_metadata({"device": spec.label})

    stored_env = json.loads(ctx.path("env.json").read_text(encoding="utf-8"))
    assert stored_env["device"]["device"] == spec.label
    assert stored_env["device"]["torch_version"]
    assert stored_env["precision"]["primary_dtype"] == "float32"
    assert stored_env["git"]["available"] in (True, False)

    stored_metrics = json.loads(ctx.path("metrics.json").read_text(encoding="utf-8"))
    assert stored_metrics["hit_rate"] == 0.123
    assert stored_metrics["seed"] == 42
    assert stored_metrics["run_id"] == ctx.run_id


def test_resolved_config_is_written_and_hashed(tmp_path: Path) -> None:
    ctx = RunContext.create(tmp_path, "smoke", 42)
    path = ctx.write_config({"project": {"seed": 42}, "training": {"steps": 10}})
    assert path.exists()
    metrics = json.loads(ctx.write_metrics({"x": 1}).read_text(encoding="utf-8"))
    assert metrics["config_hash"] is not None


def test_iter_runs_finds_completed_directories(tmp_path: Path) -> None:
    a = RunContext.create(tmp_path, "exp_a", 1)
    b = RunContext.create(tmp_path, "exp_b", 2)
    assert len(iter_runs(tmp_path)) == 2
    assert iter_runs(tmp_path, "exp_a") == [a.directory]
    assert iter_runs(tmp_path, "exp_b") == [b.directory]
    assert iter_runs(tmp_path, "missing") == []
