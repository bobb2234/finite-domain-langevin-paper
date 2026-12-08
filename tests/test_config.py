"""Configuration composition, overrides, validation and hashing."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import (
    ConfigError,
    apply_override,
    config_hash,
    deep_merge,
    load_config,
    parse_override,
    save_config,
    validate_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def test_deep_merge_is_recursive_and_non_mutating() -> None:
    base = {"a": 1, "nested": {"x": 1, "y": 2}, "lst": [1, 2]}
    overlay = {"nested": {"y": 3, "z": 4}, "lst": [9]}
    out = deep_merge(base, overlay)
    assert out == {"a": 1, "nested": {"x": 1, "y": 3, "z": 4}, "lst": [9]}
    assert base["nested"]["y"] == 2  # unchanged


def test_parse_override_handles_types() -> None:
    assert parse_override("training.lr=0.002") == (["training", "lr"], 0.002)
    keys, value = parse_override("experiment.grid_extent=[4, 6]")
    assert keys == ["experiment", "grid_extent"]
    assert value == [4, 6]
    assert parse_override("sampling.anneal=false")[1] is False
    assert parse_override("training.grad_clip=null")[1] is None


def test_parse_override_rejects_malformed() -> None:
    with pytest.raises(ConfigError):
        parse_override("training.lr")


def test_apply_override_creates_intermediate_mappings() -> None:
    cfg: dict = {}
    apply_override(cfg, ["a", "b", "c"], 5)
    assert cfg == {"a": {"b": {"c": 5}}}


def test_base_config_loads_and_validates() -> None:
    cfg = load_config(CONFIGS / "base.yaml")
    assert cfg["basis"]["n_nodes"] == 64
    assert cfg["basis"]["n_modes"] == 30
    assert cfg["model"]["rank"] == 24
    assert cfg["training"]["steps"] == 2000
    assert cfg["training"]["batch_size"] == 512
    assert cfg["training"]["lr"] == pytest.approx(0.008)
    assert cfg["sampling"]["n_levels"] == 15
    assert cfg["sampling"]["steps_per_level"] == 50
    assert cfg["experiment"]["grid_extent"] == [4, 6, 8]


def test_overlays_compose_on_base() -> None:
    fixed = load_config(CONFIGS / "fixed_kappa.yaml")
    assert fixed["experiment"]["kappa_mode"] == "fixed"
    assert fixed["experiment"]["seeds"] == list(range(42, 52))
    assert fixed["basis"]["n_modes"] == 30  # inherited from base

    scaled = load_config(CONFIGS / "scaled_kappa.yaml")
    assert scaled["experiment"]["kappa_mode"] == "scaled"
    assert scaled["experiment"]["epsilons"] == [0.005, 0.001]
    assert scaled["experiment"]["descriptive"] is True

    extended = load_config(CONFIGS / "extended.yaml")
    assert len(extended["experiment"]["seeds"]) == 30
    assert extended["runtime"]["results_dir"] == "results/extended"


def test_overrides_apply_after_includes() -> None:
    cfg = load_config(
        CONFIGS / "fixed_kappa.yaml",
        overrides=["experiment.kappa=0.2", "training.steps=5"],
    )
    assert cfg["experiment"]["kappa"] == 0.2
    assert cfg["training"]["steps"] == 5


def test_invalid_device_preference_rejected() -> None:
    with pytest.raises(ConfigError, match="project.device"):
        load_config(CONFIGS / "base.yaml", overrides=["project.device=gpu"])


def test_invalid_dtype_rejected() -> None:
    with pytest.raises(ConfigError, match="project.dtype"):
        load_config(CONFIGS / "base.yaml", overrides=["project.dtype=float16"])


def test_mode_count_cannot_exceed_nodes() -> None:
    with pytest.raises(ConfigError, match="n_modes"):
        load_config(CONFIGS / "base.yaml", overrides=["basis.n_modes=100"])


def test_missing_required_key_rejected() -> None:
    cfg = load_config(CONFIGS / "base.yaml")
    del cfg["training"]["lr"]
    with pytest.raises(ConfigError, match="Missing required config key"):
        validate_config(cfg)


def test_empty_seed_list_rejected() -> None:
    with pytest.raises(ConfigError, match="seeds"):
        load_config(CONFIGS / "base.yaml", overrides=["experiment.seeds=[]"])


def test_config_hash_is_stable_and_content_sensitive() -> None:
    a = load_config(CONFIGS / "base.yaml")
    b = load_config(CONFIGS / "base.yaml")
    c = load_config(CONFIGS / "base.yaml", overrides=["training.lr=0.007"])
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(c)
    assert len(config_hash(a)) == 16


def test_save_and_reload_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(CONFIGS / "fixed_kappa.yaml")
    out = save_config(cfg, tmp_path / "resolved.yaml")
    assert out.exists()
    again = load_config(out)
    assert again["experiment"]["seeds"] == cfg["experiment"]["seeds"]
    assert config_hash(again) == config_hash(cfg)


def test_circular_include_detected(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("include: b.yaml\nx: 1\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("include: a.yaml\ny: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Circular include"):
        load_config(tmp_path / "a.yaml")
