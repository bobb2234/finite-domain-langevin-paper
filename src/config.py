"""YAML configuration loading, composition, validation and hashing.

Composition rules
-----------------
* An overlay file may declare ``include: base.yaml`` (a string or a list, resolved
  relative to the overlay's own directory). Included documents are merged first, then the
  overlay's own keys, recursively; scalars and lists replace, mappings merge.
* ``--set a.b.c=value`` style overrides are applied last and parsed with ``yaml.safe_load``
  so lists/booleans/numbers round-trip correctly.
* The fully resolved configuration is written next to every run and hashed, so two runs
  can be compared without diffing directories.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping

import yaml

CONFIG_DIR = Path("configs")
BASE_CONFIG = CONFIG_DIR / "base.yaml"


class ConfigError(ValueError):
    """Raised when a configuration is structurally invalid or an override is malformed."""


# --------------------------------------------------------------------------------------
# composition
# --------------------------------------------------------------------------------------
def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if doc is None:
        return {}
    if not isinstance(doc, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return doc


def _resolve_includes(doc: Mapping[str, Any], base_dir: Path, seen: tuple[Path, ...]) -> dict[str, Any]:
    includes = doc.get("include")
    if not includes:
        return {k: v for k, v in doc.items() if k != "include"}
    if isinstance(includes, str):
        includes = [includes]
    if not isinstance(includes, (list, tuple)):
        raise ConfigError(f"'include' must be a string or list, got {type(includes).__name__}")

    merged: dict[str, Any] = {}
    for inc in includes:
        inc_path = (base_dir / str(inc)).resolve()
        if inc_path in seen:
            raise ConfigError(f"Circular include detected: {inc_path}")
        inc_doc = _read_yaml(inc_path)
        resolved = _resolve_includes(inc_doc, inc_path.parent, seen + (inc_path,))
        merged = deep_merge(merged, resolved)

    own = {k: v for k, v in doc.items() if k != "include"}
    return deep_merge(merged, own)


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` into ``base`` without mutating either input."""
    out: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def parse_override(text: str) -> tuple[list[str], Any]:
    """Parse ``"a.b.c=1.5"`` into (``["a","b","c"]``, 1.5)."""
    if "=" not in text:
        raise ConfigError(f"Override {text!r} must look like 'path.to.key=value'")
    dotted, raw = text.split("=", 1)
    keys = [k for k in dotted.strip().split(".") if k]
    if not keys:
        raise ConfigError(f"Override {text!r} has an empty key path")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Cannot parse value in override {text!r}: {exc}") from exc
    return keys, value


def apply_override(cfg: MutableMapping[str, Any], keys: Iterable[str], value: Any) -> None:
    """Set ``cfg[keys[0]][keys[1]]... = value``, creating intermediate mappings."""
    keys = list(keys)
    node: MutableMapping[str, Any] = cfg
    for key in keys[:-1]:
        nxt = node.get(key)
        if not isinstance(nxt, MutableMapping):
            nxt = {}
            node[key] = nxt
        node = nxt
    node[keys[-1]] = value


def load_config(
    path: str | Path = BASE_CONFIG,
    overrides: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Load, compose, override and validate a configuration."""
    path = Path(path)
    cfg = _resolve_includes(_read_yaml(path), path.parent, (path.resolve(),))
    for item in overrides or []:
        keys, value = parse_override(item)
        apply_override(cfg, keys, value)
    validate_config(cfg)
    return cfg


# --------------------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------------------
def _require(cfg: Mapping[str, Any], dotted: str) -> Any:
    node: Any = cfg
    for key in dotted.split("."):
        if not isinstance(node, Mapping) or key not in node:
            raise ConfigError(f"Missing required config key: {dotted}")
        node = node[key]
    return node


def validate_config(cfg: Mapping[str, Any]) -> None:
    """Structural validation only: enough to catch typos, not to constrain science."""
    for key in (
        "project.seed",
        "project.dtype",
        "project.device",
        "basis.n_nodes",
        "basis.n_modes",
        "rbf.kernel",
        "training.steps",
        "training.batch_size",
        "training.lr",
        "sampling.n_levels",
        "sampling.steps_per_level",
        "sampling.epsilon",
        "metrics.hit_radius",
        "experiment.seeds",
        "experiment.grid_extent",
    ):
        _require(cfg, key)

    device = str(_require(cfg, "project.device")).lower()
    if not (device in ("auto", "cpu", "cuda") or device.startswith("cuda:")):
        raise ConfigError(
            f"project.device must be auto|cpu|cuda|cuda:N, got {device!r}"
        )

    dtype = _require(cfg, "project.dtype")
    if dtype not in ("float32", "float64"):
        raise ConfigError(f"project.dtype must be float32 or float64, got {dtype!r}")

    n_nodes = int(_require(cfg, "basis.n_nodes"))
    n_modes = int(_require(cfg, "basis.n_modes"))
    if n_nodes < 2:
        raise ConfigError("basis.n_nodes must be >= 2")
    if not (1 <= n_modes <= n_nodes):
        raise ConfigError(
            f"basis.n_modes ({n_modes}) must satisfy 1 <= n_modes <= n_nodes ({n_nodes})"
        )

    if _require(cfg, "rbf.kernel") not in ("gaussian", "laplace"):
        raise ConfigError("rbf.kernel must be 'gaussian' or 'laplace'")

    if cfg.get("basis", {}).get("kind", "neumann") not in ("neumann", "dirichlet"):
        raise ConfigError(
            "basis.kind must be 'neumann' or 'dirichlet'; periodic modes are not implemented "
            "(they are a complex-valued construction and the paper does not specify one)"
        )

    poly_degree = cfg.get("rbf", {}).get("poly_degree", 0)
    if int(poly_degree) != 0:
        raise ConfigError(
            "rbf.poly_degree must be 0: polynomial augmentation is unspecified in the paper "
            "(ASSUMPTIONS A-06) and is refused rather than guessed"
        )

    capacity_mode = cfg.get("model", {}).get("capacity_mode", "paper_symbols")
    if capacity_mode not in ("paper_symbols", "dense", "capacity_matched"):
        raise ConfigError(
            "model.capacity_mode must be 'paper_symbols', 'dense' or 'capacity_matched'"
        )

    convention = cfg.get("sampling", {}).get("epsilon_convention", "half")
    if convention not in ("half", "full"):
        raise ConfigError("sampling.epsilon_convention must be 'half' or 'full'")

    kappa_mode = cfg.get("experiment", {}).get("kappa_mode", "fixed")
    if kappa_mode not in ("fixed", "scaled"):
        raise ConfigError("experiment.kappa_mode must be 'fixed' or 'scaled'")

    seeds = _require(cfg, "experiment.seeds")
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ConfigError("experiment.seeds must be a non-empty list")
    if not all(isinstance(s, int) for s in seeds):
        raise ConfigError("experiment.seeds must contain integers")

    grid = _require(cfg, "experiment.grid_extent")
    if not isinstance(grid, (list, tuple)) or not grid:
        raise ConfigError("experiment.grid_extent must be a non-empty list")
    if not all(float(g) > 0 for g in grid):
        raise ConfigError("experiment.grid_extent entries must be positive")

    for key in ("training.steps", "training.batch_size", "sampling.n_levels", "sampling.steps_per_level"):
        if int(_require(cfg, key)) < 1:
            raise ConfigError(f"{key} must be a positive integer")

    if float(_require(cfg, "metrics.hit_radius")) <= 0:
        raise ConfigError("metrics.hit_radius must be positive")


# --------------------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------------------
def canonical_json(cfg: Mapping[str, Any]) -> str:
    """Stable serialisation used for hashing (sorted keys, no whitespace variance)."""
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(cfg: Mapping[str, Any]) -> str:
    """Short content hash identifying the resolved protocol of a run."""
    return hashlib.sha256(canonical_json(cfg).encode()).hexdigest()[:16]


def save_config(cfg: Mapping[str, Any], path: Path) -> Path:
    """Write the resolved configuration verbatim (atomic replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(cfg), fh, sort_keys=False, default_flow_style=False)
    tmp.replace(path)
    return path


def load_saved_config(path: Path) -> dict[str, Any]:
    """Read back a resolved config without re-validating (used when resuming)."""
    return _read_yaml(Path(path))
