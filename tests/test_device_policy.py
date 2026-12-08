"""Device handling: one resolver, no literals elsewhere, explicit CPU/CUDA branches."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from src.utils.device import (
    DeviceError,
    describe_devices,
    memory_stats,
    select_device,
    timed,
)

SRC = Path(__file__).resolve().parents[1] / "src"
DEVICE_MODULE = SRC / "utils" / "device.py"

# Patterns that would hardcode a device decision outside src/utils/device.py.
FORBIDDEN = [
    re.compile(r"\.cuda\(\)"),
    re.compile(r"\.to\(\s*[\"']cuda"),
    re.compile(r"torch\.device\(\s*[\"'](?:cpu|cuda)"),
    re.compile(r"torch\.Tensor\(.*device\s*=\s*[\"'](?:cpu|cuda)"),
]


def test_only_device_module_constructs_devices() -> None:
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        if path == DEVICE_MODULE:
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for pattern in FORBIDDEN:
                if pattern.search(line):
                    offenders.append(f"{path.relative_to(SRC)}:{lineno}: {stripped}")
    assert not offenders, "device literals outside src/utils/device.py:\n" + "\n".join(offenders)


def test_auto_selects_available_device() -> None:
    spec = select_device("auto")
    if torch.cuda.is_available():
        assert spec.is_cuda
    else:
        assert spec.type == "cpu"
        assert spec.is_cuda is False
        assert spec.label == "cpu"


def test_cpu_preference_is_honoured_even_with_cuda() -> None:
    spec = select_device("cpu")
    assert spec.type == "cpu"
    assert spec.index is None


def test_explicit_cuda_without_cuda_build_raises_actionable_error() -> None:
    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this machine")
    with pytest.raises(DeviceError) as exc:
        select_device("cuda")
    message = str(exc.value)
    assert "torch.cuda.is_available()" in message
    assert "cpu" in message  # tells the user what to do instead


def test_unknown_preference_rejected() -> None:
    for bad in ("gpu", "tpu", "cuda:x"):
        with pytest.raises((ValueError, DeviceError)):
            select_device(bad)


def test_describe_is_json_serialisable_and_records_device() -> None:
    import json

    spec = select_device("auto")
    record = spec.describe()
    json.dumps(record)  # must not raise
    assert record["device"] == spec.label
    assert record["torch_version"] == torch.__version__
    assert "cuda_build" in record


def test_inventory_reports_selected_default() -> None:
    inv = describe_devices()
    assert inv["selected_default"] == select_device("auto").label
    assert isinstance(inv["cuda_devices"], list)


def test_memory_stats_empty_on_cpu() -> None:
    spec = select_device("cpu")
    assert memory_stats(spec) == {}


def test_timed_measures_wall_clock() -> None:
    spec = select_device("auto")
    with timed(spec) as t:
        _ = sum(range(1000))
    assert t["seconds"] >= 0.0


def test_torch_device_property_matches_label() -> None:
    spec = select_device("auto")
    dev = spec.torch_device
    assert isinstance(dev, torch.device)
    assert dev.type == spec.type
    if spec.type == "cpu":
        assert dev.index is None
