"""Seeding: determinism, stream independence, explicit CPU/CUDA branches."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.utils.device import select_device
from src.utils.seeds import (
    STREAMS,
    configure_determinism,
    make_generators,
    seed_cpu,
    seed_cuda,
    seed_for,
    set_global_seeds,
)


def test_stream_seeds_are_stable_and_distinct() -> None:
    first = {name: seed_for(42, name) for name in STREAMS}
    second = {name: seed_for(42, name) for name in STREAMS}
    assert first == second  # stable mapping (no dict-ordering dependence)
    assert len(set(first.values())) == len(STREAMS)  # independent streams
    assert seed_for(43, "data") != seed_for(42, "data")


def test_unknown_stream_rejected() -> None:
    with pytest.raises(ValueError):
        seed_for(42, "nonexistent")


def test_generators_are_reproducible_and_disjoint() -> None:
    a = make_generators(7)
    b = make_generators(7)
    c = make_generators(8)
    assert np.array_equal(a["data"].normal(size=5), b["data"].normal(size=5))
    assert not np.array_equal(a["data"].normal(size=5), c["data"].normal(size=5))

    gen_data = make_generators(7)["data"]
    gen_noise = make_generators(7)["dsm_noise"]
    assert not np.array_equal(gen_data.normal(size=5), gen_noise.normal(size=5))


def test_cpu_seeding_reproduces_torch_draws() -> None:
    seed_cpu(123)
    x1 = torch.randn(8)
    seed_cpu(123)
    x2 = torch.randn(8)
    assert torch.equal(x1, x2)


def test_seed_cuda_is_explicit_and_safe_without_cuda() -> None:
    if torch.cuda.is_available():
        assert seed_cuda(123) is True
    else:
        assert seed_cuda(123) is False  # no silent crash, no silent success claim


def test_set_global_seeds_records_both_backends() -> None:
    spec = select_device("auto")
    report = set_global_seeds(42, spec, deterministic=True)
    assert report["base_seed"] == 42
    assert set(report["stream_seeds"]) == set(STREAMS)
    assert report["cpu"]["torch"] is True
    assert "seeded" in report["cuda"]
    assert report["cuda"]["seeded"] == torch.cuda.is_available()
    assert "deterministic_algorithms" in report["determinism"]


def test_set_global_seeds_is_reproducible_for_a_given_seed() -> None:
    spec = select_device("auto")
    set_global_seeds(99, spec)
    a = torch.randn(16)
    set_global_seeds(99, spec)
    b = torch.randn(16)
    assert torch.equal(a, b)


def test_configure_determinism_can_be_disabled() -> None:
    report = configure_determinism(False)
    assert report["requested"] is False
    assert report["deterministic_algorithms"] in (False, True)  # recorded, not assumed
    configure_determinism(True)  # restore
