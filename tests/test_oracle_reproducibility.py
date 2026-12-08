"""Oracle RNG behaviour: same seed, different seed, stream independence, no global side effects."""

from __future__ import annotations

import numpy as np
import torch

from src.data import GaussianMixture, OracleSampler, oracle_samples
from src.utils.seeds import STREAMS, make_generators, seed_for


def _mixture():
    return GaussianMixture([[0.0, 0.0], [2.0, 0.0], [-2.0, 0.0]], sigma=0.15)


def test_oracle_is_a_named_stream_disjoint_from_the_others() -> None:
    assert "oracle" in STREAMS
    seeds = {name: seed_for(42, name) for name in STREAMS}
    assert len(set(seeds.values())) == len(STREAMS)
    assert seed_for(42, "oracle") != seed_for(42, "data")


def test_same_seed_reproduces_samples_bitwise() -> None:
    m = _mixture()
    a = OracleSampler(m, 42).draw(2048)
    b = OracleSampler(m, 42).draw(2048)
    assert torch.equal(a.x, b.x)
    assert torch.equal(a.component, b.component)


def test_different_seed_changes_samples_and_latent_draws() -> None:
    m = _mixture()
    a = OracleSampler(m, 42).draw(2048)
    c = OracleSampler(m, 43).draw(2048)
    assert not torch.equal(a.x, c.x)
    assert float((a.x - c.x).abs().max()) > 1.0


def test_consuming_the_data_stream_does_not_perturb_the_oracle() -> None:
    """Training batches (stream "data") and evaluation samples ("oracle") are independent."""
    m = _mixture()
    reference = OracleSampler(m, 42).draw(512).x

    data_rng = make_generators(42)["data"]
    _ = data_rng.standard_normal(1_000_000)  # arbitrary consumption
    after = OracleSampler(m, 42).draw(512).x
    assert torch.equal(reference, after)


def test_oracle_draws_do_not_consume_the_global_torch_rng() -> None:
    m = _mixture()
    torch.manual_seed(1234)
    expected = torch.randn(16)
    torch.manual_seed(1234)
    _ = OracleSampler(m, 42).draw(4096)
    assert torch.equal(expected, torch.randn(16))


def test_oracle_does_not_consume_the_global_numpy_rng() -> None:
    m = _mixture()
    np.random.seed(99)
    expected = np.random.standard_normal(8)
    np.random.seed(99)
    _ = OracleSampler(m, 42).draw(4096)
    assert np.array_equal(expected, np.random.standard_normal(8))


def test_interleaved_samplers_do_not_share_state() -> None:
    """Two independently constructed samplers advance their own streams only."""
    m = _mixture()
    a = OracleSampler(m, 5)
    b = OracleSampler(m, 5)
    first = a.draw(256).x
    _ = b.draw(256)
    second = a.draw(256).x

    fresh = OracleSampler(m, 5)
    fresh_first = fresh.draw(256).x
    fresh_second = fresh.draw(256).x
    assert torch.equal(first, fresh_first)
    assert torch.equal(second, fresh_second)


def test_different_stream_names_give_different_draws() -> None:
    m = _mixture()
    oracle = oracle_samples(m, 1024, seed=42).x
    other = oracle_samples(m, 1024, seed=42, stream="data").x
    assert not torch.equal(oracle, other)
