"""Gate G6: measured parameter counts and the capacity-claim rule.

The paper's counts (818 spectral, 802 RFF, 856 MLP) are claims about an architecture it
never states. This gate measures what is actually built and applies the project's existing
5% rule (``src/utils/counting.capacity_check``). A count is only called "matched" when the
measurement supports it; the primary spectral model is explicitly *not* matched and that
fact is asserted here so it cannot drift.
"""

from __future__ import annotations

import pytest
import torch

from src.models.domain import Grid
from src.models.mlp_energy import MLPEnergy
from src.models.rff_energy import RFFEnergy
from src.models.spectral_energy import SpectralEnergy, spectral_param_count
from src.utils.counting import capacity_check, format_capacity_table

F32 = torch.float32
L, N, K = 4.0, 64, 15
PAPER = {"spectral": 818, "rff": 802, "mlp": 856}


def _spectral(mode: str = "paper_symbols") -> SpectralEnergy:
    torch.manual_seed(0)
    return SpectralEnergy(
        grid=Grid(extent=L, n_nodes=N),
        n_levels=K,
        capacity_mode=mode,
        dtype=F32,
        init_scale=0.05,
    )


def test_formula_matches_instantiated_counts() -> None:
    assert spectral_param_count(30, 24, K) == 1800
    assert _spectral("paper_symbols").param_count() == 1800

    assert _spectral("dense").param_count() == 30 * 30 + K  # 915
    assert _spectral("capacity_matched").param_count() == 803


def test_capacity_matched_variant_is_closest_but_not_exact() -> None:
    model = _spectral("capacity_matched")
    assert model.n_modes == 29
    assert model.rank == 11
    assert model.param_count() == 803  # -1.8% against 818


def test_primary_spectral_model_is_not_capacity_matched() -> None:
    """Guard: the candidate S1 form must never be described as matching the paper."""
    record = capacity_check(_spectral("paper_symbols").param_count(), PAPER["spectral"], label="spectral")
    assert record["matched"] is False
    assert record["measured"] == 1800
    assert record["rel_diff"] == pytest.approx((1800 - 818) / 818)


def test_capacity_matched_variant_passes_and_dense_variant_fails_the_rule() -> None:
    assert capacity_check(_spectral("capacity_matched").param_count(), 818)["matched"] is True
    assert capacity_check(_spectral("dense").param_count(), 818)["matched"] is False


def test_no_unidentifiable_level_constant_exists() -> None:
    """A per-level additive constant would cancel in -grad E; it must not be a parameter."""
    model = _spectral("paper_symbols")
    names = dict(model.named_parameters())
    assert set(names) == {"A", "B", "g"}
    assert names["g"].shape == (K, 24)


def test_rff_count_is_within_the_rule() -> None:
    torch.manual_seed(0)
    model = RFFEnergy(n_levels=K, n_features=200, dtype=F32)
    record = capacity_check(model.param_count(), PAPER["rff"], label="rff")
    # 800 = 2*200 (W) + 200 (b) + 200 (w). The former per-level bias (815 total) was dead
    # capacity: a constant that depends only on the noise level cancels in s = -grad E.
    # See docs/PHASE8_DEFECT_RFF.md.
    assert record["measured"] == 800
    assert record["matched"] is True  # -0.2%
    assert record["rel_diff"] == pytest.approx((800 - 802) / 802)
    # No parameter may be unidentifiable through the score.
    assert set(dict(model.named_parameters())) == {"W", "b", "w"}


def test_mlp_count_is_within_the_rule_under_the_documented_reading() -> None:
    torch.manual_seed(0)
    model = MLPEnergy(n_levels=K, width=19, depth=3, dtype=F32)
    # 856 slots under 3->19->19->19->1, minus the output bias, which is a gauge constant
    # (a constant added to E vanishes in s = -grad E). See docs/PHASE8_DEFECT_BASELINES.md.
    assert model.param_count() == 855
    assert capacity_check(model.param_count(), PAPER["mlp"], label="mlp")["matched"] is True
    assert dict(model.named_parameters())["net.6.weight"].shape == (1, 19)
    assert "net.6.bias" not in dict(model.named_parameters())


def test_mlp_shallower_variants_do_not_match() -> None:
    """Documents why depth 3 + 3 inputs was chosen: other readings miss the target."""
    for depth in (1, 2):
        torch.manual_seed(0)
        m = MLPEnergy(n_levels=K, width=19, depth=depth, dtype=F32)
        assert m.param_count() != 855
        assert capacity_check(m.param_count(), 856)["matched"] is False


def test_capacity_table_reports_every_architecture() -> None:
    torch.manual_seed(0)
    records = [
        capacity_check(_spectral("paper_symbols").param_count(), 818, label="spectral:S1"),
        capacity_check(_spectral("capacity_matched").param_count(), 818, label="spectral:matched"),
        capacity_check(RFFEnergy(n_levels=K, dtype=F32).param_count(), 802, label="rff"),
        capacity_check(MLPEnergy(n_levels=K, dtype=F32).param_count(), 856, label="mlp"),
    ]
    table = format_capacity_table(records)
    assert "spectral:S1" in table and "NOT matched" in table
    assert records[0]["matched"] is False and records[1]["matched"] is True


def test_counts_are_independent_of_device_and_dtype() -> None:
    a = SpectralEnergy(Grid(L, N), K, capacity_mode="paper_symbols", dtype=F32)
    b = SpectralEnergy(Grid(L, N), K, capacity_mode="paper_symbols", dtype=torch.float64)
    assert a.param_count() == b.param_count() == 1800
