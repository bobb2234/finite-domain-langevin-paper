"""Parameter counting and the capacity-claim guard."""

from __future__ import annotations

import torch
from torch import nn

from src.utils.counting import (
    capacity_check,
    count_parameters,
    format_capacity_table,
    parameter_breakdown,
    summary_counts,
)


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 3)  # 2*3 + 3 = 9
        self.extra = nn.Parameter(torch.zeros(5))  # 5

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - shape only
        return self.lin(x) + self.extra.sum()


def test_count_matches_hand_computation() -> None:
    model = Tiny()
    assert count_parameters(model) == 14
    assert count_parameters(model, trainable_only=False) == 14


def test_frozen_parameters_excluded_from_trainable_count() -> None:
    model = Tiny()
    model.extra.requires_grad_(False)
    assert count_parameters(model) == 9
    assert count_parameters(model, trainable_only=False) == 14


def test_breakdown_lists_submodules_and_total() -> None:
    breakdown = parameter_breakdown(Tiny())
    assert breakdown["lin"] == 9
    assert breakdown["total"] == 14


def test_summary_counts_reports_dtypes() -> None:
    counts = summary_counts(Tiny())
    assert counts["tensors"] == 3
    assert counts["dtype_numel_float32"] == 14
    assert counts["dtype_numel_float64"] == 0


def test_capacity_check_marks_mismatch_not_matched() -> None:
    exact = capacity_check(818, 818, label="spectral")
    assert exact["matched"] is True
    assert exact["rel_diff"] == 0.0

    off = capacity_check(900, 818, label="spectral")
    assert off["matched"] is False
    assert "NOT MATCHED" in off["message"]

    within = capacity_check(820, 818, label="spectral")
    assert within["matched"] is True  # inside the 5% tolerance


def test_capacity_check_refuses_to_certify_without_target() -> None:
    record = capacity_check(1234, None)
    assert record["matched"] is False
    assert record["target"] is None


def test_format_table_mentions_status() -> None:
    table = format_capacity_table(
        [capacity_check(818, 818, label="a"), capacity_check(1815, 818, label="b")]
    )
    assert "matched" in table
    assert "NOT matched" in table
