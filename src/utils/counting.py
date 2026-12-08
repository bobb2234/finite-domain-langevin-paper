"""Programmatic parameter counting and capacity matching.

The paper claims 818 / 802 / 856 parameters for its three models but never states
architectures from which those counts follow (see ``docs/PAPER_AUDIT.md`` §2, §15).
This module therefore makes counts *measured* and makes any capacity claim *checked*:
:func:`capacity_check` refuses to certify a match outside a tolerance, so no table can
silently describe an 1800-parameter model as "matched".
"""

from __future__ import annotations

from typing import Any, Iterable

import torch
from torch import nn

DEFAULT_TOLERANCE = 0.05


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Total scalar parameters, optionally restricted to ``requires_grad`` tensors."""
    return int(
        sum(
            p.numel()
            for p in module.parameters()
            if (p.requires_grad or not trainable_only)
        )
    )


def parameter_breakdown(module: nn.Module) -> dict[str, int]:
    """Per-submodule parameter counts (immediate children, plus ``."total"``)."""
    out: dict[str, int] = {}
    for name, child in module.named_children():
        out[name] = count_parameters(child, trainable_only=False)
    out["total"] = count_parameters(module, trainable_only=False)
    return out


def capacity_check(
    measured: int,
    target: int | None,
    tolerance: float = DEFAULT_TOLERANCE,
    label: str = "model",
) -> dict[str, Any]:
    """Compare a measured count with a claimed target.

    Returns a record with ``matched`` (bool), ``rel_diff`` and a human-readable
    ``message``. ``matched`` is False when no target is given, which is the correct
    outcome: an unverified count must not be reported as matched.
    """
    if target is None:
        return {
            "label": label,
            "measured": int(measured),
            "target": None,
            "rel_diff": None,
            "matched": False,
            "message": f"{label}: {measured} parameters (no capacity target given)",
        }
    rel = (measured - target) / target
    matched = abs(rel) <= tolerance
    verdict = "MATCHED" if matched else "NOT MATCHED"
    return {
        "label": label,
        "measured": int(measured),
        "target": int(target),
        "rel_diff": float(rel),
        "tolerance": tolerance,
        "matched": bool(matched),
        "message": (
            f"{label}: {measured} parameters vs target {target} "
            f"({rel:+.1%}) -> {verdict} at +/-{tolerance:.0%} tolerance"
        ),
    }


def format_capacity_table(records: Iterable[dict[str, Any]]) -> str:
    """Render capacity records as a fixed-width table for logs and reports."""
    rows = list(records)
    if not rows:
        return "(no capacity records)"
    header = f"{'model':<26}{'measured':>10}{'target':>9}{'rel.diff':>10}  status"
    lines = [header, "-" * len(header)]
    for r in rows:
        target = "-" if r["target"] is None else str(r["target"])
        rel = "-" if r["rel_diff"] is None else f"{r['rel_diff']:+.1%}"
        status = "matched" if r["matched"] else "NOT matched"
        lines.append(f"{r['label']:<26}{r['measured']:>10}{target:>9}{rel:>10}  {status}")
    return "\n".join(lines)


def summary_counts(module: nn.Module) -> dict[str, int]:
    """Scalars plus a tensor count, useful when logging startup diagnostics."""
    tensors = list(module.parameters())
    return {
        "parameters": count_parameters(module, trainable_only=False),
        "trainable": count_parameters(module, trainable_only=True),
        "tensors": len(tensors),
        "dtype_numel_float32": int(
            sum(p.numel() for p in tensors if p.dtype == torch.float32)
        ),
        "dtype_numel_float64": int(
            sum(p.numel() for p in tensors if p.dtype == torch.float64)
        ),
    }
