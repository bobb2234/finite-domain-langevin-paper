"""Metrics: hit rate, per-mode occupancy, escape fractions (Phase 7).

Every definition here is an explicit, documented assumption, because the paper does not define
them: see ``docs/METRIC_SPEC.md`` and ``ASSUMPTIONS.md`` A-14.  Two rules are enforced in code:

* the hit radius is an argument (or read from ``metrics.hit_radius``); there is no default inside
  the metric functions, so no result can depend on a hidden constant;
* escape fractions are computed under both the ``linf`` and ``l2`` norms and every report names
  the one it used, because the paper does not state a norm.

Contents
--------
* :mod:`src.metrics.hit_rate` -- radius test, hit rate, per-mode occupancy, nearest-mode distance.
* :mod:`src.metrics.escape` -- ``Esc(|h|>2)``, ``Esc(>L/2)``, outside-domain fraction.
* :mod:`src.metrics.extraction` -- read stored samples back so metrics can be re-applied.
"""

from src.metrics.escape import (
    escape_config,
    escape_report,
    norm_value,
    outside_domain_fraction,
    threshold_fraction,
)
from src.metrics.extraction import final_positions, load_samples
from src.metrics.hit_rate import (
    HitReport,
    hit_config,
    hit_mask,
    hit_report,
    nearest_mode,
)

__all__ = [
    "HitReport",
    "escape_config",
    "escape_report",
    "final_positions",
    "hit_config",
    "hit_mask",
    "hit_report",
    "load_samples",
    "nearest_mode",
    "norm_value",
    "outside_domain_fraction",
    "threshold_fraction",
]
