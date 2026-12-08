"""Stage 4: metric unit tests on synthetic points with hand-computable answers.

The expected value in every test is written down from the definition in ``docs/METRIC_SPEC.md``
§2, not from the implementation.  The radius in each test is chosen for arithmetic clarity
(0.5 and integers) and is unrelated to any sampling result or to the paper.

Ambiguities are encoded as assertions, so a future change of convention fails a test rather than
silently changing a history of reported rates:

* exactly on the radius is a hit (test 2);
* a point outside the domain is still evaluated by distance (test 10);
* overlapping radii give one hit, credited to the nearest centre, ties to the lower index (11);
* zero particles gives ``None``, never 0.0 (test 7).
"""

from __future__ import annotations

import pytest
import torch

from src.metrics import escape_report, hit_config, hit_mask, hit_report, nearest_mode

CENTERS = torch.tensor([[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]], dtype=torch.float64)


# 1 -- exact mode centre ----------------------------------------------------------------
def test_exact_centre_is_a_hit_with_zero_distance():
    report = hit_report([[0.0, 0.0]], CENTERS, 0.3)
    assert report.n_particles == 1
    assert report.n_hits == 1
    assert report.hit_rate == 1.0
    assert report.distance_max == 0.0
    assert report.occupancy == [0, 1, 0]
    assert report.unique_modes == 1


# 2 -- point exactly on the radius ------------------------------------------------------
def test_point_exactly_on_the_radius_is_a_hit_by_convention():
    report = hit_report([[0.5, 0.0]], CENTERS, 0.5)
    assert report.n_hits == 1
    assert report.distance_max == 0.5  # exactly the radius, not merely close
    # and the alternative convention is represented explicitly, not by an accident
    strict = hit_report([[0.5, 0.0]], CENTERS, 0.5, inclusive=False)
    assert strict.n_hits == 0


# 3 -- just outside the radius ----------------------------------------------------------
def test_point_just_outside_the_radius_misses():
    report = hit_report([[0.5 + 1e-6, 0.0]], CENTERS, 0.5)
    assert report.n_hits == 0
    assert report.hit_rate == 0.0
    assert report.no_modes_hit


# 4 -- halfway between two modes --------------------------------------------------------
def test_point_halfway_between_two_modes_misses_and_still_has_a_nearest_mode():
    two = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    report = hit_report([[0.5, 0.0]], two, 0.3)
    assert report.n_hits == 0
    assert report.distance_max == pytest.approx(0.5)
    distance, index = nearest_mode([[0.5, 0.0]], two)
    assert float(distance[0]) == pytest.approx(0.5)
    assert int(index[0]) == 0  # tie -> lower index, documented


# 5 -- duplicate samples on the same mode ------------------------------------------------
def test_duplicate_samples_on_one_mode_count_twice():
    points = [[0.0, 0.0], [0.0, 0.0], [5.0, 5.0], [5.0, 5.0]]
    report = hit_report(points, CENTERS, 0.3)
    assert report.n_particles == 4
    assert report.n_hits == 2
    assert report.hit_rate == pytest.approx(0.5)
    assert report.occupancy == [0, 2, 0]
    assert report.occupancy_fraction == pytest.approx([0.0, 1.0, 0.0])


# 6 -- samples hitting different modes ---------------------------------------------------
def test_samples_on_different_modes_give_per_mode_occupancy():
    report = hit_report([[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]], CENTERS, 0.3)
    assert report.hit_rate == 1.0
    assert report.occupancy == [1, 1, 1]
    assert report.unique_modes == 3


# 7 -- zero samples ----------------------------------------------------------------------
def test_zero_samples_is_undefined_not_zero():
    report = hit_report(torch.zeros(0, 2), CENTERS, 0.3)
    assert report.n_particles == 0
    assert report.n_hits == 0
    assert report.hit_rate is None  # 0/0 must not become 0.0
    assert report.unique_modes == 0
    assert report.no_modes_hit
    assert not report.all_modes_hit
    assert report.distance_min is None
    assert report.as_dict()["hit_rate"] is None


# 8 -- all modes hit ---------------------------------------------------------------------
def test_all_modes_hit_flag():
    report = hit_report([[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]], CENTERS, 0.3)
    assert report.all_modes_hit
    assert report.empty_modes == []


# 9 -- no modes hit ----------------------------------------------------------------------
def test_no_modes_hit_flag():
    report = hit_report([[10.0, 10.0]], CENTERS, 0.3)
    assert report.no_modes_hit
    assert not report.all_modes_hit
    assert report.unique_modes == 0
    assert report.occupancy == [0, 0, 0]


# 10 -- boundary / outside-domain samples -------------------------------------------------
def test_outside_domain_points_are_still_evaluated_by_distance():
    # centre (2,0); L=4 means the domain ends at 2, so (2.05, 0) is outside but 0.05 away.
    report = hit_report([[2.05, 0.0]], CENTERS, 0.3)
    assert report.n_hits == 1
    escape = escape_report([[2.05, 0.0]], extent=4.0)
    assert escape["outside_domain"]["n_outside"] == 1
    assert escape["by_norm"]["linf"]["absolute"]["n_beyond"] == 1  # 2.05 > 2


# 11 -- a point within the radius of two modes -------------------------------------------
def test_overlapping_radii_count_once_and_are_credited_to_the_nearest():
    two = torch.tensor([[0.0, 0.0], [2.0, 0.0]], dtype=torch.float64)
    report = hit_report([[1.0, 0.0]], two, 1.5)
    assert report.n_hits == 1
    assert sum(report.occupancy) == 1
    assert report.occupancy == [1, 0]  # tie -> lower index

    nearer = hit_report([[0.4, 0.0]], two, 1.5)
    assert nearer.occupancy == [1, 0]
    farther = hit_report([[1.6, 0.0]], two, 1.5)
    assert farther.occupancy == [0, 1]


# 12 -- the norm is an explicit parameter ------------------------------------------------
def test_norm_switch_changes_the_answer():
    point = [[0.45, 0.45]]
    centre = [[0.0, 0.0]]
    l2 = hit_report(point, centre, 0.5, norm="l2")
    linf = hit_report(point, centre, 0.5, norm="linf")
    assert l2.n_hits == 0  # 0.6364 > 0.5
    assert linf.n_hits == 1  # max(0.45, 0.45) = 0.45 <= 0.5
    with pytest.raises(ValueError):
        hit_report(point, centre, 0.5, norm="l1")


# 13 -- escape metrics --------------------------------------------------------------------
def test_escape_metrics_use_strict_inequality_and_both_norms():
    points = [[0.0, 0.0], [2.0, 0.0], [2.5, 0.0], [3.5, 0.0]]
    report = escape_report(points, extent=6.0)
    absolute = report["by_norm"]["linf"]["absolute"]
    relative = report["by_norm"]["linf"]["relative_to_extent"]
    # |h| > 2 strictly: 2.0 itself is not beyond, so 2.5 and 3.5 are -> 2/4
    assert absolute["n_beyond"] == 2
    assert absolute["fraction"] == pytest.approx(0.5)
    # > L/2 = 3: only 3.5 -> 1/4
    assert relative["n_beyond"] == 1
    assert relative["fraction"] == pytest.approx(0.25)
    # outside the box [-3,3]^2: 3.5 -> 1/4 (a coordinate strictly beyond the half extent)
    assert report["outside_domain"]["n_outside"] == 1
    assert report["relative_escape_ratio"] is None

    corner = escape_report([[2.0, 2.0]], extent=6.0)
    assert corner["by_norm"]["linf"]["absolute"]["n_beyond"] == 0  # 2.0 not > 2
    assert corner["by_norm"]["l2"]["absolute"]["n_beyond"] == 1  # sqrt(8) = 2.83 > 2


def test_escape_metrics_handle_zero_particles():
    report = escape_report(torch.zeros(0, 2), extent=6.0)
    assert report["by_norm"]["linf"]["absolute"]["fraction"] is None
    assert report["outside_domain"]["fraction"] is None


def test_escape_extra_thresholds_are_reported():
    report = escape_report([[0.0, 0.0], [3.5, 0.0]], extent=6.0, extra_thresholds=[3.0])
    assert report["by_norm"]["linf"]["extra_thresholds"]["3"]["n_beyond"] == 1


# 14 -- the radius is an argument, and it comes from config --------------------------------
def test_radius_is_an_argument_not_a_constant():
    point = [[0.4, 0.0]]
    assert hit_report(point, CENTERS, 0.3).n_hits == 0
    assert hit_report(point, CENTERS, 0.5).n_hits == 1
    assert hit_mask(point, CENTERS, 0.5).tolist() == [True]


def test_hit_config_reads_the_configured_radius_and_defaults_the_rest():
    cfg = {"metrics": {"hit_radius": 0.31, "hit": {"norm": "linf", "inclusive": False}}}
    resolved = hit_config(cfg)
    assert resolved == {"radius": 0.31, "norm": "linf", "inclusive": False}
    assert hit_config({"metrics": {"hit_radius": 0.2}}) == {
        "radius": 0.2,
        "norm": "l2",
        "inclusive": True,
    }
    with pytest.raises(KeyError):
        hit_config({"metrics": {}})  # no silent fallback to a hardcoded radius


def test_non_positive_radius_is_rejected():
    with pytest.raises(ValueError):
        hit_report([[0.0, 0.0]], CENTERS, 0.0)
    with pytest.raises(ValueError):
        hit_report([[0.0, 0.0]], CENTERS, -0.3)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        hit_report([[0.0, 0.0, 0.0]], CENTERS, 0.3)


def test_generating_component_diagnostic_is_reported_separately():
    report = hit_report(
        [[0.0, 0.0], [5.0, 5.0]],
        CENTERS,
        0.3,
        component=[1, 0],
    )
    table = report.by_component
    assert table is not None
    assert table["1"]["n_hits"] == 1
    assert table["0"]["n_hits"] == 0
    assert table["0"]["hit_rate"] == 0.0
    # the diagnostic never alters the metric
    assert report.hit_rate == pytest.approx(0.5)
