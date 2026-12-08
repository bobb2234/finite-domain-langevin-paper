"""G10 and G13: exact score vs autograd vs finite differences, and score sanity.

The oracle score is compared against two constructions that do not share its algebra:

* reverse-mode autograd of :meth:`GaussianMixture.log_prob` (a different code path, same
  density);
* central finite differences of the same log density (`O(h^2)` truncation).

Finite differences are truncation-limited and are checked at several step sizes rather than
at whichever one happens to look best.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml

from src.data import GaussianMixture

F64 = torch.float64
CONFIG = Path("configs/base.yaml")


def mixture(name: str) -> GaussianMixture:
    with CONFIG.open("r", encoding="utf-8") as fh:
        task = yaml.safe_load(fh)["data"]["tasks"][name]
    return GaussianMixture.from_task_config(task, dtype=F64)


def _evaluation_points(m: GaussianMixture) -> tuple[torch.Tensor, torch.Tensor]:
    """Centers, midpoints, an interior point, and moderate exterior points (labels ignored)."""
    centers = m.centers_
    points = [centers.clone(), 0.5 * (centers + centers.roll(1, 0)), torch.zeros(1, 2, dtype=F64)]
    points.append(torch.tensor([[0.37, -0.62], [-2.05, 2.02], [3.4, 0.0], [0.0, -3.4]], dtype=F64))
    return torch.cat(points), centers


def finite_difference(m: GaussianMixture, x: torch.Tensor, h: float) -> torch.Tensor:
    out = torch.zeros_like(x)
    for d in range(x.shape[1]):
        step = torch.zeros_like(x)
        step[:, d] = h
        out[:, d] = (m.log_prob(x + step) - m.log_prob(x - step)) / (2 * h)
    return out


@pytest.mark.parametrize("name", ["nine_gaussian", "four_gaussian"])
def test_score_matches_autograd_of_the_log_density(name: str) -> None:
    m = mixture(name)
    x, _ = _evaluation_points(m)
    xg = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(m.log_prob(xg).sum(), xg)
    analytic = m.score(x)
    assert float((grad - analytic).abs().max()) < 1e-12
    ref = analytic.norm(dim=1)
    assert bool((ref > 1e-9).any())
    rel = (grad - analytic).norm(dim=1)[ref > 1e-9] / ref[ref > 1e-9]
    assert float(rel.max()) < 1e-10


@pytest.mark.parametrize("name", ["nine_gaussian", "four_gaussian"])
@pytest.mark.parametrize("h", [1e-4, 1e-5, 1e-6])
def test_score_matches_central_differences(name: str, h: float) -> None:
    """Two-sided differences of log p: relative error must fall near the O(h^2) + eps/h floor.

    With h=1e-4 the truncation term dominates (measured ~1e-8), and at h=1e-6 roundoff in
    log p (~1e-16) divided by h (~1e-10) dominates; 1e-5 is a bound that holds across all
    three step sizes and still fails if the analytic score is wrong by 0.001%.
    """
    m = mixture(name)
    x, _ = _evaluation_points(m)
    analytic = m.score(x)
    fd = finite_difference(m, x, h)
    ref = analytic.norm(dim=1)
    mask = ref > 1e-9
    rel = (fd - analytic).norm(dim=1)[mask] / ref[mask]
    assert float(rel.max()) < 1e-5, (h, float(rel.max()))
    # absolute agreement on the far points, where the score is O(1/sigma^2)
    assert float((fd - analytic).abs().max()) < 1e-2


def test_mixture_score_is_the_posterior_weighted_component_average() -> None:
    """Independent composition: r_k * (mu_k - x)/sigma^2 with r from a separate softmax."""
    m = mixture("nine_gaussian")
    x = torch.tensor([[0.11, -0.3], [1.2, 1.9]], dtype=F64)
    log_joint = m.component_log_prob(x) + torch.log(m.weights_)
    r = torch.exp(log_joint - torch.logsumexp(log_joint, dim=1, keepdim=True))
    manual = -(r.unsqueeze(-1) * (x.unsqueeze(1) - m.centers_)).sum(dim=1) / m.variance
    assert torch.allclose(m.score(x), manual, atol=0, rtol=1e-15)
    assert torch.allclose(r.sum(dim=1), torch.ones(2, dtype=F64), atol=1e-15)


def test_score_is_antisymmetric_and_density_symmetric_about_the_origin() -> None:
    m = mixture("nine_gaussian")
    x = torch.tensor([[0.3, -1.7], [2.0, 2.0], [0.0, 0.9]], dtype=F64)
    assert float((m.log_prob(x) - m.log_prob(-x)).abs().max()) < 1e-12
    assert float((m.score(x) + m.score(-x)).abs().max()) < 1e-12


def test_score_points_at_an_isolated_mode_and_rejects_unweighted_averaging() -> None:
    m = mixture("nine_gaussian")
    target = m.centers_[0]
    x = (target + 1e-2).unsqueeze(0)
    score = m.score(x)[0]
    expected = (target - x[0]) / m.variance  # single-component limit
    assert torch.allclose(score, expected, atol=1e-12)
    # the test has discriminating power: a wrong unweighted average is O(1) different
    unweighted = ((m.centers_ - x[0]) / m.variance).mean(dim=0)
    assert float((unweighted - score).norm() / score.norm()) > 10.0


def test_score_vanishes_at_a_point_equidistant_from_two_dominant_modes() -> None:
    m = mixture("four_gaussian")
    midpoint = torch.tensor([[-1.0, 0.0]], dtype=F64)
    score = m.score(midpoint)[0]
    r = m.responsibilities(midpoint)[0]
    assert float(r[0] + r[1]) == pytest.approx(1.0, abs=1e-12)  # these two dominate
    assert abs(float(score[1])) < 1e-12  # mirror-symmetric coordinate
    # In x the two equal modes cancel each other, leaving only the far pair at x=+1, which
    # pulls the point to the right: the midpoint is not a fixed point of the score.
    assert float(score[0]) > 0.0


def test_low_density_score_is_governed_by_the_nearest_component() -> None:
    m = mixture("nine_gaussian")
    far = torch.tensor([[12.0, 9.0], [-14.0, 11.0], [0.0, 9.7]], dtype=F64)
    d2 = ((far.unsqueeze(1) - m.centers_.unsqueeze(0)) ** 2).sum(-1)
    nearest = m.centers_[d2.argmin(dim=1)]
    expected = (nearest - far) / m.variance
    got = m.score(far)
    rel = (got - expected).norm(dim=1) / expected.norm(dim=1)
    # nearest-component dominance ratio is at least exp(-20) at these points
    assert float(rel.max()) < 1e-6


def test_score_grows_linearly_far_outside_and_stays_finite() -> None:
    m = mixture("nine_gaussian")
    sigma = m.sigma
    distances = torch.tensor([1.0, 10.0, 100.0, 1000.0], dtype=F64)
    x = torch.stack([distances, -distances], dim=1)
    s = m.score(x)
    assert bool(torch.isfinite(s).all())
    norms = s.norm(dim=1)
    assert bool((norms.diff() > 0).all())  # monotone growth, no spurious saturation
    # at 1000 data units the nearest mode is 1000 - 2 away, so |s| ~ d/sigma^2
    assert float(norms[-1]) == pytest.approx(math.sqrt(2) * (1000 - 2) / sigma**2, rel=1e-3)
