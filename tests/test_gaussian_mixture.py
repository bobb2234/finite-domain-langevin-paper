"""Exact-mixture definition: provenance, density normalisation and input validation."""

from __future__ import annotations

import math

import pytest
import torch
import yaml
from pathlib import Path

from src.data import GaussianMixture

F64 = torch.float64
CONFIG = Path("configs/base.yaml")


def task_config(name: str) -> dict:
    with CONFIG.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)["data"]["tasks"][name]


def mixture(name: str) -> GaussianMixture:
    return GaussianMixture.from_task_config(task_config(name), dtype=F64)


# ---------------------------------------------------------------------------------------
# provenance of the parameters
# ---------------------------------------------------------------------------------------
def test_nine_gaussian_matches_the_documented_assumption() -> None:
    """ASSUMPTIONS A-07: 3x3 lattice at {-2,0,2}^2, uniform weights, isotropic sigma=0.15."""
    m = mixture("nine_gaussian")
    assert m.n_components == 9
    assert m.dim == 2
    assert m.sigma == pytest.approx(0.15)
    assert m.variance == pytest.approx(0.0225)
    lattice = {(x, y) for x in (-2.0, 0.0, 2.0) for y in (-2.0, 0.0, 2.0)}
    observed = {(float(a), float(b)) for a, b in m.centers_}
    assert observed == lattice
    assert torch.allclose(m.weights_, torch.full((9,), 1 / 9, dtype=F64), atol=0, rtol=1e-15)


def test_four_gaussian_centers_are_the_paper_values() -> None:
    """The only [A] mixture parameters: the four centers at (+-1, +-1) (Table 0)."""
    m = mixture("four_gaussian")
    assert m.n_components == 4
    expected = {(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)}
    assert {(float(a), float(b)) for a, b in m.centers_} == expected
    assert torch.allclose(m.weights_, torch.full((4,), 0.25, dtype=F64))
    assert m.sigma == pytest.approx(0.15)


def test_custom_weights_are_normalised_and_order_preserved() -> None:
    m = GaussianMixture([[0.0, 0.0], [1.0, 0.0]], [3.0, 1.0], sigma=0.2)
    assert float(m.weights_.sum()) == pytest.approx(1.0)
    assert m.weights_.tolist() == pytest.approx([0.75, 0.25])
    assert m.mean().tolist() == pytest.approx([0.25, 0.0])


def test_unsupported_or_invalid_settings_are_refused() -> None:
    base = {"centers": [[0.0, 0.0]], "weights": None, "sigma": 0.15}
    with pytest.raises(ValueError, match="cov"):
        GaussianMixture.from_task_config({**base, "cov": "full"})
    with pytest.raises(ValueError, match="truncate"):
        GaussianMixture.from_task_config({**base, "cov": "isotropic", "truncate": True})
    with pytest.raises(ValueError, match="Unrecognised"):
        GaussianMixture.from_task_config({**base, "cov": "isotropic", "mystery": 1})

    with pytest.raises(ValueError):
        GaussianMixture([[0.0, 0.0]], [1.0, 2.0])  # wrong weight count
    with pytest.raises(ValueError):
        GaussianMixture([[0.0, 0.0]], [-1.0])  # negative weight
    with pytest.raises(ValueError):
        GaussianMixture([[0.0, 0.0]], sigma=0.0)
    with pytest.raises(ValueError):
        GaussianMixture(torch.tensor([[float("nan"), 0.0]]))


# ---------------------------------------------------------------------------------------
# density
# ---------------------------------------------------------------------------------------
def test_log_prob_matches_a_linear_space_sum_where_nothing_underflows() -> None:
    """Independent formulation: log(sum pi_k N_k) with the Gaussian written out in numpy."""
    m = mixture("nine_gaussian")
    x = torch.tensor([[0.0, 0.0], [0.2, -1.9], [-1.4, 0.6]], dtype=F64)
    centers = m.centers_.numpy()
    weights = m.weights_.numpy()
    sigma = m.sigma
    manual = []
    for row in x.numpy():
        terms = []
        for w, c in zip(weights, centers):
            r2 = ((row - c) ** 2).sum()
            terms.append(w * math.exp(-r2 / (2 * sigma**2)) / (2 * math.pi * sigma**2))
        manual.append(math.log(sum(terms)))
    assert m.log_prob(x).tolist() == pytest.approx(manual, rel=1e-13)


def test_log_prob_at_origin_matches_the_closed_form() -> None:
    """At the lattice centre the multiplicities are known: one mode, four at d^2=4, four at d^2=8."""
    m = mixture("nine_gaussian")
    sigma = m.sigma
    norm = 1.0 / (2 * math.pi * sigma**2)
    expected = math.log(norm / 9 * (1 + 4 * math.exp(-4 / (2 * sigma**2)) + 4 * math.exp(-8 / (2 * sigma**2))))
    assert float(m.log_prob(torch.zeros(1, 2, dtype=F64))) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("name", ["nine_gaussian", "four_gaussian"])
def test_density_integrates_to_one_and_to_the_analytic_box_mass(name: str) -> None:
    """G9 at test scale: trapezoid mass vs the normal-CDF reference (different code path)."""
    m = mixture(name)
    sigma = m.sigma

    def cdf(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    for half in (2.0, 3.0):
        reference = sum(
            w
            * math.prod(
                cdf((half - mu) / sigma) - cdf((-half - mu) / sigma)
                for mu in centre
            )
            for w, centre in zip(m.weights_.tolist(), m.centers_.tolist())
        )
        # sigma/h = 0.15/0.01 = 15 intervals per sigma; trapezoid error is ~1e-30, so 1e-10
        # is a bound on the implementation, not on the quadrature.
        assert m.numerical_mass(half, n_per_axis=401) == pytest.approx(reference, abs=1e-10)

    assert m.numerical_mass(8.0, n_per_axis=401) == pytest.approx(1.0, abs=1e-10)


def test_probability_underflows_but_log_density_stays_finite_far_away() -> None:
    m = mixture("nine_gaussian")
    far = torch.tensor([[50.0, -50.0], [1000.0, 0.0]], dtype=F64)
    logp = m.log_prob(far)
    assert bool(torch.isfinite(logp).all())
    assert logp.max() < -700  # far enough that exp() underflows to exactly zero
    assert m.prob(far).tolist() == [0.0, 0.0]
    assert bool(torch.isfinite(m.score(far)).all())


def test_dtype_conversion_preserves_the_distribution() -> None:
    m64 = mixture("four_gaussian")
    m32 = m64.to(torch.float32)
    x = torch.tensor([[0.1, -0.2]], dtype=F64)
    assert m32.dtype is torch.float32
    assert float(m64.log_prob(x)) == pytest.approx(
        float(m32.log_prob(x.to(torch.float32))), rel=1e-5
    )
