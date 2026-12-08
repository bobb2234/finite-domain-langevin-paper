"""G11 and G12: oracle component frequencies, moments, and per-component consistency.

Every tolerance is a 4-standard-error bound computed from the *analytic* mixture, not from
the sample, so the test cannot be satisfied by a self-consistent but wrong estimator. At
n = 50_000 the binomial SE for a frequency is sqrt(pi(1-pi)/n) = 1.4e-3, and the SE of a mean
entry is sqrt(Var_ii/n) = 7.3e-3 (nine-Gaussian), giving 4-SE bounds of 5.6e-3 and 2.9e-2.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.data import GaussianMixture, OracleSampler, empirical_frequencies, empirical_moments

F64 = torch.float64
N = 50_000
SEED = 42
Z = 4.0
CONFIG = Path("configs/base.yaml")


def mixture(name: str) -> GaussianMixture:
    with CONFIG.open("r", encoding="utf-8") as fh:
        task = yaml.safe_load(fh)["data"]["tasks"][name]
    return GaussianMixture.from_task_config(task, dtype=F64)


@pytest.mark.parametrize("name", ["nine_gaussian", "four_gaussian"])
def test_component_frequencies_match_the_mixture_weights(name: str) -> None:
    m = mixture(name)
    batch = OracleSampler(m, SEED, dtype=F64).draw(N)
    observed = empirical_frequencies(batch.component, m.n_components)
    expected = m.weights_.numpy()
    se = np.sqrt(expected * (1 - expected) / N)
    assert np.abs(observed - expected).max() <= Z * se.max()

    # labels are in range and every component was actually visited
    assert int(batch.component.min()) >= 0
    assert int(batch.component.max()) < m.n_components
    assert len(np.unique(batch.component.numpy())) == m.n_components


@pytest.mark.parametrize("name", ["nine_gaussian", "four_gaussian"])
def test_oracle_mean_and_covariance_match_the_analytic_moments(name: str) -> None:
    m = mixture(name)
    batch = OracleSampler(m, SEED, dtype=F64).draw(N)
    mean_hat, cov_hat = empirical_moments(batch.x)
    mean_true, cov_true = m.mean(), m.covariance()

    se_mean = torch.sqrt(torch.diagonal(cov_true) / N)
    se_cov = math.sqrt(2.0 / (N - 1)) * float(torch.diagonal(cov_true).max())
    assert float(((mean_hat - mean_true).abs() / se_mean).max()) <= Z
    assert float(((cov_hat - cov_true).abs() / se_cov).max()) <= Z

    # symmetry of the isotropic lattice means the analytic covariance is diagonal and the
    # empirical off-diagonals must be consistent with zero
    assert float(cov_true[0, 1]) == pytest.approx(0.0, abs=1e-15)
    assert abs(float(cov_hat[0, 1])) <= Z * se_cov


@pytest.mark.parametrize("name", ["nine_gaussian", "four_gaussian"])
def test_samples_within_each_component_are_centred_on_their_own_mode(name: str) -> None:
    """Conditional check: the label must agree with the generated coordinates."""
    m = mixture(name)
    batch = OracleSampler(m, SEED, dtype=F64).draw(N)
    sigma = m.sigma
    for k in range(m.n_components):
        sel = batch.x[batch.component == k]
        assert sel.shape[0] > 0
        se = sigma / math.sqrt(sel.shape[0])
        assert float((sel.mean(dim=0) - m.centers_[k]).abs().max()) <= Z * se
        # and the within-component spread must be sigma^2, not merely "small"
        var = sel.var(dim=0, unbiased=True)
        assert float((var - sigma**2).abs().max()) <= Z * math.sqrt(2.0 / sel.shape[0]) * sigma**2


def test_sampled_density_recovers_the_analytic_shape() -> None:
    """Histogram mass inside the L=4 box must equal the analytic mass inside it."""
    m = mixture("nine_gaussian")
    batch = OracleSampler(m, SEED, dtype=F64).draw(N)
    inside = ((batch.x.abs() <= 2.0).all(dim=1)).double().mean()
    # analytic mass inside [-2,2]^2 is exactly (2/3)^2 for this lattice (each coordinate has
    # one mode at 0.5 partial mass, one at 0.5 and one at 1.0 -> mean 2/3 per axis)
    expected = (2.0 / 3.0) ** 2
    se = math.sqrt(expected * (1 - expected) / N)
    assert float(inside) == pytest.approx(expected, abs=Z * se)


def test_sampler_does_not_use_langevin_steps() -> None:
    """An oracle draw is one component draw plus one Gaussian draw, so it is exact.

    Consequence tested here: the empirical covariance equals sigma^2 I plus the mode spread
    without any burn-in, i.e. the first `n` draws are already stationary.
    """
    m = mixture("four_gaussian")
    n = 5_000
    batch = OracleSampler(m, 7, dtype=F64).draw(n)
    _, cov = empirical_moments(batch.x)
    expected = m.covariance()
    se_cov = math.sqrt(2.0 / (n - 1)) * float(torch.diagonal(expected).max())
    assert float((cov - expected).abs().max()) <= Z * se_cov
