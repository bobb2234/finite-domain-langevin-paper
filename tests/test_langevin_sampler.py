"""Stage 5: sampler correctness tests, independent of any trained model.

Test A  analytic Gaussian stationary variance (both epsilon conventions)
Test B  zero-score behaviour matches the implemented noise convention
Test C  determinism: same seed bitwise identical, different seed differs
Test D  outside-domain behaviour: no clipping unless explicitly configured
Test E  the step uses the canonical ``s = -grad E`` path, exactly

The tolerance for test A is the pre-declared constant in ``src/sampling/validation.py``
(2 %).  Nothing here is chosen after seeing a result, and no value is compared with the paper.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.metrics import load_samples
from src.sampling import (
    LangevinConfig,
    LangevinSampler,
    SamplingError,
    write_samples,
)
from src.sampling.validation import (
    STATIONARY_TOLERANCE,
    AnalyticQuadraticEnergy,
    ZERO_SCORE_TOLERANCE,
    ZeroScoreEnergy,
    determinism_check,
    exact_stationary_variance,
    outside_domain_check,
    recursion_check,
    single_level,
    stationary_variance_check,
    zero_score_check,
)
from src.training.score_matching import NoiseLadder


# ---------------------------------------------------------------------------------------
# A -- stationary variance
# ---------------------------------------------------------------------------------------
def test_stationary_variance_matches_the_exact_discrete_law():
    payload = stationary_variance_check(convention="half")
    assert payload["passed"], payload
    # the closed form used as the target is derived in docs/SAMPLING_SPEC.md section 3.3
    assert payload["expected_variance_exact_discrete"] == pytest.approx(
        exact_stationary_variance(0.5, 1.0, "half")
    )
    assert payload["expected_variance_exact_discrete"] == pytest.approx(1.0 / 0.875)
    assert payload["relative_error_vs_exact"] <= STATIONARY_TOLERANCE
    # the continuum target is not the comparison; its gap is reported separately
    assert payload["relative_error_vs_continuum"] == pytest.approx(
        0.5 / (4 * 1.0**2), abs=2 * STATIONARY_TOLERANCE
    )


def test_the_factor_two_between_conventions_is_detectable():
    half = stationary_variance_check(convention="half")
    full = stationary_variance_check(convention="full")
    assert half["passed"] and full["passed"], (half, full)
    assert full["expected_variance_exact_discrete"] > half["expected_variance_exact_discrete"]
    # ≈ V_half * (1 + epsilon/(4 tau^2)) = 1.1429 * 1.1667 ≈ 1.333
    ratio = full["measured_variance"] / half["measured_variance"]
    assert ratio == pytest.approx(1.1667, abs=0.04)


# ---------------------------------------------------------------------------------------
# B -- zero score
# ---------------------------------------------------------------------------------------
def test_zero_score_grows_by_exactly_the_noise_term():
    payload = zero_score_check()
    assert payload["passed"], payload
    for convention in ("half", "full"):
        block = payload[convention]
        assert block["relative_error"] <= ZERO_SCORE_TOLERANCE
        assert block["mean_within_4se"]
    # full convention injects twice the variance per step -- the noise coefficient is real
    assert payload["variance_ratio_full_over_half"] == pytest.approx(2.0, abs=0.02)


def test_zero_score_model_energy_is_flat():
    model = ZeroScoreEnergy()
    x = torch.randn(5, 2, dtype=torch.float64)
    score = model.score(x, torch.zeros(5, dtype=torch.long))
    assert torch.equal(score, torch.zeros_like(score))
    assert model.energy(x, torch.zeros(5, dtype=torch.long)).tolist() == [0.0] * 5


# ---------------------------------------------------------------------------------------
# C -- determinism
# ---------------------------------------------------------------------------------------
def test_sampling_is_bitwise_deterministic_and_seed_sensitive():
    payload = determinism_check()
    assert payload["passed"], payload
    assert payload["bitwise_identical_final"]
    assert payload["bitwise_identical_trajectory"]
    assert payload["identical_per_step_rows"]
    assert payload["different_seed_changes_trajectory"]


def test_sampling_does_not_touch_the_global_torch_rng():
    config = LangevinConfig(
        epsilon=0.005, init="gaussian", extent=6.0, n_levels=1, steps_per_level=2
    )
    sampler = LangevinSampler(
        AnalyticQuadraticEnergy(), single_level(), config, seed=3, dtype=torch.float64
    )
    torch.manual_seed(1234)
    before = torch.random.get_rng_state()
    sampler.run(8)
    after = torch.random.get_rng_state()
    assert torch.equal(before, after)


# ---------------------------------------------------------------------------------------
# D -- outside-domain behaviour
# ---------------------------------------------------------------------------------------
def test_particles_leave_the_box_and_are_not_clipped_or_reflected():
    payload = outside_domain_check()
    assert payload["passed"], payload
    free = payload["unclamped"]
    assert free["left_the_box"]
    assert free["clipped_total"] == 0
    assert free["not_reflected"]  # a reflected walk would stay within L/2 on average
    assert payload["clamped"]["within_box"]
    assert payload["clamped"]["clipped_total"] > 0


def test_clamping_is_off_by_default():
    assert LangevinConfig(epsilon=0.005).clamp_to_grid is False


# ---------------------------------------------------------------------------------------
# E -- recursion and the single score path
# ---------------------------------------------------------------------------------------
def test_step_equals_the_documented_recursion_using_the_model_score():
    payload = recursion_check()
    assert payload["passed"], payload
    assert payload["bitwise_equal"]
    assert payload["max_abs_difference_from_formula"] == 0.0
    assert payload["drift_moves_toward_energy_minimum"]


def test_sampler_calls_the_model_score_once_per_step_and_in_level_order():
    calls: list[tuple[int, torch.Tensor]] = []

    class Recorder(AnalyticQuadraticEnergy):
        def score(self, x, level, create_graph=False):
            calls.append((int(level[0]), x.detach().clone()))
            return super().score(x, level, create_graph=create_graph)

    model = Recorder(tau=1.0)
    config = LangevinConfig(
        epsilon=0.005,
        init="gaussian",
        extent=6.0,
        n_levels=3,
        steps_per_level=2,
        trajectory_stride=1,
    )
    sampler = LangevinSampler(
        model, NoiseLadder(0.5, 0.01, 3), config, seed=11, dtype=torch.float64
    )
    result = sampler.run(4)

    assert [level for level, _ in calls] == [0, 0, 1, 1, 2, 2]
    assert len(calls) == config.total_steps
    # chained, not reset: the state entering level 1 is the state that left level 0
    assert torch.equal(calls[2][1], result.trajectory[2])
    assert result.resets == []
    assert len(result.level_summaries) == 3


def test_anneal_false_reinitialises_at_each_level():
    config = LangevinConfig(
        epsilon=0.005,
        init="gaussian",
        extent=6.0,
        n_levels=3,
        steps_per_level=2,
        anneal=False,
        trajectory_stride=1,
    )
    sampler = LangevinSampler(
        AnalyticQuadraticEnergy(),
        NoiseLadder(0.5, 0.01, 3),
        config,
        seed=5,
        dtype=torch.float64,
    )
    result = sampler.run(4)
    assert result.resets == [1, 2]


# ---------------------------------------------------------------------------------------
# configuration, provenance and persistence
# ---------------------------------------------------------------------------------------
def test_config_resolves_the_documented_recursion():
    cfg = {
        "sampling": {
            "n_levels": 15,
            "steps_per_level": 50,
            "epsilon": 0.005,
            "epsilon_convention": "half",
            "init": "data",
            "anneal": True,
            "clamp_to_grid": False,
        },
        "runtime": {"trajectory_stride": 50},
    }
    config = LangevinConfig.from_config(cfg, extent=6.0)
    drift, noise_std = config.drift_and_noise()
    assert drift == pytest.approx(0.0025)
    assert noise_std == pytest.approx(math.sqrt(0.005))
    assert noise_std**2 == pytest.approx(2 * drift)
    assert config.total_steps == 750
    assert config.recursion_string() == (
        "x_{t+1} = x_t + (epsilon/2) * s_theta(x_t, k) + sqrt(epsilon) * z_t"
    )
    described = config.describe()
    assert described["burn_in"] == 0 and described["thinning"] == 0
    assert described["provenance"]["recursion"].startswith("C")


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        LangevinConfig(epsilon=0.0)
    with pytest.raises(ValueError):
        LangevinConfig(epsilon=0.005, epsilon_convention="quarter")
    with pytest.raises(ValueError):
        LangevinConfig(epsilon=0.005, init="mode")


def test_data_initialisation_requires_the_mixture():
    config = LangevinConfig(epsilon=0.005, init="data", n_levels=1, steps_per_level=2)
    sampler = LangevinSampler(
        AnalyticQuadraticEnergy(), single_level(), config, seed=1, dtype=torch.float64
    )
    with pytest.raises(ValueError):
        sampler.run(4)


def test_non_finite_score_raises_instead_of_propagating():
    class Exploding:
        def score(self, x, level, create_graph=False):
            return torch.full_like(x, float("inf"))

    config = LangevinConfig(
        epsilon=0.005, init="gaussian", n_levels=1, steps_per_level=2
    )
    sampler = LangevinSampler(Exploding(), single_level(), config, seed=1, dtype=torch.float64)
    with pytest.raises(SamplingError, match="non-finite score"):
        sampler.run(4)


def test_samples_round_trip_and_feed_the_metric(tmp_path):
    config = LangevinConfig(
        epsilon=0.005, init="gaussian", extent=6.0, n_levels=2, steps_per_level=3
    )
    sampler = LangevinSampler(
        AnalyticQuadraticEnergy(tau=2.0),
        NoiseLadder(0.5, 0.01, 2),
        config,
        seed=9,
        dtype=torch.float64,
    )
    result = sampler.run(6)
    path = write_samples(tmp_path / "samples.npz", result)
    loaded = load_samples(path)
    assert loaded["final_positions"].shape == (6, 2)
    assert torch.equal(torch.as_tensor(loaded["final_positions"]), result.final)
    assert loaded["trajectory"].shape[1:] == (6, 2)
    assert loaded["snapshot_steps"][-1] == config.total_steps
    assert list(loaded["level_of_step"]) == [0, 0, 0, 1, 1, 1]
