"""Gate G3 (RBF normalization) and the numerical facts behind the saturation argument.

Tested regions, as required by the brief: domain centre, interior, near the boundary,
exactly at the boundary, and outside the boundary (0.1 kappa, 1 kappa, 5 kappa, 40 kappa,
50 kappa beyond the edge).

The paper's argument needs the *interpolant* to stay finite far outside the grid, because
that is where gradients are claimed to vanish. Beyond ~39 kappa in float64 the naive
weighted average underflows to 0/0, so the implementation uses an algebraically identical
max-shift; :func:`test_naive_form_would_underflow` demonstrates the difference rather than
asserting it.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.models.domain import Grid
from src.models.rbf_interpolation import NormalizedRBFInterpolator, partition_of_unity_error

F64 = torch.float64
L, N, KAPPA = 4.0, 64, 0.1


@pytest.fixture()
def interp() -> NormalizedRBFInterpolator:
    nodes = Grid(extent=L, n_nodes=N).nodes(dtype=F64)
    return NormalizedRBFInterpolator(nodes, kappa=KAPPA)


def _points() -> dict[str, torch.Tensor]:
    half = L / 2
    return {
        "centre": torch.tensor([0.0], dtype=F64),
        "interior": torch.tensor([-1.0, 0.7, 1.2], dtype=F64),
        "near_boundary": torch.tensor([half - 1e-3, -(half - 1e-3)], dtype=F64),
        "at_boundary": torch.tensor([half, -half], dtype=F64),
        "outside_0p1k": torch.tensor([half + 0.1 * KAPPA], dtype=F64),
        "outside_1k": torch.tensor([half + KAPPA], dtype=F64),
        "outside_5k": torch.tensor([half + 5 * KAPPA], dtype=F64),
        "outside_40k": torch.tensor([half + 40 * KAPPA], dtype=F64),
        "outside_50k": torch.tensor([half + 50 * KAPPA], dtype=F64),
    }


def test_g3_rows_sum_to_one_everywhere(interp: NormalizedRBFInterpolator) -> None:
    for label, x in _points().items():
        err = partition_of_unity_error(interp, x)
        assert err < 1e-12, f"G3 failed at {label}: |sum w - 1| = {err:.3e}"


def test_g3_weights_are_non_negative_and_finite(interp: NormalizedRBFInterpolator) -> None:
    for label, x in _points().items():
        w = interp.weights(x)
        assert torch.isfinite(w).all(), f"non-finite weights at {label}"
        assert (w >= 0).all(), f"negative weights at {label}"


def test_g3_all_weights_underflow_without_the_shift() -> None:
    """Justifies the max-shift: the naive form degenerates to 0/0 far outside."""
    nodes = Grid(extent=L, n_nodes=N).nodes(dtype=F64)
    x = torch.tensor([L / 2 + 50 * KAPPA], dtype=F64)
    naive = torch.exp(-((x.unsqueeze(-1) - nodes) ** 2) / (2 * KAPPA**2))
    assert float(naive.sum()) == 0.0, "expected underflow of the unshifted weights"
    assert bool(torch.isnan(naive / naive.sum()).all()), "naive form should be 0/0"

    shifted = NormalizedRBFInterpolator(nodes, kappa=KAPPA).weights(x)
    assert torch.isfinite(shifted).all()


def test_g3_smoothing_scale_is_reported_not_assumed() -> None:
    """With kappa ~ 1.6 * spacing the normalized RBF is a smoother, not an interpolant.

    At kappa = 0.1 (spacing 0.0635) the weight on a neighbour node is exp(-s^2/(2k^2)) ~ 0.82,
    so evaluating at a node returns a local average; only as kappa/spacing -> 0 does the node
    value get reproduced. This is recorded because it changes how 'tabulated basis' should be
    read (docs/MATHEMATICAL_SPEC.md section 3).
    """
    nodes = Grid(extent=L, n_nodes=N).nodes(dtype=F64)
    values = torch.cos(nodes)
    errors = {}
    for kappa in (0.1, 0.05, 0.01):
        interp = NormalizedRBFInterpolator(nodes, kappa=kappa)
        errors[kappa] = float((interp.interpolate(nodes.clone(), values) - values).abs().max())
    assert errors[0.1] < 0.1  # smoothed but recognisably the same function
    assert errors[0.01] < 1e-8  # delta limit reached
    assert errors[0.1] > 100 * errors[0.01]  # smoothing shrinks with kappa


def test_g3_far_field_limit_is_the_nearest_node_value(interp: NormalizedRBFInterpolator) -> None:
    rng = torch.Generator().manual_seed(1)
    values = torch.randn(interp.nodes.numel(), generator=rng, dtype=F64)
    x = torch.tensor([L / 2 + 50 * KAPPA, -(L / 2 + 50 * KAPPA)], dtype=F64)
    out = interp.interpolate(x, values)
    assert torch.allclose(out, torch.stack([values[-1], values[0]]), atol=1e-10)


def test_g3_saturation_drives_the_derivative_to_zero() -> None:
    """The gradient magnitude must fall monotonically with distance beyond the edge."""
    nodes = Grid(extent=L, n_nodes=N).nodes(dtype=F64)
    interp = NormalizedRBFInterpolator(nodes, kappa=KAPPA)
    values = torch.cos(nodes)  # arbitrary smooth data
    d = torch.tensor([0.0, 0.5, 1.0, 2.0, 4.0, 8.0], dtype=F64)
    x = (L / 2 + d).requires_grad_(True)
    out = interp.interpolate(x, values)
    (grad,) = torch.autograd.grad(out.sum(), x)
    mags = grad.detach().abs()
    assert bool((mags.diff() < 0).all()), f"gradient not strictly decreasing: {mags}"
    assert float(mags[-1]) < 1e-6 * float(mags[0])


def test_lambda_kernel_variant_normalizes_too() -> None:
    nodes = Grid(extent=L, n_nodes=N).nodes(dtype=F64)
    interp = NormalizedRBFInterpolator(nodes, kappa=KAPPA, kernel="laplace")
    for label, x in _points().items():
        assert partition_of_unity_error(interp, x) < 1e-12, f"laplace kernel failed at {label}"


def test_invalid_kernel_and_kappa_rejected() -> None:
    nodes = Grid(extent=1.0, n_nodes=8).nodes(dtype=F64)
    with pytest.raises(ValueError, match="kernel"):
        NormalizedRBFInterpolator(nodes, kappa=0.1, kernel="multiquadric")
    with pytest.raises(ValueError, match="kappa"):
        NormalizedRBFInterpolator(nodes, kappa=0.0)


def test_polynomial_augmentation_is_refused_not_guessed() -> None:
    """A-06: the paper's 'explicit polynomial terms' are unspecified, so we refuse them."""
    nodes = Grid(extent=1.0, n_nodes=8).nodes(dtype=F64)
    with pytest.raises(NotImplementedError, match="Polynomial augmentation"):
        NormalizedRBFInterpolator(nodes, kappa=0.1, poly_degree=1)


def test_gaussian_decay_prediction_matches_measured_slope() -> None:
    """For a Gaussian kernel the two-node limit predicts rate spacing/kappa^2.

    Fitted over d in [0.5, 3]; beyond ~5 kappa the ratios fall below float64 resolution and
    the measured slope is dominated by rounding, so the window is stated, not optimised.
    """
    nodes = Grid(extent=L, n_nodes=N).nodes(dtype=F64)
    interp = NormalizedRBFInterpolator(nodes, kappa=KAPPA)
    values = torch.cos(nodes)
    d = torch.linspace(0.5, 3.0, 40, dtype=F64)
    x = (L / 2 + d).requires_grad_(True)
    out = interp.interpolate(x, values)
    (grad,) = torch.autograd.grad(out.sum(), x)

    y = torch.log(grad.detach().abs())
    design = torch.stack([d.detach(), torch.ones_like(d)], dim=1)
    slope = float(torch.linalg.lstsq(design, y.reshape(-1, 1)).solution[0])
    predicted = -Grid(extent=L, n_nodes=N).spacing / KAPPA**2
    assert abs(slope - predicted) / abs(predicted) < 0.05, (
        f"measured log-slope {slope:.3f} vs predicted {predicted:.3f}"
    )
