"""Gate G8: identical seeds and configuration give identical numeric results on CPU.

Scope and honesty
-----------------
This gate establishes *in-process and cross-instance* reproducibility on CPU for the
mathematical core: parameter initialisation from a seeded generator, and energies/scores
from two independently constructed models. It does not establish bitwise reproducibility
across machines, dtypes or devices. Known sources of residual nondeterminism are recorded
in docs/PHASE4_VALIDATION.md: float32 reduction order in ``matmul``/``einsum`` on
multi-threaded CPU, autograd engine thread scheduling, and any future CUDA kernels.
"""

from __future__ import annotations

import torch

from src.models.domain import Grid
from src.models.laplacian_basis import LaplacianBasis
from src.models.mlp_energy import MLPEnergy
from src.models.spectral_energy import SpectralEnergy

L, N, K = 4.0, 64, 15


def _build(seed: int, dtype: torch.dtype = torch.float64) -> SpectralEnergy:
    generator = torch.Generator().manual_seed(seed)
    return SpectralEnergy(
        grid=Grid(extent=L, n_nodes=N),
        n_levels=K,
        dtype=dtype,
        init_scale=0.1,
        generator=generator,
    )


def test_same_generator_seed_gives_identical_parameters() -> None:
    a, b = _build(7), _build(7)
    assert a.param_count() == b.param_count()
    for (name_a, pa), (name_b, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert name_a == name_b
        assert torch.equal(pa, pb), f"parameter {name_a} differs between identical seeds"


def test_different_generator_seed_gives_different_parameters() -> None:
    a, b = _build(7), _build(8)
    diffs = [
        not torch.equal(pa, pb)
        for pa, pb in zip(a.parameters(), b.parameters())
    ]
    assert any(diffs), "different seeds produced identical parameters"


def test_same_inputs_give_bitwise_identical_outputs(float64_or_skip=None) -> None:
    model = _build(3)
    x = torch.linspace(-2.0, 2.0, 20, dtype=torch.float64).reshape(10, 2)
    lvl = torch.arange(10) % K
    e1, e2 = model.energy(x, lvl), model.energy(x, lvl)
    s1, s2 = model.score(x, lvl), model.score(x, lvl)
    assert torch.equal(e1, e2)
    assert torch.equal(s1, s2)


def test_basis_and_table_are_deterministic() -> None:
    basis = LaplacianBasis(Grid(L, N), n_modes=30)
    assert torch.equal(basis.table(dtype=torch.float64), basis.table(dtype=torch.float64))
    assert torch.equal(basis.eigenvalues(dtype=torch.float64), basis.eigenvalues(dtype=torch.float64))


def test_global_seed_path_is_reproducible() -> None:
    """The seed path used by experiments (torch.manual_seed) also reproduces the model."""
    torch.manual_seed(11)
    a = SpectralEnergy(Grid(L, N), K, dtype=torch.float64, init_scale=0.1)
    torch.manual_seed(11)
    b = SpectralEnergy(Grid(L, N), K, dtype=torch.float64, init_scale=0.1)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_mlp_uses_one_initialization_distribution_for_both_call_paths() -> None:
    """Decision D13: seeded and global-RNG construction draw the same N(0, 1/sqrt(width))."""
    torch.manual_seed(5)
    unseeded = MLPEnergy(n_levels=K, width=19, depth=3, dtype=torch.float64)
    generator = torch.Generator().manual_seed(5)
    seeded = MLPEnergy(n_levels=K, width=19, depth=3, dtype=torch.float64, generator=generator)
    for (name_a, pa), (name_b, pb) in zip(unseeded.named_parameters(), seeded.named_parameters()):
        assert name_a == name_b
        assert torch.equal(pa, pb), f"MLP parameter {name_a} differs between call paths"


def test_mlp_initialization_is_the_documented_normal() -> None:
    """Replay the weights from a fresh generator; fails if PyTorch's default init returns."""
    scale = 1.0 / 19**0.5
    model = MLPEnergy(
        n_levels=K, width=19, depth=3, dtype=torch.float64,
        generator=torch.Generator().manual_seed(11),
    )
    replay = torch.Generator().manual_seed(11)
    shapes = [(19, 3), (19, 19), (19, 19), (1, 19)]
    for (rows, cols), module in zip(shapes, [m for m in model.net if isinstance(m, torch.nn.Linear)]):
        expected = torch.empty(rows, cols, dtype=torch.float64).normal_(0.0, scale, generator=replay)
        assert torch.equal(module.weight, expected)
        if module.bias is None:
            # Only the output layer has no bias: it would be a gauge constant, invisible to
            # s = -grad E (docs/PHASE8_DEFECT_BASELINES.md).
            assert rows == 1
        else:
            assert torch.count_nonzero(module.bias) == 0


def test_float32_reproducibility_within_process() -> None:
    model = _build(5, dtype=torch.float32)
    x = torch.randn(64, 2)
    lvl = torch.zeros(64, dtype=torch.long)
    e1 = model.energy(x, lvl)
    e2 = model.energy(x, lvl)
    assert torch.equal(e1, e2)


def test_moving_a_model_between_dtypes_preserves_finite_outputs() -> None:
    """A documented (not bitwise) equivalence: float32 and float64 agree to ~1e-5 relative."""
    model64 = _build(9, dtype=torch.float64)
    model32 = _build(9, dtype=torch.float64).to(torch.float32)
    x = torch.linspace(-1.5, 1.5, 24, dtype=torch.float64).reshape(12, 2)
    lvl = torch.zeros(12, dtype=torch.long)
    e64 = model64.energy(x, lvl).detach()
    e32 = model32.energy(x.to(torch.float32), lvl).detach().to(torch.float64)
    rel = (e64 - e32).abs() / e64.abs().clamp_min(1e-6)
    assert float(rel.max()) < 1e-4
