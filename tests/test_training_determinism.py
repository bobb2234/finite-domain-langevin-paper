"""Determinism, resume and RNG-isolation tests for the DSM training loop.

Phase 6 brief §5: identical configuration, seed, dataset generation, initialization and
device must give identical (or quantified-as-identical-up-to-float) initial parameters, loss
trajectory, final parameters and diagnostic scores. On CPU with the same build these are
expected to be **bitwise** identical; the tests assert ``torch.equal`` and report the largest
difference if that ever stops holding.
"""

from __future__ import annotations

import torch

from src.data.datasets import MixtureBatchStream
from src.data.gaussian_mixture import GaussianMixture
from src.models.domain import Grid
from src.models.spectral_energy import SpectralEnergy
from src.training.diagnostics import diagnostic_regions
from src.training.score_matching import NoiseLadder
from src.training.trainer import TrainConfig, Trainer

F32 = torch.float32


def _mixture() -> GaussianMixture:
    centers = [[-2.0, -2.0], [-2.0, 0.0], [-2.0, 2.0], [0.0, -2.0], [0.0, 0.0],
               [0.0, 2.0], [2.0, -2.0], [2.0, 0.0], [2.0, 2.0]]
    return GaussianMixture(centers, None, sigma=0.15, dtype=F32)


def _model(seed: int = 42) -> SpectralEnergy:
    generator = torch.Generator().manual_seed(seed)
    return SpectralEnergy(
        Grid(4.0, 32),
        5,
        n_modes=6,
        rank=3,
        kappa=0.1,
        dtype=F32,
        init_scale=0.2,
        generator=generator,
    )


def _config(steps: int = 8) -> TrainConfig:
    return TrainConfig(steps=steps, batch_size=32, log_every=1, checkpoint_every=1000, probe_every=1)


def _setup(seed: int = 42, steps: int = 8):
    mixture = _mixture()
    ladder = NoiseLadder(0.5, 0.01, 5)
    model = _model(seed)
    batches = MixtureBatchStream(mixture, 32, seed)
    probe = (diagnostic_regions(mixture.to(torch.float64), 2.0)["centers"], 2)
    trainer = Trainer(model, batches, ladder, _config(steps), seed, probe=probe)
    return model, trainer


def _params(model: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def _max_abs_diff(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    return max(float((x - y).abs().max()) for x, y in zip(a, b))


def test_two_runs_with_the_same_seed_are_bitwise_identical() -> None:
    model_a, trainer_a = _setup()
    initial_a = _params(model_a)
    summary_a = trainer_a.train(write_csv=False)
    final_a = _params(model_a)

    model_b, trainer_b = _setup()
    initial_b = _params(model_b)
    summary_b = trainer_b.train(write_csv=False)
    final_b = _params(model_b)

    assert all(torch.equal(x, y) for x, y in zip(initial_a, initial_b))
    assert summary_a.loss_trajectory == summary_b.loss_trajectory
    assert summary_a.grad_norms == summary_b.grad_norms
    assert summary_a.probe_score_norms == summary_b.probe_score_norms
    max_diff = _max_abs_diff(final_a, final_b)
    assert max_diff == 0.0, f"final parameters differ by {max_diff}"
    assert all(torch.equal(x, y) for x, y in zip(final_a, final_b))


def test_different_seed_changes_initialization_and_batches() -> None:
    model_a, trainer_a = _setup(seed=42)
    model_b, trainer_b = _setup(seed=43)
    assert not all(torch.equal(x, y) for x, y in zip(_params(model_a), _params(model_b)))

    # Same step index, different base seed -> different data.
    batch_a = trainer_a.batches.batch(0).x
    batch_b = trainer_b.batches.batch(3).x
    assert not torch.equal(batch_a, batch_b)

    summary_a = trainer_a.train(write_csv=False)
    summary_b = trainer_b.train(write_csv=False)
    assert summary_a.loss_trajectory != summary_b.loss_trajectory


def test_resume_from_checkpoint_reproduces_an_uninterrupted_run_bitwise(tmp_path) -> None:
    steps, split = 8, 4

    # Uninterrupted reference.
    model_ref, trainer_ref = _setup()
    trainer_ref.train(write_csv=False)
    ref_params = _params(model_ref)

    # Interrupted: train to `split`, checkpoint, then resume in a *fresh* trainer.
    model_part, trainer_part = _setup()
    trainer_part.train(end_step=split, write_csv=False)
    path = trainer_part.save(tmp_path / "checkpoint.pt", tag="test-split")

    model_resumed, trainer_resumed = _setup()
    info = trainer_resumed.restore(path)
    assert info["step"] == split
    trainer_resumed.train(write_csv=False)

    diff = _max_abs_diff(ref_params, _params(model_resumed))
    assert diff == 0.0, f"resumed run differs from the uninterrupted one by {diff}"


def test_training_does_not_consume_the_global_torch_rng() -> None:
    _, trainer = _setup()
    torch.manual_seed(1234)
    expected = torch.randn(4)
    torch.manual_seed(1234)
    trainer.train(write_csv=False)
    assert torch.equal(torch.randn(4), expected)


def test_batches_are_a_pure_function_of_the_step_index() -> None:
    mixture = _mixture()
    stream = MixtureBatchStream(mixture, 16, seed=42)
    first = stream.batch(3).x
    stream.batch(9)  # out-of-order access must not shift anything
    stream.batch(4)
    assert torch.equal(stream.batch(3).x, first)

    # A second, independent stream object agrees too (no hidden mutable state).
    other = MixtureBatchStream(mixture, 16, seed=42)
    assert torch.equal(other.batch(3).x, first)

    # The "data" stream is not the oracle stream.
    from src.data.oracle import oracle_samples

    oracle = oracle_samples(mixture.to(torch.float64), 16, seed=42).x.to(F32)
    assert not torch.equal(oracle, first)


def test_noise_is_a_pure_function_of_the_step_index() -> None:
    from src.data.datasets import step_generator
    from src.training.score_matching import sample_dsm_noise

    ladder = NoiseLadder(0.5, 0.01, 5)
    levels_a, eps_a = sample_dsm_noise(ladder, 64, step_generator(42, "dsm_noise", 7), dim=2)
    sample_dsm_noise(ladder, 64, step_generator(42, "dsm_noise", 8), dim=2)  # intervening step
    levels_b, eps_b = sample_dsm_noise(ladder, 64, step_generator(42, "dsm_noise", 7), dim=2)
    assert (levels_a == levels_b).all()
    assert (eps_a == eps_b).all()
