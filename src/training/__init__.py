"""Training: denoising score matching and the training loop (Phase 6).

Contents
--------
* :mod:`src.training.score_matching` -- noise ladder, DSM target and loss, and the exact
  Gaussian-smoothed reference density/score (``p_sigma``).
* :mod:`src.training.trainer` -- seeded training loop: Adam, cosine schedule, per-step
  instrumentation, checkpointing, resume, and the objective stability checks.
* :mod:`src.training.diagnostics` -- fixed point sets and per-region score-error statistics
  against the exact oracle score.
* :mod:`src.training.protocol` -- config -> mixture/model construction (kappa rule, seeded
  initialization).

No module here defines a score: the loss is evaluated on
:meth:`src.models.base.EnergyModel.score`, i.e. ``s = -grad_x E``, which remains the single
score implementation in the project.
"""

from src.data.datasets import MixtureBatchStream, TrainingBatch, step_generator
from src.training.diagnostics import (
    diagnostic_regions,
    score_error_map,
    score_error_stats,
    score_field_report,
)
from src.training.protocol import build_mixture, build_model, model_generator, resolve_kappa
from src.training.score_matching import (
    DSM_NOISE_STREAM,
    NoiseLadder,
    dsm_loss,
    dsm_target,
    sample_dsm_noise,
    smoothed_log_prob,
    smoothed_mixture,
    smoothed_score,
)
from src.training.trainer import TrainConfig, Trainer, TrainingSummary

__all__ = [
    "DSM_NOISE_STREAM",
    "MixtureBatchStream",
    "NoiseLadder",
    "TrainConfig",
    "Trainer",
    "TrainingBatch",
    "TrainingSummary",
    "build_mixture",
    "build_model",
    "diagnostic_regions",
    "dsm_loss",
    "dsm_target",
    "model_generator",
    "resolve_kappa",
    "sample_dsm_noise",
    "score_error_map",
    "score_error_stats",
    "score_field_report",
    "smoothed_log_prob",
    "smoothed_mixture",
    "smoothed_score",
    "step_generator",
]
