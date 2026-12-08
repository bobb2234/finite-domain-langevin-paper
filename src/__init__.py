"""Independent reimplementation of the spectral domain-extent study.

Package layout mirrors the task brief:

    src/utils/      device selection, seeding, environment capture, logging, checkpointing
    src/data/       Gaussian mixtures, dataset streams, oracle sampler support
    src/models/     Laplacian basis, RBF interpolation, spectral / RFF / MLP energies
    src/training/   score matching, trainer
    src/sampling/   Langevin, oracle sampler
    src/metrics/    hit rate, escape, score-error maps

Nothing in this package reads the paper's reported numbers; those live in ``docs/``.
"""

__version__ = "0.1.0"
