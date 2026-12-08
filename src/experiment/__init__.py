"""Phase 8 experiment machinery: frozen matrix, execution, validation and analysis.

The module contains no scientific choice of its own. Every number comes from
``configs/phase8.yaml`` (which inherits ``configs/base.yaml``) and is documented in
``docs/PHASE8_PROTOCOL.md``.
"""

from src.experiment.phase8 import (  # noqa: F401
    PAPER_REFERENCE,
    RunSpec,
    analyse,
    evaluate_one,
    matrix,
    oracle_specs,
    preflight,
    protocol_hash,
    run_config,
    run_oracle,
    spec_hashes,
    train_one,
    validate_block,
)

__all__ = [
    "PAPER_REFERENCE",
    "RunSpec",
    "analyse",
    "evaluate_one",
    "matrix",
    "oracle_specs",
    "preflight",
    "protocol_hash",
    "run_config",
    "run_oracle",
    "spec_hashes",
    "train_one",
    "validate_block",
]
