# TRAINING SPECIFICATION (Phase 6)

The denoising score matching (DSM) pipeline as implemented, with the provenance of every
choice: **[A]** stated in the paper, **[C]** assumption from `ASSUMPTIONS.md`, **[B]** produced
by this implementation. Nothing here is claimed to be the paper's training procedure beyond
what is explicitly tagged **[A]**.

Companion documents: `docs/PAPER_AUDIT.md` §7/§9/§10 (what is missing), `ASSUMPTIONS.md`
A-08…A-13 (what was assumed), `docs/PHASE6_VALIDATION.md` (what was measured),
`docs/IMPLEMENTATION_DECISIONS.md` D14–D16 (new decisions taken here).

---

## 1. Required provenance audit of DSM choices

Performed by re-reading `PAPER_AUDIT.md`, `ASSUMPTIONS.md`, `IMPLEMENTATION_DECISIONS.md`,
`MATHEMATICAL_SPEC.md`, `DATA_AND_ORACLE_SPEC.md`, `PHASE4_INDEPENDENT_AUDIT.md` and
`PHASE5_VALIDATION.md` **before** writing code. Every item below was classified first; nothing
was filled in silently.

| # | DSM detail | Paper | Class | Implemented as | Where |
|---|---|---|---|---|---|
| 1 | Objective family | "Score matching [2,10]", "multi-scale score-based models [3]", caveat mentions denoising score matching | **A** (family only) | Gaussian DSM | `score_matching.dsm_loss` |
| 2 | Optimizer | Adam | **A** | `torch.optim.Adam` | `trainer.Trainer` |
| 3 | Steps | 2000 | **A** | config `training.steps` | `Trainer._train_step` |
| 4 | Batch size | 512 | **A** | config `training.batch_size` | `datasets.MixtureBatchStream` |
| 5 | Initial LR | `8e-3` | **A** | config `training.lr` | `TrainConfig.learning_rate` |
| 6 | LR schedule | cosine | **A** | cosine to `lr_min = 0` over `T = steps`, per step | `TrainConfig.learning_rate` |
| 7 | Noise law `p(sigma)` | not stated | **C** A-09 | one discrete level per example, uniform over indices | `score_matching.sample_dsm_noise` |
| 8 | Noise level values | not stated (only σ = 0.15 for score maps) | **C** A-09 | 15 geometric levels 0.5 → 0.01 | `NoiseLadder` |
| 9 | Shared with sampler levels | not stated | **C** A-09 | yes: same `NoiseLadder`, integer conditioning | `protocol.build_model` |
| 10 | Target convention | not stated | **C** A-08/A-10 | `t = -z/sigma` (standardised noise) | `score_matching.dsm_target` |
| 11 | Loss reduction | not stated | **C** A-11 | mean over batch **and** coordinates | `dsm_loss(reduction="mean")` |
| 12 | `sigma^2` weighting | not stated | **C** A-11 | none | — |
| 13 | Adam betas / eps | not stated (defaults presumed) | **C** A-13 | (0.9, 0.999), 1e-8 | `TrainConfig` |
| 14 | Weight decay | not stated | **C** A-13 | 0.0 | `TrainConfig` |
| 15 | Gradient clipping | not stated | **C** A-13 | off; gradient norm logged every step | `TrainConfig.grad_clip` |
| 16 | Warmup | not stated | **C** A-13 | none | — |
| 17 | Data normalisation | not stated | **C** A-12 | none (raw coordinates) | `MixtureBatchStream` |
| 18 | Dataset / resampling | not stated | **C** A-12 | infinite stream, fresh 512 per step, no split | `MixtureBatchStream` |
| 19 | Precision | not stated | **C** A-21 | float32 training, float64 validation | `project.dtype` |
| 20 | Initialisation | not stated | **C** D13 | `W ~ N(0, 1/width)`, `b = 0`, seeded via `model_init` | `SpectralEnergy`, `protocol.model_generator` |
| 21 | Score head | not stated | **C** A-03 | scalar energy, `s = -grad_x E`, autograd | `models/base.py` |

**Inferred (class I) and used here:** none. The only inferred quantity in the project (spacing
`L/(N−1)`) belongs to the basis, not to DSM.

**Discrepancies found during this audit (reported, not silently resolved):**

1. `PAPER_AUDIT.md` row 17 says the assumption is "log-uniform over the 15 evaluation σs",
   while `ASSUMPTIONS.md` A-09 says "uniform over levels". For a geometric ladder these are the
   same statement after discretisation — see D14. The code implements the discrete draw, which
   satisfies both readings.
2. `ASSUMPTIONS.md` A-09 states that σ = 0.15 "falls between levels 6 and 7" and that "level 8
   ≈ 0.077". Both parentheticals are off: with the stated formula σ_k = 0.5·(0.01/0.5)^{(k−1)/14},
   σ_5 = 0.163512, σ_6 = 0.123650, σ_7 = 0.093506, σ_8 = 0.070711 (values read back from the
   diagnostic run's stored ladder; the formula reproduces them to 0.0 absolute), and
   |σ_5 − 0.15| < |σ_6 − 0.15|. The **formula** is unchanged and is what the code implements; the
   descriptive parentheticals in A-09 are wrong, and the nearest level to 0.15 is index 4 (paper
   level 5). This is a documentation defect left in place and flagged rather than edited,
   consistent with how stale `PAPER_AUDIT.md` rows 27/41 were handled after Phase 5.
3. `PAPER_AUDIT.md` rows 27/41 (pitch 1.0, unit covariance, `r_hit = 0.35`) are still the stale
   pre-Phase-5 readings. They are not used by anything in Phase 6; A-14 remains unresolved.

---

## 2. Exact target equation implemented

Definitions: data ``x ~ p_data``, standardised noise ``z ~ N(0, I)``, level index
``k ~ Uniform{0..14}``, ``sigma_k`` from the ladder, perturbed sample ``x~ = x + sigma_k z``,
model score ``s_theta(x, k) = -grad_x E_theta(x, k)``.

```
t(x~, z, k) = -z / sigma_k                      (= -(x~ - x)/sigma_k^2)
L(theta)    = (1/(B·D)) · Σ_{i=1..B} Σ_{d=1..D} [ s_theta(x~_i, k_i)_d - t_i,d ]^2
```

``t`` is ``grad_{x~} log N(x~ | x, sigma_k^2 I)``, whose conditional expectation given ``x~``
is ``grad log p_{sigma_k}(x~)``: the DSM population minimiser.

**Sign and scale are verified analytically, not by observing a decreasing loss.**
`tests/test_dsm_target.py` fits the scalar family ``s_a(x~) = a x~`` to the DSM objective for
``p = N(0,1)`` and recovers ``a* = -1/(1+sigma^2)`` (the true smoothed score coefficient) within
4 Monte-Carlo standard errors, and checks the minimum value against the closed form
``1/(sigma^2 (1 + sigma^2))``. It also shows that the flipped sign ``+1/(1+sigma^2)`` has a
**higher** loss than predicting zero score, which is why loss decay alone cannot detect a sign
error.

**One score, one implementation.** The loss consumes ``EnergyModel.score`` and nothing else;
`tests/test_dsm_target.py::test_dsm_loss_gradient_flows_through_the_canonical_model_score`
reconstructs the score independently from ``energy`` and asserts the loss is *bitwise* the same
function of it.

---

## 3. Noise convention

| Property | Value |
|---|---|
| Noise distribution | ``z ~ N(0, I)``, isotropic Gaussian |
| Noise level | ``sigma_k`` from 15 geometric levels, ``sigma_1 = 0.5`` … ``sigma_15 = 0.01`` |
| Per example or global? | **per example**: each of the 512 samples has its own level and its own ``z`` |
| Level distribution | uniform over the 15 indices (D14) |
| Target sign | ``t = -z/sigma_k``, pointing from the noisy sample back toward the data |
| Scaling | ``1/sigma_k`` on the standardised noise (equivalently ``1/sigma_k^2`` on the displacement) |
| Reduction | mean over batch and both coordinates |
| `sigma^2` weighting | none |
| Detaching | none inside the loss: gradients flow through ``score`` to the energy parameters. The RBF max-shift inside the interpolator is detached, but it is an exact algebraic constant (a common factor of the normalised weights), so no gradient is lost (D4/A-06). The probe and diagnostic evaluations detach only their *output*. |

---

## 4. Optimizer, schedule, batching, step counting

```
Adam(lr_t, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
lr_t = 0.5 · lr · (1 + cos(pi · t / T)),  lr = 8e-3, T = 2000, t = 0..T-1
```

* ``lr`` is set on the parameter group before each step from the absolute step index, so a
  resumed run continues the same schedule.
* Step counting is absolute and 0-based: ``self.step`` is the number of completed optimizer
  updates; ``train(end_step)`` runs to exactly ``end_step``.
* Batch handling: `MixtureBatchStream.batch(step)` returns a fresh i.i.d. batch; there are no
  epochs, so "step" and "batch" are the same index.
* Adam state is checkpointed, so resume restores the moment estimates (required for bitwise
  identity — verified).

---

## 5. Data stream and RNG policy

| Stream | Consumer | Derivation |
|---|---|---|
| `data` | training batches | `SeedSequence([seed_for(seed,"data"), step, 0])` |
| `dsm_noise` | level indices and Gaussian noise | `SeedSequence([seed_for(seed,"dsm_noise"), step, 0])` |
| `model_init` | parameter initialisation | `seed_for(seed,"model_init")` into `torch.Generator` |
| `oracle` | evaluation samples | unchanged (Phase 5) |
| `langevin` | sampler noise | untouched in Phase 6 |

Consequences (D15): a step is reproducible from its index alone; logging a probe cannot shift
any draw; resume needs no RNG state; different streams cannot perturb one another. The training
loop never reads or writes the global torch/NumPy/Python RNG
(`tests/test_training_determinism.py::test_training_does_not_consume_the_global_torch_rng`).

---

## 6. Instrumentation

At every ``log_every`` steps (diagnostic: 10) the loop records, to ``loss.csv`` and to memory:

| Column | Definition |
|---|---|
| `step` | absolute step index |
| `lr` | learning rate actually used |
| `dsm_loss` | the DSM loss of that step (there is no separate data term: the objective is pure DSM) |
| `grad_norm` | global L2 norm of all parameter gradients, after backward, before any clipping |
| `param_norm` | L2 norm of all parameters after the update |
| `probe_score_norm` | mean ``||s_theta||_2`` over a **fixed** diagnostic batch (the 45 mode-centre points at the level nearest σ = 0.15), no RNG, no gradient retained |
| `elapsed_s` | wall time since the CSV was opened |

The full per-step loss/gradient/parameter series is also kept in memory and written into
``metrics.json`` (2000 values each) so figures do not depend on the CSV.

---

## 7. Objective stability checks

Thresholds are fixed in advance (`src/training/trainer.py`, module docstring) and recorded with
each run; they are not adjusted after seeing a result.

| Check | Rule | On violation |
|---|---|---|
| `nonfinite` | all losses/gradients/parameter norms finite | raises if `training.nan_guard` (default), else records `passed: false` |
| `grad_explosion` | `max grad_norm <= 1000 × grad_norm` of the first step | recorded |
| `param_explosion` | `max param_norm <= 10 ×` the norm before the first update | recorded |
| `pathological_loss` | `max loss after step 0 <= 100 ×` the first-step loss | recorded |
| `silent_zero_grad` | no trainable parameter has a `None` or exactly-zero gradient | recorded |

Each check has a test that it can actually fail: a dead-branch model (parameter multiplied by
0) trips `silent_zero_grad`, and a model whose NaN reaches the gradient trips `nonfinite` with
and without the guard (`tests/test_training_stability.py`).

---

## 8. Capacity accounting

The trainable count is measured (`utils/counting.count_parameters`) and compared with the
paper's 818 only for display, through `capacity_check(..., tolerance=0.05)`:

```
spectral (S1, M=30, R=24): 1800 parameters vs target 818 (+120.0%) -> NOT MATCHED
```

The architecture is **not** altered to reach 818, no "capacity-matched" claim is made, and the
configuration that would match (803 params, `capacity_matched`) is not used here. The 818 issue
remains open (A-01; audit §2/§16).

---

## 9. Diagnostic score-field comparison

Fixed point sets, built by rule from the mixture (no RNG), with ``L = 6``:

| Region | Rule | Points |
|---|---|---|
| `centers` | each mode centre, plus ±σ_data/2 along each axis | 45 |
| `between_modes` | midpoints of every pair of distinct centres, de-duplicated | 21 |
| `near_boundary` | ``|x| = L/2`` at the lattice coordinates inside the grid | 12 |
| `outside` | ``L/2 + {0.5, 1, 2}`` on those coordinates, plus corner directions | 48 |
| `low_density` | plaquette centres (equidistant from four modes) | 4 |

Statistics per region, per level: ``mae`` (mean of ``||Delta||_2``), ``mae_componentwise``,
``rmse``, ``max_abs``, ``max_componentwise``, ``mean_ref_norm``, ``mean_pred_norm``, mean cosine
similarity, and relative error over points with ``||s_ref|| >= 1e-3`` (the excluded count is
reported). Two references: the smoothed score at the level's own σ (the DSM population target)
and the unsmoothed oracle score (D16).

**A property the reader must know when interpreting these numbers.** Every pairwise midpoint of
a symmetric lattice is a symmetry centre, so the *exact* score there is zero (to rounding) and
at the plaquette centres too. In those regions the reference norm is ``~0``, hence relative
error is undefined (reported as `null`) and cosine similarity is meaningless; MAE against zero
is the whole story. This is a property of the task, not of the metric.

---

## 10. Reproducibility bookkeeping

Each run directory (`results/runs/<experiment>/<run_id>/`) contains:

```
config_resolved.yaml   fully composed config (base + phase6 overlay + overrides)
env.json               torch/numpy/scipy versions, device, GPU inventory, precision policy,
                       seeding report, git commit/dirty flag (or why unavailable)
metadata.json          phase, purpose, config hash, assumptions in force, decision versions,
                       creation time, repository and device snapshot
status.json            created / running / complete / failed, with step and final loss
loss.csv               per-log-interval instrumentation (section 6)
metrics.json           full per-step series, stability checks, capacity record, diagnostics
checkpoint.pt          periodic checkpoint (step, model state, optimizer state, metadata)
checkpoint_final.pt    final checkpoint
```

`run_id` embeds experiment, seed, `L`, kappa mode, step count and a UTC timestamp; directory
creation is `exist_ok=False`, so a run never overwrites another.

---

## 11. Deliberately not implemented (Phase 6 scope)

| Not implemented | Why |
|---|---|
| Any reference/hit-rate metric | A-14 still unresolved; forbidden in this phase |
| Langevin sampling of the model | Phase 8 (or later), explicitly excluded |
| `L`, `epsilon` or seed sweeps | explicitly excluded; one seed, one `L` |
| Continuous-σ noise conditioning | the model is conditioned on an integer level |
| `sigma^2`-weighted DSM | no evidence in the paper (A-11) |
| EMA of weights, warmup, gradient clipping on by default | not stated by the paper (A-13) |
| Test-set / validation split | the data distribution is analytic (A-12) |
