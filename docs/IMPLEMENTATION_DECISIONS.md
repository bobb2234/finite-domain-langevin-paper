# IMPLEMENTATION DECISIONS

Engineering and methodological decisions made *by this reimplementation*, with the reasoning
behind each. Assumptions about missing paper details live in `ASSUMPTIONS.md` (A-xx) and are
cross-referenced here. Nothing in this file is attributed to the paper.

---

## D1 — Provenance discipline

Every produced artifact carries a provenance tag:

| Tag | Meaning | Where |
|---|---|---|
| **A** | value transmitted from the PDF | `docs/REPORTED_RESULTS.md`, `configs/*.yaml` comments |
| **B** | value produced by this implementation | `results/**`, `figures/**` |
| **C** | assumption / candidate formulation | `ASSUMPTIONS.md`, `configs/*.yaml` comments |

Rules enforced in code: (i) no paper number appears as a constant anywhere in `src/`; (ii) reported
paper values live only in `docs/` (and in the explicitly named `paper_reference` block of the
statistical-analysis step, used only for side-by-side display, never as an input to a metric);
(iii) every figure is generated from a saved results file, never from literals.

A test (`tests/test_provenance.py`, Phase 3) greps `src/` for the paper's magical numbers
(0.271, 0.517, 0.501, 0.818) and fails if they appear in computational code.

---

## D2 — Repository layout and module boundaries

As specified by the task brief, with these added modules:

- `src/utils/counting.py` — programmatic parameter counting (needed by A-01/A-19).
- `src/metrics/extraction.py` — pulls final particle positions from stored trajectories so metric
  definitions can be re-applied retrospectively (needed by A-14's sensitivity check).
- `src/utils/env.py` — captures environment/GPU/precision metadata for every run.

Dependency direction is strictly one-way: `utils → data/models/sampling/metrics → training →
scripts`. No script imports another script; all reusable logic lives in `src/`.

---

## D3 — Model interface

All energy models implement one protocol:

```python
class EnergyModel(Protocol):
    def energy(self, x: Tensor, level: Tensor) -> Tensor:   # (B,2), (B,) -> (B,)
    def score(self, x: Tensor, level: Tensor) -> Tensor:    # = -grad_x energy  (B,2)
    def param_count(self) -> int
```

`score` is implemented once, generically, via `torch.autograd.grad(..., create_graph=False)` in
`src/models/base.py`, so the sign convention `s = −∇E` is defined in exactly one place (A-03).
Spectral/RFF/MLP models differ only in `energy`. This makes the "does this architecture have the
same saturation pathology?" question answerable without duplicated code.

---

## D4 — Basis construction is precomputed, differentiable, and cached

The 1-D interpolation operator `W ∈ R^{N_query × 64}` (normalized RBF weights) is built once per
`L`/`κ` and cached; the interpolated 1-D modes at a batch of queries are then `U = W @ U_grid`,
which keeps autograd honest (the gradient flows through `W`, whose entries depend on `x`) and makes
the per-step cost a small matmul rather than an `N_query × 64` broadcast. Because `W` depends on
`x`, it must be rebuilt per batch but is differentiable by construction. Grid tabulation
`U_grid ∈ R^{64 × M}` is fixed (analytic cosine modes, float64, cast to the run dtype once).

---

## D5 — Parameter matching is measured, not asserted

`M=30, R=24` are taken from the paper, but the resulting model has **1800** measured parameters,
not 818 (A-01). Therefore:
- every table of results prints the **measured** parameter count next to the model name;
- two alternative capacity modes exist behind `model.capacity_mode`: `dense` (915 params) and
  `capacity_matched` (803 params, −1.8 % vs 818, which satisfies the 5 % rule);
- any claim of "matched capacity" is forbidden in generated text unless the measured counts are
  within 5%, and a warning is emitted by `scripts/05_baselines.py` if they are not.

---

## D6 — Numerical policy

- float64 for: basis orthonormality, eigenvalue ordering, RBF gradient checks, exact-score
  comparisons, Langevin stationary-variance test.
- float32 for: training and sampling (primary experiments).
- No mixed precision. The brief forbids assuming a benefit; with a 4 GB GPU and a model this small
  it is irrelevant, and it would compromise the ε-sensitivity work. Any future use must be
  benchmarked first and reported.
- `NaN`/`Inf` guard: every loss and gradient is checked; a non-finite value raises and marks the
  run `status: failed` rather than producing a silently bad metric.

---

## D7 — Determinism

One seed drives everything, derived by `numpy.random.SeedSequence(seed).spawn()` into four
independent streams: `data`, `model_init`, `dsm_noise`, `langevin`. This means "same seed ⇒ same
result" even if a different number of DSM batches is drawn, which matters for resuming.

`torch.use_deterministic_algorithms(True)` is attempted; if an op in use raises, the run records
which op forced the fallback in `env.json` instead of failing silently. CUDA runs additionally set
`CUBLAS_WORKSPACE_CONFIG`. Nondeterministic-but-harmless ops (atomic reductions) are noted.

---

## D8 — Statistics pipeline

Verified against the paper's own Appendix A (audit §18), so the definitions are pinned:

- per-run statistic → per-seed value → mean, sample SD (`ddof = 1`), 95% CI;
- paired comparisons paired **by seed**, `scipy.stats.wilcoxon(..., alternative="two-sided")`,
  exact or `auto` method, ties reported;
- Holm–Bonferroni across the **predefined** family only (the three primary L-comparisons), with
  raw and adjusted p-values both printed;
- effect size: Cohen's `d_z` for paired designs (our addition — the paper reports no statistic);
- small-n (5-seed) tables are explicitly marked descriptive and the pipeline refuses to emit
  "significant" language for them (a `descriptive_only: true` flag suppresses p-values).

No significance is ever inferred from SD-bar overlap.

---

## D9 — Run management

`run_id = "{experiment}__{slug}__L{L}__kappa{k}__eps{e}__seed{s}__{utc_timestamp}"`, created with
`os.makedirs(..., exist_ok=False)`. Collisions raise instead of overwriting (the brief's rule: no
silent overwrite of earlier results). Each run directory contains `config_resolved.yaml`,
`env.json`, `metrics.json`, `langevin_samples.npz` (final + subsampled trajectory),
`loss.csv`, `checkpoint.pt`, `status.json`. `--resume` skips runs whose `status.json` says
`complete` and resumes from the last checkpoint otherwise.

---

## D10 — Validation gates (hard stops)

No experiment launches unless all gates pass; each gate writes a JSON artifact under
`results/validation/` and is re-checked by the experiment scripts.

| Gate | Test | Tolerance |
|---|---|---|
| G1 basis orthonormality (discrete) | `max|⟨u_i,u_j⟩_discrete − δ_ij|` on the 64-node grid with the trapezoid rule | < 1e-10 (float64) |
| G2 eigenvalue ordering / analytic match | compare `−u''` finite-difference eigenvalues to `(mπ/L)²` | rel. err < 1e-8 |
| G3 RBF normalization | `Σ_j w_j(x)` partition-of-unity holds exactly where expected; no NaN for `|x|` up to `50κ` beyond the edge | exact / no NaN |
| G4 RBF autograd vs finite differences | interior, edge, and 3κ-outside points | rel. err < 1e-6 (float64) |
| G5 energy/score finiteness | energies and scores finite over `[−2L, 2L]²` | no NaN/Inf |
| G6 mixture score vs finite differences of `log p` | analytic score `∇log p` | rel. err < 1e-6 |
| G7 Langevin stationary variance | Gaussian target, analytic score, `ε = 1e-4`, 2e6 steps | empirical var within 2% of theory |
| G8 saturation-rate measurement | fitted decay of `‖∂_x û‖` beyond the edge | report value + R², no pass/fail (A-04) |

If any of G1–G7 fails, the pipeline stops before Phase 6 experiments and reports the failure —
per the brief's rule "do not proceed to large experiments while mathematical validation fails".

**Renumbering note (Phase 4).** The Phase 4 brief defines a different G1–G8: its G5 (domain and
spacing consistency), G6 (parameter accounting) and G8 (reproducibility) are new, and its G7 is
this table's G5. The definitions were written down before implementation in
`docs/PHASE4_VALIDATION.md` §0, together with the mapping to this table. This table's G6/G7/G8
remain the project's gates for Phases 5 and 7 (mixture score, Langevin stationarity, saturation
measurement).

---

## D12 — Device policy (decided: CPU now, device-agnostic always)

Decision: keep the existing CPU-only PyTorch build; do **not** install CUDA packages.
Consequences implemented in Phase 3:

1. `src/utils/device.py` is the **only** module that may construct or name a device.
   `select_device(preference)` maps `auto` → CUDA if `torch.cuda.is_available()` else CPU,
   honours `cpu`, and raises `DeviceError` with an actionable message for a CUDA request that
   cannot be satisfied. `tests/test_device_policy.py` scans `src/` and fails on any
   `torch.device("cpu")`, `.to("cuda")`, `.cuda()` etc. outside that module.
2. Every model/experiment receives a `DeviceSpec`; nothing hardcodes a device.
3. `build_env_record()` writes the resolved device, GPU inventory, torch/CUDA versions and
   precision policy into each run's `env.json`.
4. CPU and CUDA RNG handling are separate functions (`seed_cpu`, `seed_cuda`), both called by
   `set_global_seeds`, whose report (stream seeds, cuDNN flags, determinism state) is stored in
   the run metadata.
5. `scripts/bench_device.py` measures three project-shaped workloads on every usable device and
   writes `results/validation/device_benchmark.json`; with one device it reports CPU only rather
   than inventing a comparison.

Measured CPU cost per run is ~8 s, so the sweep budget is minutes and the decision costs nothing
scientifically.

---

## D13 — MLP initialization: one distribution, both call paths (decided in Phase 5)

**Decision: project-default deterministic initialization with a single distribution.**

Every `nn.Linear` in `MLPEnergy` is initialized as

```
W ~ N(0, 1/width)   (std = 1/sqrt(19) = 0.2294 for the paper's width)
b = 0
```

drawn from the supplied `torch.Generator` when one is given, and from the global torch RNG
otherwise. There is no second path, no PyTorch-default fallback, and no mode flag.

**Why this policy rather than "paper-faithful".** The paper states nothing about
initialization (audit §15: “Not stated: … initialization”), so there is no evidence to be
faithful to. Inventing a paper-faithful choice would be a fabrication; PyTorch's default
would silently make the baseline a different distribution from the spectral and RFF models.

**What was wrong before.** Phase 4's audit (E-2) found the generator path used the explicit
normal while the default path kept `kaiming_uniform`: first-layer weight std `0.3024`
(unseeded) vs `0.2399` (seeded), `torch.equal` false. A seeded baseline run and an unseeded
one were therefore different model families, and a 10-seed sweep on the seeded path explored
a narrower distribution than the default. (These two numbers describe the pre-decision code;
they are no longer reproducible.)

**Implementation detail that makes the two paths bitwise identical.** A plain `nn.Linear`
consumes global RNG for its kaiming draw before our explicit draw, so `torch.manual_seed(5)`
and `Generator(5)` would land at different stream positions. The layers are therefore built
with `torch.nn.utils.skip_init`, which leaves the parameters uninitialised, and are then
filled by the explicit normal. `skip_init` materialises on a meta device and needs a concrete
target, so the code queries torch's current default device (`torch.empty(0).device`) rather
than naming a literal — the device policy (D12) still holds.

**Verification.** `tests/test_reproducibility.py`:

* `test_mlp_uses_one_initialization_distribution_for_both_call_paths` — global seed 5 and
  `Generator(5)` give bitwise identical parameters;
* `test_mlp_initialization_is_the_documented_normal` — the weights equal an independent
  replay of `N(0, 1/sqrt(19))` draws from a fresh generator, so a return of PyTorch's default
  initialization fails the test.

**Scope of impact.** Phase 4 trained nothing, so no reported result changes. The parameter
count (`856`) is unaffected, as are the RFF and spectral models, which already had a single
explicit-normal path. Every later baseline run must use this path; no run may mix them.

---

## D14 — Noise-level sampling: one discrete level per example, uniform over indices

**Decision:** each training sample draws a level index ``k ~ Uniform{0, …, 14}`` and uses
``sigma_k`` from the geometric ladder (A-09). Noise is drawn per example; there is no global
(per-batch) ``sigma`` and no continuous ``sigma`` draw.

**Why this is not a choice between two different schemes.** `ASSUMPTIONS.md` A-09 says
"uniform over levels"; `PAPER_AUDIT.md` row 17 records the assumption as "log-uniform over the
15 evaluation σs". Because the ladder is geometric, **uniformity over indices is uniformity
in ``log sigma``** — the two statements coincide once the continuous law is restricted to the
15 levels the sampler uses. The only genuinely different reading would be continuous
log-uniform ``sigma``, which would require interpolating between levels; that is not
implemented because the model is conditioned on an integer level index, so a continuous
``sigma`` has no well-defined input.

**Consequence, measured.** Since the loss is an unweighted mean (A-11) while the target
``-z/sigma`` grows like ``1/sigma``, the smallest-σ levels dominate the loss value: the
irreducible part alone is ``~1/sigma^2`` per level, so a loss of order 15–20 % above the
floor is not evidence of failed training. This is why Phase 6 reports score errors per level
rather than relying on the loss.

---

## D15 — Per-step RNG derivation (random access instead of a running stream)

**Decision:** every stochastic quantity a training step consumes is a pure function of its
step index. Batch ``t`` comes from
``numpy.random.default_rng(SeedSequence([seed_for(seed, "data"), t, 0]))``; noise ``t`` from
the same construction with the ``"dsm_noise"`` stream; ``key`` separates independent draws
within one step. There is no long-lived generator whose position depends on history.

**Why.** Three requirements made a running stream the wrong tool:

1. **Resume.** A stream position is state that must be checkpointed exactly; a step index is
   already in the checkpoint. A resumed run therefore replays the same trajectory without
   storing RNG internals (verified bitwise in `tests/test_training_determinism.py` and in the
   smoke run's ``resume`` block).
2. **Instrumentation.** The brief requires logging at deterministic intervals *without*
   changing RNG consumption. With a running stream, adding a probe or a debug draw shifts every
   later batch. Here it cannot: nothing is consumed, only indexed.
3. **Stream isolation.** The ``data`` and ``dsm_noise`` streams stay independent of
   ``oracle``, ``model_init`` and ``langevin``, in the sense of D7 *and* in the stronger sense
   that no ordering between streams matters.

**Cost.** Four extra hash/SeedSequence constructions per step (~microseconds; the step itself
is ~5 ms). No statistical cost: values for different ``t`` remain independent and identically
distributed.

---

## D16 — Diagnostic reference for the score field: the smoothed score is the target

**Decision:** model score error is reported against **both**
``grad log p_sigma`` at the level's own ``sigma`` (the DSM population target, and therefore the
quantity training actually targets) and the unsmoothed oracle score ``grad log p``. Neither is
presented alone.

**Why.** A trained level-``k`` score is not supposed to equal the data score: at ``sigma_0 =
0.5`` the population target is a heavily smoothed field. Reporting only the deviation from
``grad log p`` would misattribute a smoothing difference to a training defect; reporting only
the smoothed error would hide the fact that coarse levels do not describe the data density.
The Phase 6 tables therefore have two columns and say which is which.

**Related convention.** ``metrics.score_error.sigma = 0.15`` (the paper's map σ) does not
coincide with any ladder value; the nearest level is index 4 with ``sigma = 0.163512``. The
report states both numbers instead of silently substituting one for the other.

**Why ``mean_pred_norm`` accompanies every error row.** Beyond the grid edge the trained
spectral model's score collapses to ``||s|| ~ 0.05–0.20`` while the reference field is of order
100 (measured in Phase 6). There, MAE ≈ the reference norm and says nothing about model
quality. Both norms are stored so the reader can tell an error of *magnitude* from an error of
*absence*.

---

## D17 — Phase 7 sampler and metric conventions (all labelled, none tuned)

Four engineering/methodological decisions taken while implementing Phase 7. The scientific
assumptions behind them remain A-14, A-16 and A-17; this entry records only *how* they were
implemented and why that implementation is the simplest auditable one.

1. **Constant step size across the 15 levels.** The paper prints one `ε` per run (Table 0), so
   one number is used for every level. The alternative is reference [3]'s `α_i ∝ σ_i²`, which
   under A-09's ladder would give `α_0 = ε·(0.5/0.01)² = 12.5`: a per-step displacement far larger
   than the domain, i.e. a different and almost certainly divergent protocol. The choice is
   recorded in `docs/SAMPLING_SPEC.md` §4 and its measurable consequence (the finest level's
   injected noise exceeds its own σ) is reported, not corrected.
2. **`half` convention as the default, `full` kept as a switch.** `half` is the recursion of the
   cited sampler and the one whose stationary law is the energy's Gibbs measure. The switch exists
   so the factor-2 ambiguity is measured (`src/sampling/validation.py` test A: the two conventions
   differ by 17 % in stationary variance at `ε = 0.5`), not assumed away.
3. **Step-keyed RNG, extended from training to sampling (D15).** Chain noise at global step `t`
   comes from `SeedSequence([seed_for(seed, "langevin"), t, 0])`; the initial particles use
   `key = 1` once. No generator state is carried, so the run is reproducible from its metadata,
   resume needs no RNG checkpoint, and adding a diagnostic consumes no stream position.
4. **Metric conventions are explicit parameters.** The hit radius is a required argument read
   from `metrics.hit_radius` (never a literal inside a function), the hit test is inclusive and
   per-particle, occupancy is credited to the nearest centre (ties → lower index), and zero
   particles returns `null` rather than `0.0`. `hit_rate` stores counts (`n_hits`, `occupancy`)
   beside every rate so it can be re-derived at another radius from the stored samples, which is
   A-14's mitigation and the reason `src/metrics/extraction.py` exists.

**What was deliberately not done.** No `ε`, radius, particle count, step count or initialisation
was changed after looking at a sampling or metric result; no ratio called "relative escape" was
invented; no paper hit rate was used as a target. Phase 7's own numbers are not results —
`docs/PHASE7_VALIDATION.md` §6 says exactly which of them are quotable and which are not.

---

## D11 — Deviations from the original run environment

The paper reports "CPU, PyTorch 2.x". If this project runs on CUDA, every results file records
`device`, `torch_version`, `cuda_version`, `gpu_name`, and the peak memory. Absolute numbers may
shift slightly versus CPU due to different reduction orders; this is documented rather than
corrected.
