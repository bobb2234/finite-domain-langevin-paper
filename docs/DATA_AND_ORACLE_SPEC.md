# DATA AND ORACLE SPECIFICATION (Phase 5)

**Scope.** The two synthetic data-generating distributions of the paper, their exact
log-density, exact score and exact sampling procedure, plus the numerical policy behind them.
Implemented in `src/data/gaussian_mixture.py` and `src/data/oracle.py`. No model, no training,
no DSM, no Langevin sampler is involved.

**Sources inspected before writing this spec:** `docs/PAPER_AUDIT.md` (§§8, 19, 22),
`ASSUMPTIONS.md` (A-07, A-15), `docs/MATHEMATICAL_SPEC.md` (§§1–7),
`docs/PHASE4_INDEPENDENT_AUDIT.md` (E-2, F), and `configs/base.yaml` (`data:`).

**Provenance tags.**

| Tag | Meaning in this document |
|---|---|
| **[A]** | explicitly reported by the paper |
| **[I]** | inferred from paper evidence (the evidence is quoted) |
| **[C]** | implementation assumption required because the paper is incomplete |

`[I]` is used only where a number is *constrained* by reported results; `[C]` marks a free
choice. No value below is labelled `[A]` unless it appears in the PDF.

---

## 1. What the paper states, and what it does not

§3 / Table 0 name the tasks only:

> "Main task: a nine-Gaussian mixture in 2-D. Second task: a four-Gaussian mixture with
> centers at (±1, ±1)." — Table 0, p.2

For the nine-Gaussian task **no** parameter is given: not the component count beyond "nine",
not the centres, weights, covariance, σ, or whether components are truncated. For the
four-Gaussian task only the centres are given. `docs/PAPER_AUDIT.md` §8 records this as
"Status: missing (all mixture parameters)" and ranks it fifth in the list of items that block
confident reconstruction (§22).

**Consequences for this phase.** There is no mixture parameter that can be called a
reproduction. Every number in §2 is either a paper value (four centres) or a documented
assumption. The absolute hit rates produced later are therefore **not** comparable to the
paper's except under the assumption that these distributions coincide with theirs — a
statement this project can never verify.

---

## 2. Distribution specification

### 2.1 Task 1 — nine-Gaussian mixture (`data.tasks.nine_gaussian`)

| Parameter | Value | Class | Basis |
|---|---|---|---|
| Dimension `D` | 2 | **[A]** | "in 2-D" (§3) |
| Component count `K` | 9 | **[A]** | "nine-Gaussian mixture" |
| Component centres | `{−2, 0, 2} × {−2, 0, 2}` (3×3 lattice, pitch 2.0) | **[C]** | A-07; three mutually consistent inferences, quoted in §2.3 |
| Mixing weights `π_k` | uniform, `1/9` | **[C]** | A-07; no anchor in the paper |
| Covariance structure | isotropic, `Σ_k = σ² I` | **[C]** | A-07; paper gives none |
| `σ` (per coordinate) | `0.15` | **[C]** | A-07; the only scale the paper mentions is σ = 0.15 for the score-error maps (§4.3) — that is *not* a statement about the data |
| Truncation | none (Gaussian tails extend outside any finite domain) | **[C]** | A-07; truncation would change the normalising constant and is refused by `from_task_config` |
| Support reach | outermost centres at `|x|_∞ = 2`; 3σ tail to `2.45` | **[I]** | follows from the centres/σ above |

Two quantities that matter downstream and are computed, not assumed:

| Quantity | Value (measured, `results/validation/oracle_density.json`) |
|---|---|
| mass inside `[-2,2]²` (the `L = 4` box) | `0.444444444444426` (analytic `0.444444444444445`) |
| analytic mean / covariance | `(0, 0)` / `diag(2.689166…, 2.689166…)` = `8/3 + σ²` |

The `L = 4` box therefore contains `44.4 %` of the data mass, not ~100 %: the corner modes sit
exactly on the boundary and lose half their mass per axis. This is the quantitative form of
the "sharp cliff at `L = 4`" argument in A-07 and is worth remembering when interpreting hit
rates at `L = 4`.

### 2.2 Task 2 — four-Gaussian mixture (`data.tasks.four_gaussian`)

| Parameter | Value | Class | Basis |
|---|---|---|---|
| Dimension `D` | 2 | **[A]** | implied by the task family (§3) |
| Component count `K` | 4 | **[A]** | "four-Gaussian mixture" |
| Component centres | `(−1,−1), (−1,1), (1,−1), (1,1)` | **[A]** | Table 0: "centers at (±1, ±1)" — the only mixture value in the paper |
| Mixing weights | uniform, `1/4` | **[C]** | A-07 |
| Covariance structure | isotropic `σ² I` | **[C]** | A-07 |
| `σ` | `0.15` | **[C]** | A-07 |
| Truncation | none | **[C]** | A-07 |

Verified independently in `tests/test_gaussian_mixture.py`:
`test_four_gaussian_centers_are_the_paper_values` checks set equality with
`{(−1,−1), (−1,1), (1,−1), (1,1)}` and the uniform weights; the numerical mass inside
`[-2,2]²` is `0.999999999973680` against the analytic `0.999999999973832` (the deficit is the
`6.67σ` tails), so the box choice cannot be mistaken for truncation.

### 2.3 Evidence behind the Task-1 assumptions (from A-07, restated)

1. The headline comparison is a cliff between `L = 4` (hit `0.271`) and `L = 6` (`0.517`) with
   a plateau at `L = 8`. A cliff exactly at `L = 4` (`[−2,2]²`) is what one expects if the data
   support reaches `|x| = 2`, i.e. outermost centres at ±2.
2. At `L = 6` Table 1 reports `Esc(|h| > 2) = 0.183` but `Esc(|h| > 3) = 0.039`. With
   `σ = 0.15`, the tails of a component at `|μ| = 2` cannot supply 18 % of particles beyond
   `|x| = 2`; the excess must be *displaced* particles, which only makes sense if the mode
   lattice ends at ±2.
3. The paper's practical rule ("choose `L` from oracle-sampler reach") plus the oracle hit
   rate `0.796` implies a modest reach, not ±4.

These are inferences, not quotations. Item 3 is the weakest: it is qualitative and could be
read several ways. Items 1 and 2 are the load-bearing ones, and both are consistent with
pitch 2.0 and inconsistent with pitch 1.0.

### 2.4 Parameters that remain unknown

None of the *implemented* parameters is unset: `configs/base.yaml` fixes every field and
`from_task_config` refuses unsupported values rather than filling them in. What remains
unknown is whether these values are the paper's:

| Unknown | Effect |
|---|---|
| true nine-Gaussian centres / pitch | changes task difficulty and the location of the `L` cliff |
| true weights | with uniform weights the task is symmetric; non-uniform weights would break the `x → −x` symmetry used in G13 |
| true covariance (isotropic vs full; `σ`) | changes separability and the optimal `κ` |
| whether components are truncated to the grid | would change normalisation and make the score discontinuous at the edge |

**Documentation inconsistency found (reported, not fixed).** `docs/PAPER_AUDIT.md` master table
row 27 says "3×3 lattice with pitch 1.0, unit covariance (A-07)" and row 41 says "distance <
0.35 to nearest mode", while `ASSUMPTIONS.md` A-07 says pitch 2.0 / isotropic σ = 0.15, A-14
says `r_hit = 0.30`, and `configs/base.yaml` implements 2.0 / 0.15 / 0.30. The two master-table
rows are stale. The authoritative chain used here is A-07 → config → code, but the stale rows
were left untouched because they are Phase 1–4 artifacts and Phase 4 is approved; they should
be corrected in a documentation pass, not silently.

---

## 3. Exact log-density

For `p(x) = Σ_k π_k N(x | μ_k, σ² I)` with `D = 2`:

```
log N(x | μ_k, σ² I) = −‖x − μ_k‖² / (2σ²) − D·log σ − (D/2)·log(2π)
log p(x)            = logsumexp_k ( log π_k + log N(x | μ_k, σ² I) )
```

Implemented in `GaussianMixture.component_log_prob` and `GaussianMixture.log_prob`. The
`logsumexp` is not an optimisation detail: computing `log(Σ π_k N_k)` in linear space
underflows for every component beyond roughly `39σ` in float64, which is exactly the far-field
regime the experiments evaluate. The implementation never forms `exp` of a component density.

**Verification.** `tests/test_gaussian_mixture.py`:
`test_log_prob_matches_a_linear_space_sum_where_nothing_underflows` (independent `math.exp`
formulation, `rel < 1e-13`), `test_log_prob_at_origin_matches_the_closed_form` (known
multiplicities: one mode at `d²=0`, four at `d²=4`, four at `d²=8`, `rel < 1e-14`).

---

## 4. Exact score

Starting from `log p = logsumexp_k(log π_k + log N_k)` and using
`∇_x log N(x | μ_k, σ² I) = (μ_k − x)/σ²`:

```
r_k(x)   = π_k N(x|μ_k,σ²I) / Σ_j π_j N(x|μ_j,σ²I)        (exact posterior)
∇ log p(x) = Σ_k r_k(x) · (μ_k − x) / σ²
```

Implemented as `GaussianMixture.score`, with `r` obtained by a stable softmax
(`responsibilities`). **No autograd, no basis interpolation and no model code is used**; the
score is a closed form over the mixture parameters, so it is mathematically independent of
everything in `src/models/`.

Coordinates are consistent with `MATHEMATICAL_SPEC.md` §5 (`s = −∇E` for models); the oracle
score is `+∇ log p`, and the two are related by `s_θ ≈ ∇ log p_data` at convergence, not by a
sign flip inside either implementation.

**Verification (G10).** Against autograd of the same log density and against central finite
differences — see `docs/PHASE5_VALIDATION.md` §3.

---

## 5. Numerical stability, underflow and overflow

Measured (`results/validation/oracle_numerics.json`, float64):

| offset from the nearest mode | `log p` | `prob` | `‖score‖` |
|---|---|---|---|
| `0` | `−2.409e−01` | `7.860e−01` | `0.0` (by symmetry) |
| `6.7σ` | `−4.330e+01` | `1.568e−19` | `0.0` (at a centre) |
| `133σ` | `−1.440e+04` | `0.0` | `1.131e+03` |
| `667σ` | `−4.268e+05` | `0.0` | `6.160e+03` |
| `6667σ` | `−4.427e+07` | `0.0` | `6.273e+04` |

* **Underflow is expected and documented, not an error.** `prob()` returns exactly `0.0` once
  `log p < log(tiny)` (`≈ −745` in float64, `≈ −104` in float32). `log_prob` stays finite at
  every tested distance because the maximum component log-density is factored out inside
  `logsumexp`.
* **Overflow does not occur in float64**: the largest magnitude reached at `6667σ` is
  `−4.4e7`, far below the float64 limit. In float32 the same input is representable but
  precision degrades (`−1.44e4` loses ~4 significant digits relative to float64); nothing in
  the pipeline evaluates `log p` that far out, and float32 is used only for training.
* **The score does not saturate**: `‖s‖ ≈ d/σ²` grows linearly with distance, so the oracle
  provides a real force outside the domain. This is deliberately unlike the interpolated
  model basis and is the contrast the paper is about.
* `score` remains finite even where every `prob` is zero, because it is computed from the
  log-space posterior, not from the density.
* Both mixture objects are immutable and device-agnostic; `.to(dtype)` is the only supported
  conversion (`tests/test_gaussian_mixture.py::test_dtype_conversion_preserves_the_distribution`).

---

## 6. Oracle sampler

Algorithm (`OracleSampler.draw`, one draw):

1. `k_i ~ Categorical(π)` for `i = 1..n`, via `Generator.choice(p=π)`.
2. `z_i ~ N(0, I_2)` from the same generator.
3. `x_i = μ_{k_i} + σ z_i`.

This is exact: no burn-in, no dynamics, no Metropolis correction. The labels are returned with
the samples and are drawn **once** — `sample()` accepts the already-drawn indices, because a
second internal draw would produce labels that are correct marginally but misaligned per
sample (a defect found and fixed during this phase; see `tests/test_oracle_sampling.py::
test_samples_within_each_component_are_centred_on_their_own_mode`, which fails on the old
behaviour).

**Moments used for validation** (`GaussianMixture.mean/covariance`):

```
E[x]   = Σ_k π_k μ_k
Cov[x] = Σ_k π_k ( σ² I + (μ_k − E[x])(μ_k − E[x])ᵀ )
```

For Task 1 this gives `diag(8/3 + 0.0225) = diag(2.689166…)`; for Task 2, `diag(1 + 0.0225)`.

---

## 7. RNG streams and reproducibility

Phase 3 derives one stream per purpose via `seed_for(seed, name) = BLAKE2b(f"{seed}:{name}")`.
Phase 5 adds the name `"oracle"`:

| stream | consumer |
|---|---|
| `data` | training batches (Phase 6) |
| **`oracle`** | **evaluation samples (this phase)** |
| `model_init` | parameter initialization |
| `dsm_noise` | DSM noise levels and Gaussian noise |
| `langevin` | sampler noise |

Adding the name does not shift any existing stream: the mapping is a hash of `(seed, name)`,
not a spawn sequence.

Guarantees, each verified in `tests/test_oracle_reproducibility.py` and
`results/validation/oracle_reproducibility.json`:

| Property | Evidence |
|---|---|
| same base seed ⇒ identical samples | bitwise equal, `True` |
| different seed ⇒ different samples | `False` on equality, `max|x_a − x_c| = 4.66` |
| `data` stream consumption does not perturb the oracle | bitwise equal after 1e6 draws from `data` |
| oracle is independent of global torch RNG | `torch.randn` identical with/without an oracle draw |
| oracle is independent of global NumPy RNG | same |
| two samplers do not share state | interleaved draws equal fresh sequential draws |
| `"oracle"` and `"data"` streams differ | different samples from the same base seed |

Reproducibility is *within* a machine and dtype; no cross-machine bitwise claim is made.

---

## 8. Validation utility: `numerical_mass`

`GaussianMixture.numerical_mass(half_width, n_per_axis)` integrates `exp(log_prob)` over
`[−h, h]²` by the composite trapezoid rule, in chunks, going through the implemented density
rather than an analytic shortcut. It exists so G9 compares two genuinely different
constructions (quadrature vs normal-CDF).

**Defect found and fixed during implementation.** The first version used a rectangle sum in
2-D. That is wrong at `O(h)` here — not the usual `O(h²)` — because several modes sit exactly
on the box boundary (`half_width = 2` for Task 1), where the density has an *endpoint maximum*
rather than a vanishing tail, so the omitted half-intervals do not cancel. Measured for Task 1
at `half_width = 2`: `0.4684` (n=201), `0.4563` (401), `0.4504` (801), `0.4474` (1601) —
converging to `0.4444` only linearly. With separable trapezoid weights the value is
`0.444444444444` at every resolution. The final implementation uses the trapezoid weights;
G9's tolerance (`5e-12`) was set after this fix and is smaller than the old error by 11 orders
of magnitude, so the gate would have caught it.

---

## 9. Deliberately not implemented

| Not implemented | Why |
|---|---|
| DSM objective / training batches | Phase 6 |
| Gaussian-smoothed density `p_σ` and its score | needed for DSM targets (Phase 6), not for the oracle reference |
| Full (non-isotropic) covariance | neither task needs it; paper specifies none — refused rather than guessed |
| Truncated components | changes the normalising constant; paper never states truncation |
| A `GaussianMixtureEnergy` wrapper | would blur the independence of the oracle from the model; the oracle is a density and a score, not an energy |
| Hit-rate / escape metrics | A-14 is still unresolved; defining `r_hit` is explicitly a later phase |

---

## 10. Provenance summary

| Item | Class |
|---|---|
| nine-Gaussian existence and count (9), 2-D | A |
| four-Gaussian existence, count (4) and centres (±1, ±1) | A |
| nine-Gaussian centres/pitch, weights, covariance, σ, truncation | C (A-07) |
| four-Gaussian weights, covariance, σ, truncation | C (A-07) |
| `log_prob` / `score` formulas | C (derived from the Gaussian, not stated in the paper) |
| log-sum-exp implementation, underflow policy | C (engineering choice, measured) |
| `"oracle"` stream name and derivation | C (consistent with Phase 3's seeding design) |
| every number in `results/validation/oracle_*.json` | B (produced here) |
