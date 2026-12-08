# SAMPLING SPECIFICATION (Phase 7, Stages 1–2)

The Langevin sampler as implemented, with the provenance of every choice:
**[A]** directly stated in the paper, **[C]** assumption introduced because the paper is silent
(`ASSUMPTIONS.md`), **[I]** deduction from the paper's own numbers or citations, **[D]**
implementation decision of this project (engineering, not science).

Rules this document obeys:

1. No `[C]`/`[I]`/`[D]` item is presented as something the paper specified.
2. Where the paper is silent, the text says **"not specified in paper"** rather than supplying a
   paper-faithful-sounding answer.
3. No sampler parameter is chosen because it makes a result resemble the paper's. Phase 7
   performs no sweep of `L`, `ε`, seeds, steps per level, particle count, initialisation or hit
   radius (`docs/PHASE7_VALIDATION.md` §0).

Companion documents: `docs/PAPER_AUDIT.md` §11–§13 (what is missing), `ASSUMPTIONS.md` A-16/A-17,
`docs/METRIC_SPEC.md` (hit / escape definitions), `docs/PHASE7_VALIDATION.md` (what was measured).

---

## 1. Evidence inventory — every Langevin-related statement in the PDF

The PDF is `paper/research.pdf`; quotations below are from `paper/research_layout.txt`
(`pdftotext -layout`). There is no equation anywhere in the paper about the sampler.

| # | Location | Statement (verbatim or near-verbatim) | What it establishes |
|---|---|---|---|
| E1 | Table 0, p.2 | "Langevin — 15 levels × 50 steps; ε=0.005 or 0.001" | **A**: level count, steps per level, the two ε values |
| E2 | Abstract, p.1 | "2000 training steps, 15×50 Langevin steps" | **A**: the budget is 15 · 50 = 750 chain steps per sample |
| E3 | §2, p.1 | "Score matching [2,10] and multi-scale score-based models [3] provide the objective and sampler." | **A**: the sampler is the one of reference [3] (Song & Ermon, NeurIPS 2019) |
| E4 | Figure 2 caption, p.3 | "Step size × L interaction under fixed κ." | **A**: ε is a *step size* (not a noise scale, not a temperature) |
| E5 | Table 1, p.2 | "Esc (\|h\|>2)" and "Esc (>L/2)" columns | **A**: escape is measured as a threshold on a quantity written `\|h\|`, with a fixed threshold 2 and a grid-relative threshold L/2 |
| E6 | Table 1, p.2 | At L=4 both escape columns read 0.621 ± 0.038 | **I**: the two rules coincide when L/2 = 2, i.e. they are thresholds on the *same* quantity |
| E7 | Table 1, p.2 | At L=6, "Esc (>L/2) = 0.039 ± 0.008" > 0 | **I**: final particle positions outside the grid are retained and reported, so there is **no projection/clipping** of chains to the grid |
| E8 | Figure 3 axis labels, p.4 | axes labelled "h1" (and its pendant) | **I**: `h` is the *coordinate vector* of the particle (an axis name), not a distance to a mode |
| E9 | §5, p.4 | "choose L from oracle-sampler reach under the planned schedule; monitor relative escape" | **A**: the oracle *sampler* (not the exact density) defines "reach"; "relative escape" exists as a quantity, undefined |
| E10 | Table 0 caveat, p.2 | "denoising score matching does not enforce a metric-gradient structure or path-wise energy decrease" | **A**: no path-wise monotonicity is claimed; the dynamics is not asserted to be a provable descent |
| E11 | §4.2, Table 2 | ε = 0.005 vs 0.001 rows | **A**: two step sizes were run; nothing about their per-level treatment |

**Everything else is absent.** The paper never writes: the recursion, the relation between ε and
the drift/noise coefficients, the per-level step-size schedule, the initialisation distribution,
whether chains are reset or carried between levels, burn-in, thinning, particle count, the
boundary/out-of-domain treatment, or the level values.

### 1.1 The one external anchor: reference [3]

E3 makes reference [3] load-bearing. Its annealed Langevin algorithm (NeurIPS 2019, Algorithm 1;
verified against the published proceedings version, `proceedings.neurips.cc` paper
`3001ef257407d5a371a96dcd947c7d93`) is

```
α_i ← ε · σ_i² / σ_L²                       (α_i is the step size, σ_L the smallest level)
x_t ← x_{t−1} + (α_i/2) · s_θ(x_{t−1}, σ_i) + √α_i · z_t ,   z_t ~ N(0, I)
x_0 ← x_T   (chained across levels)
```

Two facts follow, and they are the only two the paper's citation supplies:

* **I-1**: the drift coefficient is *half* the step size and the noise variance is the step size
  itself (the `ε/2 · s + √ε · z` convention). This is the meaning of "score-based sampler" in the
  cited reference.
* **I-2**: reference [3] *does* scale its step size with the noise level (`α_i ∝ σ_i²`), so the
  paper's single ε could in principle be [3]'s ε rather than a constant per-level step size.

Both are listed as open items in §8; neither turns into a paper fact.

---

## 2. Classification of every choice (Stage 2 checklist)

Config keys are in `configs/base.yaml`; the Phase 7 overlay is `configs/phase7_sampling.yaml`.

| # | Choice | Paper | Class | Implemented value | Where |
|---|---|---|---|---|---|
| 1 | Recursion family (over-damped Langevin) | "Langevin" (E1), sampler of [3] (E3) | **A** (family) | over-damped Langevin | `src/sampling/langevin.py` |
| 2 | Exact recursion | not specified in paper | **C** (A-16) | `x ← x + (ε/2)s_θ(x,k) + √ε z` | `LangevinSampler.step` |
| 3 | Does α equal the paper's ε? | not specified in paper | **C** | no: drift coefficient is `α = ε/2`, i.e. the paper's ε is the *step size* in the [3] sense, and the generic form is `x += α s + √(2α) z` with `α = ε/2` | §3.2 |
| 4 | Is the paper's ε a step size? | "Step size × L" (E4) | **A** | yes, a step size | — |
| 5 | Noise coefficient | not specified in paper | **C** | `√ε` (variance ε = 2α) | `LangevinSampler.step` |
| 6 | Score sign | not specified in paper | **C** (A-03) | `s_θ = −∇_x E_θ`, autograd, single implementation | `src/models/base.py` |
| 7 | Steps per level | 50 | **A** | 50 | `sampling.steps_per_level` |
| 8 | Number of levels | 15 | **A** | 15 | `sampling.n_levels` |
| 9 | Level values | not specified in paper | **C** (A-09) | geometric 0.5 → 0.01, shared with DSM | `NoiseLadder` |
| 10 | Level ordering | not specified in paper | **C** (A-17) | index 0 (σ=0.5, coarsest) → index 14 (σ=0.01, finest) | `LangevinSampler.run` |
| 11 | Per-level step size | not specified in paper | **C** | **constant ε for every level** (the paper prints one number); the `α ∝ σ²` variant of [3] is *not* implemented (§8, item U2) | `LangevinConfig` |
| 12 | Initialisation distribution | not specified in paper | **C** (A-17) | `x_0 ~ p_data` (exact mixture draw) | `LangevinSampler.initial_state` |
| 13 | Chains reset between levels? | not specified in paper | **C** (A-17) | **no** — carried (annealed), `anneal: true`; `false` re-draws per level and is implemented only to make the choice testable | `LangevinSampler.run` |
| 14 | Burn-in | not specified in paper | **C** | **none**; all 50 steps per level are part of the stated budget | — |
| 15 | Thinning | not specified in paper | **C** | **none** for the metric (final positions only); states are *stored* at stride 50 for inspection, which does not affect the chain | `runtime.trajectory_stride` |
| 16 | Number of particles | not specified in paper | **C**/`[I]` (A-15: 1000 for paper-scale runs) | Phase 7 integration run: 64, deliberately small (pipeline test, not a result) | `configs/phase7_sampling.yaml` |
| 17 | Boundaries: reflect / clip / wrap? | not specified in paper | **C** (A-17) + **I** (E7) | **none** — unconstrained `R²`; `clamp_to_grid: false` | `LangevinConfig.clamp_to_grid` |
| 18 | Samples outside the domain | not specified in paper | **C** | retained, counted, and reported (fraction outside `[-L/2,L/2]²`) | `src/metrics/escape.py` |
| 19 | Noise-level input to the model | not specified in paper | **C** (D14) | integer level index `k`, the same conditioning used in training | `LangevinSampler.step` |
| 20 | Precision | not specified in paper | **C** (A-21) | float32 for sampling; float64 for the analytic validation tests | `project.dtype` |
| 21 | RNG | not discussed | **D** (D7/D15) | per-step derivation from the `langevin` stream, keyed by `(seed, stream, step, key)` | §5 |
| 22 | Gradient tracking during sampling | not applicable | **D** | `torch.no_grad()` around the score call; the score graph is never needed for a step | `LangevinSampler.step` |

---

## 3. The recursion as implemented

### 3.1 Equation

For level index `k` and step `t` within that level:

```
z_t            ~ N(0, I)
s_t            =  s_θ(x_t, k)  =  −∇_x E_θ(x_t, k)      (the single canonical score)
x_{t+1}        =  x_t + (ε/2) · s_t + √ε · z_t
```

`ε` is one scalar for all 15 levels (row 11). `k` changes only at level boundaries; `z_t` is fresh
at every step. The chain is carried from level `k` to level `k+1` without re-initialisation
(row 13). 750 steps are taken in total (15 · 50).

The alternative convention is implemented behind the same interface, so the factor-2 ambiguity is
testable rather than hidden:

```
epsilon_convention: half   x_{t+1} = x_t + (ε/2) s_t + √ε z_t          (default, used in Phase 7)
epsilon_convention: full   x_{t+1} = x_t + ε     s_t + √(2ε) z_t
```

### 3.2 Why the "half" convention, and what `α` is

* **The factor-2 ambiguity is real and is not resolved by the paper.** E4 tells us only that ε is
  a step size; it does not say whether the drift coefficient is ε or ε/2.
* **I-1**: the sampler the paper points at ([3], E3) uses `(α/2)·s + √α·z`. Under that reading,
  the paper's ε is [3]'s step size and the drift coefficient is `ε/2`.
* **Generic form.** Writing the recursion as `x += α s + √(2α) z` — the form whose stationary
  distribution is `∝ exp(−E)` for `s = −∇E` — the two conventions correspond to `α = ε/2`
  (half) and `α = ε` (full). **The paper's ε is therefore an `α`-scale only up to this factor.**
  This is exactly why the paper's ε cannot be transplanted into another codebase without a stated
  convention.
* **Which is used and why.** `half`, because it is the convention of the cited sampler and the one
  whose stationary distribution is the energy's Gibbs measure. The `full` convention is kept as a
  config switch and is used in the validation tests to show that the factor is detectable
  (`docs/PHASE7_VALIDATION.md` §3, test A).

### 3.3 Stationary distribution and the exact discrete variance

For a quadratic energy `E(x) = x²/(2τ²)` on one coordinate, `s(x) = −x/τ²`, so

```
x_{t+1} = (1 − ε/(2τ²)) · x_t + √ε · z_t          (half convention)
```

an AR(1) process with `a = 1 − ε/(2τ²)`. Its stationary variance is exactly

```
V_half(ε, τ) = ε / (1 − a²) = τ² / (1 − ε/(4τ²))  →  τ²  as ε → 0
```

and for the `full` convention

```
V_full(ε, τ) = 2ε / (1 − (1 − ε/τ²)²) = τ² / (1 − ε/(2τ²))
```

The two differ by ≈ `ε/(4τ²)` in relative terms — the quantitative signature by which a wrong
convention is detected. The validation test compares the measured variance against `V_half`, not
against `τ²`, so that discretisation bias is not mistaken for a sampler bug; the distance to `τ²`
is reported separately as the measured bias.

**One documentation defect found during this audit, since corrected:**
`ASSUMPTIONS.md` A-16 originally said the stationary distribution is `∝ exp(E)`. With `s = −∇E`
the stationary distribution is `∝ exp(−E)` (equivalently: mass concentrates at *minima* of `E`), so
the original sentence was inconsistent with the implemented score sign. It was corrected in A-16
during the Phase 7 closure (`docs/PHASE7_CLOSURE.md` §1), which keeps the earlier wording in its
correction record. The correction is mathematical only: the recursion, the `half`/`full` switch and
every source file are unchanged, and A-16's status as a class **C** assumption (the paper states
neither the recursion nor its stationary law) is preserved.

---

## 4. Annealing schedule and budget arithmetic

| Quantity | Value | Provenance |
|---|---|---|
| Levels | 15 | **A** (E1) |
| Steps per level | 50 | **A** (E1) |
| Total steps per sample | 750 | **A** (E2) |
| σ per level | `0.5 · (0.01/0.5)^{k/14}`, k = 0..14 | **C** (A-09) |
| Order | k = 0 → 14 (coarsest → finest) | **C** (A-17) |
| ε | 0.005 (primary), 0.001 (secondary), constant in level | **A** values, **C** application |
| Particle count | 1000 at paper scale (A-15); 64 in the integration test | **C**/`[I]` |

**A consequence that is measured and reported, not corrected.** With a *constant* step size, the
finest level has `√ε = 0.0707` (ε=0.005) against `σ_15 = 0.01`, i.e. the injected per-step noise
is 7× the level's own noise scale. At the coarsest level the same ε is small relative to
`σ_1 = 0.5`. Whether the paper's ε was meant to be constant is **not specified in paper**; the
alternative ([3]'s `α_i ∝ σ_i²`) is not applied (§8, U2). This asymmetry is a property of the
stated protocol under our documented convention, and no value of ε, steps, or scaling is changed
to remove it (that would be tuning).

---

## 5. Initialisation and RNG policy

* `x_0 ~ p_data`: an exact mixture draw (`GaussianMixture.sample`), which requires no model and no
  chain. **C** (A-17). Alternatives (`uniform_grid`, `gaussian`) exist and are tested for
  reproducibility, but only `data` is used in Phase 7.
* **Determinism (D15, extended to sampling).** Every stochastic quantity is a pure function of its
  cell: the sampler owns the `langevin` stream, and step `t` of the global chain draws

  ```
  z_t = default_rng(SeedSequence([seed_for(seed, "langevin"), t, key])).standard_normal(shape)
  ```

  with `key = 0` for the chain noise and `key = 1` used once for the initial particles. There is no
  long-lived generator, so (i) resume needs no RNG state, (ii) instrumenting a step cannot shift
  any later draw, and (iii) the stream is disjoint from `data`, `dsm_noise`, `model_init` and
  `oracle` (D7). Same seed + config + device ⇒ bitwise-identical output.
* **Number of RNG cells.** The initial draw consumes exactly one cell; each of the 750 steps
  consumes one. Adding a diagnostic evaluation consumes none.

---

## 6. Boundaries and out-of-domain behaviour

* No reflection, no clipping, no wrapping, no projection. **C** (A-17), supported by **I** (E7):
  the paper reports non-zero escape beyond `L/2`, which a projection would make impossible.
* A particle outside `[-L/2, L/2]²` is kept exactly where the dynamics put it. The score there is
  whatever the (saturating) model returns; no special-casing, no fallback, no re-draw.
* Out-of-domain status is *reported*, never *enforced*: `fraction_outside_domain`,
  `fraction_beyond_2`, `fraction_beyond_L_over_2`, and per-threshold escape counts
  (`src/metrics/escape.py`).
* `sampling.clamp_to_grid: true` exists solely to make the alternative testable; if enabled it
  clips to the box and records that it did so. It is **false** in every Phase 7 run.

---

## 7. Numerical safety

| Check | Rule | Action |
|---|---|---|
| finiteness of the state | every step asserts `torch.isfinite(x).all()` | raises `SamplingError` naming step and level (hard stop #5) |
| finiteness of the score | same check after the model call | raises |
| step displacement reported | `‖x_{t+1} − x_t‖₂` mean / max per step | logged; an unbounded growth is visible in the CSV before it becomes Inf |
| blow-up guard | `nonfinite` only; **no** clipping, damping or ε reduction | a blown-up run is a finding, not something silently repaired |

No tolerance in this pipeline was chosen after looking at a result: the stationary-variance
tolerance, the metric conventions and the particle count are fixed in
`docs/PHASE7_VALIDATION.md` §1 and in the test constants before the integration run.

---

## 8. Ambiguities that remain open

| ID | Ambiguity | Status | Materiality | Handling in Phase 7 |
|---|---|---|---|---|
| U1 | Factor 2 between drift and noise (ε vs ε/2) | **C** A-16 | high — 2× effective step size | convention named, switchable, quantitatively tested; `half` used |
| U2 | Constant ε vs [3]'s `α_i ∝ σ_i²` | **C** | high — up to 2500× difference at the coarsest level under our ladder | constant ε used; not implemented, because under A-09's ladder `α_0 = ε·(0.5/0.01)² = 12.5`, a per-step displacement far outside the domain, which no reading of "ε = 0.005" supports as a *sampling* step; the alternative is named here for a later sensitivity phase |
| U3 | Initialisation distribution | **C** A-17 | medium-high | `data`, switchable |
| U4 | Whether chains are carried across levels | **C** A-17 | medium-high | carried, switchable |
| U5 | Whether "particles" are 1000 or another count | `[I]` A-15 | medium (Monte-Carlo error only) | 1000 at paper scale; 64 in the pipeline test |
| U6 | Constant-ε consequence at the finest level (§4) | **C** | high for absolute hit rates | reported, not corrected |
| U7 | `h` norm (∞ vs 2) for escape | **C** A-14 | medium | `linf` default, both reported |

**Hard-stop review (brief condition 1).** The recursion is fully specified by U1's declared
convention and the documented switch; every unresolved item is either named in this table or
tested. Nothing here is *undocumented*, so condition 1 is not triggered. What remains is a set of
quantified sensitivities that a later phase must sweep — not a blocker for implementing a correct,
auditable sampler.

---

## 9. What Phase 7 does not do

* No sweep of `L`, `ε`, seeds, steps per level, particle count, initialisation, hit radius or
  architecture.
* No comparison of any produced number with the paper's hit rates (0.271, 0.517, …), and no
  selection of any parameter on the basis of such a comparison.
* No tuning of `ε` after seeing step-size or hit statistics.
* No change to the DSM objective or the trained model.
* No use of the paper's reported numbers as inputs anywhere (`src/` contains no paper constant;
  the Phase 6 provenance rule is unchanged).

---

## 10. What may and may not be concluded

**May be concluded.** For the stated protocol — constant ε, half convention, data initialisation,
chained levels, no boundary constraint, geometric 15-level ladder — the sampler is implemented,
deterministic, finite, and consistent with the analytic stationary distribution of the recursion
(§3.3), and every quantity the metric needs is logged with its provenance.

**May not be concluded.** That any hit rate, escape fraction or trajectory produced here is *the
paper's* quantity. The paper does not define the hit metric (`docs/METRIC_SPEC.md`), and it does
not state the recursion, the initialisation, or the per-level step-size treatment. Absolute
agreement or disagreement with a reported number would be uninterpretable either way.
