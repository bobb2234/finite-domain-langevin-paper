# ASSUMPTIONS

**Provenance class: C — assumptions introduced because the PDF is incomplete.**

Read this alongside `docs/PAPER_AUDIT.md` (what the paper says) and
`docs/IMPLEMENTATION_DECISIONS.md` (how the code is organized). Every assumption below is
implemented as a **configurable** field in `configs/`, so it can be changed without touching code.

Rules this file obeys:
- No assumption is presented as something the paper specified.
- Each entry states the *evidence* (if any) that motivated the choice, its *expected impact*, and
  the *sensitivity check* that will be run so the reader can see how much the choice matters.
- Where the paper gives an anchor that constrains the choice, that anchor is quoted.

Legend for **Risk**: how much the assumption threatens comparability with the paper's numbers.
`high` = the headline numbers would change materially; `medium` = shifts numbers by a few
tenths; `low` = cosmetic/convention-level.

---

## A-01 — Spectral parameterization (M, R ↦ functional form)

**Missing:** what `M = 30` and `R = 24` denote, and therefore the model itself. 818 parameters
cannot be derived from any standard reading (audit §2).

**Assumption (candidate formulation S1, explicitly labelled):**

```
E_θ(x; k) = Σ_{r=1}^{R} g[k, r] · a_r(x₁) · b_r(x₂)
a_r(x₁)   = Σ_{i=1}^{M} A[r, i] · û_i(x₁)
b_r(x₂)   = Σ_{j=1}^{M} B[r, j] · û_j(x₂)
```

- `û_i` = 1-D grid-tabulated eigenfunction evaluated by normalized RBF interpolation (A-05/A-06).
- `M = 30` modes per axis, `R = 24` rank components — the paper's own integers.
- `k` indexes the 15 discrete Langevin noise levels; `g ∈ R^{15×24}` is a learned per-level gate
  (this is how the model becomes noise-conditional).
- Total parameters `2·M·R + 15·R = 1800`, i.e. **2.2× the paper's 818**.
- **No per-level additive constant.** It cancels in `s = −∇E` and would be unidentifiable; a test
  enforces its absence (Phase 4 finding).

**Why this form:** it is the minimal expansion that (i) is a *separable spectral* energy in
products of 1-D eigenfunctions, (ii) uses both stated integers as meaningful sizes (modes per
axis; rank of the separable coupling), and (iii) supports the rank truncation that a symbol `R`
in a 30×30 tensor product would naturally denote. A dense `C ∈ R^{30×30}` (900 params) is the
alternative reading; both are implemented behind one interface (`capacity.mode`).

**Impact:** high — capacity and expressiveness differ from the paper's model. **We will not claim
parameter-matched comparison to the paper's spectral row.**

**Mitigation (implemented in Phase 4):** the code reports the *measured* parameter count for every
model (`src/utils/counting.py`) and applies the 5 % capacity rule. Measured: `paper_symbols` 1800
(+120 %, **not matched**), `dense` 915 (+11.9 %), `capacity_matched` (`M=29, R=11`) 803 (-1.8 %,
matched). The 803 variant exists only to enable a capacity-controlled comparison later; there is
no reason to believe it is the paper's model.

**Sensitivity check:** compare S1 against the dense-`C` variant and the 818-matched variant at
`L = 6`, 3 seeds, reporting hit rate and escape. If conclusions (ordering over `L`) are invariant,
the choice is not load-bearing.

---

## A-02 — Domain rectangle, boundary condition, and grid spacing convention

**Missing:** the domain (`[0,L]²` vs `[−L/2,L/2]²`), the boundary condition (Dirichlet/Neumann/
periodic), analytic eigenfunctions vs graph-Laplacian eigenvectors, and the spacing convention.

**Assumption:**
- Domain: `[−L/2, L/2]²`, centered at the origin. *Evidence:* the escape threshold `|h| > L/2`
  in Table 1 is only a meaningful "outside the grid" test if the grid half-extent is `L/2`.
- Boundary condition: **Neumann** (cosine modes), `u_m(x) = cos(mπ(x+L/2)/L)`, `m = 0..M−1`.
  *Rationale (not evidence):* a cosine basis is the standard smooth non-vanishing-at-the-boundary
  choice for interpolation-based EBMs; Dirichlet modes vanish at the edge, which would make the
  out-of-grid behaviour trivially zero and would contradict the paper's framing of *saturation*
  as the failure mode.
- Tabulation: analytic modes evaluated at `N = 64` equally spaced nodes including both endpoints,
  spacing `s = L/(N−1)`.
- *Evidence for `s = L/(N−1)`:* `1.5 · 4/63 = 0.09524 ≈ 0.1 = κ_fixed`, exactly the paper's fixed κ
  at `L = 4`. Using `L/N` would give `0.0938`, also ≈0.1 but less exactly. This is a consistency
  argument, not a statement in the paper.

**Impact:** medium (Dirichlet vs Neumann changes the basis and hence every number).
**Sensitivity check:** basis type is a config switch (`basis.kind: neumann | dirichlet | periodic`);
run `L ∈ {4,6}`, 3 seeds, and report whether the L-ordering is unchanged.

---

## A-03 — Scalar energy vs direct score head

**Missing:** the paper never writes the model output or the score relation.

**Assumption:** each model is a **scalar energy** `E_θ(x, k)` and the score is
`s_θ(x, k) = −∇_x E_θ(x, k)`, computed by autograd. Sign convention verified by a unit test
(Phase 4/7): the sampled distribution must concentrate at energy minima.

**Impact:** medium. A direct vector-score baseline would not have "saturating gradients" for the
same reason, so the paper's mechanism statement implies the scalar-energy reading. This is a
*reading*, not a quotation.

---

## A-04 — The saturation claim is treated as an empirical observation

**Missing:** no derivation, no rate constant, no statement of which norm.

**Assumption:** the implementation **tests** saturation numerically (Phase 4: measure
`‖∂_x û_m‖` vs distance beyond the edge, fit an exponential in `d/κ`, report the fitted rate and
`R²`) and reports whatever is measured — including if the measurement disagrees with an
exponential decay. **No proof, stability guarantee or Lyapunov property is claimed anywhere in
this project.**

**Impact:** none on the code; high on the interpretation (`docs/RESULTS_INTERPRETATION.md`).

---

## A-05 — RBF kernel form and bandwidth convention

**Missing:** the radial function.

**Assumption:** Gaussian RBF in 1-D, per axis:

```
w_j(x) = exp( −(x − x_j)² / (2κ²) ),   û(x) = Σ_j w_j(x) · u(x_j) / Σ_j w_j(x)
```

(`κ` is the standard deviation of the kernel; `exp(−r²/(2κ²))` convention.)

**Impact:** high — the out-of-grid decay rate is `~exp(−d²/(2κ²))` in the numerator over an
`O(1)` denominator, i.e. Gaussian rather than the paper's "exponential in d/κ". With a **squared**
exponent the decay is *faster* than the paper's description; with `exp(−|r|/κ)` (Laplace kernel)
it is exactly exponential. Both are implemented (`rbf.kernel: gaussian | laplace`) and the
measured decay rate is reported for each in Phase 4.

**Sensitivity check:** measure the saturation profile for both kernels at `κ = 0.1`; report fitted
decay constants. This is the single most important numerical test of the paper's stated mechanism.

---

## A-06 — Normalization denominator, numerics, and the "polynomial terms"

**Missing:** how normalization is stabilized, and what "up to explicit polynomial terms" means.

**Assumption:**
- Denominator floored at `ε_num = 1e-300` (float64) / `1e-30` (float32); if all weights underflow,
  the interpolant returns the nearest-node value (documented fallback) rather than `NaN`.
- Optional degree-1 polynomial augmentation (`rbf.poly_degree: 0 | 1`), **default 0 (off)**.
  The paper's phrase "up to explicit polynomial terms" is consistent with an augmentation term,
  but its presence, degree and coefficient count are unknown; enabling it by default would
  silently add unknown capacity.
- **Explicit non-substitution:** the normalized form is used everywhere; an unnormalized variant
  is provided only under `rbf.normalize: false` for the Phase 4 ablation, never as the default.

**Impact:** high for out-of-grid behaviour.
**Test:** unit tests at points inside, exactly on the edge, `1κ`, `3κ`, `10κ` beyond the edge, plus
autograd-vs-finite-difference gradient checks in all regions.

---

## A-07 — Gaussian-mixture parameters for both tasks

**Missing:** all centers (except the second task's four), weights, and covariances.

**Assumption:**

| Task | Centers | Weights | Covariance |
|---|---|---|---|
| Main, 9-Gaussian | 3×3 lattice, pitch 2.0 → `{−2,0,2} × {−2,0,2}` | uniform `1/9` | isotropic, `σ_data = 0.15`, untruncated |
| Second, 4-Gaussian | `(−1,−1), (−1,1), (1,−1), (1,1)` | uniform `1/4` | isotropic, `σ_data = 0.15`, untruncated |

**Evidence for the pitch-2.0 / ±2 extent choice** (the only mixture parameter with any anchor in
the paper):
1. The headline result is a sharp cliff between `L = 4` (hit 0.271) and `L = 6` (0.517) with a
   plateau at `L = 8`. A cliff exactly at `L = 4` (`[−2,2]²`) is what one expects if the data
   support reaches `|x| = 2`, i.e. outermost centers at ±2.
2. At `L = 6` (`[−3,3]²`) Table 1 reports `Esc(|h|>2) = 0.183` — 18% of final particles lie
   outside `|x| = 2` while only 3.9% lie outside `|x| = 3`. With `σ_data = 0.15` the tails of a
   component at `|μ| = 2` cannot supply 18%; the excess must be *displaced* particles, which only
   makes sense if the mode lattice ends at ±2.
3. The paper's practical rule ("choose L from oracle-sampler reach") plus oracle hit rate 0.796
   implies the reach is modest, not ±4.

All three are *inferences*, mutually consistent, and none is stated by the paper. `σ_data = 0.15`
is adopted because it is the only scale value the paper mentions (σ = 0.15 for score-error maps)
and because it makes the mixture visually separable; **it is not stated as the data covariance.**

**Impact:** high on absolute hit rates (harder/easier task), low on the *ordering* over L.
**Sensitivity check:** `σ_data ∈ {0.10, 0.15, 0.20}` × pitch `{1.5, 2.0}`, `L ∈ {4,6}`, 3 seeds;
report whether the L-ordering and the cliff location are stable. Configurable via
`data.nine_gaussian.*`.

---

## A-08 — Objective: denoising score matching, exact form

**Missing:** the objective's exact expression.

**Assumption:** Gaussian denoising score matching

```
L(θ) = E_{x~p_data, k~U{1..15}, z~N(0,I)} ‖ s_θ(x + σ_k z, k) + z/σ_k ‖²
```

with `s_θ = −∇_x E_θ`. The `+z/σ_k` target convention (equivalently `−(x̃−x)/σ_k²`) is the
standard DSM target; the sign is checked against finite differences of the known `log p` in a
unit test on a single Gaussian.

**Impact:** high. Alternative label conventions would flip the sampler's drift sign.

---

## A-09 — Noise levels: values and the training σ distribution

**Missing:** the 15 σ values, their spacing, and the training-time σ distribution (the paper only
mentions σ = 0.15 for score-error maps).

**Assumption:**
- 15 levels, geometric from `σ_1 = 0.5` to `σ_15 = 0.01`, `σ_k = 0.5 · (0.01/0.5)^{(k−1)/14}`.
  Level 15 ≈ 0.01, level 8 ≈ 0.077, σ = 0.15 falls between levels 6 and 7.
- Training draws `k ~ Uniform{1..15}` (one discrete level per sample, shared with the sampler).
- The model is conditioned on the level index `k`, not on a continuous σ.

**Impact:** high on absolute numbers (annealing range controls mode-hopping ability).
**Sensitivity check:** `σ_max ∈ {0.3, 0.5, 1.0}`, 3 seeds, `L = 6`; report hit rate and escape.
Configurable via `sampling.sigma_levels`.

---

## A-10 — Score target temperature / scaling

**Missing:** whether the target is `−ε/σ²` or `−ε/σ`.

**Assumption:** `−ε/σ²`-equivalent (Tweedie), i.e. the DSM target `z/σ_k` above. Rationale: the
`1/σ²` scaling is what makes the score of a Gaussian-smoothed distribution correct; the `1/σ`
variant corresponds to a different (unscaled) parameterization. Verified on the analytic Gaussian
case in Phase 4: for `p = N(0, I)` smoothed at σ, the exact score is `−x/(1+σ²)`; our estimator at
`σ→0` must converge to `−x`.

**Impact:** high (a factor σ between conventions is a factor 10–50 in target magnitude).

---

## A-11 — Loss reduction and weighting

**Missing:** reduction and any `σ²`-weighting.

**Assumption:** unweighted mean over batch and over the 2 coordinates; no `σ²` weighting
(the paper gives no evidence for the weighted NCSN variant, which would have needed a stated
weight).

**Impact:** medium (changes the effective learning-rate balance across noise levels).
**Sensitivity check:** optional `weighting: none | sigma2`, `L = 6`, 3 seeds.

---

## A-12 — Data normalization and batching

**Missing:** normalization, dataset size, resampling.

**Assumption:** raw coordinates (no normalization — normalizing would make `L` units
uninterpretable), infinite stream from the analytic mixture (a fresh batch of 512 every step), no
fixed train/test split (the mixture is known analytically, so "test" data is unnecessary).

**Impact:** low-medium. Normalization would silently rescale `L` and `κ`, contradicting the
paper's geometry.

---

## A-13 — Cosine schedule endpoint, Adam details, clipping

**Missing:** `η_min`, `T_max` convention, βs, weight decay, clipping.

**Assumption:** `η_t = η_min + 0.5(η_0 − η_min)(1 + cos(π t/T))` with `η_0 = 8e-3`,
`η_min = 0`, `T = 2000`, applied per step; Adam defaults `β = (0.9, 0.999)`, `eps = 1e-8`;
no weight decay; **gradient clipping off by default**, with a config flag, and gradient norms
logged every step so clipping necessity is visible rather than assumed. NaN/Inf detection aborts
the run loudly instead of silently continuing.

**Impact:** low-medium.

---

## A-14 — Hit rate, escape, and `h` (the most consequential assumption)

**Missing:** the definition of "hit" and of `h`.

**Assumption (primary definitions, all configurable):**
- `h(x) = x` (the sample's position); the escape tests are the per-sample indicators
  `‖h‖_∞ > 2` and `‖h‖_∞ > L/2`, evaluated on the **final** particle positions
  (`metric.escape.norm: linf | l2`, default `linf`).
- **Hit** = `min_k ‖x − μ_k‖₂ ≤ r_hit`, with `r_hit = 0.30` default.
- Hit rate = mean over the `n_eval = 1000` final particles.
- **Relative escape** (the Figure 1 caption's "relative escape") is reported as
  `escape_rate / escape_rate_of_oracle` under the same ε and schedule, since the paper never
  defines it. This is *our* definition and is labelled as such in every figure.

**Evidence for `r_hit ≈ 0.3`:**
1. With `σ_data = 0.15`, `r = 0.30 = 2σ_data`, and a perfect sampler would already "miss" with
   probability `exp(−r²/(2σ²)) = 0.135`. The paper's oracle hits 0.796 (miss 0.204) under the
   same metric, so an imperfect oracle plus a `2σ` ball is consistent; `r = 0.25` would force a
   25% miss even for a perfect sampler, leaving no room for the observed oracle gap.
2. The threshold is independent of `L` (a "hit" cannot depend on the grid), which is required for
   the L-sweep to be interpretable.

**Impact:** **high** — hit rate is the headline metric. Our absolute hit rates are therefore
comparable to the paper's *only under the assumption that this definition coincides with theirs*,
which is unverifiable. All reports must state this.
**Sensitivity check (mandatory before any L-sweep):** recompute hit rate at
`r_hit ∈ {0.20, 0.25, 0.30, 0.35, 0.40}` from *stored final samples* (samples are saved, so this
is free) and show the L-ordering is invariant. Ship the curves in `figures/`.

---

## A-15 — Evaluation sample size

**Missing:** number of particles.

**Assumption:** `n_eval = 1000` per run. *Evidence (strong):* every reported hit rate and escape
value is a multiple of 0.001 with odd thousandths present (0.519, 0.183, 0.039, 0.077, 0.044,
0.607), which excludes a denominator of 500 and below. 1000 is the smallest value consistent with
the data and the natural choice.

**Impact:** low (affects Monte-Carlo SE, ≈0.016 at p=0.5, consistent with the ±0.02–0.03 SDs
reported across seeds).

---

## A-16 — Langevin recursion and ε convention

**Missing:** the update equation.

**Assumption:**

```
x_{t+1} = x_t + (ε/2) · s_θ(x_t, k) + √ε · z_t,     z_t ~ N(0, I)
```

i.e. the over-damped Langevin discretization whose stationary distribution is
`p(x) ∝ exp(−E_θ(x, k))` for the canonical score `s_θ = −∇_x E_θ` — mass concentrates at **minima**
of the energy. This is a mathematical consequence of the recursion and the score convention, not a
statement from the paper: for drift `b = (ε/2)s_θ = −(ε/2)∇E` and noise variance `ε`, the
stationary solution of the Fokker–Planck equation is `p ∝ exp(2∫ b/σ² dx) = exp(−E)`.
Implemented as `sampling.epsilon_convention: half | full` (`full` = `ε·s + √(2ε)·z`) to expose the
factor-2 ambiguity; the *effective* step size differs by 2× between conventions, so the paper's
`ε = 0.005` cannot be mapped to ours without this assumption.

**Correction record (Phase 7 closure, 2026-12-02).** The original text of this entry read
`∝ exp(E)`, which is inconsistent with the implemented score: with `s = −∇E` that sign would put
mass at energy *maxima* and make the drift anti-diffusive. The sign was corrected here after the
discrepancy was flagged in `docs/SAMPLING_SPEC.md` §3.3 and `docs/PHASE7_VALIDATION.md` §2. This is
a **mathematical consistency correction of the active specification**, with provenance preserved:

* it does **not** claim the paper specified a stationary density — A-16 remains class **C**, and
the paper still states neither the recursion nor its stationary law;
* **no code changed**: the implemented recursion always used `+α s = −α ∇E`, i.e. it always
concentrated at minima, and `tests/test_langevin_sampler.py` asserts that direction; the sampler
was not re-run (Phase 7's integration artifact is unchanged);
* the earlier wording is retained in this paragraph rather than erased from the record, in line
with the project's rule not to rewrite historical audit records silently.

**Validation (mandatory, Phase 7):** with the analytic score of a single Gaussian `N(0, I)` and
`ε → small`, the empirical stationary covariance must approach `(1+σ²)`-smoothed theory; a wrong
convention produces exactly a 2× error in the stationary variance. This is a quantitative test,
not an eyeball check.

**Impact:** high — this is the second-largest risk after the hit-rate definition, because the
paper's ε comparison (0.005 vs 0.001) is a headline result.

---

## A-17 — Chain initialization, annealing, and level carrying

**Missing:** initialization and whether chains persist across levels.

**Assumption:** chains start from freshly drawn data samples (`x_0 ~ p_data`), **one chain per
evaluation particle**, and are **carried across the 15 levels** with `50` steps each (750 steps
total), in the order σ_1 = 0.5 → σ_15 = 0.01. Rationale: annealing from large to small noise is the
standard NCSN procedure and is the only reading under which "15 levels × 50 steps" is a meaningful
budget. No clipping or projection to the grid (Table 1's escape rates leave no room for
projection).

**Impact:** medium-high.
**Sensitivity check:** `init ∈ {data, uniform_in_grid, gaussian}`, 3 seeds, `L ∈ {4,6}`.

---

## A-18 — Score-error map construction

**Missing:** resolution, plotted extent, normalization, noise protocol.

**Assumption:** a `256 × 256` evaluation lattice on `[−L, L]²` (extends one half-extent beyond the
grid on each side, so "near and beyond the edge" is visible), absolute error
`‖s_θ(x,k) − s_true(x)‖₂` at the **single fixed σ = 0.15** (i.e. *not* averaged over noise levels:
the error is evaluated at the smoothed true score `s_{σ}(x) = ∇ log p_{σ}(x)`), averaged over 16
independent smoothing-noise realizations, with mode centers and the grid box drawn as the paper's
caption specifies. Both absolute and relative (`‖Δs‖/‖s_true‖`) maps are stored; the figure labels
which is shown.

**Impact:** low-medium (qualitative figure) but it must be labelled because the paper's map is
unlabelled as to normalization.

---

## A-19 — Baseline architectures

**Missing:** RFF lengthscale, MLP depth/activation, energy-vs-score head, initialization.

**Assumption:** both baselines are scalar energies with `s = −∇E` (A-03), noise-level-conditioned
by concatenating a learned embedding of the level index onto the input, one hidden layer of width
19 for the MLP with `tanh` activation (**untuned**, matching the paper's own description), and
`200` RFF features with lengthscale set to the data scale (`γ = 1/(2·0.15²)`), also untuned.
Parameter counts are **measured, not assumed**, and reported next to the paper's 802/856.
A separately labelled tuned-baseline experiment (Phase 11) is kept strictly apart.

**Impact:** medium. The paper's 802/856 counts are not reproducible from canonical architectures
(audit §15); our counts will differ and this will be stated rather than papered over.

---

## A-20 — Secondary seed identities

**Missing:** which 5 seeds were used for the descriptive rows.

**Assumption:** seeds `42–46` (the first five of the primary block). Any 5-seed number in this
project is labelled descriptive and is never used in a formal test.

**Impact:** low.

---

## A-21 — Precision, determinism, and hardware

**Missing:** all three are unstated (the paper only says "CPU, PyTorch 2.x").

**Assumption:** `float32` for training and sampling; `float64` for all mathematical validation
(orthonormality, eigen-ordering, autograd-vs-finite-difference, stationary-variance tests).
Seeds set via `torch.manual_seed` / `numpy` / `random` plus `torch.use_deterministic_algorithms`
where it does not break the chosen ops; residual nondeterminism (e.g. `index_add`, some
reductions, cuDNN autotuning) is logged per run in `env.json`. Original work was CPU; using CUDA
here is a **documented deviation** that affects timing, not the protocol.

**Impact:** low on results, medium on run-to-run bitwise reproducibility.
