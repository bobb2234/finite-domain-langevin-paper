# METRIC SPECIFICATION (Phase 7, Stage 3) — hit rate and escape

**Headline:** **A-14 remains unresolved from the paper.** The paper never defines "hit", the
quantity `h`, the hit radius, or "relative escape". What follows separates (i) everything the PDF
does say, (ii) what its own numbers *deduce* about the metric's granularity, and (iii) the
operational metric this project implements as an explicit, parameterised **[C]** assumption.

Tags: **[A]** stated in the paper, **[C]** assumption (`ASSUMPTIONS.md`), **[I]** deduction from
the paper's own numbers, **[D]** implementation decision.

---

## 1. Exhaustive evidence audit for "hit"

Every occurrence of the word "hit" in `paper/research.pdf` (via `paper/research_layout.txt`):

| # | Location | Text | What it establishes |
|---|---|---|---|
| H1 | Abstract, p.1 | "hit rate rises from 0.271 at L=4 to 0.517 at L=6" | **A**: the metric exists, is per run, and is a rate |
| H2 | Table 0, p.2 | — (no metric row) | nothing; the protocol table omits the metric |
| H3 | Table 1, p.2 | column header "Hit rate", rows "0.058±0.004 … 0.501±0.026" | **A**: a scalar per (L, seed-set), reported as mean ± SD over seeds |
| H4 | Table 2, p.2–3 | column header "Hit rate" | **A**: same metric used under κ-scaling and both ε |
| H5 | §4.3, p.3 | "RFF-200 … hit 0.389±0.023; MLP-w19 … hit 0.438±0.031; oracle 0.796±0.009" | **A**: the metric is applied to the oracle *sampler* too, so it is not model-specific |
| H6 | §4.3, p.3 | "On the second task … L=4 hit 0.044±0.006, L=6 hit 0.478±0.073, oracle 0.741±0.015" | **A**: same metric on a 4-mode task |
| H7 | Figure 1 caption, p.3 | "Hit rate and relative escape versus L" | **A**: hit rate is plotted per L; "relative escape" is a separate, undefined quantity |
| H8 | Table A1, p.5 | "Per-seed hit rates"; values 0.278, 0.290, …, 0.509 | **A**: one value per (seed, L) |
| H9 | §5, p.4 | "the oracle gap (0.52 vs 0.80)" | **A**: model 0.52 vs oracle 0.80 at the same metric |
| H10 | §6 Limitations, p.4 | — (metric ambiguity not mentioned) | nothing |
| H11 | Reproducibility, p.5 | file names only (`main_sweep.json`, …) | nothing; code unavailable (placeholder URLs) |

**There is no definition, no appendix, no equation, no footnote, and no figure caption that
defines a hit, a radius, `h`, a per-mode criterion, or a component-identity criterion.** The
audit's original finding (`PAPER_AUDIT.md` §13, §22 item 1) stands unchanged.

### 1.1 What the paper's own numbers do decide — and it is only granularity

| Deduction | Evidence | Class |
|---|---|---|
| **The rate is per particle, not per mode.** | A per-mode rate over 9 uniform modes would be a multiple of 1/9 = 0.111. Table A1 contains 0.278, 0.290, 0.261, 0.286, 0.281, 0.264, 0.222, 0.230, 0.292, 0.305 — none is `k/9`. Table 1 adds 0.517, 0.183, 0.039, 0.077, 0.058, 0.234, 0.621, 0.895, 0.902, 0.614, 0.540, 0.269. No `k/9` among them. | **I** |
| **The denominator is a multiple of 1000.** | 0.519 = 519/1000 with 519 coprime to 1000; 0.183, 0.077, 0.039 likewise. A fraction `k/n = 0.519` in lowest terms requires `n` divisible by 1000. 1000 is the smallest consistent sample size. | **I** (A-15) |
| **Duplicates count as separate successes.** | If the rate is per particle, two particles in the same mode are two hits. This follows from the per-particle reading, not from a sentence in the paper. | **I** |
| **The metric is applied identically to the model and to the oracle.** | H5, H6, H9 report one "hit rate" for each. | **I** |
| **A perfect sampler would not score 1.0.** | Oracle = 0.796 (9-mode task) and 0.741 (4-mode task) — an imperfect *sampler* under the same metric. The metric's attainable ceiling is unknown and cannot be used to pin a radius. | **I** |
| **Hit is not simply "inside the grid".** | At L=3, hit = 0.058 while `Esc(>L/2) = 0.902`: 9.8 % of particles are inside the grid but only 5.8 % hit, so the hit criterion is stricter than grid membership. | **I** |
| **Hit is not simply "not escaped".** | At L=6, `Esc(|h|>2) = 0.183`, so 81.7 % are within `|h|≤2`, yet hit = 0.517. Being inside a 4×4 box is far from sufficient. | **I** |
| **The radius is not `σ = 0.15`.** | Not decidable from the paper; σ = 0.15 appears only in the score-error-map context (§4.3, Figure 3). Any use of it as a radius is an assumption, not a reading. | **I** (negative) |

### 1.2 What remains undecidable

Not recoverable from the PDF, in any wording, appendix, table, figure or caption:

1. Whether a hit is a **distance-to-centre** test, a **mixture-component identity** test (the
   generating label), or a **basin-of-attraction** test.
2. The **radius value**, whether it is fixed across L, whether it is scaled by `σ_data`, by `L`,
   or by grid spacing.
3. Whether a particle must be inside the radius of **one** mode, **all** modes, or its **nearest**
   mode.
4. Whether the rate is computed on the **final** positions only or over the trajectory.
5. The norm used for the distance (ℓ2 vs ℓ∞), and the tie/inclusivity conventions.
6. Whether any particle is excluded (e.g. escaped particles) before the rate is computed.
7. Whether `r_hit` relates to the "oracle-sampler reach" of §5 at all.

**A-14 remains unresolved from the paper.** No value of `r_hit` is inferred from 0.271, 0.517,
0.519 or any other reported rate, and none will be tuned towards them.

---

## 2. Operational metric — explicit **[C]** definition

Implemented in `src/metrics/hit_rate.py`. The radius is a **required argument**; the default is
read from `metrics.hit_radius` in `configs/base.yaml`, never hardcoded inside a function.

### 2.1 Definitions

Let `x_i ∈ R²`, i = 1..N be the **final** particle positions of one run; `μ_k`, k = 1..K, the
mixture centres in index order; `r = r_hit` a scalar radius.

```
d_i          = min_k ‖x_i − μ_k‖₂                     (distance to the nearest centre, ℓ2)
hit_i        = 1[ d_i ≤ r ]                           (inclusive: exactly on the radius is a hit)
hit_rate     = (1/N) Σ_i hit_i          for N > 0
hit_rate     = null                     for N = 0    (explicitly undefined, not 0)
nearest_i    = argmin_k ‖x_i − μ_k‖₂                  (ties → lowest index k)
occupancy_k  = #{ i : hit_i = 1 and nearest_i = k }
unique_modes = #{ k : occupancy_k ≥ 1 }
all_modes_hit = (unique_modes == K)
no_modes_hit  = (unique_modes == 0)
```

**Conventions fixed by this document (each one is an assumption, not a reading):**

| Convention | Choice | Why |
|---|---|---|
| Distance | ℓ2 (Euclidean) | the natural distance for a Gaussian mixture; ℓ∞ is available via `metrics.hit.norm` and both are reported for the escape metrics |
| Boundary | **inclusive** `≤` | the paper does not say; inclusive makes the test stable under floating-point equality and is stated once here |
| Multiplicity | one particle contributes at most one hit, even inside two radii | per-particle rate (deduced in §1.1) |
| Duplicates | two particles in the same mode are two hits | same deduction |
| Assignment | a hit is credited to the **nearest** centre (ties → lowest index) | makes per-mode occupancy well defined without a second convention |
| Domain | the hit test **does not depend on L** | otherwise the L-comparison would be circular; this is the same reasoning as A-14's original note |
| Zero particles | `hit_rate = null`, count fields 0 | 0/0 must not silently become 0.0 |
| Position used | final positions after the last level | the paper reports one rate per run; the trajectory is stored so an alternative convention can be recomputed later without retraining |

### 2.2 Why `r_hit = 0.30` (and why it is not tuned)

The default was fixed in `ASSUMPTIONS.md` A-14 **before Phase 7 existed** (`configs/base.yaml`
carries `metrics.hit_radius: 0.30` since Phase 4). The recorded reasoning: with `σ_data = 0.15`,
`r = 2σ_data`; a smaller radius (0.25) would make even an exact sample miss ~25 % of the time,
leaving no room for an oracle gap. That is a *consistency* argument about the mixture scale, not a
fit to the paper's rates. **Phase 7 does not change it, sweep it, or compare it with anything.**
The sensitivity sweep over `r_hit ∈ {0.20, 0.25, 0.30, 0.35, 0.40}` remains scheduled for a later
phase and is recomputable from stored samples (A-14's mitigation).

### 2.3 Escape metrics

`h` is the **particle position vector** — **I** from the Figure 3 axis labels ("h1", E8), which
name `h` as a coordinate axis, and from E6 (the two escape rules coincide at L = 4, where L/2 = 2,
i.e. they threshold the same quantity at the same value).

```
Esc(|h| > 2)   = fraction of final particles with ‖x‖ > 2
Esc(> L/2)     = fraction of final particles with ‖x‖ > L/2
```

* Norm: `‖·‖∞` by default (`metrics.escape.norm: linf`, A-14), with `‖·‖₂` also reported so the
  choice is visible.
* Inequality is **strict** (`>`), matching the paper's notation.
* `fraction_outside_domain` = fraction with any coordinate outside `[-L/2, L/2]` (per-coordinate
  test), reported separately from `Esc(> L/2)` because the two coincide only under ℓ∞.
* **"Relative escape"** (H7) is never defined by the paper. This project does **not** invent a
  ratio in Phase 7: it reports the absolute fractions and labels them. Defining
  `escape_rate / oracle_escape_rate` remains an open **[C]** item that needs an oracle run under
  the same schedule, which is out of scope here.

### 2.4 Additional diagnostics (Stage 7), same module

| Quantity | Definition |
|---|---|
| `distance_min`, `distance_median`, `distance_max` | over all final particles, to the nearest centre |
| `hit_distance_mean` | mean distance to nearest centre over hits only |
| `occupancy` | per-mode count, index order, plus `occupancy_fraction` |
| `unique_modes_reached` | count of modes with occupancy ≥ 1 |
| `empty_modes` | list of mode indices with occupancy 0 |
| `n_particles`, `n_hits` | raw counts so any rate can be re-derived |
| `hit_fraction_by_component` | hits grouped by the *generating* component label (available because the initial particles come from the mixture); this is **not** the metric and is labelled as a diagnostic |

---

## 3. Unit tests implemented before any sampling (Stage 4)

`tests/test_hit_metric.py`, synthetic points with hand-computable answers. The radius used in the
tests is chosen per test for arithmetic clarity and is unrelated to any result.

| # | Case | Expected (and asserted) |
|---|---|---|
| 1 | point at an exact centre | hit; `d = 0`; occupancy on that mode |
| 2 | point exactly on the radius | **hit** (inclusive convention) |
| 3 | point at `r + 1e-6` | miss; rate 0 |
| 4 | point halfway between two modes (distance > r) | miss; nearest-mode assignment still defined |
| 5 | duplicate particles on the same mode | rate = 2/N (duplicates count), occupancy = 2 |
| 6 | particles on different modes | rate = 3/N, `unique_modes = 3`, occupancy each 1 |
| 7 | zero particles | `hit_rate is None`, counts 0, no division error |
| 8 | all modes occupied | `all_modes_hit = True`, `unique_modes = K` |
| 9 | no modes occupied | `unique_modes = 0`, `no_modes_hit = True`, rate 0 |
| 10 | points outside the domain | still evaluated by distance; a point outside but within `r` of a centre is a hit, and the domain test does not change the hit count |
| 11 | two centres, point within `r` of both | single hit, credited to the nearest (tie → lower index) |
| 12 | ℓ2 vs ℓ∞ switch | a point at `(0.9r, 0.9r)` from a centre is a hit under ℓ∞ and a miss under ℓ2 — proves the norm is an explicit parameter |
| 13 | escape metrics | hand-built positions verify `>2`, `>L/2`, strict inequality at exactly the threshold, and `fraction_outside_domain` |
| 14 | radius is an argument | the same points give different rates for two radii; no global constant is read |

**Ambiguities encoded explicitly, not guessed away:** on-radius is a hit (test 2); outside-domain
does not change a hit (test 10); multi-centre overlap is one hit (test 11); zero particles is
null (test 7).

---

## 4. What the metric does and does not license

**Does.** Gives a deterministic, auditable, radius-parameterised success fraction, per-mode
occupancy and escape fractions, computed from stored samples, so:
* every rate can be recomputed for another radius without re-sampling;
* an L-comparison would be non-circular (the radius does not depend on L);
* the number counts (`n_hits`, `occupancy`) are stored beside every rate, so rounding can be
  checked.

**Does not.** Establish that these are the paper's metrics. The paper defines neither "hit" nor
`h`. Any absolute comparison of a rate produced here with 0.271, 0.517, 0.796 or any other
reported value is therefore **uninterpretable** and must not be made — not in Phase 7, and not
later without an explicit statement that the definitions differ by an unquantified amount.
