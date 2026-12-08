# MATHEMATICAL SPECIFICATION

Equations, conventions and provenance for the mathematical core implemented in Phase 4.
Every choice is tagged **[A]** (stated in the paper), **[C]** (assumption introduced because the
paper is silent — see `ASSUMPTIONS.md`), or **[I]** (inference by this audit from the paper's own
numbers, documented with its evidence).

Nothing in this document is a proof. Where a claim would need a theorem (decay rates, stability,
convergence guarantees), the text says what was *measured* and with which tolerance.

---

## 1. Domain, grid, spacing

**[A]** "bounded grid of extent L" with "64 nodes fixed" for all L (Table 0).

**[C, A-02]** The interval is centred: ``Ω = [−L/2, L/2]``. Evidence: the paper's escape threshold
`|h| > L/2` is only an "outside the grid" test if the half-extent is `L/2`.

**[C, A-02]** Nodes include both endpoints, uniform:

```
x_j = −L/2 + j·s,   j = 0 … N−1,   s = L/(N−1),   N = 64
```

**[I]** Evidence for `s = L/(N−1)` rather than `L/N`: with `κ = 1.5·s`, the value at `L = 4` is
`1.5·4/63 = 0.095238`, i.e. exactly 5.00 % below the paper's fixed `κ = 0.1`. The alternative
`L/N` convention gives `0.09375`, which is 6.67 % below — 33 % further off. This is a consistency
argument, not a statement in the paper.

**Distance beyond the grid**: ``d(x) = max(|x| − L/2, 0)``.

---

## 2. Laplacian eigenfunctions

**[A]** The model expands a potential "in products of Laplacian eigenfunctions" (abstract, §1).
**[C, A-02]** Boundary condition and the analytic-vs-graph choice are not stated; Neumann
(cosine) is the default, with Dirichlet implemented so the choice is testable.

Neumann on ``[−L/2, L/2]`` (``u'(±L/2) = 0``):

```
ψ_0(x) = 1
ψ_m(x) = √2 · cos( m·π·(x + L/2) / L ),     m = 1, 2, …
−ψ_m'' = λ_m ψ_m,                            λ_m = (m·π/L)²
```

Dirichlet on the same interval (``u(±L/2) = 0``):

```
ψ_m(x) = √2 · sin( m·π·(x + L/2) / L ),     m = 1, 2, …
λ_m = (m·π/L)²
```

**Inner product** (**[C]**, chosen to make the normalization statement precise):

```
⟨f, g⟩ = (1/L) · ∫_{−L/2}^{L/2} f(x) g(x) dx
```

so that ``⟨ψ_m, ψ_n⟩ = δ_mn`` exactly.

**Discrete equivalent**: trapezoid weights ``w_j = (s/L)·[½, 1, …, 1, ½]``, ``Σ_j w_j = 1``.
The composite trapezoid rule is exact for trigonometric polynomials of degree `< N`, so
``Σ_j w_j ψ_m(x_j) ψ_n(x_j) = δ_mn`` for all ``m + n ≤ N − 1``. With ``M = 30`` and ``N = 64``
the largest sum is ``58 ≤ 63``, so the discrete Gram matrix is the identity to rounding.

**Two discretisation facts measured in G2** (both are findings, not assumptions):

1. The *analytic* modes satisfy the eigenvalue equation to machine precision when differentiated
   twice by autograd (relative residual `2.7e-16`).
2. The discrete operator must be chosen with care. The bare path-graph Neumann Laplacian has
   spectrum

   ```
   λ_m^naive = (4/s²)·sin²( m·π / (2N) )
   ```

   which converges to `(mπ/L)²` only at **O(1/N)** — its uniform measure spans `N·s`, not `(N−1)·s`,
   giving a leading factor `((N−1)/N)² = 0.969` at `N = 64`. The lumped-mass (finite-element)
   operator ``K v = λ M v`` with trapezoidal mass `M` — the discretisation consistent with our
   inner product — converges at **O(s²)** (measured rate 2.04 per doubling of N). G2 validates
   against the latter and reports the former as a documented caveat.

Note the practical consequence: with `M = 30` modes on `N = 64` nodes, modes near `m ≈ 30` are at
~94 % of the grid's Nyquist limit. The analytic table is exact there, but any finite-difference
reading of those modes is not. This matters for interpreting the paper's `M = 30` at `N = 64`.

---

## 3. Normalized RBF interpolation

**[A]** "normalized RBF interpolation" of grid-tabulated eigenfunctions (§1). **[C, A-05/A-06]**
kernel family, bandwidth convention and stabilization.

```
w_j(x) = φ(|x − x_j|; κ)
W(x)   = Σ_j w_j(x)
û(x)   = Σ_j [ w_j(x) / W(x) ] · u(x_j)
```

```
φ_gauss(r)   = exp( −r² / (2κ²) )          [C] default
φ_laplace(r) = exp( −r / κ )               [C] alternative, for the A-05 sensitivity check
```

**Max-shift stabilization** (exact algebra, not an approximation): since the normalized weights are
invariant to a common factor,

```
w_j(x) = exp( log w_j(x) − max_k log w_k(x) )
```

The shift is detached, so the value is identical to the naive form wherever that form is
representable, and the gradient is unchanged because the shift cancels analytically. Without it,
beyond roughly `39κ` in float64 every weight underflows and the naive form is `0/0 = NaN` — in
exactly the far-field regime the paper is about. `tests/test_rbf_normalization.py` demonstrates the
underflow rather than asserting it.

**Partition of unity**: every row sums to 1 to `2.2e-16`, at the centre, at the boundary, and up to
`50κ` outside (G3).

**The interpolant is a smoother, not an interpolant, at the paper's κ.** With `κ = 0.1` and
`s = 0.0635`, the neighbour weight at a node is `exp(−s²/(2κ²)) = 0.82`, so evaluating at `x_j`
returns a local average, not `u(x_j)` (measured deviation `5.7e-2`). It approaches the node value
only as `κ/s → 0` (`1.0e-10` at `κ = 0.01`). This is a property of the stated construction, not a
defect, but it means "tabulated basis" must not be read as "exactly reproduced at nodes".

**Refused extension**: polynomial augmentation. The paper's phrase "up to explicit polynomial
terms" does not specify a degree or coefficient convention, so `poly_degree != 0` raises instead of
guessing (A-06). Adding a guessed term would silently change capacity.

---

## 4. Energy model (candidate formulation S1)

**[A]** "Separable spectral energy", potential expanded in products of Laplacian eigenfunctions;
`M = 30`, `R = 24`, "818 parameters"; untuned beyond that choice.

**[C, A-01]** The functional form is **not** in the paper. Implemented candidate:

```
E_θ(x, k) = Σ_{r=1}^{R} g[k, r] · a_r(x₁) · b_r(x₂)
a_r(x₁)   = Σ_{i=1}^{M} A[r, i] · û_i(x₁)
b_r(x₂)   = Σ_{j=1}^{M} B[r, j] · û_j(x₂)
```

with `û` the **RBF-interpolated** tabulated mode — this is what makes the model saturate outside
the grid — and `k` the discrete noise-level index. Parameters: `A, B ∈ R^{M×R}`,
`g ∈ R^{K×R}`.

**There is no additive per-level constant `c[k]`.** A constant depending only on `k` cancels in
`s = −∇E`, so it would be an unidentifiable parameter. An earlier draft included it, which is what
made an exact 818-parameter configuration possible; that coincidence was a reason to remove it.

Capacity modes, all measured (`G6`):

| mode | parameterization | params | vs 818 |
|---|---|---|---|
| `paper_symbols` | S1 with `M=30, R=24` (the paper's integers) | **1800** | +120 % — **not matched** |
| `dense` | full tensor product `C ∈ R^{30×30}` + per-level gain | **915** | +11.9 % |
| `capacity_matched` | S1 with `M=29, R=11` (closest form to 818) | **803** | −1.8 % |

The primary model does **not** match the paper's capacity and is never described as matched.

**Baselines** (**[C, A-19]**):

```
RFF:  E(x,k) = Σ_f w_f cos(W_f·x + b_f) + c[k]        815 params
MLP:  [x₁, x₂, k/(K−1)] → 19 → 19 → 19 → 1             856 params
```

`W` and `b` count as parameters because the paper's "200 features (802 params)" only follows if the
features are counted (`2·200 + 200 + 200 + 2 = 802`). The MLP's 856 is reproduced by a
3-input, 3-hidden-layer width-19 network; the audit listed this reading before implementation, and
it establishes only that the count is consistent, not that the paper used it.

---

## 5. Score — the single canonical definition

**[C, A-03]** The paper never writes the score, but "energy", "potential" and "gradients vanish"
imply a scalar energy. Implemented once, in `EnergyModel.score`:

```
s_θ(x, k) = −∇_x E_θ(x, k)
```

computed with `torch.autograd.grad`, never by a separate formula. Sign convention verified on a
quadratic with a known score, and verified explicitly that a step along the score decreases the
distance to the well's centre.

**Gradient check (G4)**: autograd score versus central differences of the energy at seven points
(centre, interior, boundary corner, boundary edge, `1κ` outside, `5κ` outside, `10κ` outside), with
`h ∈ {1e-4, 1e-5, 1e-6}`. Measured maximum relative error `5.0e-8`, absolute `~1e-10`. Report every
step size, not only the best one.

---

## 6. Saturation of the interpolated basis

The paper's stated observation (§1): the discrete derivative "vanishes exponentially in distance
measured in units of κ". This is implemented as a **measurement**, not as an assumption, and the
result is reported whatever it shows.

Two-node argument (a derivation, not a theorem about the full interpolant):
beyond the last node, adjacent Gaussian weights differ by a fixed log-ratio per unit distance,

```
d/dx [ log w_{j−1} − log w_j ] = −s/κ²
```

so the normalized interpolant tends to the last node's value with **exponential** rate `s/κ²` per
unit distance, i.e. `s/κ` per unit of `d/κ`. For a Laplace kernel the same argument gives rate
`s/κ` per unit distance — but the Laplace case is degenerate, see below.

Measured (mode `m = 1`, `N = 64`, fit window `d ∈ [0.5, 3]`), reported in
`results/validation/saturation.json`:

| kernel | L | κ | exp fit R² | gauss fit R² | fitted slope | predicted `−s/κ²` |
|---|---|---|---|---|---|---|
| gaussian | 4 | 0.1000 | **1.0000** | 0.966 | −6.364 | −6.349 |
| gaussian | 4 | 0.0952 | **1.0000** | 0.966 | −7.009 | −7.000 |
| gaussian | 6 | 0.1000 | 0.995 | 0.958 | −9.455 | −9.524 |
| laplace | 4 | 0.1000 | 0.053 | 0.067 | (meaningless) | — |
| laplace | 6 | 0.1000 | 0.064 | 0.041 | (meaningless) | — |

**Findings.**

1. **Gaussian kernel**: the decay is exponential in `d` and the measured rate matches the two-node
   prediction to 0.2–0.7 %. An exponential fits far better than a Gaussian (`R² = 1.0000` vs
   `0.966`), which is worth stating because "Gaussian kernel" invites the opposite guess: it is the
   *ratio* of two weights, not a weight, that sets the decay.
2. **Laplace kernel**: the derivative is **identically zero** outside the grid (relative magnitude
   `1e-15` immediately beyond the edge), not merely exponentially small. Beyond the last node every
   weight carries the same factor `exp(−x/κ)`, so the normalized interpolant is exactly constant.
   The `R²` values in the table are fits to floating-point noise and are reported only to show that
   nothing was cherry-picked.
3. The exponential regime is observable only up to `d ≈ 3–4` in float64; beyond that the weight
   ratio falls below representable resolution and the curve is the rounding floor (~`1e-13`
   relative), visible as the ragged tail in `figures/validation/saturation.png`.

**No theoretical claim is made.** The numbers above are measurements on one mode at one grid size;
the paper's prose suggests a general statement that this project neither proves nor refutes.

---

## 7. Conventions summary

| quantity | convention | provenance |
|---|---|---|
| domain | `[−L/2, L/2]²` | [C] A-02 |
| nodes | 64, endpoints included, `s = L/(N−1)` | [A] + [I] |
| basis | Neumann `√2·cos(mπ(x+L/2)/L)`, `λ=(mπ/L)²` | [C] A-02 |
| inner product | `(1/L)∫`, trapezoid discrete | [C] |
| kernel | Gaussian `exp(−r²/2κ²)`, max-shifted | [C] A-05/A-06 |
| normalization | partition of unity | [A] |
| energy | S1 rank-structured separable | [C] A-01 |
| score | `−∇E` by autograd, defined once | [C] A-03 |
| dtype | float32 experiments / float64 validation | [C] A-21 |
| device | selected centrally, never in models | [C] D12 |
