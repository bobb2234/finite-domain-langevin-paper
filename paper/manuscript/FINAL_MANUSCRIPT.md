# Descriptive Limits of $\rho = d/\sigma$ in Finite-Domain Score-Based Langevin Sampling: A From-Scratch Reimplementation and Four-Family 2-D Study

**Author:** Bahaa Aldeen Altellawi

**Affiliation:** Arab International University (AIU), Daraa, Syria

## Abstract

Score-based Langevin samplers on bounded domains can lose mass across boundaries. This study asks whether the dimensionless clearance $\rho=d/\sigma$ is a useful descriptive coordinate for such finite-domain effects. We reimplemented the model from scratch, without access to the original implementation, and evaluated it in a controlled four-family, two-dimensional design with 27 geometry conditions and 175 nested runs. Hit fractions rise with $\rho$, and normalized hit is comparatively tight at high $\rho$, but that tightness is partly definitional and the normalization contrast is not statistically significant. Escape is not universally collapsed by $\rho$: after separating observed from ideal target escape, $L$ is the stronger in-sample descriptive predictor than $\rho$ for absolute-escape excess, but this result is confounded in Family C and neither predictor transfers stably under leave-one-family-out evaluation. Conditions ($n=27$), not runs, are the inferential units. The design does not support causal separation of mass truncation, score distortion, or sampler effects.

**Keywords:** score-based models; Langevin dynamics; finite-domain effects; spectral energy models; denoising score matching; boundary normalization; empirical characterization

---

# 1. Introduction

## Scientific Positioning

This paper investigates the descriptive usefulness and limitations of

$$\rho = \frac{d}{\sigma}$$

for characterizing finite-domain effects in score-based Langevin sampling with separable spectral energy models. Here $d$ is the Euclidean distance from the outermost mode centre to the nearest boundary, and $\sigma$ is the standard deviation (Gaussian width) of the target Gaussian mixture components. In this project $\sigma$ is also the geometric length scale: family C rescales the whole geometry with $q=\sigma/0.15$, so that $L/\sigma$ and $\Delta/\sigma$ are held fixed while the absolute scale changes. The reference value is $\sigma_{\mathrm{ref}} = 0.15$. Family C varies $\sigma\in\{0.10,0.20,0.30\}$ across three scale copies (12 of the 27 conditions); the other families hold $\sigma=0.15$.

Several quantities that are sometimes conflated with $\sigma$ are distinct in the frozen implementation and must not be substituted for it:

| Symbol | Meaning | Frozen value / source | Varies across conditions? |
|---|---|---|---|
| $\sigma$ | Standard deviation of the target Gaussian mixture components (target Gaussian width); geometric length scale used in $\rho=d/\sigma$ | Section 3.4; Table 4.1 | Yes — only in Family C ($0.10,0.20,0.30$); all other families hold $\sigma=0.15$ |
| $\sigma_{\mathrm{ref}}$ | Reference scale used only to define the normalized escape thresholds | $0.15$ (analysis setting) | No |
| $\varepsilon$ | Langevin step size in $x \leftarrow x + (\varepsilon/2)\,s(x) + \sqrt{\varepsilon}\,z$ | $0.005$, half-$\varepsilon$ convention | No — 0.005 for all 175 runs |
| $\kappa$ | RBF interpolation bandwidth of the spectral energy model | Fixed $\kappa=0.1$ | No |
| DSM noise schedule | Gaussian noise levels used to train the denoising score model | $\sigma_{\max}=0.5$, $\sigma_{\min}=0.01$, 50 steps per level | No |
| Fixed hit radius | Absolute hit radius used by `hit_fixed` | $0.30$ in original units | No |

In particular, $\sigma$ is **not** the RBF kernel bandwidth $\kappa$, **not** the Langevin step size $\varepsilon$, and **not** a DSM noise level. The project does not claim that $\sigma$ sets the effective range of a Langevin update; the update magnitude is controlled by $\varepsilon$, and the score is evaluated at the DSM noise levels above.

The project does not present $\rho=d/\sigma$ as a newly discovered universal law. It provides a controlled cross-family empirical characterization that documents both the descriptive scope and the limits of $\rho$ as an organizing variable. All statements about "effects" below are statements about observed associations in the frozen measurements, not about identified causal mechanisms.

**Contribution.** The paper's contribution is a controlled cross-family empirical characterization:
it measures how hit and escape outcomes of a standard, unadjusted, unprojected DSM-Langevin sampler
vary with $\rho=d/\sigma$ across four deliberately varied geometric families (27 conditions, 175
nested runs), and it documents where that description holds and where it fails. The claim is
descriptive and is scoped to the audited literature search; no universal law, causal mechanism, or
new method is proposed.

---

## 1.1 Motivation

In idealized settings with an exact score and suitable confinement, score-based Langevin sampling constructs Markov chains whose stationary distribution approximates a target density. That background is distinct from the finite-step, annealed, unprojected sampler used in this study, for which no normalizable stationary law is claimed. On a bounded domain, the sampler used here is neither reflected nor projected, so samples can leave the domain and the measured hit and escape fractions are empirical descriptors of the resulting behaviour. The observed values co-vary with domain geometry, with the target Gaussian width $\sigma$, and with the accuracy of the learned score near the boundary. The project measures these associations; it does not isolate a causal contribution of any one factor.

A natural hypothesis is that a dimensionless boundary coordinate such as $\rho=d/\sigma$ might organize the measurements. If the target Gaussian width is the natural unit for boundary distance, then measuring distance-to-boundary in those units could describe variation across domain sizes and scales. Prior work on score matching for truncated or bounded densities (Williams & Liu 2022; Fan et al. 2026; Wang & Kanamori 2026) modifies the estimation objective to handle boundary terms, but does not test $\rho=d/\sigma$ as an empirical organizing variable for downstream Langevin hit and escape outcomes.

The question addressed here is therefore descriptive: across four deliberately varied geometric families, how much of the variation in hit and escape endpoints is described by $\rho=d/\sigma$, and where does that description fail? A companion question is methodological: because seeds are nested within one geometry, run-level $n=175$ observations are not 175 independent geometry conditions, and geometry-level statements should be made at the condition level ($n=27$).

---

## 1.2 Hit and Escape Endpoints

Both endpoint families are computed from the absolute final particle positions. They are not
trajectory-wide statistics, and they are not displacement from a particle's starting position. The
formal definitions, with their equations, are given in Section 3.10 and fixed for the design in
Section 4.7.

**Hit endpoints.** The distance is from each particle's final position to the nearest mode centre,
and both thresholds are inclusive ($\le r$). `hit_norm_c2` uses the normalized radius $r=c\sigma$
with $c=2.0$, which equals $0.30$ at $\sigma_{\mathrm{ref}}=0.15$; `hit_fixed` uses the absolute
radius $r=0.30$ in original units, independent of $\sigma$.

**Escape endpoints.** Escape compares the infinity norm of the absolute final coordinate,
$\lVert x_i^{\mathrm{final}}\rVert_\infty=\max_j |x_{ij}^{\mathrm{final}}|$, against a threshold,
strictly. `escape_abs_2` and `escape_abs_3` use the absolute thresholds $2.0$ and $3.0$.
`escape_norm_q1` and `escape_norm_q2` divide that norm by $\sigma$ and compare it with the fixed
constants $q_1=2.0/0.15\approx13.3333$ and $q_2=3.0/0.15=20.0$, so the coordinate threshold is
$T=q\sigma$.

Three arithmetic facts follow from these definitions and constrain every later comparison.

(i) **Identity at $\sigma=0.15$.** In the 15 conditions of Families A, B and D, $q_1\sigma=2.0$ and
$q_2\sigma=3.0$, so `escape_norm_q1` is numerically identical to `escape_abs_2` and `escape_norm_q2`
to `escape_abs_3`. The identity fails in Family C, where $\sigma\in\{0.10,0.20,0.30\}$ and the
normalized endpoints evaluate different absolute thresholds.

(ii) **Wall coincidence is condition-specific.** A threshold can lie inside the domain, exactly on
the wall, or beyond it. The absolute threshold $2.0$ is wall-coincident in 5 of 27 conditions
(`A_varying_L__r0` and the four Family C conditions with $\sigma=0.10$, where $L/2=2.0$); $q_1$ is
wall-coincident in 1 of 27 (`A_varying_L__r0`) and lies strictly below the wall in the other 26;
$q_2$ is wall-coincident in 22 of 27 (all of B, C
and D) and lies above the wall in the five Family A conditions, where $L/2\in[2.0,2.6]$. In Family
C the coincidence arises because the geometry is rescaled with $\sigma$ ($L=40\sigma$), so
$L/2=20\sigma=q_2\sigma$ at every scale; in Family A the same $q_2$ is not wall-coincident because
$L$ is not tied to $\sigma$.

(iii) **Equal thresholds, not independent evidence.** Where a threshold equals $L/2$, the
corresponding normalized metric is algebraically identical to `outside_domain`, because both apply a
strict infinity-norm comparison.

The endpoints are therefore not four independent threshold tests, and the analysis does not count
them as independent evidence. The hit and escape families need not respond to geometry in the same
way, and both are reported.

---

## 1.3 Experimental Strategy Across Four Geometry Families

The study uses 27 conditions and 175 runs. Family A has 5 conditions and 45 runs; Family B has 5 conditions and 45 runs; Family C has 12 conditions and 60 runs; Family D has 5 conditions and 25 runs. The counts follow from the frozen condition table of Section 4.3: families A, B and D use the five $\rho$ values and the core/secondary seed rule (10 seeds at $\rho\in\{0,1,2,4\}$, 5 seeds at $\rho=0.5$), while Family C uses four $\rho$ values at each of three $\sigma$ scales with 5 secondary seeds.

- **Family A (`A_varying_L`)** — fixed target spacing and $\sigma=0.15$; domain extent $L=4+2d$, so $\rho=d/\sigma$ varies with $d$. 5 conditions.
- **Family B (`B_translate`)** — fixed $L=6$, spacing 2, $\sigma=0.15$; the whole lattice is translated so that $d$ changes at fixed domain size. 5 conditions.
- **Family C (`C_vary_sigma`)** — the whole geometry is scaled by $q=\sigma/0.15$, with $\sigma\in\{0.10,0.20,0.30\}$ and $\rho\in\{0,1,2,4\}$. This holds $L/\sigma$ and $\Delta/\sigma$ fixed and changes the absolute scale. 12 conditions (4 $\rho$ values $\times$ 3 scale copies), 5 seeds each.
- **Family D (`D_vary_spacing`)** — fixed $L=6$, $\sigma=0.15$; lattice spacing co-varies as $\Delta=3-d$. 5 conditions.

The condition, not the run, is the inferential unit for geometry-level statements ($n=27$). The 175 runs are seeds nested within shared geometries; treating them as 175 independent geometry observations would be pseudoreplication. This distinction is preserved throughout the manuscript.

---

## 1.4 Literature and Research Gap

The relevant work on score matching for bounded densities, boundary-aware samplers, finite-domain
Langevin dynamics, and spectral energy parameterizations is reviewed in Sections 2.1–2.4. Within the
audited search scope, the idea of normalizing boundary distance by a scale appears in prior work,
but no prior work performs the specific controlled cross-family comparison of hit and escape
outcomes under $\rho=d/\sigma$ across changed extent, translation, Gaussian width, and spacing. The
precise gap is:

> Within the audited search scope, no prior work empirically characterizes how hit-rate and escape
> outcomes of standard (non-reflected, non-projected) DSM-Langevin sampling vary with
> $\rho=d/\sigma$ across four controlled geometric families, or documents the condition-level limits
> of that characterization.

The project does not claim that $\rho$ is a universal organizing law. It documents the descriptive
value of $\rho$ for hit-rate variation and the qualified limits of that value. Statements of the
form "no prior work" are scoped to the audited search and are not claims of exhaustive literature
coverage.

---

## 1.5 Research Questions

The scientific questions are:

1. Does $\rho=d/\sigma$ descriptively organize hit-rate variation across the four families, and is the description family-specific or broadly applicable?
2. Does $\rho=d/\sigma$ descriptively organize escape variation, and how does its descriptive power compare with raw domain extent $L$? The comparison is descriptive and separates raw observed escape from ideal target escape implied by each condition's Gaussian mixture. It accounts for threshold identities and wall coincidences (absolute threshold coincident with the domain boundary in 5 conditions; admissible normalized $q_1$ coincident only in A at $\rho=0$; $q_2$ wall-coincident in 22/27 and excluded).
3. Is the observed hit-rate normalization pattern restricted to Family C, or does it also appear in families that hold $\sigma$ fixed?

The following are diagnostic and methodological questions. They are reported in the analysis but are not presented as independent literature gaps or as separate scientific discoveries:

- **D1 (diagnostic analysis).** How does `band_mass_1sigma` relate to $\rho=d/\sigma$? Is it a family-specific nonlinear recoding of $\rho$, or does it carry additional descriptive information? This is a recoding question about the measured geometries, not a claim of a new mechanism.
- **D2 (statistical methodology).** Are run-level $p$-values pseudo-replicated for geometry-level inference? Because seeds are nested within one geometry, the condition level ($n=27$) is the appropriate unit for geometry-level statements.
- **D3 (experimental scope).** The claims are conditional on the implemented setting: a separable spectral energy model, a finite two-dimensional domain, DSM training, unadjusted and unprojected Langevin sampling, and $\sigma$ variation only in Family C. The model/sampler combination defines the scope of the measurements; it is not itself claimed as a scientific gap.

---

## 1.6 Contributions, With Explicit Limits

1. **Controlled cross-family empirical characterization (central contribution).** A controlled comparison of $\rho=d/\sigma$ across four geometric families (varying extent, translation, Gaussian width, spacing), 27 conditions, 175 runs, and both hit and escape endpoints, for a standard, unadjusted, unprojected DSM-Langevin sampler. The design exposes where the description holds and where it does not. It is not claimed to be the first such study in any absolute sense; the claim is scoped to the audited literature search.

2. **Condition-level account of where the description holds.** The apparent normalization pattern for hit-rate is observed in Family C; in the fixed-$\sigma$ families normalization is an identity ($r_{\mathrm{hit}}/\sigma$ is constant because $\sigma$ is fixed), so no separate normalization effect is tested there. For escape endpoints, after separating raw observed escape from ideal target escape, $L$ remains descriptively stronger than $\rho$ for absolute-escape excess in-sample and under leave-one-condition-out refits, while for $q_1$ excess both predictors are weak; neither shows stable leave-one-family-out transfer. These are descriptive associations, not causal claims or claims of inferential superiority.

3. **No universal law and no causal decomposition.** The project does not claim a universal $\rho$ law, a causal boundary mechanism, or a quantified causal decomposition between mass truncation and score distortion; those descriptors are correlated properties of the same geometries.

4. **Explicit scope and methodological limits.** The claims are conditional on the implemented model, sampler and domain (D3 above). `band_mass_1sigma` is treated as a diagnostic recoding rather than an independent mechanism, run-level $p$-values are not treated as geometry-level evidence (D2), and no method-design contribution is claimed: the training objective is DSM, and the sampler is neither reflected nor projected.

---

## 1.7 Organization of the Paper

Section 2 reviews related work and states the remaining gap. Section 3 defines the target mixtures,
the four families, $\rho=d/\sigma$ with $\sigma$ as the target Gaussian width, DSM, the unadjusted
Langevin sampler, and the endpoint definitions. Section 4 covers condition construction, seed
nesting, the 27/175 counts, and the condition-level inferential unit. Section 5 reports the
descriptive hit and escape findings, the Family C restriction, the $L$-versus-$\rho$ comparison, and
the endpoint coincidences. Section 6 interprets the results within the audited literature and states
the limits of the design, and Section 7 restates the qualified descriptive finding and the scope of
the contribution. No section presents $\rho=d/\sigma$ as a newly discovered universal law or promotes
a descriptive association into a causal or inferential claim.

---

# 2. Related Work

## 2.1 Score Matching and Bounded Domains

Score matching estimates a score function by minimizing a divergence-like objective that avoids explicit density estimation (Hyvärinen 2005). The classical derivation uses integration by parts: for the boundary terms to vanish, the target density and the score must satisfy regularity and decay assumptions (for example, sufficient smoothness and decay at infinity). Classical score matching is therefore stated under assumptions that are natural on an unbounded domain, but the requirement is not "an unbounded domain" per se; it is the combination of regularity and decay needed to justify dropping the boundary terms. On a bounded domain those terms need not vanish, and the objective must be modified or weighted accordingly.

The implemented objective in this project is **denoising score matching (DSM)**: Gaussian noise is added to the data and the model is trained to match the score of the perturbed density (Song & Ermon 2019). This is distinct from classical score matching and from boundary-corrected score matching. DSM does not by itself remove finite-domain boundary effects; it changes the estimation problem, and the sampler used here remains unadjusted and unprojected. The DSM noise schedule is fixed (`sigma_max = 0.5`, `sigma_min = 0.01`, `steps_per_level = 50` in Table 4.2) and is separate from the target Gaussian width $\sigma$ used in $\rho=d/\sigma$.

Several lines of work modify score matching for truncated or bounded densities:

- **Liu, Kanamori & Williams (2022)** study parameter estimation for truncated densities with a weighted Fisher divergence whose weight is the shortest distance from a data point to the domain boundary. The weight is derived from a Stein-discrepancy argument and a finite-sample error bound. The estimator is not the same as the unweighted DSM objective used here.
- **Williams & Liu (2022)** extend truncated score matching to a Riemannian manifold with boundary, with applications to von Mises–Fisher and Kent distributions on the sphere. Their setting is a parametric manifold estimation problem, not a cross-family finite-domain Langevin study.
- **Shetty, Mahajan & Seelamantula (2026)** derive generalised score matching on open convex subsets of $\mathbb{R}^d$ as a small-neighbourhood limit of minimum probability flow, so that boundary terms vanish through the choice of weight. They establish convexity, consistency, and asymptotic normality for exponential families under boundary conditions. Their analysis concerns parameter estimation, not sampling outcomes.
- **Fan, Feng, Leng & Wu (2026)** study nonparametric density estimation and interaction-graph recovery on bounded product domains using boundary-weighted score matching (P-WSM). Their population result concerns edge exclusion between independent subsystems; it is not an analysis of Langevin hit or escape rates.
- **Wang & Kanamori (2026)** analyse the boundary term in score learning for reflected diffusion. They show that the term depends on a conormal trace, that the no-flux condition fixes its normal component while leaving other components unrestricted, and they give an exact hyperrectangle construction that can represent the true score under regularity assumptions. This is a reflected-diffusion setting, which the present project does not use.

Common to these works is a modification of the estimation objective or of the forward process to make the boundary tractable. The present project does none of those modifications: it uses a standard DSM objective and an unadjusted Langevin sampler, and it measures the empirical association between geometry and hit/escape outcomes.

## 2.2 Boundary Effects and Reflected or Projected Samplers

A separate literature handles boundaries by changing the sampler rather than the objective:

- **Reflected diffusion models** reverse a reflected stochastic differential equation on the support of the data, instead of thresholding or projecting after each step; this removes a training/generation mismatch (Lou & Ermon 2023).
- **Statistical guarantees for denoising reflected diffusion models** establish convergence rates in total variation under Sobolev smoothness, up to polylogarithmic factors of the minimax bound, for reflected rather than thresholded processes (Holk, Strauch & Trottner 2026).
- **Conormal-trace analysis** for reflected score learning identifies which boundary components the no-flux condition fixes (Wang & Kanamori 2026).

These works show that reflection, projection, or a boundary-aware forward process can change boundary behaviour. The present project deliberately does not adopt any of them: the sampler is unadjusted and unprojected, and the goal is to describe the empirical outcomes of that standard sampler, not to propose or evaluate a boundary correction. Consequently, results here do not carry over to reflected or projected samplers, and the project makes no claim that they do.

## 2.3 Langevin Dynamics on Finite Domains

Langevin algorithms on constrained domains have been analysed mainly through convergence guarantees:

- **Roberts & Rosenthal (1998)** derive optimal scaling for the Metropolis-adjusted Langevin algorithm (MALA), a Metropolis-corrected proposal derived from a Langevin diffusion. In their unconstrained asymptotic setting the proposal scale is $O(n^{-1/6})$ and the optimal acceptance rate is $0.574$. This concerns a Metropolis-corrected algorithm and proposal scaling; it is not a result about the unadjusted Langevin sampler used here, and it does not supply a step-size rule for it.
- **Zheng & Lamperski (2022)** analyse projected Langevin for non-convex losses over a compact convex domain with $L$-mixing data, obtaining an $O(T^{-1/2}\log T)$ deviation in 1-Wasserstein distance. This is a projected algorithm with a convergence guarantee, not an empirical study of unadjusted sampling.
- **Tu, Wang, Wang, Zhang & Zhu (2026)** introduce reflected anchored Langevin dynamics (RALD), a reflected diffusion that converges to non-differentiable targets on constrained domains by using a smooth anchored reference potential. Its Euler–Maruyama discretization with projection gives the RALMC algorithm, with explicit convergence bounds in 2-Wasserstein distance and an iteration-complexity statement made for fixed model parameters; the authors explicitly do not claim dimension-free dependence. The anchored construction and reflection are not used here.
- **Lelièvre & Nier (2015)** analyse the low-temperature asymptotics of the quasi-stationary distribution of overdamped Langevin dynamics in a bounded domain. They show that the hyperdynamics algorithm is exact in terms of state-to-state dynamics up to an exponentially small factor in the small-temperature limit, under relaxed assumptions on the energy landscape. This is a small-temperature asymptotic result for a different algorithm; it does not characterize the finite-temperature hit or escape rates measured here.

The present project does not derive a new convergence bound and does not adopt reflection, projection, anchoring, or hyperdynamics. It reports descriptive finite-sample measurements from a frozen, unadjusted sampler across four geometric families.

## 2.4 Spectral and Energy-Based Parameterizations

The project uses a separable spectral energy model with a fixed RBF interpolation bandwidth $\kappa=0.1$. This is an implementation choice for the score model, not a methodological contribution of the paper.

$\kappa$ is distinct from the target Gaussian width $\sigma$ used in $\rho=d/\sigma$ and from the DSM noise schedule. In particular, $\kappa$ is the RBF bandwidth of the model's basis, whereas $\sigma$ is the standard deviation of the target mixture components. The paper does not claim that $\kappa$ is a boundary scale, and it does not transfer results about $\kappa$ to $\sigma$.

The project makes no claim that this parameterization is novel, and it does not compare architectures. The empirical claims concern the relation between geometry and sampling outcomes under this fixed model, not the merits of the model class.

## 2.5 Empirical Finite-Domain Effects and Remaining Gap

Within the audited search, empirical work on finite-domain effects in score-based Langevin sampling
is limited. The closest works are theoretical or methodological: Liu, Kanamori & Williams (2022),
Williams & Liu (2022), Shetty et al. (2026), Fan et al. (2026) and Wang & Kanamori (2026) study
estimation on bounded domains rather than downstream hit and escape rates; Lou & Ermon (2023) and
Holk et al. (2026) study reflected diffusion rather than unadjusted Langevin; Zheng & Lamperski
(2022) and Tu et al. (2026) give convergence results for projected or reflected algorithms; and
Lelièvre & Nier (2015) give small-temperature quasistationary asymptotics for a different dynamics.
None of these works, within the audited scope, reports how hit-rate and escape outcomes of a standard
unadjusted DSM-Langevin sampler vary with $\rho=d/\sigma$ across controlled changes in extent,
translation, Gaussian width, and spacing.

The project's closest empirical content is therefore its own measurement set. The finding that the
hit-rate normalization pattern is observed in Family C and not inferred in the fixed-$\sigma$
families, together with the observation that $L$ is descriptively stronger than $\rho$ for escape, is
reported as an empirical phenomenon. It is not presented as a universal law, an inferential
superiority result, or a causal mechanism. The defensible scientific gap is a single, narrowly scoped
claim:

> **Central gap (within the scope of the audited literature search).** No prior work provides a
> controlled empirical characterization of hit-rate and escape outcomes for a standard, unadjusted,
> unprojected DSM-Langevin sampler across multiple geometric families, examining the descriptive
> value and limitations of $\rho=d/\sigma$.

Two qualifications bound that gap without adding new ones: the characterization is made at the
condition level ($n=27$), and the analysis states the arithmetic relationships among normalized and
absolute escape thresholds (Section 1.2) so that correlated endpoints are not presented as
independent evidence. The diagnostic questions of Section 1.5 (D1–D3) are reported as analysis and
scope, not as additional literature gaps. The project does not claim a universal $\rho$ law, a causal
boundary mechanism, inferential superiority of $\rho$ over $L$, a novel sampler or model
architecture, a method-design contribution, or an exhaustive proof that no related prior work exists;
statements of the form "no prior work" are scoped to the audited literature search.

---

# 3. Problem Setup and Model

## 3.1 Scope and Provenance

This section defines the actual implemented problem. The original paper (Altellawi 2026) specifies the
model family, the use of a bounded grid, normalized RBF interpolation, denoising score
matching (DSM), and a small set of protocol values. It does not specify the functional form
of the energy, the boundary condition of the Laplacian basis, the domain centring, the RBF
kernel, the exact DSM target, the Langevin recursion, the initialization of the chains, or
the hit and escape definitions. Those details are reconstruction assumptions or
implementation conventions, and they are labelled as such here and in Table 4.2.

The reconstruction is a from-scratch reimplementation and controlled empirical extension.
It is not an exact reproduction of the original paper, and no result in this manuscript is
presented as a numerical reproduction of the paper's tables. Throughout, "paper-stated"
means that the element is present in the original paper; "reconstruction assumption" means
that the paper is silent and a choice had to be made; "implementation convention" means a
specific way of instantiating an assumption in code. Each provenance classification is stated with
the equation or convention it covers, both in this section and in Table 4.2.

No new sampler, architecture, convergence theorem, Lyapunov function, or causal boundary
mechanism is proposed. The model and sampler below are the objects whose empirical
behaviour is measured in later sections.

## 3.2 Target Density

Let $x=(x_1,x_2)\in\mathbb{R}^2$. The target is an isotropic Gaussian mixture

$$
p(x)=\sum_{k=1}^{K_{\mathrm{m}}}\pi_k\,
\mathcal{N}\!\left(x;\mu_k,\sigma^2 I_2\right),
\qquad
\sum_{k=1}^{K_{\mathrm{m}}}\pi_k=1,
\qquad
\pi_k>0,
\tag{3.1}
$$

where $\mu_k\in\mathbb{R}^2$ are the mode centres, $\pi_k$ are the mixing weights, and
$\sigma>0$ is the common target Gaussian width. The components are untruncated: the target
has support on $\mathbb{R}^2$, not on the bounded evaluation domain introduced below.

The main task is a nine-component mixture ($K_{\mathrm{m}}=9$) on a $3\times3$ lattice with
uniform weights $\pi_k=1/9$ and $\sigma=0.15$. Family A uses the reference lattice

$$
\mu_k\in\{-2,0,2\}\times\{-2,0,2\}
\tag{3.2}
$$

with these uniform weights and $\sigma=0.15$. Family B translates the reference lattice;
Family C rescales the baseline Family-B geometry at matched $\rho$, including its translation;
and Family D changes its spacing, in each case as specified in Section 3.4. The four-component task is not used in the cross-family analysis
and is therefore not developed here.

For an isotropic Gaussian mixture, the exact target score is

$$
\nabla_x\log p(x)
=
\sum_{k=1}^{K_{\mathrm{m}}} r_k(x)\,\frac{\mu_k-x}{\sigma^2},
\qquad
r_k(x)=
\frac{\pi_k\,\mathcal{N}(x;\mu_k,\sigma^2 I_2)}
{\sum_{j=1}^{K_{\mathrm{m}}}\pi_j\,\mathcal{N}(x;\mu_j,\sigma^2 I_2)},
\tag{3.3}
$$

where $r_k(x)$ is the exact posterior responsibility of component $k$. Equation (3.3) is
used only as an analytic reference for diagnostics; it is not the learned model.

The values of $\mu_k$, $\pi_k$, and $\sigma$ for the nine-component task are reconstruction
assumptions. The original paper names a nine-Gaussian mixture but does not print its
centres, weights, or covariance.

## 3.3 Domain, Grid, and Boundary Coordinate

The evaluation domain is the centred square

$$
\Omega_L=\left[-\frac{L}{2},\frac{L}{2}\right]^2,
\qquad L>0.
\tag{3.4}
$$

Each axis is discretized with $N=64$ nodes including both endpoints:

$$
x_j=-\frac{L}{2}+j s,
\qquad
j=0,\ldots,N-1,
\qquad
s=\frac{L}{N-1}=\frac{L}{63}.
\tag{3.5}
$$

The domain $\Omega_L$ is the region on which the spectral basis is tabulated and on which
boundary distance is measured. It is not the support of the target density and it is not a
constraint set for the sampler.

For a condition with outermost lattice coordinate
$a_{\max}=\max_j |a_j|$ on either axis, the boundary distance is

$$
d=\frac{L}{2}-a_{\max}\ge 0.
\tag{3.6}
$$

This is the Euclidean distance from an outermost mode centre to the nearest side of
$\Omega_L$. The dimensionless boundary coordinate is

$$
\rho=\frac{d}{\sigma}.
\tag{3.7}
$$

Here $\sigma$ is the target Gaussian width of Equation (3.1), not an RBF bandwidth, a
Langevin step size, or a DSM noise level. In Family C, $\sigma$ is also the geometric length
scale because the whole lattice and domain are rescaled with it; that coupling is a property
of the Family C design, not a general identification of $\sigma$ with every scale in the
model.

The centred domain, the Neumann boundary condition, and the spacing convention
$s=L/(N-1)$ are reconstruction assumptions. The paper states a bounded grid of extent $L$
and 64 nodes, but does not state the domain centring, the boundary condition, or the spacing
convention.

## 3.4 Geometry Families A–D

All four families use a nine-component $3\times3$ lattice with equal spacing and uniform
weights. Writing the three lattice coordinates as $a=(a_1,a_2,a_3)$, the nine centres are
the Cartesian product

$$
\{\mu_k\}=\{(a_i,a_j):i,j\in\{1,2,3\}\}.
\tag{3.8}
$$

The spacing is $\Delta=a_2-a_1=a_3-a_2>0$. The families differ only in which geometric
quantity is varied and which quantities are held fixed.

Table 4.1 collects the family formulas, the fixed and varying quantities, and all 27 frozen conditions.

In Family A, the lattice is fixed at $\{-2,0,2\}^2$ and the extent grows as
$L=4+2d$; the outer mode therefore remains at distance $d$ from the wall. In Family B, the
extent and spacing are fixed and the whole lattice is translated by $-d$; the outermost
coordinate becomes $3-d$, so its distance to the wall at $3$ is again $d$. In Family C, the
scale factor is $q=\sigma/0.15$, so $L=6q=40\sigma$ and the spacing is $2q=40\sigma/3$; the
dimensionless ratios $L/\sigma$ and $\Delta/\sigma$ are constant while the absolute scale
changes. In Family D, the extent is fixed at $6$ and the spacing is compressed as
$\Delta=3-d$, so the outermost coordinate is $3-d$ and the boundary distance is $d$.

The $\rho$ grid is $\{0,0.5,1,2,4\}$ in Families A, B, and D, and $\{0,1,2,4\}$ in Family C.
Families A and B use ten seeds at $\rho\in\{0,1,2,4\}$ and five seeds at $\rho=0.5$;
Families C and D use five seeds per condition. The resulting design has 27 conditions and
175 runs: 45 in A, 45 in B, 60 in C, and 25 in D. The condition, not the run, is the
inferential unit for geometry-level statements.

## 3.5 Laplacian Basis and Normalized RBF Interpolation

On the interval $[-L/2,L/2]$, the implemented Neumann Laplacian eigenfunctions are

$$
\psi_0(x)=1,
\qquad
\psi_m(x)=\sqrt{2}\cos\!\left(\frac{m\pi(x+L/2)}{L}\right),
\qquad
m=1,\ldots,M-1,
\tag{3.9}
$$

with eigenvalues

$$
-\psi_m''=\lambda_m\psi_m,
\qquad
\lambda_m=\left(\frac{m\pi}{L}\right)^2.
\tag{3.10}
$$

The modes are orthonormal under
$\langle f,g\rangle=L^{-1}\int_{-L/2}^{L/2}f(x)g(x)\,dx$. The default uses $M=30$ modes per
axis. A Dirichlet sine basis is implemented as an alternative, but it is not used for the
reported results.

Each tabulated mode is evaluated between grid nodes by normalized Gaussian RBF
interpolation. With nodes $x_j$, bandwidth $\kappa>0$, and node values $\psi_i(x_j)$,

$$
w_j(x)=\exp\!\left(-\frac{(x-x_j)^2}{2\kappa^2}\right),
\qquad
\widehat{\psi}_i(x)=
\frac{\sum_{j=0}^{N-1}w_j(x)\,\psi_i(x_j)}
{\sum_{j=0}^{N-1}w_j(x)}.
\tag{3.11}
$$

The implementation evaluates the normalized weights in a max-shifted logarithmic form so
that the partition of unity remains numerically defined far outside the grid. This is an
algebraic stabilization, not a change to Equation (3.11). No polynomial augmentation is
used: the paper's phrase "up to explicit polynomial terms" does not specify a degree or
coefficient convention, so the reconstruction does not guess one.

The bandwidth is fixed at $\kappa=0.1$ in all reported conditions. It is an interpolation
bandwidth of the model basis. It is not the target Gaussian width $\sigma$, not the Langevin
step size $\varepsilon$, and not a DSM noise level.

## 3.6 Separable Spectral Energy

Let $k\in\{1,\ldots,K\}$ index the discrete DSM noise level, with $K=15$. The implemented
candidate energy is the rank-structured separable form

$$
E_\theta(x,k)
=
\sum_{r=1}^{R}g_{k,r}\,a_r(x_1)\,b_r(x_2),
\tag{3.12}
$$

where

$$
a_r(x_1)=\sum_{i=0}^{M-1}A_{i,r}\,\widehat{\psi}_i(x_1),
\qquad
b_r(x_2)=\sum_{j=0}^{M-1}B_{j,r}\,\widehat{\psi}_j(x_2).
\tag{3.13}
$$

The parameters are $A,B\in\mathbb{R}^{M\times R}$ and $g\in\mathbb{R}^{K\times R}$. With
$M=30$, $R=24$, and $K=15$, the measured parameter count is

$$
2MR+KR=2(30)(24)+(15)(24)=1800.
\tag{3.14}
$$

There is no additive per-level constant $c_k$. Such a term would cancel in
$-\nabla_x E_\theta$ and would be unidentifiable from the score.

The symbols $M=30$ and $R=24$ are taken from the original paper, but the mapping from those
symbols to Equation (3.12) is a reconstruction assumption. The paper reports 818 parameters
and does not print the functional form. The implemented primary model has 1800 parameters,
not 818, and is never described as capacity-matched. The candidate form is used because it
is separable in the two coordinates, expands the potential in products of one-dimensional
eigenfunctions, and gives both stated integers an explicit role (modes per axis and rank of
the separable coupling).

## 3.7 Score and Sign Convention

The model is a scalar energy, and the score is defined once by

$$
s_\theta(x,k)=-\nabla_x E_\theta(x,k).
\tag{3.15}
$$

The negative sign is part of the definition, not a fitted convention. The deterministic
drift follows the negative energy gradient; the stochastic noise, however, does not imply
monotone energy decrease along individual trajectories. The implementation computes Equation
(3.15) by automatic differentiation of Equation (3.12); no separate score head or independent
score formula is maintained.

The target score in Equation (3.3) is the exact score of the untruncated mixture. The
learned score $s_\theta$ is trained to approximate the score of the Gaussian-smoothed target
at the selected DSM level, as described next. No claim is made that the learned score
equals the target score everywhere, and no convergence or stationarity theorem is asserted.

## 3.8 Denoising Score Matching

Training uses Gaussian denoising score matching. For a clean sample $x\sim p$, a noise level
$\sigma_k^{\mathrm{DSM}}$, and standard normal noise $z\sim\mathcal{N}(0,I_2)$, define

$$
\widetilde{x}=x+\sigma_k^{\mathrm{DSM}}z.
\tag{3.16}
$$

The DSM target is the score of the Gaussian corruption kernel,

$$
t_k(\widetilde{x},z)=-\frac{z}{\sigma_k^{\mathrm{DSM}}}
=-\frac{\widetilde{x}-x}{\left(\sigma_k^{\mathrm{DSM}}\right)^2},
\tag{3.17}
$$

and the loss is the unweighted mean squared error

$$
\mathcal{L}(\theta)
=
\mathbb{E}_{x,k,z}
\left[
\frac{1}{2}\sum_{d=1}^{2}
\left(
s_{\theta,d}(\widetilde{x},k)
+\frac{z_d}{\sigma_k^{\mathrm{DSM}}}
\right)^2
\right].
\tag{3.18}
$$

The fifteen DSM levels form the geometric ladder

$$
\sigma_k^{\mathrm{DSM}}
=
0.5\left(\frac{0.01}{0.5}\right)^{(k-1)/14},
\qquad
k=1,\ldots,15,
\tag{3.19}
$$

so level $1$ has width $0.5$ and level $15$ has width $0.01$. Each training example draws
one level index uniformly from $\{1,\ldots,15\}$; the model is conditioned on that discrete
index. Training uses 2000 Adam steps, batch size 512, learning rate $8\times10^{-3}$, and a
cosine schedule.

The DSM family is paper-stated. The ladder values, the target convention in Equation
(3.17), the unweighted reduction in Equation (3.18), and the discrete level sampling are
reconstruction assumptions. The DSM level index $k$ is not the target Gaussian width
$\sigma$ of Equation (3.1); the two use the same Greek letter in the original paper's
notation only because both are noise scales. In this manuscript, $\sigma_k^{\mathrm{DSM}}$
always carries the superscript and $\sigma$ without a superscript is the target width that
enters $\rho=d/\sigma$.

## 3.9 Langevin Sampler

Sampling uses the annealed, unadjusted Langevin recursion

$$
x_{t+1}
=
x_t+\frac{\varepsilon}{2}\,s_\theta(x_t,k_t)+\sqrt{\varepsilon}\,z_t,
\qquad
z_t\sim\mathcal{N}(0,I_2),
\tag{3.20}
$$

with step size $\varepsilon=0.005$. The chain visits the fifteen DSM levels in order from
the coarsest level to the finest, using 50 steps per level (750 steps total), and the
particles are carried across levels rather than reinitialized. The initial particles are
drawn from the target mixture, $x_0\sim p$.

Equation (3.20) is the half-step convention. The equivalent full-step form
$x_{t+1}=x_t+\varepsilon s_\theta+\sqrt{2\varepsilon}z_t$ differs by a factor of two in the
effective step and is implemented only as a validation alternative; it is not used for the
reported results. The step size is constant across levels.

The sampler has no reflection, projection, clipping, or wrapping to $\Omega_L$. Particles
may leave the evaluation domain, and the escape endpoints in Section 3.10 measure that
behaviour. The bounded domain is therefore a property of the spectral representation and of
the distance coordinate, not a constraint on the Markov chain. The recursion, the
initialization, the annealing schedule, the constant step size, and the absence of a
boundary constraint are reconstruction assumptions; the paper states the level/step budget
and the step-size values but not these rules.

## 3.10 Evaluation Endpoints

All endpoints are computed from the final particle positions
$x_i^{\mathrm{final}}$, $i=1,\ldots,N_{\mathrm{eval}}$, with $N_{\mathrm{eval}}=1000$.
They are not accumulated over the trajectory and are not measured from each particle's
starting position.

For hit endpoints, let

$$
r_i=\min_{1\le k\le K_{\mathrm{m}}}
\left\|x_i^{\mathrm{final}}-\mu_k\right\|_2
\tag{3.21}
$$

be the distance to the nearest mode centre. The two hit fractions are

$$
\mathrm{hit}_{\mathrm{norm},c2}
=
\frac{1}{N_{\mathrm{eval}}}
\sum_{i=1}^{N_{\mathrm{eval}}}\mathbf{1}\!\left[r_i\le 2\sigma\right],
\qquad
\mathrm{hit}_{\mathrm{fixed}}
=
\frac{1}{N_{\mathrm{eval}}}
\sum_{i=1}^{N_{\mathrm{eval}}}\mathbf{1}\!\left[r_i\le 0.30\right].
\tag{3.22}
$$

Both hit tests are inclusive. The first radius is proportional to the target width $\sigma$;
the second is an absolute radius in the original coordinate units.

For escape endpoints, all comparisons use the infinity norm of the absolute final
coordinate,

$$
\left\|x_i^{\mathrm{final}}\right\|_\infty
=
\max\left(\left|x_{i,1}^{\mathrm{final}}\right|,
\left|x_{i,2}^{\mathrm{final}}\right|\right).
\tag{3.23}
$$

The four escape fractions are

$$
\begin{aligned}
\mathrm{esc}_{\mathrm{abs},2}
&=
\frac{1}{N_{\mathrm{eval}}}
\sum_{i=1}^{N_{\mathrm{eval}}}
\mathbf{1}\!\left[\left\|x_i^{\mathrm{final}}\right\|_\infty>2\right],\\
\mathrm{esc}_{\mathrm{abs},3}
&=
\frac{1}{N_{\mathrm{eval}}}
\sum_{i=1}^{N_{\mathrm{eval}}}
\mathbf{1}\!\left[\left\|x_i^{\mathrm{final}}\right\|_\infty>3\right],\\
\mathrm{esc}_{\mathrm{norm},q_1}
&=
\frac{1}{N_{\mathrm{eval}}}
\sum_{i=1}^{N_{\mathrm{eval}}}
\mathbf{1}\!\left[
\frac{\left\|x_i^{\mathrm{final}}\right\|_\infty}{\sigma}>q_1
\right],\\
\mathrm{esc}_{\mathrm{norm},q_2}
&=
\frac{1}{N_{\mathrm{eval}}}
\sum_{i=1}^{N_{\mathrm{eval}}}
\mathbf{1}\!\left[
\frac{\left\|x_i^{\mathrm{final}}\right\|_\infty}{\sigma}>q_2
\right],
\end{aligned}
\tag{3.24}
$$

with $q_1=2.0/0.15$ and $q_2=3.0/0.15$. All escape tests are strict. The absolute threshold
$2.0$ is the escape threshold reported in the original paper; the absolute threshold $3.0$
and the normalized thresholds $q_1,q_2$ are this project's frozen extensions. The absolute
and normalized escape endpoints can coincide numerically at $\sigma=0.15$, and the
normalized thresholds can coincide with a domain wall in particular conditions. Section 1.2
states those identities and coincidences explicitly; they are not treated as independent
evidence here.

The hit radius and the escape definitions are reconstruction assumptions. The original
paper reports hit rates and two escape fractions but does not define the hit radius, the
reference point for the hit distance, or the quantity $h$ in "Esc $(|h|>2)$" and
"Esc $(>L/2)$".

## 3.11 What Is Paper-Stated, Assumed, and Implemented

The following table separates the three provenance classes used in this section. It is a
summary, not a claim that every unlisted detail is resolved.

| Element | Original paper | Reconstruction / implementation |
|---|---|---|
| Target family | Nine-Gaussian mixture (main task); four-Gaussian centres for the second task | Nine-component $3\times3$ lattice with uniform weights, $\sigma=0.15$, untruncated isotropic components |
| Domain | Bounded grid of extent $L$; 64 nodes | Centred square $[-L/2,L/2]^2$; nodes include endpoints; spacing $L/63$ |
| Basis | Products of Laplacian eigenfunctions; normalized RBF interpolation; $M=30$ | Neumann cosine modes per axis; Gaussian normalized RBF with $\kappa=0.1$; max-shifted weights; no polynomial term |
| Energy | "Separable spectral energy"; $R=24$; 818 parameters | The form in Equations (3.12)–(3.13); 1800 measured parameters; no per-level constant |
| Score | Not written | $s_\theta=-\nabla_xE_\theta$, computed by autograd |
| Objective | DSM with multi-scale noise; 2000 Adam steps, batch 512, lr $8\times10^{-3}$ | Gaussian DSM target in Equation (3.17); geometric ladder in Equation (3.19); unweighted loss in Equation (3.18) |
| Sampler | 15 levels $\times$ 50 steps; $\varepsilon=0.005$ or $0.001$ | Half-step recursion in Equation (3.20); data initialization; carried chains; no projection |
| Hit / escape | Hit rate and two escape fractions reported, not defined | Equations (3.21)–(3.24), with $N_{\mathrm{eval}}=1000$ and radius $0.30$ |
| Geometry families | Not part of the original paper's primary design | Families A–D in Section 3.4; 27 conditions and 175 runs |

The reconstruction is therefore best described as a controlled empirical study using a
from-scratch implementation of the spectral energy model and an unadjusted DSM-Langevin sampler. It
does not inherit the original paper's numerical results, and it does not claim that its
parameter count, mixture parameters, or metric definitions coincide with the original
implementation. Those differences are part of the stated scope, not defects to be hidden. Nothing in this setup establishes that the sampler converges to the target, that the learned score is accurate everywhere, that the energy decreases along trajectories, or that the boundary coordinate $\rho$ has a causal effect; those are scope conditions for the empirical claims, not results of this section.

---

# 4. Experimental Design

## 4.1 Scope and Provenance Classes

This section describes the design that produced the frozen measurements analysed in this
manuscript. It covers the four geometry families, the 27 conditions, the 175 training runs and
175 evaluations, the seed structure, the fixed model and training protocol, the Langevin sampling
protocol, the endpoints, and the statistical procedures. It describes what was executed; it does
not report the outcomes, which belong to Sections 5 and 6.

Four provenance classes are used, and they are kept separate throughout:

- **Paper-stated (P).** Present in the original paper as transcribed from the reported results. Examples are the optimizer, step counts, batch size, learning rate, Langevin level/step budget, and the reported seed block.
- **Reconstruction assumption (C).** The paper is silent and the reimplementation had to choose. Examples are the energy functional form, the centred domain, the Neumann basis, the DSM noise ladder, the sampler recursion, and the hit radius.
- **Implementation decision (D).** A concrete engineering convention instantiating an assumption. Examples are the single autograd score definition, step-keyed RNG, and the max-shifted RBF normalization.
- **New experimental design choice (E).** A design element added by this project and not part of the original paper: the four families, the 27 conditions, the 175-run structure, the normalized hit and escape endpoints, the contact descriptors, and the condition-level reanalysis.

The reconstruction is a from-scratch implementation and a controlled empirical extension, not an exact reproduction. The original code and the paper's underlying result files were not available to us, so no numerical reproduction of its tables is claimed. Where a paper value and an implemented value differ, both are stated rather than reconciled by assumption.

## 4.2 Design Overview and the Unit of Analysis

The design is an unbalanced condition study with four geometry families. A **condition** is one fully specified
geometry: a domain extent $L$, a target Gaussian width $\sigma$, a nine-mode lattice, and a
resulting boundary distance $d$ and dimensionless coordinate $\rho=d/\sigma$. A **run** is one
training of the model at one condition under one seed, followed by one evaluation of that trained
model. Each condition is replicated over a fixed seed block.

The design contains 27 conditions, 175 training runs, and 175 evaluations:

| Family | Design role | Conditions | Seeds per condition | Runs | Evaluations |
|---|---|---:|---|---:|---:|
| A (`A_varying_L`) | Vary domain extent at a fixed target | 5 | 10 at $\rho\in\{0,1,2,4\}$; 5 at $\rho=0.5$ | 45 | 45 |
| B (`B_translate`) | Translate the target at fixed extent | 5 | 10 at $\rho\in\{0,1,2,4\}$; 5 at $\rho=0.5$ | 45 | 45 |
| C (`C_vary_sigma`) | Vary target width with the whole geometry scaled | 12 | 5 | 60 | 60 |
| D (`D_vary_spacing`) | Vary lattice spacing at fixed extent | 5 | 5 | 25 | 25 |
| **Total** | | **27** | | **175** | **175** |

Each evaluation uses the trained model from the corresponding training run and 1000 final
particles. There are no additional evaluation-only runs, and no run is reused as an evaluation of
a different training checkpoint.

**Seeds are nested within conditions, and conditions are the geometry-level units.** The 175 runs
are 175 distinct training checkpoints, but they are not 175 independent geometry-level
observations: all seeds within a condition share exactly the same geometry. For any statement
about how an endpoint varies with $\rho$, $d$, $L$, $\sigma$, or spacing, the independent unit is
the condition ($n=27$). The run level ($n=175$) describes run-to-run training and sampling
variability within a fixed geometry. Treating the 175 runs as 175 independent geometries is
pseudoreplication and is not admitted as evidence anywhere in this manuscript.

The condition level is itself clustered. Families A–D are not exchangeable populations, Family C contains four $\rho$ shapes at each of three scale copies (an effective four independent shapes for the normalization contrast), and the same-$\rho$ cells are unbalanced: $\rho=0$ and $\rho\in\{1,2,4\}$ each contain six conditions, while $\rho=0.5$ contains three and no Family C member. These facts constrain what each analysis can estimate and are reported with the corresponding analyses.

## 4.3 Condition Construction and the Four Families

All families use a coherent nine-component Gaussian mixture with equal weights, isotropic
covariance, and no truncation. Writing the three lattice coordinates as
$a=(a_1,a_2,a_3)$, the nine centres are the Cartesian product
$\{\mu_k\}=\{(a_i,a_j):i,j\in\{1,2,3\}\}$, with equal spacing
$\Delta=a_2-a_1=a_3-a_2$. Individual modes are never moved independently. The target width is
$\sigma$, and the boundary distance is

$$
d=\frac{L}{2}-a_{\max},
\qquad
a_{\max}=\max_j|a_j|,
\qquad
\rho=\frac{d}{\sigma}.
\tag{4.1}
$$

The four families differ only in which geometric quantity is varied and which are held fixed.

| Family | What varies | What is held fixed | Extent $L$ | Boundary distance $d$ | Lattice coordinates $a$ |
|---|---|---|---|---|---|
| A | Domain extent | Target lattice, $\sigma=0.15$, spacing $2$ | $L=4+2d$ | $d=\rho\sigma$ | $(-2,0,2)$ |
| B | Lattice translation | $L=6$, spacing $2$, $\sigma=0.15$ | $6$ | $d=\rho\sigma$ | $(-1-d,\;1-d,\;3-d)$ |
| C | Target width and absolute scale | $L/\sigma=40$, $\Delta/\sigma=40/3$ | $L=40\sigma$ | $d=\rho\sigma$ | $q(-1,1,3)-d$, $q=\sigma/0.15$ |
| D | Lattice spacing | $L=6$, $\sigma=0.15$ | $6$ | $d=\rho\sigma$ | $(-(3-d),\;0,\;3-d)$ |

**Family A (varying extent).** The target is the reference lattice $\{-2,0,2\}^2$ with
$\sigma=0.15$ and spacing $2$ in every condition. The domain half-extent is $2+d$, so
$L=4+2d$ and the outer mode remains at distance $d$ from the wall. This family tests whether
increasing the domain helps through increased absolute clearance while the target is unchanged.
$\rho=0$ reproduces the original paper's Task-1 geometry with fresh models and seeds; it is not a reuse of
the earlier runs.

**Family B (translation).** The extent is fixed at $L=6$, spacing at $2$, and $\sigma$ at
$0.15$. Relative to the reference axis $(-2,0,2)$, Family B applies a common translation of
$1-d$, yielding the axis $(-1-d,1-d,3-d)$. Equivalently, it translates the baseline Family-B
axis $(-1,1,3)$ by $-d$. Internal spacing, weights, and
density shape are unchanged. This family separates boundary proximity from domain size at fixed
absolute scale.

**Family C (width and scale).** Family C is the only family that varies the target Gaussian width.
It takes $\sigma\in\{0.10,0.20,0.30\}$ and uses $\rho\in\{0,1,2,4\}$ at each width, giving twelve
conditions with five seeds each. The scale factor is $q=\sigma/0.15$, so
$L=6q=40\sigma$, spacing is $2q=40\sigma/3$, and the axis is $q(-1,1,3)-d$ with
$d=\rho\sigma$. The dimensionless ratios $L/\sigma$ and $\Delta/\sigma$ are therefore constant
across the three widths; changing $\sigma$ changes the absolute scale, not those ratios.

This construction follows a pre-execution amendment recorded before any training run. The first
draft held $L=6$ and spacing $2$ fixed while changing $\sigma$. A geometry check showed that at
$\sigma=0.30$ and $\rho=4$ the translated lattice would be $0.8$ from the opposite wall while the
intended $+x$ clearance was $1.2$, so the achieved $d/\sigma$ would not have equalled $\rho$. The
family was changed to the scaled construction above. No run had been executed when the amendment
was made. Two consequences are part of the design, not defects discovered after the fact: (i) in
Family C, $\sigma$ is coupled to the absolute length scale, so width and scale cannot be separated
within that family; and (ii) the primary fixed hit radius $0.30$ is an absolute radius, so
$r_{\mathrm{hit}}/\sigma$ differs across the three widths and a normalized secondary radius is
computed from the same stored particles for diagnosis only.

**Family D (spacing control).** The extent is fixed at $L=6$ and $\sigma$ at $0.15$. The lattice
is centred and its spacing is compressed as $\Delta=3-d$, with axis $(-(3-d),0,3-d)$. Spacing and
boundary distance therefore co-vary by construction. Family D is an explicitly secondary control:
it checks whether a $\rho$ description survives a nuisance covariate, and it is never used as a
clean manipulation of proximity alone.

Table 4.1 lists all 27 conditions with the frozen geometry, seed count, and run count. The wall
contact columns are geometry-only counts: the number of mode/axis incidences on a wall and the
number of distinct modes touching at least one wall. They are included because the $\rho=0$
conditions do not share a single contact configuration.

**Table 4.1. Frozen 27-condition design.**

| Family | Condition key | $\rho$ | $\sigma$ | $L$ | $d$ | Spacing | Seeds | Runs | Wall contacts | Modes touching |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| A | `A_varying_L__r0` | 0.0 | 0.15 | 4.00 | 0.000 | 2.000 | 42–51 | 10 | 12 | 8 |
| A | `A_varying_L__r0p5` | 0.5 | 0.15 | 4.15 | 0.075 | 2.000 | 42–46 | 5 | 0 | 0 |
| A | `A_varying_L__r1` | 1.0 | 0.15 | 4.30 | 0.150 | 2.000 | 42–51 | 10 | 0 | 0 |
| A | `A_varying_L__r2` | 2.0 | 0.15 | 4.60 | 0.300 | 2.000 | 42–51 | 10 | 0 | 0 |
| A | `A_varying_L__r4` | 4.0 | 0.15 | 5.20 | 0.600 | 2.000 | 42–51 | 10 | 0 | 0 |
| B | `B_translate__r0` | 0.0 | 0.15 | 6.00 | 0.000 | 2.000 | 42–51 | 10 | 6 | 5 |
| B | `B_translate__r0p5` | 0.5 | 0.15 | 6.00 | 0.075 | 2.000 | 42–46 | 5 | 0 | 0 |
| B | `B_translate__r1` | 1.0 | 0.15 | 6.00 | 0.150 | 2.000 | 42–51 | 10 | 0 | 0 |
| B | `B_translate__r2` | 2.0 | 0.15 | 6.00 | 0.300 | 2.000 | 42–51 | 10 | 0 | 0 |
| B | `B_translate__r4` | 4.0 | 0.15 | 6.00 | 0.600 | 2.000 | 42–51 | 10 | 0 | 0 |
| C | `C_vary_sigma__r0__s010` | 0.0 | 0.10 | 4.00 | 0.000 | 1.333 | 42–46 | 5 | 6 | 5 |
| C | `C_vary_sigma__r1__s010` | 1.0 | 0.10 | 4.00 | 0.100 | 1.333 | 42–46 | 5 | 0 | 0 |
| C | `C_vary_sigma__r2__s010` | 2.0 | 0.10 | 4.00 | 0.200 | 1.333 | 42–46 | 5 | 0 | 0 |
| C | `C_vary_sigma__r4__s010` | 4.0 | 0.10 | 4.00 | 0.400 | 1.333 | 42–46 | 5 | 0 | 0 |
| C | `C_vary_sigma__r0__s020` | 0.0 | 0.20 | 8.00 | 0.000 | 2.667 | 42–46 | 5 | 6 | 5 |
| C | `C_vary_sigma__r1__s020` | 1.0 | 0.20 | 8.00 | 0.200 | 2.667 | 42–46 | 5 | 0 | 0 |
| C | `C_vary_sigma__r2__s020` | 2.0 | 0.20 | 8.00 | 0.400 | 2.667 | 42–46 | 5 | 0 | 0 |
| C | `C_vary_sigma__r4__s020` | 4.0 | 0.20 | 8.00 | 0.800 | 2.667 | 42–46 | 5 | 0 | 0 |
| C | `C_vary_sigma__r0__s030` | 0.0 | 0.30 | 12.00 | 0.000 | 4.000 | 42–46 | 5 | 6 | 5 |
| C | `C_vary_sigma__r1__s030` | 1.0 | 0.30 | 12.00 | 0.300 | 4.000 | 42–46 | 5 | 0 | 0 |
| C | `C_vary_sigma__r2__s030` | 2.0 | 0.30 | 12.00 | 0.600 | 4.000 | 42–46 | 5 | 0 | 0 |
| C | `C_vary_sigma__r4__s030` | 4.0 | 0.30 | 12.00 | 1.200 | 4.000 | 42–46 | 5 | 0 | 0 |
| D | `D_vary_spacing__r0` | 0.0 | 0.15 | 6.00 | 0.000 | 3.000 | 42–46 | 5 | 12 | 8 |
| D | `D_vary_spacing__r0p5` | 0.5 | 0.15 | 6.00 | 0.075 | 2.925 | 42–46 | 5 | 0 | 0 |
| D | `D_vary_spacing__r1` | 1.0 | 0.15 | 6.00 | 0.150 | 2.850 | 42–46 | 5 | 0 | 0 |
| D | `D_vary_spacing__r2` | 2.0 | 0.15 | 6.00 | 0.300 | 2.700 | 42–46 | 5 | 0 | 0 |
| D | `D_vary_spacing__r4` | 4.0 | 0.15 | 6.00 | 0.600 | 2.400 | 42–46 | 5 | 0 | 0 |

Geometry is verified in code before any run: `d = rho*sigma` is checked for every condition and a
mismatch aborts the plan. Table 4.1 reproduces the frozen condition table; all 27 rows satisfy
this identity and the family formulas above.

## 4.4 Seed Structure and Run Accounting

Seeds are fixed a priori and are never chosen after seeing a result. The seed blocks are:

- Families A and B: seeds 42–51 (ten seeds) at $\rho\in\{0,1,2,4\}$, and seeds 42–46 (five seeds)
  at $\rho=0.5$.
- Families C and D: seeds 42–46 (five seeds) at every condition.

This gives $4\times10+1\times5=45$ runs in A, 45 in B, $12\times5=60$ in C, and $5\times5=25$ in D,
for 175 runs and 175 evaluations. Nineteen conditions have five seeds and eight conditions have ten.

The seed labels 42–51 are paper-stated for the original paper's primary block (Appendix A,
Table A1). The original paper states that five seeds were used for its non-primary rows but does
not identify them. Reusing 42–46 for the five-seed conditions is therefore a reconstruction
assumption, not a paper-stated seed list. The 10-seed primary block of the original paper
covers $L\in\{4,6,8\}$ at $\varepsilon=0.005$, which does not coincide with the cross-family
design here; the present study does not inherit the paper's tested comparisons.

Each seed drives four independent streams derived from
`numpy.random.SeedSequence(seed).spawn()`: `data`, `model_init`, `dsm_noise`, and `langevin`.
Within training and sampling, stochastic quantities are keyed by the global step index
rather than drawn from a long-lived generator, so a resumed run replays the same trajectory and
adding a diagnostic does not shift later draws. The same seed therefore denotes a
reproducible training-plus-sampling unit. Seeds are paired by label across conditions within a
family, which permits paired seed-level comparisons; they are not paired across families except
where the same seed label is used by construction.

Seed labels are not evidence of independence. Two runs with the same seed at different geometries
share random-number ancestry but not geometry; two runs with different seeds at the same geometry
share geometry but not random ancestry. The inferential consequences are stated in Section 4.8.

## 4.5 Model and Training Protocol

The model is the frozen separable spectral-energy form of Section 3.6, used for every reported run. The protocol is fixed
across all 175 runs; no condition changes the model, optimizer, schedule, precision, or step
budget. Table 4.2 lists the frozen model and training configuration.

**Table 4.2. Frozen model and training configuration.**

| Element | Value | Provenance |
|---|---|---|
| Target | Nine-component $3\times3$ Gaussian lattice, uniform weights, isotropic, untruncated | Mixture family paper-stated; parameters reconstruction assumption |
| Target width $\sigma$ | 0.15 in A, B, D; 0.10/0.20/0.30 in C | Reconstruction assumption; Family C is an experimental design choice |
| Basis | Neumann cosine modes on $[-L/2,L/2]$, 64 nodes including endpoints, $M=30$ modes per axis | 64 nodes and $M=30$ paper-stated; Neumann and spacing reconstruction assumptions |
| Interpolation | Normalized Gaussian RBF, $\kappa=0.1$ fixed, max-shifted, no polynomial term | Normalized RBF paper-stated; kernel and stabilization reconstruction assumptions |
| Energy | $E_\theta(x,k)=\sum_{r=1}^{R}g_{k,r}a_r(x_1)b_r(x_2)$, rank $R=24$, 15 level gates | $M=30$, $R=24$ paper symbols; functional form reconstruction assumption |
| Parameter count | `paper_symbols` mode, 1800 measured ($2MR+KR$) | Implementation; paper reports 818, not matched |
| Score | $s_\theta(x,k)=-\nabla_xE_\theta(x,k)$ by autograd, defined once | Implementation; single autograd definition |
| Objective | Gaussian DSM, target $-z/\sigma_k^{\mathrm{DSM}}$, unweighted mean squared error | DSM family paper-stated; details reconstruction assumptions |
| Noise ladder | 15 geometric levels, $0.5\to0.01$; one discrete level per example, uniform over levels | Reconstruction assumption; discrete-level sampling |
| Optimizer | Adam, 2000 steps, batch 512, learning rate $8\times10^{-3}$, cosine schedule to zero | 2000/512/$8\times10^{-3}$/cosine paper-stated; betas and decay are implementation conventions |
| Adam details | $\beta=(0.9,0.999)$, $\epsilon_{\mathrm{Adam}}=10^{-8}$, no weight decay, gradient clipping off | Implementation convention |
| Initialization | Spectral weights with `init_scale=0.05` | Frozen implementation value |
| Precision / device | float32 training and sampling; float64 validation only; CPU in the original execution | Implementation convention |
| Determinism | One seed → four streams; deterministic algorithms requested; residual nondeterminism logged | Implementation conventions |
| Run guards | Non-finite loss/gradient aborts the run; stability checks recorded per run | Implementation convention; frozen evaluation protocol |

Training data are drawn as a fresh batch of 512 samples from the analytic mixture at every step.
Coordinates are used raw, with no normalization, and there is no fixed train/test split because
the target density is known analytically. A non-finite loss or gradient aborts the run
rather than producing a silently bad metric.

The model is noise-conditioned on a discrete level index $k\in\{1,\dots,15\}$, not on a continuous
$\sigma$. The DSM level index is not the target width $\sigma$ that enters $\rho$; Section 3 uses
the superscript $\sigma_k^{\mathrm{DSM}}$ for the former and reserves $\sigma$ for the latter. The
RBF bandwidth $\kappa$, the Langevin step $\varepsilon$, and the target width $\sigma$ are three
distinct quantities and are never substituted for one another.

Every training run records five pre-registered stability checks, and a failed check marks the run
as failed rather than producing a silently bad metric:

| Check | Criterion recorded in the run |
|---|---|
| `nonfinite` | All losses, gradients, and parameters finite throughout |
| `grad_explosion` | Maximum gradient norm below 1000× the first-step reference gradient norm |
| `param_explosion` | Maximum parameter norm below 10× the initial parameter norm |
| `pathological_loss` | Maximum post-first-step loss below 100× the reference loss and final loss decreased |
| `silent_zero_grad` | No parameter has a missing or identically zero gradient |

The check thresholds are frozen implementation choices, not paper-stated values. All 175
runs passed all five checks; the design rule remains that a failing run would be reported, not
silently discarded. No run was selected, excluded, or replaced after inspection.

Each run stores its resolved configuration, environment record, loss trace, checkpoint hash,
training metrics, evaluation metrics, and final samples. Completed runs are reused on resume and
are never overwritten; an incomplete run directory is refused rather than clobbered.

## 4.6 Langevin Sampling Protocol

After training, each run is evaluated once with 1000 particles, using the unadjusted, annealed
Langevin recursion of Equation (3.20) with step size $\varepsilon=0.005$ held constant across levels
and conditions. As in the model definition, the chain visits the fifteen DSM levels in order from
$\sigma=0.5$ to $\sigma=0.01$, uses 50 steps per level (750 steps total), carries the particles
across levels rather than reinitializing at each level, and draws the initial particles from the
target mixture, $x_0\sim p$. There is no reflection, projection, clipping, or wrapping to $\Omega_L$;
particles may leave the domain, and the escape endpoints measure that behaviour, so the bounded
domain is a property of the spectral representation and of the distance coordinate, not a constraint
on the Markov chain.

Equation (3.20) follows the standard half-step Langevin convention. However, the present learned,
finite-step, annealed, and unprojected sampling procedure is not shown to possess a normalizable Gibbs
stationary distribution or to converge to the target mixture; no stationary-law or convergence
guarantee is claimed. The full-step alternative is implemented only as a validation switch and is not
used for any reported run. Sampling uses the `langevin` stream with step-keyed RNG; the initial
particles use the same construction with a fixed key. No sampler parameter, particle count, step
budget, initialization, or threshold was changed after inspecting a sampling or metric result.

Two diagnostic conventions accompany the sampler. First, the exact score reference is the
Gaussian-smoothed mixture at the noise-ladder level nearest each condition's target $\sigma$, with
$s_{\mathrm{ref}}=\nabla\log p_{\mathrm{smoothed}}$; the discrete level actually used is recorded
per condition, and an unsmoothed reference at the nine centres is stored for completeness.
Second, score distortion is measured on a $32\times32$ lattice over the closed domain and at four
fixed inward probes relative to the corner mode nearest the $+x$ wall: $0.25\sigma$, $0.5\sigma$,
$1\sigma$, and $2\sigma$ inward. Two outward probes ($+0.5\sigma$, $+1\sigma$) are evaluated only
when they lie inside the closed domain and are secondary. A probe cosine or relative error is
reported as null when the reference norm is below $10^{-3}$; no direction is fabricated.

## 4.7 Endpoints and Descriptive Quantities

All endpoints are computed from the final particle positions $x_i^{\mathrm{final}}$,
$i=1,\dots,1000$. They are not accumulated over the trajectory and are not measured as displacement
from a particle's starting position; the defining equations are those of Section 3.10 and are not
restated here.

Two endpoint choices are fixed by the design. $\mathrm{hit}_{\mathrm{fixed}}$ with radius $0.30$ is
the primary hit endpoint, and $\mathrm{hit}_{\mathrm{norm},c2}$ is the $\sigma$-normalized endpoint
introduced for the measurement-resolution analysis; at $\sigma=0.15$ the two radii coincide, so in
Families A, B and D the two endpoints are numerically identical on the same particles and differ only
in Family C. $\mathrm{esc}_{\mathrm{abs},2}$ is the primary escape endpoint, and
$\mathrm{esc}_{\mathrm{norm},q_1}$ is its pre-registered normalized counterpart; $q_2$ is excluded
from independent-evidence claims because it is wall-coincident by construction (Section 1.2). All hit
tests are inclusive and all escape tests are strict. The absolute threshold $2.0$ is the escape
threshold reported in the original paper; the absolute threshold $3.0$ and the normalized thresholds
are extensions introduced here.

**Outside-domain fraction.** A particle is outside when
$|x_{i,1}^{\mathrm{final}}|>L/2$ or $|x_{i,2}^{\mathrm{final}}|>L/2$; the fraction is the mean of
that indicator. It is a realized counterpart to the analytic mass loss.

**Analytic mass loss.** For each geometry, the exact fraction of target mass outside the domain is

$$
M_{\mathrm{out}}
=
1-\frac{1}{9}\sum_{k=1}^{9}
P\big(X_k\in[-L/2,L/2]^2\big),
\tag{4.2}
$$

evaluated in float64 from the normal CDF. This is a property of the target and the domain, not an
empirical sampler statistic. The number of wall contacts and the number of modes touching a wall
are recorded with it.

**Contact descriptors.** For a condition with half-extent $h=L/2$, width $\sigma$, and centres
$\mu_k$, the clearance of centre $k$ is $\mathrm{clear}_k=h-\max(|\mu_{kx}|,|\mu_{ky}|)$, and the
frozen descriptors are: `n_wall_contacts` (wall incidences over all modes and both axes),
`n_components_touching_wall` (modes with at least one coordinate on a wall),
`contact_incidence` (wall incidences divided by 18), `min_clearance_sigma` (equal to $\rho$ by
construction and therefore never used as an additional predictor), `mean_clearance_sigma`, and
`band_mass_1sigma`/`band_mass_2sigma`. The band mass is the analytic fraction of mixture mass
within $b$ of any wall, computed per mode from the independent coordinates and averaged over the
nine modes. It is a geometry-only descriptor and is seed-invariant. It is not a response-derived
quantity, but it is also not an independent experimental factor: its values are determined by the
same geometry that determines $\rho$ and family membership.

**Score distortion.** The stored score diagnostics are the fixed-sigma inward-probe cosine,
relative error, and normalized MAE, plus the boundary-normal score MAE. They are computed against
the smoothed reference described in Section 4.6. The centre is not used as a direction endpoint
because the reference score is exactly zero at component means.

**Secondary hit radii.** Radii $1.0\sigma,1.5\sigma,2.0\sigma,2.5\sigma,3.0\sigma$ are computed
from the same stored particles for descriptive robustness. They never replace the primary
endpoint, and they are not used to select a favourable radius.

Per-run values are aggregated to a per-seed value where a run contains multiple particles, then to
a condition mean and sample standard deviation ($\mathrm{ddof}=1$). A condition mean is therefore
a mean over seeds, not a pool of 1000 particles treated as independent. Within-condition seed
variability is reported as a standard deviation and is never interpreted as between-geometry
variation.

## 4.8 Statistical Procedures

The analysis separates four procedures that are not interchangeable: the original paper's stated procedure, the descriptive cross-family analysis, the paired measurement-resolution analysis, and the condition-level reanalysis.

**Paper-stated procedure (P).** The original paper reports a paired Wilcoxon signed-rank test,
two-sided, at $n=10$, with Holm–Bonferroni correction over exactly three predefined comparisons
($L=4$ vs $6$, $4$ vs $8$, $6$ vs $8$ at fixed $\kappa$, $\varepsilon=0.005$), and 95% confidence
intervals on mean paired differences. Everything else in that paper is descriptive at five seeds.
The reimplementation records and implements this procedure for the paper-faithful protocol,
including `scipy.stats.wilcoxon` paired by seed and Holm adjustment over the three predefined
comparisons only. That procedure belongs to the reproduction layer; it is not the inferential
procedure of the 27-condition cross-family study, which the original paper did not run.

**Cross-family descriptive analysis.** For the four-family design, condition means are the primary
summary. The analysis reports seed standard deviations, within-group and between-group residual
variation, matched-pair absolute differences for conditions sharing a value of $\rho$, $d$, or
$L$, single-predictor ordinary least squares fits and their $R^2$, Spearman rank correlations
across condition means, and a four-parameter logistic fit
$\mathrm{lo}+(\mathrm{hi}-\mathrm{lo})/(1+\exp(-(\rho-\rho_{50})/w))$ where a non-degenerate
plateau exists. The grouped residual construction uses
$\mathrm{explained}=1-\mathrm{SS}_{\mathrm{within}}/\mathrm{SS}_{\mathrm{total}}$ and reports the
number of distinct grouping values so that unequal cells are visible. These are descriptive
summaries. A large $R^2$ is not a causal effect, and a residual-SD improvement is not a test of
superiority. No $p$-value is used to rescue a weak or inconsistent effect.

**Paired measurement-resolution analysis.** This analysis compares endpoints computed from the same
stored particles under two definitions, paired on the identical run and seed. For each comparison
it reports the paired mean difference, a two-sided paired $t$-test
(`scipy.stats.ttest_rel`), a Wilcoxon signed-rank test (`scipy.stats.wilcoxon`,
`zero_method="wilcox"`), Cohen's $d_z=\mathrm{mean}(\Delta)/\mathrm{sd}(\Delta)$ with
$\mathrm{ddof}=1$, and a percentile bootstrap 95% confidence interval with 5000 resamples and
seed 12345. The same procedure is applied at the condition level using condition means. Because
only Family C varies $\sigma$, all fixed-vs-normalized differences in A, B, and D are exactly zero
by construction; the paired contrast is a Family C contrast, not a four-family contrast.

**Unit of analysis.** The inferential hierarchy is:

| Unit | $n$ | Admissible use | Inadmissible use |
|---|---:|---|---|
| Run (seed) | 175 | Run-to-run training and sampling variability within a fixed geometry | Geometry or $\rho$ inference; seeds share one geometry |
| Condition | 27 | Geometry and $\rho$ statements; paired condition tests | Unqualified cross-family generalization; families are clusters |
| Family C condition | 12 | The normalization contrast (only C varies $\sigma$) | Independent shapes; it is 4 $\rho$ shapes × 3 scale copies |
| $\rho$ cell | 5 cells | Same-$\rho$ dispersion description | Inference; $\rho=0.5$ has three conditions and $\rho=4$ contains three C scale copies |
| Band predictor | 12 distinct values | Descriptive geometry coding | Regression with 27 nominal degrees of freedom |

The condition level is the primary inferential unit for geometry-level statements. Run-level
$p$-values are not admitted for those statements, and a condition-cluster bootstrap is used when a
run-level contrast is described, so that the clustering is visible. For the Family C contrast, the
effective shape count is approximately four. The $\rho=0.5$ cell is thin and cannot anchor
inference. The `band_mass_1sigma` descriptor takes only twelve distinct values across the 27
conditions and is a family-specific nonlinear function of $\rho$; its incremental contribution is
therefore evaluated over $\rho$ plus family, not over $\rho$ alone, and its $\rho=0$ contrast is
family identity at $n=6$, not a contact mechanism.

**Interpretation of the mechanism regressions.** Mass truncation and contact geometry are separately estimable as statistical predictors when assessed pairwise, but they are
not separable as causal mechanisms, because the design is observational and family-clustered; a
large variance-inflation factor computed in the full six-predictor block is a property of that
block, not evidence that the two descriptors are the same physical channel. The two
score-distortion metrics are transforms of the same probe and are not independent measurements;
their coefficients change sign by endpoint and held-out family. The in-sample residual of a seven-parameter model on 27 clustered observations is
optimism-biased and is not a mechanism share. These are analysis constraints, not results to be
recovered by a different model.

**Cross-validation and diagnostics.** Leave-one-condition-out (LOCO) and leave-one-family-out
(LOFO) prediction errors are reported for the descriptive models. LOCO removes one condition at a
time and refits; LOFO removes one whole family and refits. A leave-one-condition-out jackknife of
$\Delta R^2$ is reported as a stability check on single-point influence. Model diagnostics include
standardized condition numbers, variance inflation factors
$\mathrm{VIF}=1/(1-R^2(\mathrm{predictor}\sim\mathrm{others}))$, Shapiro–Wilk residual normality,
Breusch–Pagan heteroskedasticity, and Cook's distance. LOFO is not interpreted where
within-family variance is approximately zero, because the held-out $R^2$ denominator is then
pathological; that is reported as a denominator failure, not as evidence for or against a
predictor.

**Multiplicity and language.** No multiplicity correction is applied to the project's exploratory
condition-level analyses; raw $p$-values are reported with their unit and sample size, and no
family-wise significance claim is made. The paper's Holm procedure applies only to its three
predefined comparisons. Assessments are reported in three descriptive categories---supported as descriptive only, weakened, or not identifiable---which are neither inferential confirmations nor refutations.

## 4.9 Validation, Integrity, and Stop Conditions

The design is frozen before execution. Geometry is verified before training: each condition's
achieved $d$ must equal $\rho\sigma$, each family's extent and spacing must satisfy the formulas
in Table 4.1, and a mismatch aborts the plan. The plan records the resolved-config hash, protocol
hash, specification and code hashes, family geometry tables, seed lists, and analytic mass values.
Every run stores its resolved configuration, environment, stability checks, checkpoint hash, and
provenance hashes.

The analysis is read-only with respect to the execution artefacts: it reads the stored final-position
records and recomputes every endpoint without training or sampling. Recomputation of the fixed hit and
absolute escape endpoints must agree with the stored values to within $10^{-9}$, and a disagreement is
reported rather than silently ignored. The reanalysis generates no seeds, geometries, thresholds,
models, or data, and byte-level inventories taken before and after confirm that no stored analysis
artefact changed.

The stop condition is explicit: no boundary-aware architecture, boundary loss, adaptive
$\sigma$ or $\varepsilon$, geometry-aware sampler, hybrid model, correction factor,
post-processing correction, regularizer, hyperparameter optimization, or method design is
introduced. The study measures the frozen sampler; it does not propose a replacement.

## 4.10 What the Design Does and Does Not Establish

The design supports descriptive statements about how the measured hit and escape endpoints vary
with the frozen geometries, at the condition level, within the implemented model and sampler. It
supports statements about where a $\rho$ description is better or worse than raw $L$ or raw $d$,
and about which apparent effects are confined to Family C.

It does not establish a universal law for $\rho=d/\sigma$, a quantitative cross-family collapse,
a causal role for mass truncation or score distortion, an independent contact mechanism, or a
method-design contribution. It does not establish that the original paper's model, parameter
count, mixture parameters, sampler, or metric definitions have been reproduced. It does not
generalize beyond four geometric families, 27 conditions, two dimensions, one spectral energy
model, one DSM schedule, one Langevin step size, and one unprojected sampler without further
evidence. These limits are properties of the design and are carried into the interpretation of
every result.

---

# 5. Results

This section reports the frozen outcomes of the measurement campaign, the measurement-resolution analysis, and the condition-level reanalysis. No model was trained, no
particle was sampled, no endpoint was regenerated, and no threshold was changed for this section.
Every value below is read from or arithmetically derived from the
frozen analysis tables cited in this section.

Two conventions govern the whole section. First, the **condition** is the geometry-level unit of
analysis ($n=27$). The 175 runs are nested seed replications within those 27 geometries; they
describe run-to-run training and sampling variability and are never treated as 175 independent
geometries. Second, the results are primarily **descriptive**. Ordinary least-squares $R^2$,
grouped explained variance, residual standard deviations, and leave-one-out prediction errors
describe how well a coordinate organizes the measured condition means. They do not identify a
causal effect. Where a $p$-value is reported, its unit and sample size are stated with it, and a
run-level $p$-value is never used to support a geometry-level claim.

## 5.1 Execution, Validation, and the Analysis Unit

The executed design is complete and internally consistent. Table 5.1 summarizes the counts and the
integrity checks that condition the interpretation of every later result.

**Table 5.1. Execution and integrity summary.**

| Check | Result | Source |
|---|---|---|
| Conditions | 27 | Section 4.2; Table 4.1 |
| Training runs | 175 | 27 condition rows; seed counts sum to 175 |
| Evaluations | 175 | one evaluation per trained checkpoint |
| Family counts (A / B / C / D) | 5 / 5 / 12 / 5 conditions | Table 4.1, Family column |
| Runs by family (A / B / C / D) | 45 / 45 / 60 / 25 | Table 4.1, Seeds and Runs columns |
| Seed-count distribution | 19 conditions with 5 seeds; 8 with 10 | Table 4.1, Seeds and Runs columns |
| Training stability | all 175 runs pass all five checks | frozen run records |
| Evaluation finiteness | all 175 evaluations report `finite = true` | frozen evaluation records |
| Model size | 1800 parameters in every run | frozen run records; Section 3.6 |
| Recomputation agreement | maximum absolute difference $0.0$ for fixed hit, absolute escape, and outside-domain | Recomputation on frozen records |
| Artefact inventory | 3,295 files before and after; 0 added, 0 removed, 0 changed | Frozen integrity inventory |

The five training checks are the frozen non-finite, gradient-explosion, parameter-explosion,
pathological-loss, and silent-zero-gradient guards described in Section 4.5. No run failed, and no
run was excluded, replaced, or selected after inspection. The paired reanalysis then recomputed the fixed hit,
absolute escape, and outside-domain endpoints from the stored final particle positions and obtained
exact agreement with the stored evaluation values. This matters for Section 5.4: the fixed-versus-
normalized comparisons are paired on identical trained checkpoints and identical stored particles,
not on two independent evaluations.

The inventory covers the original analysis artefacts, not only the paired-analysis tables: 3,295 files before and after the reanalysis, with no additions, removals, or changes. The reanalysis generated no seeds, geometries, thresholds, models, or data, so it re-expresses the same evidence at a defensible unit rather than adding a new experiment.

The unit hierarchy of Section 4.8 is the main interpretive constraint. Statements about how an endpoint varies with $\rho$, $d$, $L$, $\sigma$, or spacing are made at the condition level
($n=27$); the 175 runs describe within-geometry training and sampling variability only, because every
seed in a condition shares one geometry. The twelve Family C conditions are the only ones in which
$\sigma$ varies, so they identify the normalization contrast, and they are four $\rho$ shapes at each
of three scale copies, giving an effective number of independent shapes of approximately four. The
$\rho=0.5$ cell contains only three conditions and no Family C member, and the $\rho=4$ cell contains
three Family C scale copies. These facts are not incidental: they determine which comparisons can be
read as cross-family evidence and which are confined to Family C or to a single thin cell.

## 5.2 Cross-Family Endpoint Behaviour

Table 5.2 reports the condition means at the two extreme values of the design, $\rho=0$ and
$\rho=4$. The intermediate $\rho$ values and the thin $\rho=0.5$ cell are omitted from the table for
space; the analyses in Sections 5.3–5.6 use the condition means for all 27 rows. Each entry is a condition
mean over its seed block, not a pooled particle statistic.

**Table 5.2. Condition-mean endpoints at $\rho=0$ and $\rho=4$, by family and scale.**

| Series | $\sigma$ | `hit_fixed` (0 → 4) | `hit_norm_c2` (0 → 4) | `outside_domain` (0 → 4) | `escape_abs_2` (0 → 4) | `escape_norm_q1` (0 → 4) |
|---|---:|---:|---:|---:|---:|---:|
| A (`A_varying_L`) | 0.15 | 0.2279 → 0.7455 | 0.2279 → 0.7455 | 0.8266 → 0.0902 | 0.8266 → 0.5833 | 0.8266 → 0.5833 |
| B (`B_translate`) | 0.15 | 0.4099 → 0.7472 | 0.4099 → 0.7472 | 0.5453 → 0.0888 | 0.5976 → 0.5910 | 0.5976 → 0.5910 |
| C (`C_vary_sigma`), $\sigma=0.10$ | 0.10 | 0.5322 → 0.8822 | 0.4246 → 0.7292 | 0.5398 → 0.0816 | 0.5398 → 0.0816 | 0.6132 → 0.5888 |
| C, $\sigma=0.20$ | 0.20 | 0.3168 → 0.5676 | 0.4248 → 0.7370 | 0.5260 → 0.0686 | 0.6040 → 0.8248 | 0.5942 → 0.5844 |
| C, $\sigma=0.30$ | 0.30 | 0.2010 → 0.3310 | 0.4576 → 0.7182 | 0.4798 → 0.0408 | 0.8946 → 0.8970 | 0.5802 → 0.5734 |
| D (`D_vary_spacing`) | 0.15 | 0.1750 → 0.7084 | 0.1750 → 0.7084 | 0.8334 → 0.1046 | 0.8900 → 0.8722 | 0.8900 → 0.8722 |

*Source:* frozen condition means, columns `hit_fixed`, `hit_norm_c2`,
`outside_domain`, `escape_abs_2`, `escape_norm_q1`; rows ending `__r0` and `__r4`, including the
three `C_vary_sigma__r*__s010`, `__s020`, and `__s030` rows. In Families A, B, and D,
$\sigma=0.15$, so `hit_norm_c2` and `hit_fixed` are numerically identical by construction, as are
`escape_norm_q1` and `escape_abs_2`. The two columns differ only in Family C.

Three descriptive patterns are robust across the table.

**Hit fractions rise with $\rho$ in every series, but the level is strongly family- and
scale-dependent.** The fixed-radius endpoint increases in A from 0.2279 to 0.7455, in B from 0.4099
to 0.7472, in C from 0.5322/0.3168/0.2010 to 0.8822/0.5676/0.3310 at $\sigma=0.10/0.20/0.30$, and in
D from 0.1750 to 0.7084. The direction is reproducible; the magnitude is not. At $\rho=4$ the six condition means span 0.3310 to 0.8822, a difference of **0.5512**. Equal
nominal dimensionless clearance therefore does not imply equal fixed-radius hit behaviour. Figure 5.1
shows the two hit trajectories across the $\rho$ grid.

**Outside-domain fractions fall with $\rho$ and are more tightly organized.** They decrease from
0.8266 to 0.0902 in A, from 0.5453 to 0.0888 in B, from 0.4798–0.5398 to 0.0408–0.0816 across the
three C scales, and from 0.8334 to 0.1046 in D. At $\rho=0$ the range is 0.4798–0.8334; at $\rho=4$
it is 0.0408–0.1046. This endpoint is closely related to the analytic target mass outside the
domain, and it is also the endpoint for which a $\rho$ description is comparatively strong.

**Primary absolute escape is not a monotone function of $\rho$ across families.** In B it is nearly
flat (0.5976 → 0.5910). In C at $\sigma=0.30$ it is slightly higher at $\rho=4$ than at $\rho=0$
(0.8946 → 0.8970). In A and D it falls (0.8266 → 0.5833 and 0.8900 → 0.8722). The normalized
counterpart $q_1$ is similarly heterogeneous in Family C: at $\sigma=0.10$ it falls from 0.6132 to
0.5888, at $\sigma=0.20$ from 0.5942 to 0.5844, and at $\sigma=0.30$ from 0.5802 to 0.5734. Escape is
therefore not a simple boundary-proximity response, and the absolute and normalized escape
endpoints do not tell the same story outside the $\sigma=0.15$ families. Figure 5.2 shows both
escape trajectories.

The model-fit summary makes the endpoint dependence explicit. For the fixed hit endpoint, the
condition-level $R^2$ is 0.4594 for $\rho$ and 0.2081 for raw $L$, with a residual-SD improvement of
$+0.1307$ in favour of $\rho$. For normalized hit the contrast is larger: $R^2=0.7425$ for $\rho$
and 0.0341 for $L$, with $I=0.4949$. For outside-domain, $R^2=0.7608$ for $\rho$ and 0.0741 for $L$.
For primary absolute escape the ordering reverses: $R^2=0.0283$ for $\rho$ and 0.2548 for $L$. For
the only admissible normalized escape threshold $q_1$ it also reverses: $R^2=0.0480$ for $\rho$ and
0.1333 for $L$, with a residual-SD improvement of $-0.1121$ relative to $L$. For the grid-MAE
diagnostic, the primary evaluation grouped explained variance is 0.236 for $\rho$ and 0.629 for $L$, and the
residual-SD improvement relative to $L$ is $-0.334$. Raw $L$ is thus descriptively stronger than
$\rho$ for primary escape and for grid-MAE, while $\rho$ is descriptively stronger for hit and
outside-domain. The advantage of $\rho$ is real but **endpoint-dependent**; it is not a general
superiority.

![Figure 5.1a: condition-mean fixed-radius hit fraction against rho](../../results/phase12/plots/plot_hit_fixed_vs_rho.png)

![Figure 5.1b: condition-mean normalized hit fraction against rho](../../results/phase12/plots/plot_hit_norm_vs_rho.png)

**Figure 5.1.** Condition-mean hit fractions against $\rho$: (a) fixed radius $0.30$; (b) normalized
radius $2\sigma$. The panels plot the frozen condition means of Section 5.2; no curve is refitted here.

![Figure 5.2a: condition-mean absolute-threshold escape fraction against rho](../../results/phase12/plots/plot_escape_abs_vs_rho.png)

![Figure 5.2b: condition-mean q1-normalized escape fraction against rho](../../results/phase12/plots/plot_escape_norm_vs_rho.png)

**Figure 5.2.** Condition-mean escape fractions against $\rho$: (a) absolute threshold $2.0$;
(b) normalized threshold $q_1$. The panels plot the frozen condition means of Section 5.2.

## 5.3 Boundary Proximity and the Broad Transition

The transition in the sampling endpoints is broad and endpoint-dependent. Table 5.3 reproduces the
frozen four-parameter logistic fits of the primary evaluation,
$\mathrm{lo}+(\mathrm{hi}-\mathrm{lo})/[1+\exp(-(\rho-\rho_{50})/w)]$, fitted to condition means
pooled across families. Endpoint levels do vary across geometry families, but no family-specific
transition curves were fitted, so the fitted widths describe the pooled condition-mean curves, not
separate per-family transitions. The table is descriptive: it summarizes the shape of the
condition-mean curves and is not a hypothesis test or a claim of a universal threshold.

**Table 5.3. Frozen logistic transition parameters and regime means (condition means).**

| Endpoint | lo | hi | $\rho_{50}$ | 10–90 width | Residual RMS | Mean for $\rho<1$ | Mean for $1\le\rho<2$ | Mean for $\rho\ge2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hit, fixed radius 0.30 | 0.285 | 0.678 | **1.904** | **2.806** | 0.147 | 0.306 | 0.369 | 0.579 |
| Outside-domain | 0.677 | 0.068 | **1.719** | **2.577** | 0.115 | 0.646 | 0.516 | 0.192 |
| Escape, absolute $>2$ | 0.737 | 0.646 | 1.001 | 0.088 | 0.205 | 0.737 | 0.693 | 0.646 |
| Analytic mass outside | 0.410 | 0.007 | **0.796** | 1.201 | 0.066 | 0.363 | 0.135 | 0.010 |

*Source:* frozen logistic fits and regime means; condition means
from Section 5.2. The escape fit is a numerical step dominated by the
absolute threshold and is not interpreted as a $\rho$ transition.

The hit-rate transition is centred at $\rho_{50}=1.904$ but is extremely wide: the 10–90 width is
2.806, so the transition spans essentially the whole sampled range. Figure 5.3 shows the
outside-domain decline across the full $\rho$ grid. The outside-domain transition is centred at
$\rho_{50}=1.719$ with width 2.577. The regime means move in the expected direction—hit
rises from 0.306 to 0.369 to 0.579, and outside-domain falls from 0.646 to 0.516 to 0.192—but the
movement is gradual rather than a sharp crossing. The frozen seed-SD plateau rule identified a
plateau only at $\rho=4$, the last grid point, and only for probe relative error; for the
primary hit and outside-domain endpoints it did not. There is therefore no reproducible
"safe" $\rho$ at which all configurations become statistically indistinguishable.

The analytic mass-outside curve has a different character. Its logistic midpoint is
$\rho_{50}=0.796$ with width 1.201 and residual RMS 0.066. This is a property of the Gaussian target
and the box, not of the learned sampler. It falls steeply at small $\rho$ and is nearly exhausted by
$\rho\approx2$. The sampling transitions are broader and occur at larger $\rho$ than the analytic
mass transition, which is one reason the mass-outside account is a leading descriptive
interpretation rather than a complete explanation.

The same-$\rho$ dispersion in Table 5.4 makes the limitation visible without a model. The fixed-hit coefficients of variation across the five $\rho$ cells are 0.447, 0.396, 0.426, 0.347 and 0.289; for normalized hit they are 0.339, 0.396, 0.251, 0.137 and 0.021 (Table 5.4 also reports the cell means and standard deviations). Normalization
therefore tightens the high-$\rho$ cell substantially—0.289 to 0.021 at $\rho=4$—but the
$\rho=0.5$ cell is unchanged by construction and contains only three conditions.

**Table 5.4. Same-$\rho$ dispersion of condition means for hit endpoints.**

| $\rho$ | Conditions | Fixed hit mean $\pm$ SD | Fixed hit CV | Normalized hit CV |
|---:|---:|---:|---:|---:|
| 0 | 6 | 0.310 $\pm$ 0.139 | 0.447 | 0.339 |
| 0.5 | 3 | 0.297 $\pm$ 0.118 | 0.396 | 0.396 |
| 1 | 6 | 0.369 $\pm$ 0.157 | 0.426 | 0.251 |
| 2 | 6 | 0.495 $\pm$ 0.172 | 0.347 | 0.137 |
| 4 | 6 | 0.664 $\pm$ 0.191 | 0.289 | 0.021 |

*Source:* fixed-hit mean, SD, and CV from the frozen condition means;
normalized-hit CV from the same condition means. The $\rho=0.5$ cell has three conditions and no Family C member; the $\rho=4$ cell
contains three Family C scale copies.

The residual at high $\rho$ is important. At $\rho=4$ the analytic mass outside the domain is
approximately $2.8\times10^{-5}$, yet the fixed hit mean is 0.664 (miss 0.336) and the normalized
hit mean is 0.7309 (miss 0.269). Even with essentially all target mass inside the box, the observed fixed-radius miss at $\rho=4$ is 0.3363, while the ideal fixed-radius miss is 0.2247 (22.47%); the observed excess is therefore about 0.111--0.112. This is not a pure sampling failure: under
equal weighting of the six $\rho=4$ conditions, the observed 0.3363 includes an ideal baseline of about 0.225 and an excess of about 0.111. This
ideal value is the component-centred Gaussian-ball probability $1-\exp(-r^{2}/2\sigma^{2})$ at
$r=0.30$; the operational nearest-centre hit is the union of the nine component balls, and its
probability exceeds the component-centred reference by less than $3.2\times10^{-25}$ in every
condition, so no reported digit is affected. The corresponding component-centred ideal
normalized-hit probability is 0.8647 in every condition, so the observed normalized-hit mean of
0.7309 is about 0.134 below it. The remaining excess is consistent with a model, sampler, and
radius effect, but it is not a boundary-mass effect, and it is not decomposed into separate causes.

![Figure 5.3: condition-mean outside-domain fraction against rho](../../results/phase12/plots/plot_outside_vs_rho.png)

**Figure 5.3.** Condition-mean outside-domain fraction against $\rho$. The panel plots the frozen condition means of Section 5.2.

## 5.4 Measurement Resolution: Fixed versus Normalized Endpoints

The fixed-versus-normalized comparison is structurally confined to Family C. Families A, B, and D
all use $\sigma=0.15$, so the fixed radius $0.30$ equals $2\sigma$ and the normalized escape
thresholds equal the absolute thresholds. Every paired fixed-versus-normalized difference in those
families is exactly zero by construction, not a small empirical result. Only the twelve Family C
conditions vary $\sigma$, and those twelve are four $\rho$ shapes at three scale copies. The
normalization contrast therefore has an effective shape sample of approximately four.

### 5.4.1 Normalized Hit

Figure 5.4 compares the condition-level normalized and fixed hit values that underlie the paired
contrast. At the condition level, $\rho$ describes normalized hit far better than raw $L$ in-sample:
$R^2=0.7425$ versus 0.0341. The same ordering holds under leave-one-condition-out prediction
(0.7073 versus $-0.0980$) and under pooled leave-one-family-out prediction (0.5167 versus
$-0.4639$). The per-family LOFO $R^2$ for $\rho$ is 0.7851 (A), 0.7193 (B), $-0.0891$ (C), and
0.2214 (D). The $\rho$ relation therefore transfers to A, B, and D but **fails for Family C**, which
is precisely the family that generates the normalization contrast.

![Figure 5.4: condition-level normalized hit against fixed hit, with identity line](../../results/phase12/plots/plot_hit_fixed_vs_normalized.png)

**Figure 5.4.** Condition-level normalized hit rate versus fixed-radius hit rate. The identity line
indicates equal values under both definitions; vertical deviations represent the condition-level
differences between the two hit-rate measures.

The paired condition-level contrast is positive but not significant. Across the 27 conditions, the
mean normalized-minus-fixed difference is $+0.0455$ with a paired $t$ test $p=0.0872$, Wilcoxon
$p=0.0844$, Cohen's $d_z=0.342$, and a percentile bootstrap 95% interval of
$[-0.0035,\,0.0961]$. Restricting to the twelve Family C conditions gives a larger mean
($+0.1024$, $p=0.0864$, $d_z=0.544$, interval $[-0.0008,\,0.2018]$), but those twelve conditions
are not twelve independent shapes. At the run level, the mean difference is $+0.0351$ with
$p=0.000102$; that $p$-value is pseudoreplication, because the 175 runs are nested in 27 geometries.
A condition-cluster bootstrap of the run-level contrast gives $[-0.0011,\,0.0786]$, which includes
zero. The run-level $p$-value is reported only to document the discrepancy; it is not admitted as
geometry-level evidence.

The descriptive collapse at high $\rho$ is nevertheless real. The same-$\rho$ CV of normalized hit falls to 0.021 at $\rho=4$, compared with 0.289 for fixed hit, and the normalized condition means at $\rho=4$ lie between 0.7084 and 0.7472 across the six series. This is a compression of dispersion, not of bias: the component-centred ideal normalized-hit probability is exactly $1-e^{-2}=0.8647$ in every condition, and the observed mean of 0.7309 at $\rho=4$ is about 0.134 below that ideal. The operational nearest-centre hit is the union of nine component balls rather than a single component-centred event; it differs negligibly (per-condition corrections of order $10^{-30}$, with an equally weighted 27-condition aggregate of approximately $3.71\times10^{-30}$). The compression therefore does not establish a significant normalization benefit at
the independent-shape level, and it does not establish cross-family transfer to C, where the LOFO
$R^2$ is negative.

The assessment is therefore **supported as descriptive only**. The descriptive facts
reproduce; the inferential claim of a general normalization benefit is not supported at the
condition or effective-shape level.

### 5.4.2 Normalized Escape

The only admissible normalized escape threshold is $q_1=2.0/\sigma_{\mathrm{ref}}=2.0/0.15\approx13.3333$, a dimensionless multiplier on the condition-specific width $\sigma$. The test is $\lVert x_i^{\mathrm{final}}\rVert_\infty/\sigma>q_1$ (strict), so the coordinate threshold is $T_1=q_1\sigma$, which equals the absolute $2.0$ threshold only at $\sigma=0.15$ and scales with $\sigma$ in Family C. The second normalized threshold, $q_2=20$, is excluded from independent evidence because it is not an admissible inside-domain threshold: it is wall-coincident in 22 of 27 conditions (all of B, C and D) and lies beyond the wall in the remaining five (all of Family A), so no condition provides a $q_2$ threshold strictly inside the domain. Absolute escape is wall-coincident in 5 conditions and $q_1$ only in `A_varying_L__r0` (Section 1.2); in those cases absolute escape is not independent of the outside-domain indicator.

Raw observed escape and ideal target escape are separated before comparing $\rho$ and $L$. The
ideal escape is $P_{\mathrm{ideal}}(\|X\|_\infty > T)=1-\sum_j w_j P(\|X\|_\infty\le T\mid j)$ for
the target Gaussian mixture, computed from the condition-specific centres, $\sigma$, and threshold
($T=2$ for absolute escape; $T=q_1\sigma$ for $q_1$). The excess is $E_i=O_i-P_{\mathrm{ideal},i}$,
where $O_i$ is the observed condition mean; it is a descriptive observed-minus-ideal difference, not
a causal sampler-error estimate, and negative values are retained.

At the condition level ($n=27$), $L$ is descriptively stronger than $\rho$ for both raw and excess escape, though the margin for $q_1$ is small. For absolute-escape excess, in-sample $R^2$ is 0.0969 for $\rho$ and 0.3598 for $L$ (leave-one-condition-out $R^2$: $-0.0248$ and 0.2584); for raw absolute escape the values are $R^2=0.0283$ and 0.2548 (LOCO $-0.1737$ and 0.1528). For $q_1$ excess, in-sample $R^2$ is 0.0916 for $\rho$ and 0.1718 for $L$ (LOCO $-0.0399$ and 0.0441); for raw $q_1$ escape they are $R^2=0.0480$ and 0.1333 (LOCO $-0.1135$ and 0.0452). The excess comparison therefore preserves the direction of the raw comparison, and the $q_1$ advantage for $L$ should not be read as a strong predictive result.

As a sensitivity check, excluding Family C (12 conditions) left 15 conditions from Families A, B, and D; L remained the stronger in-sample predictor of absolute-escape excess ($R^2=0.875$ versus $0.124$ for $\rho$, $\Delta R^2=0.752$). However, among these 15 conditions, L varies only in Family A and is constant at 6 in Families B and D; within Family A, $L = 4 + 2d = 4 + 0.30\rho$. Thus, the $R^2$ contrast primarily reflects differences between Family A and Families B/D and does not separate the predictive contributions of L and $\rho$.

Neither predictor shows stable leave-one-family-out transfer for raw or excess escape. Pooled leave-one-family-out $R^2$ is negative for both predictors on both excess endpoints (absolute excess: $\rho=-0.1563$, $L=-7.6702$; $q_1$ excess: $\rho=-0.4505$, $L=-16.5572$), and the per-family held-out values are unstable where within-family variance is near zero (notably Families B and D) or where family structure is small. Leave-one-condition-out is the more defensible predictive check here, but it remains limited.

The ideal/excess decomposition also clarifies the raw family pattern. In Family B the ideal
absolute/$q_1$ escape is essentially constant at $5/9\approx 0.5556$ across $\rho$ and the observed
escape is nearly flat near 0.596, so the excess is small and roughly flat ($\approx 0.041$). In
Family D the ideal escape is near $8/9\approx 0.8889$ and the observed values are close to it,
giving small near-zero or slightly negative excesses (down to $-0.0150$ at $\rho=4$). Much of the
flat/high raw escape behaviour in B and D is therefore accounted for by ideal target-threshold
geometry; the observed excess adds only a small residual. In Family C, raw absolute escape mixes
ideal-tail geometry with observation (ideal absolute escape varies widely across $\sigma$ and
$\rho$), whereas $q_1$ excess is mainly a smaller residual after the $\sigma$-scaled ideal
reference.

A single-condition-deletion jackknife of the two predictors' in-sample fits, $\Delta R^2=R^2(L)-R^2(\rho)$, gives $\Delta R^2$ between 0.2210 and 0.3107 (median 0.2607), positive for all 27 deletions; each deletion removes one condition at a time. This is a sensitivity check, not an independent replication or confidence interval, and it does not resolve the Family C confounding ($L=40\sigma$) or establish universal or causal superiority of $L$ over $\rho$. Absolute-escape CV (sample-style convention, $\mathrm{ddof}=1$) rises from 0.2235 at $\rho=0$ to 0.4786 at
$\rho=4$, while the raw $q_1$ CV stays nearly flat (0.2007, 0.1972, 0.1839, 0.1753, 0.1862 across
$\rho=0,0.5,1,2,4$). Normalization reduces that same-$\rho$ dispersion artefact, but the
$\rho$-versus-$L$ comparison is the model-comparison result above.

The paired condition-level difference between raw $q_1$ and absolute-2 escape remains small
($-0.0143$, $p=0.6955$; Family-C-only $-0.0322$, $p=0.7057$). The statistical assessment is
therefore descriptive: $L$ is the stronger condition-level descriptive predictor than $\rho$ for
absolute-escape excess in this design, while for $q_1$ excess both predictors are weak; neither
shows stable cross-family transfer.

Table 5.5 collects the model-fit comparisons and paired contrasts reported in this subsection.

**Table 5.5. Measurement-resolution model comparisons and paired contrasts.**

*Panel A. Condition-mean model fit (descriptive; no $p$-value for $R^2$ comparisons; LOFO pooled values are unstable where within-family variance is near zero).*

| Endpoint | Predictor | $R^2$ in-sample | LOCO $R^2$ | LOFO pooled $R^2$ |
|---|---|---:|---:|---:|
| `hit_norm_c2` | $\rho$ | 0.7425 | 0.7073 | 0.5167 |
| `hit_norm_c2` | $L$ | 0.0341 | $-0.0980$ | $-0.4639$ |
| `escape_abs_2` (raw) | $\rho$ | 0.0283 | $-0.1737$ | $-0.1641$ |
| `escape_abs_2` (raw) | $L$ | 0.2548 | 0.1528 | $-0.5904$ |
| `escape_abs_2` excess (obs$-$ideal) | $\rho$ | 0.0969 | $-0.0248$ | $-0.1563$ |
| `escape_abs_2` excess (obs$-$ideal) | $L$ | 0.3598 | 0.2584 | $-7.6702$ |
| `escape_norm_q1` (raw) | $\rho$ | 0.0480 | $-0.1135$ | $-0.7455$ |
| `escape_norm_q1` (raw) | $L$ | 0.1333 | 0.0452 | $-0.4532$ |
| `escape_norm_q1` excess (obs$-$ideal) | $\rho$ | 0.0916 | $-0.0399$ | $-0.4505$ |
| `escape_norm_q1` excess (obs$-$ideal) | $L$ | 0.1718 | 0.0441 | $-16.5572$ |

*Panel B. Condition-level paired contrasts. The $p$-values and effect sizes ($d_z$) are paired tests
on the indicated units. The 95% confidence intervals are percentile-bootstrap intervals (5000
resamples, seed 12345); the run-level cluster-bootstrap row resamples 27 condition clusters with the
same count and seed. Rows marked "—" for $p$ and $d_z$ report only a percentile-bootstrap interval.*

| Contrast | Unit | $n$ | Mean $\Delta$ | $p$ | $d_z$ | 95% CI |
|---|---|---:|---:|---:|---:|---:|
| normalized hit $-$ fixed hit | Conditions | 27 | $+0.0455$ | 0.0872 | 0.342 | $[-0.0035,\,0.0961]$ |
| normalized hit $-$ fixed hit | C conditions | 12 | $+0.1024$ | 0.0864 | 0.544 | $[-0.0008,\,0.2018]$ |
| normalized hit $-$ fixed hit | Runs (naive) | 175 | $+0.0351$ | 0.000102 | 0.301 | $[0.0182,\,0.0523]$ |
| normalized hit $-$ fixed hit | Runs, cluster bootstrap | 175 / 27 | $+0.0351$ | — | — | $[-0.0011,\,0.0786]$ |
| $q_1$ escape $-$ absolute-2 escape | Conditions | 27 | $-0.0143$ | 0.6955 | $-0.076$ | $[-0.0810,\,0.0603]$ |
| $q_1$ escape $-$ absolute-2 escape | C conditions | 12 | $-0.0322$ | 0.7057 | $-0.112$ | $[-0.1786,\,0.1334]$ |

*Source:* frozen condition-level analysis tables.
The naive run-level row is labelled pseudoreplication and is not used for any geometry claim. The condition-level interval is a percentile-bootstrap interval for the same 27 condition pairs and is read descriptively rather than as an exact interval.

## 5.5 Geometry and Mechanism Diagnostics

This subsection reports the four diagnostic questions at the condition level. None of them supports
an independent causal mechanism. The value of the subsection is negative and delimiting: it records
what the frozen design cannot separate.

### 5.5.1 Contact Geometry and `band_mass_1sigma`

`band_mass_1sigma` is a geometry-only descriptor. It is seed-invariant: across the 27 conditions,
there is no within-condition variation over the 175 runs. It has no response leakage—it is not
computed from hit, escape, or outside-domain outcomes. The concern is therefore not leakage.
It is mechanical redundancy and confounding.

The descriptor takes only **12 distinct values** across the 27 conditions. It is largely a
family-specific nonlinear function of $\rho$: the $R^2$ of band on $\rho$ alone is 0.7524, on
$\rho+\rho^2$ is 0.8028, on $\rho+\mathrm{family}$ is 0.8818, and on
$\rho+\mathrm{family}+\mathrm{family}\times\rho$ is 0.9375. The headline incremental value is computed
over $\rho$ alone, where it is large for escape: $\Delta R^2=0.1709$ for normalized hit, 0.1914 for
outside-domain, and **0.4911** for $q_1$ escape. Once family is controlled, the increments collapse
to 0.0293, 0.0406, and 0.0170 respectively; adding $\rho^2$ as well raises the increments to
0.0584, 0.0517, and 0.0288. The large escape value is an artefact of $\rho$ explaining almost
nothing for $q_1$ ($R^2=0.0480$) while band largely separates families.

The leave-one-condition-out jackknife of $\Delta R^2$ is positive at every deletion: hit
$[0.1501,\,0.1902]$, outside-domain $[0.1774,\,0.2136]$, and escape $[0.4505,\,0.6074]$. This shows
stability to single conditions; it does not address family confounding. The leave-one-family-out
increment is dominated by held-out Family C: for hit it is 0.1603 (A held out), 0.2088 (B), 0.8458
(C), and 0.4807 (D). The effect is a cross-family scale-copy effect, not a stable within-design
contact channel.

The $\rho=0$ subset makes the confounding explicit. Within the six $\rho=0$ conditions,
`band_mass_1sigma` takes exactly two values, 0.4822 and 0.8072, and
`n_components_touching_wall` takes exactly two values, 5 and 8. The two-level split is exactly
{B, C} versus {A, D}. The band descriptor and the component count give identical $R^2$ within the
subset: 0.9635 for normalized hit, 0.9792 for outside-domain, and 0.9728 for $q_1$ escape. This is
family identity at $n=6$, not a continuous contact mechanism. The $\rho=0$ subset is not a clean contact contrast, for the
reasons given above. Figure 5.5 displays the
six $\rho=0$ conditions and their normalized-hit values.

The standardized $\rho$ coefficient shrinks for hit and outside-domain when band is added
(0.8617 → 0.1410, $p=0.2541$; $-0.8722$ → $-0.1095$, $p=0.2340$), but for escape it flips sign and
becomes nominally significant in the exploratory in-sample coefficient analysis ($-0.2191$ →
$+1.0025$, $p=0.00144$). This is an exploratory, unadjusted model diagnostic; it does not establish
an independent mechanism. "Band drives $\rho$ to zero" is therefore not even uniform across
endpoints.

The assessment is **weakened**. The strong claim that $\rho$ is insufficient and that a
continuous contact-mass descriptor supplies substantial independent explanatory power is not
supported. A weak descriptive association of band with hit and outside-domain survives in-sample
and under the jackknife, which is why the assessment is not a refutation. The $\rho=0$ evidence is family
identity, not a contact mechanism.

Table 5.6 reports the incremental contribution of `band_mass_1sigma` at the condition level.

**Table 5.6. Incremental contribution of `band_mass_1sigma` at the condition level.**

| Endpoint | $R^2$ ($\rho$) | $\Delta R^2$ over $\rho$ | $\Delta R^2$ over $\rho+$family | $\Delta R^2$ over $\rho+$family$+\rho^2$ | Jackknife range | LOFO $\Delta R^2$, C held out |
|---|---:|---:|---:|---:|---:|---:|
| `hit_norm_c2` | 0.7425 | 0.1709 | 0.0293 | 0.0584 | $[0.1501,\,0.1902]$ | 0.8458 |
| `outside_domain` | 0.7608 | 0.1914 | 0.0406 | 0.0517 | $[0.1774,\,0.2136]$ | 0.8278 |
| `escape_norm_q1` | 0.0480 | 0.4911 | 0.0170 | 0.0288 | $[0.4505,\,0.6074]$ | 57.3244$^{\dagger}$ |

*Source:* the frozen condition-level diagnostics reported in this subsection.
$^{\dagger}$The escape LOFO value is a denominator pathology where within-family escape variance is
near zero; it is not interpreted as evidence for or against the descriptor.

![Figure 5.5: rho=0 contact geometry against normalized hit](../../results/phase12/plots/plot_contact_rho0.png)

**Figure 5.5.** The $\rho=0$ contact subset. The panel plots the six $\rho=0$ conditions against their normalized-hit condition means (Section 5.2) and their wall-contact counts (Table 4.1).

### 5.5.2 Mass Truncation versus Contact Geometry

Analytic mass outside the domain and contact incidence are strongly correlated
($r=0.8062$), but they are separable as statistical regressors. The pairwise variance-inflation
factor is 2.8566 for each predictor, and the condition number of the three-predictor
$A+\mathrm{contact}+\rho$ design is 4.6637. The much larger value reported in the joint fit, VIF 18.7439
for $A_{\mathrm{mass}}$, is a property of the full six-predictor block (whose condition number is
11.2969), not of the mass–contact pair. A high VIF in a six-predictor block is not proof that the
two descriptors are the same physical mechanism.

Both predictors add variance, and their signs are stable. For normalized hit, $R^2$ is 0.7109 for
$A_{\mathrm{mass}}$ alone, 0.2409 for contact alone, 0.8128 for the pair, and 0.8742 when $\rho$ is
added. For outside-domain the sequence is 0.7677, 0.2772, 0.8602, and 0.9108. For $q_1$ escape it is
0.2201, 0.0514, 0.2856, and 0.3889. The $A_{\mathrm{mass}}$ coefficient is negative for hit in
100% of leave-one-condition-out fits and positive for outside-domain and escape in 100%. Across
held-out families the hit coefficient ranges from $-1.039$ to $-0.655$, the outside-domain
coefficient from 0.984 to 1.425, and the escape coefficient from 0.766 to 1.126. Contact carries the
opposite stable sign. This is the signature of separable regressors with moderate collinearity, not
a single non-identifiable channel.

The assessment is **weakened**. The strong claim of statistical
non-identifiability is overstated: mass truncation and contact geometry are separately estimable as
statistical predictors. They remain **not separable as causal mechanisms**, because the design is
observational, families are clustered, and no intervention isolates either channel. No additive
causal percentage is produced.

### 5.5.3 Score Distortion

The two stored score diagnostics, the inward cosine `B_cos` and the relative inward component
`B_rel`, are two transforms of the same boundary probe. Their correlation is $-0.8540$, and their
variance-inflation factors given the mass term are 4.0649 and 3.6954. They cannot be treated as
independent measurements.

The joint increment of the score block over mass is modest: $\Delta R^2=0.0959$ for hit, 0.0914 for
outside-domain, and 0.0340 for $q_1$ escape. The joint-fit in-sample unique (Type III) shares for hit
are approximately 0.0006 and 0.0004, which is negligible. Coefficient stability is poor.
`B_cos` is positive in 96.3% of leave-one-condition-out fits for hit, but negative in 96.3% for
outside-domain and only 66.7% positive for escape. Across held-out families it flips sign: for
escape, the held-out-A coefficient is $-0.2966$ and the held-out-D coefficient is $+0.1580$. A
coefficient that changes sign by endpoint and by family cannot support a mechanism claim.

The score distortion is nevertheless spatially localized. In the frozen evaluation inward-probe summaries,
the cosine similarity between learned and reference score is 0.701–0.976 at $0.5\sigma$ inward,
0.967–0.994 at $1\sigma$, and 0.980–0.998 at $2\sigma$. The relative error is 0.539–1.698 at
$0.25\sigma$ and 0.100–0.202 at $2\sigma$. The distortion is concentrated in the last approximately
$1\sigma$ near the wall. These are pooled descriptive values across runs, not a condition-level
inference, and the $0.25\sigma$ probe is non-monotone at low $\rho$. Localization does not make the
score channel an independent predictor of sampling failure.

The assessment is **not identifiable**. The earlier unresolved/non-identifiable
status is retained and is not upgraded.

### 5.5.4 The Residual

The full seven-parameter condition-level model leaves an in-sample residual fraction of 0.0552 for
normalized hit, 0.0269 for outside-domain, and 0.2822 for $q_1$ escape. With $n=27$ and seven
parameters, the residual degrees of freedom are 20 and the parameters-per-observation ratio is
0.2593. The in-sample residual is therefore optimism-biased and is not a mechanism share.

Out of sample, the hit and outside-domain models hold up reasonably: LOCO $R^2$ is 0.8598 and
0.9362, and pooled LOFO $R^2$ is 0.8109 and 0.9160. The escape model does not: LOCO $R^2$ is 0.3648
and pooled LOFO $R^2$ is $-0.0617$. For escape, the residual is not a stable unexplained quantity;
the model fails to transfer across families.

The assessment is **not identifiable**. The in-sample residual must not be quoted as the
share of degradation due to an unexplained physical mechanism.

Table 5.7 summarizes the mechanism diagnostics and their condition-level assessment.

**Table 5.7. Mechanism diagnostics at the condition level.**

| Question | Principal statistics | Assessment |
|---|---|---|
| does `band_mass_1sigma` add substantial power beyond $\rho$? | $\Delta R^2$ over $\rho$ 0.1709/0.1914/0.4911; over $\rho+$family 0.0293/0.0406/0.0170; band from $\rho+$family$+$interactions $R^2=0.9375$ | Weakened |
| are mass and contact separable? | $r=0.8062$; pairwise VIF 2.8566; 3-predictor condition number 4.6637; $A$ sign stable in 100% LOCO | Weakened (as regressors, not causal) |
| is score distortion separable? | $r(B_{\cos},B_{\mathrm{rel}})=-0.8540$; VIF 4.0649/3.6954; $\Delta R^2$ 0.0959/0.0914/0.0340; signs unstable | Not identifiable |
| is the residual a mechanism share? | In-sample residual 0.0552/0.0269/0.2822; LOCO 0.8598/0.9362/0.3648; LOFO 0.8109/0.9160/$-0.0617$ | Not identifiable |

*Source:* the frozen condition-level diagnostics reported in this subsection.

### 5.5.5 Mass Outside the Domain as a Descriptive Interpretation

Analytic mass outside the domain is the leading descriptive interpretation of the boundary-associated variation, but it is not an independent causal decomposition. At the condition level its $R^2$ is 0.408 for hit, 0.768 for outside-domain, and 0.089 for absolute escape, and its Spearman correlation with $\rho$ is $-0.954$. Mass outside is therefore strongly associated with outside-domain fraction, moderately with hit, and weakly with escape, and it is not statistically independent of $\rho$ in this design. The correct reading is that $\rho$ is largely a proxy for how much target mass the box clips, not that mass truncation and $\rho$ are two separately identified causes.

The high-$\rho$ residual sharpens the limitation. At $\rho=4$, analytic mass outside is approximately $2.8\times10^{-5}$, yet the observed fixed and normalized hit means remain about 0.111 and 0.134 below their component-centred ideal references (Section 5.3). Boundary mass therefore cannot explain that excess, and a model, sampler, and radius residual remains that is not attributed to any measured boundary descriptor.

## 5.6 Evidence-Based Summary

Table 5.8 collects the condition-level assessment and the principal evidence. The labels are
descriptive assessment categories (not paper-reported claims and not causal attributions).

**Table 5.8. Condition-level assessments and principal evidence.**

| Question | Assessment | Principal condition-level evidence |
|---|---|---|
| $\rho$ organizes normalized hit; beats raw $L$ | Supported as descriptive only | $R^2$ 0.7425 vs 0.0341; LOCO 0.7073 vs $-0.0980$; condition paired $p=0.0872$; C-only $p=0.0864$ with effective shape $n\approx4$; C LOFO $R^2=-0.0891$ |
| raw $L$ beats $\rho$ for escape (raw/excess) | Weak, direction-only | Absolute excess: $R^2$ 0.3598 ($L$) vs 0.0969 ($\rho$), LOCO 0.2584 vs $-0.0248$. $q_1$ excess: $R^2$ 0.1718 vs 0.092, LOCO 0.0441 vs $-0.040$ (weak). No stable LOFO transfer for either predictor/endpoint; B/D raw flatness largely explained by ideal target-threshold geometry; abs wall-coincident in 5 conditions, $q_1$ in 1. |
| $\rho$ insufficient; band adds substantially | Weakened | $\Delta R^2$ over $\rho+$family 0.0170–0.0406; band from $\rho+$family$+$interactions $R^2=0.9375$; 12 distinct values; $\rho=0$ is family identity at $n=6$ |
| mass and contact non-identifiable | Weakened | Pairwise VIF 2.8566; condition number 4.6637; both contribute; $A$ sign stable in 100% LOCO; causal attribution not identified |
| score distortion non-identifiable | Not identifiable | $r=-0.8540$; VIF 4.0649/3.6954; $\Delta R^2$ 0.0340–0.0959; signs flip by endpoint and held-out family |
| in-sample residual is a mechanism share | Not identifiable | In-sample residual 0.0552/0.0269/0.2822; LOCO 0.8598/0.9362/0.3648; LOFO 0.8109/0.9160/$-0.0617$; 7 parameters, df 20 |

*Source:* frozen condition-level analysis tables; the raw-versus-excess escape comparison is Table 5.5.

The results support the following evidence-based summary.

1. **The execution is valid and the analysis unit is condition-level.** All 27 conditions, 175
   training runs, and 175 evaluations are accounted for, every training and evaluation guard passes,
   and the reanalysis recomputes the stored endpoints exactly. Run-level $p$-values are
   pseudoreplication for geometry and support no geometry claim.

2. **$\rho$ has descriptive value for hit and outside-domain, but not uniformly.** Fixed hit rises
   with $\rho$ in every family, yet the $\rho=4$ condition means span 0.5512. Normalized hit is much
   more tightly organized at high $\rho$ (CV 0.021 at $\rho=4$), and $\rho$ describes it far better
   than $L$ in-sample ($R^2$ 0.7425 vs 0.0341) and in LOCO/LOFO for Families A, B and D. The
   scale-invariant component-centred reference explains why the Family C scale copies agree closely at
   high $\rho$, but this is a compression of dispersion, not evidence that normalization removes the
   bias relative to the ideal reference, and it does not explain the between-family differences at low
   $\rho$. The $\rho$ model nevertheless fails to transfer to Family C, and the normalization contrast
   is confined to that family with an effective shape count of approximately four.

3. **$L$ is descriptively stronger than $\rho$ for escape excess, but transfer is limited.** For
   absolute-escape excess (observed minus ideal target escape), $R^2$ is 0.3598 for $L$ versus 0.0969
   for $\rho$ (LOCO 0.2584 vs $-0.0248$); for $q_1$ excess both predictors are weak ($R^2$ 0.1718 for
   $L$ versus 0.0916 for $\rho$; LOCO 0.0441 vs $-0.0399$). Neither predictor shows stable
   leave-one-family-out transfer, and B/D raw escape flatness is largely accounted for by ideal
   target-threshold geometry. Raw $L$ is also descriptively stronger for grid-MAE (grouped explained
   variance 0.629 versus 0.236), and $q_2$ remains excluded because it is wall-coincident in 22/27
   conditions.

4. **The transition is broad, and the diagnostics delimit rather than identify mechanisms.** The hit
   logistic is centred at $\rho_{50}=1.904$ with a 10–90 width of 2.806, and outside-domain at 1.719
   with width 2.577; the analytic mass transition is narrower and earlier ($\rho_{50}=0.796$, width
   1.201), and the escape logistic is a numerical step rather than a $\rho$ transition. There is no
   sharp universal threshold or clean three-regime law. `band_mass_1sigma` is a family-specific
   nonlinear recoding of $\rho$ with 12 distinct values, and its incremental $R^2$ over $\rho+$family
   is 0.0170–0.0406, with a $\rho=0$ contrast that is family identity at $n=6$. Mass truncation and
   contact geometry are separable as statistical regressors (pairwise VIF 2.8566, condition number
   4.6637, stable signs) but not as causal mechanisms. Score distortion is spatially localized within
   approximately $1\sigma$ of the wall but not independent of the mass/geometry block, and its
   coefficients change sign by endpoint and family.

5. **A substantial residual remains and is not attributable to a measured boundary mechanism.** At
   $\rho=4$, analytic mass outside is approximately $2.8\times10^{-5}$, yet fixed hit is 0.664 versus
   an ideal 0.7753 and normalized hit is 0.7309 versus an ideal 0.8647. The in-sample residual
   fraction of 0.0552 for hit is optimistic, the LOCO and LOFO residuals are larger, and the escape
   model does not transfer across families. The residual is a model, sampler, and radius effect, not a
   quantified mechanism share.

6. **No universal law, causal mechanism, independent contact descriptor, or method-design
   contribution is claimed.** The results are conditional on four geometric families, 27 conditions,
   one separable spectral energy model, one DSM schedule, one Langevin step size, and the unadjusted,
   unprojected sampler. The appropriate conclusion is qualified: $\rho=d/\sigma$ has real descriptive
   value for hit-rate variation, but it is not a universal organizer of finite-domain effects; its
   apparent normalization benefit is confined to Family C and is not significant at the condition or
   effective-shape level; and for escape, $L$ is descriptively stronger than $\rho$ for absolute
   excess while both are weak for $q_1$ excess, with no stable cross-family transfer.

---

# 6. Discussion

This section interprets the frozen results reported in Section 5. It introduces no new measurements,
no new models, and no new statistical tests. The condition remains the geometry-level unit
($n=27$); the 175 runs are nested seed replications and are never treated as 175 independent
geometries. The statements below are descriptive unless a condition-level test is explicitly named,
and no association is promoted to a causal effect.

The discussion has one organizing question: what do the measurements license, and what do they not
license? The short answer is that $\rho=d/\sigma$ has genuine descriptive value for hit-rate
variation, but the value is endpoint-dependent, family-limited, and not sufficient to support a
universal organizing law, a causal boundary mechanism, or a method-design contribution.

## 6.1 Principal Findings and Their Interpretation

The central finding is that $\rho=d/\sigma$ has descriptive value for hit-rate variation but is not a
universal organizing variable for finite-domain effects. The qualifier is not cosmetic: it changes the
kind of claim the study can make. Hit fractions are higher at $\rho=4$ than at $\rho=0$ in every
reported series, yet equal nominal dimensionless clearance does not imply equal fixed-radius hit
behaviour, and the six $\rho=4$ condition means span 0.5512.

The relationship is **endpoint-dependent**. In-sample, $\rho$ describes the condition means better than
raw $L$ for fixed hit, normalized hit, and outside-domain, and under leave-one-condition-out prediction
the same holds for normalized hit (Section 5.4.1); the Discussion does not extend that LOCO statement
to the other endpoints. The normalized-hit leave-one-family-out result is pooled-positive but fails for
Family C. For primary absolute escape and for the only admissible normalized threshold $q_1$, the
ordering reverses and $L$ is descriptively stronger, as it also is for the grid-MAE diagnostic. These
are comparisons of descriptive fit on the same 27 conditions, not tests of a causal effect and not
evidence that one coordinate is inferentially superior.

The normalization contrast is **restricted to Family C** and rests on approximately four independent
shapes rather than twelve. At the condition level the normalized-minus-fixed hit contrast is $+0.0455$
with $p=0.0872$; at the run level the same contrast gives $p=0.000102$, but that value is
pseudoreplication, since the 175 runs are nested in 27 geometries. It is not a more powerful version of
the condition-level result; it is the same 27 geometries counted many times.

The diagnostic questions delimit mechanisms rather than identify them. `band_mass_1sigma` is a
geometry-only, seed-invariant descriptor with twelve distinct values, largely a family-specific
nonlinear recoding of $\rho$; analytic mass outside the domain is a leading descriptive interpretation
but not a complete or causal explanation; contact geometry and mass truncation are separable as
statistical regressors, not as causal mechanisms; and score distortion and the residual remain
non-identifiable. The assessment labels should be read in that spirit:

| Diagnostic question | Admissible reading | What the verdict does not license |
|---|---|---|
| Normalized hit | Supported as descriptive only: $\rho$ organizes the condition means better than $L$ in-sample and in LOCO/LOFO for A/B/D | A significant general normalization benefit, or cross-family transfer to C |
| Escape (raw/excess) | Weak, direction-only: $L$ is descriptively stronger than $\rho$ for absolute-escape excess; for $q_1$ excess both predictors are weak; no stable LOFO transfer | Inferential superiority of $L$, a strong escape law, causal sampler error, or stable cross-family transfer |
| `band_mass_1sigma` | Weakened: a weak descriptive association survives, but the strong independent-mechanism claim does not | That $\rho$ is mechanistically insufficient, or that band is an independent contact channel |
| Mass versus contact | Weakened: separable as statistical predictors, with stable signs and moderate collinearity | A causal decomposition, or interchangeable physical mechanisms |
| Score distortion | Not identifiable: two transforms of one probe, with unstable signs across endpoints and families | That score distortion explains a quantified share of degradation |
| Residual | Not identifiable: the in-sample residual is optimism-biased and not a mechanism share | That the residual measures an unexplained physical channel |

"Supported as descriptive only" is not an inferential claim; it means the descriptive association
survives the stated checks. "Weakened" means the strong version of the claim does not survive the
controls while a weak association may remain. "Not identifiable" means this design cannot measure the
channel's share, not that the channel does not exist.

## 6.2 When Dimensionless Clearance Is Informative

The strongest case for $\rho$ is hit-rate variation. Hit rises with $\rho$ in every family, and the normalized-hit endpoint compresses much more tightly at high $\rho$ (Section 5.3). That compression is a real descriptive feature of the condition means, and it is the main reason $\rho$ deserves attention rather than dismissal.

A natural reading is that $\rho$ measures boundary distance in units of the target width. When the
target is narrow relative to the distance to the wall, less target mass is clipped and the sampled
cloud has more room to remain near a mode; when the target is wide relative to that distance, the
wall is closer in target-relative terms. This reading is consistent with the direction of the hit
and outside-domain results, but it is an interpretation, not an identified mechanism. The design
does not intervene on mass truncation or on the score, so it cannot establish that this is the
pathway.

There are three qualifications, and they are substantial.

First, the normalized-hit compression is partly a property of the endpoint definition. In Family C
the normalized radius is $2\sigma$, so a larger $\sigma$ also means a larger hit radius in absolute
units and the component-centred ideal normalized-hit probability is scale-invariant. This
scale-invariant reference explains why the Family C scale copies agree closely at high $\rho$, but
the resulting agreement is a compression of dispersion, not evidence that normalization removes the
bias relative to the ideal reference; it also does not explain the between-family differences at
low $\rho$. The fixed-radius endpoint does not have this property, and it is the fixed endpoint
that shows the 0.5512 spread at $\rho=4$. The honest reading is that normalization produces a
descriptively tighter cloud, not that it has been shown to remove a universal boundary penalty.

Second, the Family C restriction and the effective shape count limit what the contrast can support.
Twelve conditions are not twelve independent shapes. The condition-level test does not reach
conventional significance, and the $\rho$ model fitted on the pooled data does not transfer to
Family C under leave-one-family-out prediction. A coordinate can be useful within the families where
it was fitted and still fail to transport to the family that generates the normalization contrast.
That is the pattern here.

Third, the descriptive value is not a design guarantee. A practitioner could use $\rho$ to summarize
or compare hit behaviour within a family, especially for a normalized radius, but the frozen data do
not justify using $\rho$ alone to predict hit in a new geometry. The appropriate use is as a
descriptive coordinate that must be validated in the target family, not as a universal clearance
law.

## 6.3 Why Endpoint Choice Matters

The endpoints are different functionals of the same sampled particles, and there is no reason they must share an organizing variable: a fixed-radius hit, a width-relative hit, a fixed escape threshold, a width-relative escape threshold, the wall itself, and a global field error ask different questions. These quantities can respond differently to $L$, to $\sigma$, and to $\rho$ without any of the responses being wrong.

This is why the study reports both absolute and normalized endpoints and why the $L$-versus-$\rho$
ordering differs by endpoint. For escape, the comparison also separates raw observed escape from the
ideal escape implied by the target mixture under each threshold. That separation matters: in
Families B and D the ideal absolute/$q_1$ escape is nearly constant (about $5/9$ for B and about
$8/9$ for D at $\sigma=0.15$), and the observed raw escape is close to those ideal values, so much
of their flat/high raw escape is accounted for by ideal target-threshold geometry rather than by a
$\rho$- or $L$-driven sampling effect. The excess (observed minus ideal) is therefore the relevant
descriptive residual for that question, and it is not a causal sampler-error estimate.

The escape comparison remains limited. At $\sigma=0.15$, $q_1$ is numerically identical to the
absolute-2 endpoint, so Families A, B, and D provide no independent normalized-escape contrast. The
absolute threshold coincides with the domain boundary in 5 conditions (A at $\rho=0$ and the four C
conditions with $\sigma=0.10$), where absolute escape is not independent of the outside-domain
indicator; $q_1$ coincides with the domain boundary only in A at $\rho=0$. The $q_2$ threshold is
wall-coincident in 22 of 27 conditions and is excluded as an independent escape endpoint. After these checks, $L$ remains the stronger condition-level descriptive predictor for absolute-escape excess, while for $q_1$ excess both predictors are weak (Section 5.4.2). Neither predictor shows stable leave-one-family-out transfer, and the per-family held-out values are unstable where within-family variance is near zero.

The practical implication is not that one coordinate wins. It is that the coordinate should match the
endpoint and the decision. If the concern is whether particles leave a fixed box, $L$ and an absolute
threshold are the natural descriptive scale. If the concern is whether particles remain near a mode
relative to the target width, $\rho$ and a normalized radius are the natural scale. The results
support that division descriptively. They do not support a single ranking of $\rho$ against $L$
across endpoints, and they do not identify a causal boundary mechanism.

## 6.4 Boundary Mass and the Remaining Sampling Gap

Analytic target mass outside the domain is the leading descriptive interpretation of the
boundary-associated variation. It is strongly associated with $\rho$ (Spearman correlation
$-0.954$) and it describes outside-domain fraction well ($R^2=0.768$), hit moderately
($R^2=0.408$), and absolute escape weakly ($R^2=0.089$). This pattern is exactly what one would
expect if $\rho$ were largely a proxy for how much target mass the box clips: the coordinate should
track outside-domain most closely, hit less closely, and escape least closely. The interpretation is
useful because it explains the ordering of the descriptive fits without invoking a separate
mechanism.

It is not a complete explanation. At $\rho=4$ the analytic mass outside is approximately $2.8\times10^{-5}$, yet the observed miss fractions exceed the component-centred ideal references (approximately 0.7753 for fixed hit and $1-e^{-2}=0.8647$ for normalized hit) by approximately 0.1116 and 0.1338 (Section 5.3); the operational nearest-centre hit differs negligibly from that reference. This high-$\rho$ excess miss is consistent with a joint model, sampler, and
endpoint residual after boundary mass is negligible, but the present design does not decompose that
excess into separately identified causal mechanisms.

The residual is not a quantified mechanism share. The in-sample residual fraction of 0.0552 for hit
is optimistic for a seven-parameter model on 27 clustered conditions; the leave-one-condition-out
and leave-one-family-out residuals are larger, and the escape model does not transfer across
families at all. The residual is therefore best read as a lower bound on what the measured boundary
descriptors leave unexplained, not as an estimate of a specific missing channel.

Several candidate contributors are consistent with the frozen design, but none is separately
measured: score approximation, sampler discretization under finite-step unadjusted Langevin
dynamics, finite particle count, mode mixing in a multimodal target, and the definitional choice of
hit radius (a fixed $0.30$ radius is not the same functional as a $2\sigma$ radius). The residual
therefore belongs to the combined model–sampler–endpoint setting, and the present design cannot
separate the contributions of these components. None of them is an identified cause, and none
carries a quantified mechanism share. The defensible statement is that the residual is a joint
model–sampler–endpoint effect, not that any one component has been shown to cause a particular
fraction of the gap.

This is also why the mass-outside account should be described as a leading interpretation rather than
a decomposition. It organizes the data and explains why $\rho$ works better for outside-domain than
for escape. It does not license the claim that mass truncation and score distortion are separately
identified causes, and it does not support an additive percentage attribution.

## 6.5 Relation to Prior Work and Scope of Contribution

Classical score matching derives its objective under regularity and decay conditions that justify dropping boundary terms (Hyvärinen 2005). On a bounded domain those terms need not vanish, and a line of work modifies the estimation problem accordingly: truncated-density score matching with a boundary-distance weight (Liu, Kanamori & Williams 2022), manifold extensions (Williams & Liu 2022), generalised score matching on convex domains (Shetty, Mahajan & Seelamantula 2026), boundary-weighted score matching on product domains (Fan, Feng, Leng & Wu 2026), and conormal-trace analysis for reflected score learning (Wang & Kanamori 2026). These works establish that boundary-aware estimation is possible and analyse its statistical properties, but they do not provide the cross-family characterization reported here, and this study does not modify the objective in the way they do; it uses denoising score matching (Song & Ermon 2019) and an unadjusted sampler.

A second literature changes the sampler: reflected diffusion models (Lou & Ermon 2023), statistical guarantees for denoising reflected diffusions (Holk, Strauch & Trottner 2026), projected Langevin algorithms (Zheng & Lamperski 2022), reflected anchored Langevin algorithms (Tu, Wang, Wang, Zhang & Zhu 2026), optimal scaling for Metropolis-adjusted Langevin (Roberts & Rosenthal 1998), and low-temperature quasistationary asymptotics for bounded-domain Langevin dynamics (Lelièvre & Nier 2015). These results concern modified dynamics or convergence guarantees, whereas the present study deliberately retains the standard unadjusted, unprojected sampler and asks what its finite-sample hit and escape behaviour looks like across controlled geometries; the results here should not be read as evidence for or against those guarantees.

Within the audited literature search, the contribution is a controlled cross-family empirical
characterization: four geometric families, 27 conditions, 175 runs, hit and escape endpoints, and an
explicit condition-level account of where the description holds and where it fails. The novelty
search classifies this as an empirical characterization, a reusable benchmark/protocol, and a
negative/limiting result, not as a new scientific question, a new theorem, or
a new method. The scope is the audited search, not an exhaustive claim that no related work
exists.

The study is a from-scratch reimplementation and controlled empirical extension, not an exact
reproduction of the original paper. The original code and result files were not available to us; the
implemented model has 1800 parameters where the paper reports 818; and the domain convention,
basis, RBF kernel, DSM details, sampler recursion, initialization, hit radius, and escape definition
are reconstruction assumptions rather than paper-stated facts. The four families and the normalized
endpoints are this project's extensions. No numerical reproduction of the paper's tables is claimed,
and none should be inferred from the shared qualitative setting.

What the study does not claim is equally part of the contribution. It does not claim a universal
$\rho$ law, a cross-family collapse, an independent contact mechanism, a quantified mass or score
decomposition, inferential superiority of $\rho$ over $L$, or a new sampler or method. Those
exclusions are not rhetorical hedges; they follow from the frozen evidence and from the unit-aware
analysis. The value of the work lies in delimiting a plausible organizing idea, not in legislating
a new one.

## 6.6 Limitations

The limitations below bound the interpretation. They are stated as limits of the frozen design, not
as defects that further rhetoric can repair.

- **Coverage.** The study is two-dimensional, uses four deliberately constructed families, and has
  27 conditions. It is not a random sample of finite-domain problems, and it does not cover higher
  dimensions, irregular domains, or other target geometries.
- **Entangled factors.** Family C couples $\sigma$ with absolute scale; Family D couples spacing
  with boundary distance; the families are clusters rather than a full factorial. The design can
  describe associations but cannot isolate the contribution of a single geometric factor.
- **Single model and sampler.** One separable spectral energy model, one RBF bandwidth, one DSM
  schedule, one step size, one level/step budget, and one unadjusted, unprojected sampler define the
  scope. No architecture or sampler comparison is available. A different model could change the level of the residual without changing the qualitative endpoint-dependence of the descriptive fits.
- **Descriptive statistics.** $R^2$, LOCO, LOFO, residual SD, CV, VIF, and condition number are
  descriptive. They do not identify causal effects. The condition-level paired tests are limited to
  the specific contrasts reported, and the exploratory coefficient diagnostics are unadjusted.
- **Threshold construction.** At $\sigma=0.15$, $q_1$ coincides with absolute-2 escape; $q_2$ is
  wall-coincident in 22 of 27 conditions. Only $q_1$ is treated as the admissible normalized escape
  threshold, and both escape fits are weak. The escape evidence is therefore thinner than the hit
  evidence.
- **Diagnostic limits.** `band_mass_1sigma` is a coarse, family-confounded recoding; the two score
  transforms overlap; the residual is optimism-biased; and the $\rho=0$ contact subset is family
  identity at $n=6$. None of these diagnostics supports an independent mechanism claim.
- **Finite sampling.** Condition means are based on seed blocks of 5 or 10 runs and on 1000
  particles per evaluation. Run-to-run variability is real, but it is not geometry-level evidence.
- **Transport.** The $\rho$ model fails to transfer to Family C under leave-one-family-out
  prediction. The pooled fits should therefore be read alongside the per-family spread, not as
  evidence of uniform cross-family behaviour.
- **Reproduction status.** The study is a from-scratch reimplementation with reconstruction
  assumptions and a different parameter count from the paper. It is not an exact reproduction and
  does not support reproduction claims.
- **Literature scope.** Statements that prior work does not perform this specific characterization
  are scoped to the audited search. They are not claims of exhaustive literature coverage.

## 6.7 Implications and Future Research

The methodological implications are immediate and apply to any follow-up study in this area. Analyse
at the condition level, and state the nesting structure explicitly. Report endpoint-specific
results rather than a single aggregate ranking. Make threshold identities and wall coincidences
explicit, and exclude coincident endpoints from independent evidence. Use leave-one-condition-out
and leave-one-family-out checks, and report the per-family spread rather than only a pooled number.
Keep descriptive fit and inferential claims separate. Label exploratory coefficient diagnostics as
exploratory and unadjusted, and do not convert a nominally small $p$-value into a mechanism claim.

The empirical implications are equally specific. The results argue against using $\rho$ as a
standalone predictor of hit or escape in a new geometry. They argue for matching the coordinate to
the endpoint: $\rho$ for target-relative hit and outside-domain description, $L$ for absolute escape
and grid-MAE. They also argue for treating analytic mass outside as a first-order descriptive
variable, not as a sufficient explanation of sampling performance.

Several extensions would be needed to move from description to identification; all are proposed future work and were not performed in this study. A proposed orthogonal factorial design (varying $\sigma$ at fixed absolute scale and absolute scale at fixed $\sigma$) would separate the two factors that Family C currently entangles. More independent shapes at each $\sigma$ would increase the effective shape count for the normalization contrast. A direct mass-truncation intervention, condition-level boundary score-error measurements, and sampler/model variants would be needed to test the corresponding causal or generality hypotheses. None of these extensions was executed here.

---

# 7. Conclusion

This study asked whether the dimensionless clearance $\rho=d/\sigma$ provides a useful descriptive
coordinate for finite-domain effects in a separable spectral energy model trained with denoising score
matching and sampled with a standard, unadjusted, unprojected Langevin scheme. The answer is qualified
rather than universal.

## 7.1 The Qualified Descriptive Finding

$\rho$ has descriptive value for hit-rate variation, especially when the hit radius is normalized to
the target width: hit fractions are higher at $\rho=4$ than at $\rho=0$ in each of the six reported
series. At high $\rho$, normalized hit is organized comparatively tightly by $\rho$, but that tightness
is partly definitional: the component-centred ideal normalized-hit probability is $1-e^{-2}=0.8647$ in
every condition, the observed $\rho=4$ mean of 0.7309 remains about 0.134 below it, and the
condition-level normalization contrast is not statistically significant. The same coordinate does not
describe every endpoint equally well. For escape, observed values were compared with the ideal escape
implied by each condition's target Gaussian mixture. After this separation, $L$ is descriptively
stronger than $\rho$ for absolute-escape excess (in-sample $R^2$ 0.360 vs 0.097; LOCO 0.258 vs
$-0.025$), while for the admissible $q_1$ excess both predictors are weak ($R^2$ 0.172 vs 0.092; LOCO
0.044 vs $-0.040$); neither shows stable leave-one-family-out transfer. The flat/high raw escape in
Families B and D is largely accounted for by ideal target-threshold geometry, and the excess is a
descriptive observed-minus-ideal residual rather than a causal sampler-error estimate. Absolute escape
is wall-coincident in 5 conditions and $q_2$ in 22/27, so $q_2$ is excluded as independent evidence.
$L$ is also descriptively stronger for grid-MAE. The data support an endpoint-dependent reading, not a
scaling law or cross-family collapse.

## 7.2 Inferential Scope and Mechanisms

The geometry-level unit is the condition ($n=27$); the 175 runs are nested seed replications, not 175
independent geometries. The condition-level normalized-hit comparison is not statistically significant
at conventional levels ($p=0.0872$), and the run-level $p=0.000102$ is pseudoreplication. Reported
$R^2$, residual, and cross-validation quantities describe fit at the condition level; they do not
establish inferential superiority of one coordinate over another. These limits are structural: the
families act as clusters, Family C contains scale copies, and the condition level remains a small,
deliberately constructed sample.

The design also does not causally separate candidate contributions. Mass outside the domain, score
approximation, sampler discretization, finite particle count, mode mixing, and endpoint definition
remain confounded in the combined model–sampler–endpoint setting, so the hit and escape associations
are descriptive only, the contact/mass-separation diagnostics are weakened by confounding, and the
score-distortion and residual-attribution questions remain unresolved.

## 7.3 Contribution and Final Statement

The contribution is a from-scratch reimplementation with explicit reconstruction assumptions and a
controlled four-family empirical extension. It is not an exact reproduction of the original paper and
claims no numerical reproduction of its tables. The work is scoped to one model, one RBF bandwidth, one
DSM schedule, one step size, and one sampler; reflected, projected, and anchored dynamics were not
tested. It introduces no new sampling method, convergence guarantee, causal mechanism, or universal
predictor.

$\rho=d/\sigma$ is therefore a useful conditional descriptive coordinate for some endpoints in this
setting, most clearly for normalized hit, but it should not be treated as a standalone or universal
predictor of finite-domain behaviour. Its value is to delimit where the description holds and where it
fails, and to make the conditions under which it holds explicit. Used within those conditions, it can
help organize and compare observed hit behaviour; used outside them, it requires revalidation rather
than assumption.

## 7.4 Code and Data Availability

The research code, experimental configurations, condition and run data, figures, tests, and reproducibility
instructions accompanying this study are publicly available at
[https://github.com/bobb2234/finite-domain-langevin-paper](https://github.com/bobb2234/finite-domain-langevin-paper).
