# Descriptive Limits of ρ = d/σ in Finite-Domain Score-Based Langevin Sampling: A From-Scratch Reimplementation and Four-Family 2-D Study

**Author:** Bahaa Aldeen Altellawi  
**Affiliation:** Arab International University (AIU), Daraa, Syria.

## Overview

This repository contains the code, experimental configurations, results, figures, tests, and reproducibility
materials for a controlled empirical study of the dimensionless clearance

\[
\rho = d/\sigma
\]

as a descriptive coordinate for finite-domain effects in a separable spectral energy model trained with
denoising score matching and sampled with a standard, unadjusted, unprojected Langevin scheme.

The study is a **from-scratch reimplementation and controlled empirical extension**, not an exact
reproduction of the original paper. The original code and result files were not available; the
implemented model has 1800 parameters where the paper reports 818, and several implementation details
are reconstruction assumptions. No numerical reproduction of the original paper's tables is claimed.

## Experimental design

Four geometric families (A, B, C, D) are studied:

- **Family A:** varying domain extent \(L\) at fixed scale.
- **Family B:** translated targets at fixed extent.
- **Family C:** coupled scale/extent conditions.
- **Family D:** varying spacing with fixed extent.

The final inferential analysis uses **27 conditions** and **175 nested runs** (seed replications nested
within conditions). Results are reported at the condition level; the 175 runs are not treated as 175
independent geometries.

## Key findings (descriptive, not causal)

- \(\rho\) has descriptive value for hit-rate variation, especially for normalized hit.
- For escape, \(L\) is descriptively stronger than \(\rho\) for absolute-escape excess.
- Neither predictor shows stable leave-one-family-out transfer.
- Analytic target mass outside the domain is a leading descriptive interpretation, not an identified
  mechanism.
- The results do not support a universal \(\rho\) law, cross-family collapse, or causal mechanism.

## Scientific limitations

- Two-dimensional setting only; four deliberately constructed families; 27 conditions.
- Family C couples \(\sigma\) with absolute scale; Family D couples spacing with boundary distance.
- Single model, single RBF bandwidth, single DSM schedule, single step size, single sampler.
- Descriptive statistics only (\(R^2\), LOCO, LOFO, CV); no causal identification.
- Threshold identities and wall coincidences limit independent escape evidence.
- From-scratch reimplementation with reconstruction assumptions; not an exact reproduction.

## Repository structure

```
src/            Research source code (models, data, training, sampling, metrics, utils)
scripts/        Experiment and analysis pipeline
configs/        Experimental configurations
tests/          Automated tests
results/phase12/ Final condition tables, run tables, and figures
figures/        Validation figures
paper/          Manuscript (Markdown) and final submission PDF
docs/           Technical and reproducibility specifications
ASSUMPTIONS.md  Provenance labels (A/B/C)
requirements.txt Python dependencies
```

## Installation

Python:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Node (for PDF build only):

```bash
cd paper/submission/source
npm install
```

## Verified usage

Run the test suite:

```bash
pytest -q
```

Rebuild the PDF from the authoritative Markdown:

```bash
cd paper/submission/source
node mathcheck.js
node build.js
node topdf.js
```

The final submission PDF is at `paper/submission/FINAL_MANUSCRIPT.pdf`.

## Manuscript and PDF

- Manuscript: `paper/manuscript/FINAL_MANUSCRIPT.md`
- Final PDF: `paper/submission/FINAL_MANUSCRIPT.pdf`

## Citation

See `CITATION.cff`.

## Code and data availability

The research code, experimental configurations, condition and run data, figures, tests, and
reproducibility materials are available at
https://github.com/bobb2234/finite-domain-langevin-paper
