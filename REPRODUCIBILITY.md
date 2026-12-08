# Reproducibility

## Environment

See `docs/ENVIRONMENT.md` and `requirements.txt`. Python 3.12 was used for the reported results.
Node.js is required only to rebuild the PDF.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd paper/submission/source
npm install
```

## Tests

```bash
pytest -q
```

## Rebuild the submission PDF

The authoritative source is `paper/manuscript/FINAL_MANUSCRIPT.md`.

```bash
cd paper/submission/source
node mathcheck.js
node build.js
node topdf.js
```

Expected: 43 pages, 0 math errors, 0 KaTeX errors.

## Data

Final condition-level and run-level tables are under `results/phase12/tables/`.
Figures are under `results/phase12/plots/` and `figures/validation/`.

## Notes

- Results depend on the frozen configurations in `configs/`.
- Seeds and run context are specified in the experiment scripts and tests.
- This repository is an independent reimplementation, not an exact reproduction of the original paper.
