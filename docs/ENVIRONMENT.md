# ENVIRONMENT

**Provenance class: B/C** — measured on this machine (B) plus policy choices (C).
Snapshot artifact: `results/validation/env_snapshot.json` (regenerate with
`py -3 scripts/00_environment_check.py`).

Audit date: 2026-12-01.

---

## 1. Measured state

| Item | Value |
|---|---|
| OS | Windows 11 (AMD64), 16 logical CPUs |
| Python | **3.12.1** (`C:\Users\bahaa\AppData\Local\Programs\Python\Python312\python.exe`) |
| `python` on PATH | **absent** — the interpreter is only reachable as `py -3` from Git Bash |
| PyTorch | **2.15.0+cpu** |
| `torch.version.cuda` | `None` (CPU-only wheel) |
| `torch.cuda.is_available()` | **False** |
| cuDNN | not present (CPU wheel) |
| float64 | available on CPU (verified by a real `isfinite` tensor op) |
| Conda / mamba | **not installed** → `environment.yml` intentionally not provided |
| Git repository | **not a git repository** → no commit hash can be recorded (see §5) |

### GPU: present at the driver level, unusable by this PyTorch build

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1650 (WDDM), 4 GiB |
| Driver | 576.88 |
| Driver-reported CUDA | 12.9 |
| Total / free memory | 4096 MiB / 3679 MiB (≈259 MiB used by desktop compositing) |
| Visible to PyTorch | **no** |

**Decision (taken): keep the existing CPU-only PyTorch install.** No CUDA package is installed
automatically and `torch` is not uninstalled or replaced. The codebase is device-agnostic
(`src/utils/device.py`), so a CUDA wheel can be swapped in later with no code change; the device
to use is selected at runtime from `project.device` in the config (`auto` → CUDA if
`torch.cuda.is_available()` else CPU) and the resolved device is written into every run's
`env.json`.

Measured justification (`results/validation/device_benchmark.json`, CPU, 30 iterations):

| workload (real project shapes) | CPU |
|---|---|
| normalized RBF weights (512×64) @ table (64×30) + backward | 0.24 ms/iter |
| separable spectral energy + score by autograd + backward (training step) | 3.48 ms/iter |
| 50 over-damped Langevin steps on 1000 particles | 4.60 ms/iter |

A complete run (2000 training steps ≈ 7 s + 15×50 sampling ≈ 0.07 s) is therefore on the order of
**8 seconds**, so a 30-run sweep is minutes. A 4 GiB GTX 1650 would add kernel-launch overhead at
these tensor sizes for no wall-clock benefit, and the paper itself reports CPU runs.

### Scientific libraries

| Package | Status |
|---|---|
| numpy 2.5.5 | installed |
| scipy 1.18.1 | installed |
| PyYAML 6.0.4 | installed (Phase 3) |
| matplotlib 3.11.2 | installed (Phase 3) |
| pandas 3.1.2 | installed (Phase 3) |
| pytest 9.2.0 | installed (Phase 3) |
| tqdm | not installed (optional, unused) |

`scripts/00_environment_check.py` exits 0 now that all required packages are present; it exits 1
if one goes missing again, so the state stays machine-visible rather than assumed.

---

## 2. Is the GPU actually needed here?

The compute is tiny: a ~10³-parameter model, 2-D data, batch 512, 2000 steps, and 1000 Langevin
particles × 750 steps. On this CPU that is seconds per run; on a 4 GiB GTX 1650 the win would be
marginal, and per-step kernel-launch overhead on a desktop GPU can even dominate for tensors this
small. The original paper ran on **CPU** ("CPU, PyTorch 2.x", p.5), so a CPU run is not a
deviation from the paper's own setup — using CUDA *would* be.

The code is device-agnostic (`src/utils/device.py` is the only module allowed to name a device),
CUDA support is implemented and tested (a `DeviceError` with an actionable message is raised when
CUDA is requested but unavailable), and `scripts/bench_device.py` measures CPU vs CUDA whenever
CUDA becomes available. The benchmark currently reports CPU only. If CUDA is enabled later,
results record `device` so the deviation is visible in every artifact.

---

## 3. Precision policy

- **float64** for all mathematical validation: basis orthonormality, eigenvalue ordering vs the
  analytic `(mπ/L)²`, RBF gradient checks against finite differences, exact-score checks, and the
  Langevin stationary-variance test.
- **float32** for training and sampling in the primary experiments (the paper states no precision;
  float32 is the PyTorch default and is sufficient given ~10³ parameters).
- **Mixed precision: disabled.** The brief forbids assuming a benefit; at this model size and
  4 GiB of VRAM there is nothing to gain, and it would perturb the ε-sensitivity comparisons.
  Any future enablement must be preceded by a timing/correctness benchmark and reported as an
  experiment, not a default.

---

## 4. Determinism

Set per run from a single integer seed, split into independent streams with
`numpy.random.SeedSequence(seed).spawn(4)` → `data`, `model_init`, `dsm_noise`, `langevin`
(`src/utils/seeds.py`, Phase 3).

Known limits, to be recorded in each run's `env.json` rather than glossed over:
- `torch.use_deterministic_algorithms(True)` is attempted; ops without deterministic kernels raise
  and the script records which op forced a fallback.
- Float32 reductions (autograd of the basis matmul, `.mean()` over a batch) are order-sensitive;
  bitwise identity across processes is not guaranteed even with fixed seeds.
- If CUDA is used, `CUBLAS_WORKSPACE_CONFIG=:4096:8` is set and cuDNN benchmarking is disabled.
- Absolute metrics are expected to agree to ~1e-6 rather than bitwise across devices; the protocol
  treats that as acceptable and does not tune anything to match.

---

## 5. Reproducibility metadata available on this machine

- Python/OS/CUDA/driver/GPU: captured automatically.
- **Git commit: unavailable** — the working directory is not a git repository
  (`git rev-parse HEAD` fails). Every run will record `git.commit: null`. Initializing a
  repository is not required for correctness, and creating one was not requested; this limitation
  is recorded in `REPRODUCIBILITY.md` when that document is produced (Phase 15).
- Run identity therefore rests on `run_id` + `config_resolved.yaml` hashes, not on commit hashes.

---

## 6. How to reproduce this audit

```bash
py -3 scripts/00_environment_check.py          # human-readable + writes JSON snapshot
py -3 scripts/00_environment_check.py --json   # additionally dump the snapshot to stdout
```

The script only measures (it never installs or mutates anything) and exits non-zero if a required
package is missing.

---

## 7. Paths the project assumes

The brief refers to `paper/research.pdf`. The supplied file was
`Spectral_Domain_Extent_vFINAL_formatted.pdf` in the repository root; it has been copied to
`paper/research.pdf` and extracted to `paper/research_layout.txt` (layout-preserving) and
`paper/research_raw.txt`. The original file is untouched.
