#!/usr/bin/env python
"""Environment audit for the spectral-domain-extent reimplementation.

Reports the interpreter, PyTorch/CUDA state, GPU inventory, precision capabilities and
scientific-library availability, then writes a machine-readable snapshot to
``results/validation/env_snapshot.json``.

Usage
-----
    py -3 scripts/00_environment_check.py            # human-readable report
    py -3 scripts/00_environment_check.py --json     # also emit JSON to stdout

The script never installs anything and never mutates the environment; it only measures.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Packages that matter for the project. `required` distinguishes hard needs (Phase 3+)
# from convenience tools.
PACKAGES: dict[str, tuple[str, bool]] = {
    "numpy": ("numpy", True),
    "scipy": ("scipy", True),
    "torch": ("torch", True),
    "yaml": ("PyYAML", True),
    "matplotlib": ("matplotlib", True),
    "pandas": ("pandas", False),
    "pytest": ("pytest", False),
    "tqdm": ("tqdm", False),
}

OUT_DIR = Path("results/validation")
OUT_FILE = OUT_DIR / "env_snapshot.json"


def _pkg_version(module_name: str) -> str | None:
    """Return the version string of a module, or None if it cannot be imported."""
    try:
        mod = importlib.import_module(module_name)
    except Exception:
        return None
    return str(getattr(mod, "__version__", "unknown"))


def python_info() -> dict[str, Any]:
    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
        "compiler": platform.python_compiler(),
        "bits": 64 if sys.maxsize > 2**32 else 32,
    }


def package_info() -> dict[str, dict[str, Any]]:
    info: dict[str, dict[str, Any]] = {}
    for module, (dist_name, required) in PACKAGES.items():
        version = _pkg_version(module)
        info[dist_name] = {
            "module": module,
            "installed": version is not None,
            "version": version,
            "required": required,
        }
    return info


def nvidia_smi() -> dict[str, Any]:
    """Best-effort driver-level GPU query. Independent of PyTorch's CUDA build."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"available": False, "reason": "nvidia-smi not on PATH"}
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv, no user input
            [
                exe,
                "--query-gpu=name,driver_version,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if out.returncode != 0:
            return {"available": False, "reason": out.stderr.strip() or "nvidia-smi failed"}
        gpus = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append(
                    {
                        "name": parts[0],
                        "driver_version": parts[1],
                        "total_memory_mib": float(parts[2]),
                        "free_memory_mib": float(parts[3]),
                        "used_memory_mib": float(parts[4]),
                    }
                )
        driver = gpus[0]["driver_version"] if gpus else None
        return {"available": bool(gpus), "driver_version": driver, "gpus": gpus}
    except Exception as exc:  # pragma: no cover - defensive
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def torch_info() -> dict[str, Any]:
    info: dict[str, Any] = {"installed": False}
    try:
        import torch
    except Exception as exc:
        info["reason"] = f"{type(exc).__name__}: {exc}"
        return info

    info["installed"] = True
    info["version"] = torch.__version__
    info["cuda_build"] = torch.version.cuda  # None for CPU-only wheels
    info["cudnn_version"] = torch.backends.cudnn.version()
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["deterministic_algorithms_supported"] = hasattr(torch, "use_deterministic_algorithms")

    # float64 support in both modes is needed by the mathematical validation gates.
    info["float64"] = {}
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            info["float64"][device] = None
            continue
        try:
            t = torch.ones(8, dtype=torch.float64, device=device)
            info["float64"][device] = bool(torch.isfinite(t.sum()).item())
        except Exception as exc:
            info["float64"][device] = f"unavailable: {type(exc).__name__}"

    if torch.cuda.is_available():
        devices = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            free_b, total_b = torch.cuda.mem_get_info(i)
            devices.append(
                {
                    "index": i,
                    "name": props.name,
                    "capability": f"{props.major}.{props.minor}",
                    "total_memory_mib": total_b / 2**20,
                    "free_memory_mib": free_b / 2**20,
                    "multi_processor_count": props.multi_processor_count,
                }
            )
        info["devices"] = devices
    else:
        info["devices"] = [
            {
                "name": "none visible to PyTorch",
                "note": (
                    "A driver-level GPU may still exist (see nvidia_smi below); "
                    "the installed torch build has no CUDA support."
                ),
            }
        ]
    return info


def cpu_info() -> dict[str, Any]:
    return {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu_count": __import__("os").cpu_count(),
    }


def recommendations(snapshot: dict[str, Any]) -> list[str]:
    """Derive actionable notes. Never installs anything; only reports."""
    notes: list[str] = []
    pkgs = snapshot["packages"]
    missing_required = [n for n, d in pkgs.items() if d["required"] and not d["installed"]]
    if missing_required:
        notes.append(f"Missing required packages: {', '.join(sorted(missing_required))}.")

    t = snapshot["torch"]
    smi = snapshot["nvidia_smi"]
    if t.get("installed"):
        if not t.get("cuda_available") and smi.get("available"):
            notes.append(
                "A GPU is present at the driver level but this torch build is CPU-only "
                f"(torch.version.cuda = {t.get('cuda_build')!r}). Per project decision the "
                "existing CPU-only torch install is kept: the work is small (~10^3 "
                "parameters), the paper itself reports CPU runs, and the code stays "
                "device-agnostic so a CUDA wheel can be used later without code changes. "
                "No CUDA package is installed automatically."
            )
        elif t.get("cuda_available"):
            free = t["devices"][0]["free_memory_mib"]
            total = t["devices"][0]["total_memory_mib"]
            notes.append(
                f"CUDA usable: {t['devices'][0]['name']}, {free:.0f} MiB free of {total:.0f} MiB."
            )
        else:
            notes.append("No CUDA device is usable; all runs will fall back to CPU.")
    notes.append(
        "Precision policy: float32 for training/sampling, float64 for mathematical validation "
        "(see docs/IMPLEMENTATION_DECISIONS.md D6)."
    )
    notes.append(
        "Mixed precision is disabled by default; enabling it requires a benchmark first."
    )
    return notes


def build_snapshot() -> dict[str, Any]:
    snap = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": python_info(),
        "platform": cpu_info(),
        "packages": package_info(),
        "torch": torch_info(),
        "nvidia_smi": nvidia_smi(),
        "git": _git_info(),
    }
    snap["recommendations"] = recommendations(snap)
    return snap


def _git_info() -> dict[str, Any]:
    if shutil.which("git") is None:
        return {"available": False}
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=10, check=False
        )
        if head.returncode != 0:
            return {"available": False, "reason": "not a git repository"}
        return {
            "available": True,
            "commit": head.stdout.strip(),
            "dirty": bool(dirty.stdout.strip()),
        }
    except Exception as exc:  # pragma: no cover
        return {"available": False, "reason": str(exc)}


def print_report(snap: dict[str, Any]) -> None:
    py = snap["python"]
    t = snap["torch"]
    smi = snap["nvidia_smi"]
    plat = snap["platform"]

    def line(k: str, v: Any) -> None:
        print(f"    {k:<26}{v}")

    print("=" * 74)
    print("ENVIRONMENT AUDIT")
    print("=" * 74)
    print("\n[python]")
    line("version", py["version"])
    line("implementation", py["implementation"])
    line("executable", py["executable"])
    line("bits", py["bits"])

    print("\n[platform]")
    line("os", plat["os"])
    line("machine", plat["machine"])
    line("cpu_count", plat["cpu_count"])

    print("\n[torch]")
    if not t.get("installed"):
        line("installed", f"NO ({t.get('reason')})")
    else:
        line("version", t["version"])
        line("cuda build", t["cuda_build"] or "None (CPU-only wheel)")
        line("cudnn", t["cudnn_version"])
        line("cuda available", t["cuda_available"])
        line("float64 cpu", t["float64"].get("cpu"))
        line("float64 cuda", t["float64"].get("cuda"))

    print("\n[gpu: torch view]")
    for dev in t.get("devices", []):
        if "name" in dev and dev["name"] != "none visible to PyTorch":
            print(
                f"    device {dev['index']}: {dev['name']} sm_{dev['capability']} "
                f"total={dev['total_memory_mib']:.0f} MiB free={dev['free_memory_mib']:.0f} MiB "
                f"sms={dev['multi_processor_count']}"
            )
        else:
            print(f"    {dev['name']}")

    print("\n[gpu: driver view]")
    if smi.get("available"):
        for g in smi["gpus"]:
            print(
                f"    {g['name']}: total={g['total_memory_mib']:.0f} MiB "
                f"free={g['free_memory_mib']:.0f} MiB used={g['used_memory_mib']:.0f} MiB "
                f"driver={g['driver_version']}"
            )
    else:
        print(f"    unavailable ({smi.get('reason')})")

    print("\n[packages]")
    for name, d in sorted(snap["packages"].items()):
        flag = "ok " if d["installed"] else "MISSING"
        req = "required" if d["required"] else "optional"
        print(f"    {name:<14}{d['version'] or '-':<14}{flag:<10}{req}")

    print("\n[git]")
    g = snap["git"]
    line("commit", g.get("commit", "n/a"))
    line("dirty", g.get("dirty", "n/a"))

    print("\n[notes]")
    for n in snap["recommendations"]:
        print(f"    - {n}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print JSON snapshot to stdout")
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_FILE,
        help=f"snapshot path (default: {OUT_FILE})",
    )
    args = parser.parse_args()

    snap = build_snapshot()
    print_report(snap)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    print(f"Snapshot written to {args.out}")

    if args.json:
        print(json.dumps(snap, indent=2))

    # Non-zero exit only if a *required* package is missing, so CI can gate on it.
    missing = [n for n, d in snap["packages"].items() if d["required"] and not d["installed"]]
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
