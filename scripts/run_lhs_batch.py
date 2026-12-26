"""Latin Hypercube Sampling (LHS) batch runner for Abaqus L-bracket dataset generation.

Features:
  - Reproducible 6D Latin Hypercube Sampling (uses scipy.stats.qmc if available, else numpy fallback)
  - Resumable: skips sample_ids already present in data/dataset.csv
  - Incremental CSV append after each completed sample
  - Automatic cleanup of heavy Abaqus intermediate files (.odb/.sim/.stt/.mdl/etc.)

Usage:
  python scripts/run_lhs_batch.py --n-samples 250 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ABAQUS_SCRIPTS_DIR, DATA_DIR, RUNS_DIR, get_abaqus_executable

# 6D Design Space (all combinations guaranteed geometrically valid for L=120, H=100, mount_h=15)
PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "W": (60.0, 100.0),         # Bracket width (mm)
    "t_flange": (2.0, 8.0),     # Flange thickness (mm)
    "t_rib": (2.0, 8.0),        # Stiffener rib thickness (mm)
    "L_rib": (30.0, 75.0),      # Rib horizontal length (mm)
    "H_rib": (30.0, 78.0),      # Rib vertical height (mm)
    "R_hole": (4.0, 15.0),      # Circular hole radius (mm)
}

PARAM_NAMES = list(PARAM_BOUNDS.keys())

DATASET_COLUMNS = [
    "sample_id",
    "W",
    "t_flange",
    "t_rib",
    "L_rib",
    "H_rib",
    "R_hole",
    "x_hole",
    "mesh_size_used",
    "node_count",
    "elem_count",
    "max_mises_MPa",
    "max_disp_mm",
    "freq1_Hz",
    "mass_kg",
    "elapsed_sec",
]


def generate_lhs_samples(n_samples: int, seed: int) -> List[Dict[str, float]]:
    """Generate n_samples in the 6D design space via Latin Hypercube Sampling."""
    d = len(PARAM_NAMES)
    try:
        from scipy.stats import qmc

        sampler = qmc.LatinHypercube(d=d, seed=seed, optimization="random-cd")
        u = sampler.random(n=n_samples)
    except Exception:
        rng = np.random.default_rng(seed)
        u = np.empty((n_samples, d), dtype=float)
        for j in range(d):
            perm = rng.permutation(n_samples)
            u[:, j] = (perm + rng.random(n_samples)) / float(n_samples)

    samples: List[Dict[str, float]] = []
    for i in range(n_samples):
        row: Dict[str, float] = {}
        for j, name in enumerate(PARAM_NAMES):
            lo, hi = PARAM_BOUNDS[name]
            row[name] = round(float(lo + u[i, j] * (hi - lo)), 3)
        samples.append(row)
    return samples


def load_or_create_plan(plan_path: Path, n_samples: int, seed: int) -> List[Dict[str, float]]:
    if plan_path.exists():
        with plan_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) == n_samples:
            plan = []
            for r in rows:
                entry = {"sample_id": int(r["sample_id"])}
                for k in PARAM_NAMES:
                    entry[k] = float(r[k])
                plan.append(entry)
            return plan

    samples = generate_lhs_samples(n_samples=n_samples, seed=seed)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    with plan_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id"] + PARAM_NAMES)
        writer.writeheader()
        for idx, s in enumerate(samples):
            row = {"sample_id": idx, **s}
            writer.writerow(row)
    return [{"sample_id": idx, **s} for idx, s in enumerate(samples)]


def load_completed_ids(dataset_path: Path) -> set[int]:
    if not dataset_path.exists():
        return set()
    done: set[int] = set()
    with dataset_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("sample_id") not in (None, ""):
                done.add(int(r["sample_id"]))
    return done


def run_abaqus_sample(
    abaqus_exe: str,
    sample_id: int,
    sample_params: Dict[str, float],
    mesh_size: float,
    work_root: Path,
    keep_files: bool,
) -> dict:
    job_name = f"lhs_{sample_id:04d}"
    case_dir = work_root / job_name
    case_dir.mkdir(parents=True, exist_ok=True)

    params = {
        "job_name": job_name,
        "mesh_size": mesh_size,
        "auto_adjust_mesh": True,
        "max_nodes_limit": 960,
        **{k: sample_params[k] for k in PARAM_NAMES},
    }
    params_file = case_dir / "params.json"
    result_file = case_dir / "result.json"
    params_file.write_text(json.dumps(params, indent=2), encoding="utf-8")

    cmd = [
        abaqus_exe,
        "cae",
        f"noGUI={ABAQUS_SCRIPTS_DIR / 'run_sample.py'}",
        "--",
        "--params",
        str(params_file),
        "--out",
        str(result_file),
        "--workdir",
        str(case_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if not result_file.exists():
        res = {
            "status": "ERROR",
            "error": f"No result.json produced (rc={proc.returncode})",
            "stderr": proc.stderr[-500:],
        }
    else:
        res = json.loads(result_file.read_text(encoding="utf-8"))

    if not keep_files and case_dir.exists():
        # Remove heavy Abaqus solver artifacts, keeping disk footprint tiny
        shutil.rmtree(case_dir, ignore_errors=True)

    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LHS Abaqus batch simulations.")
    parser.add_argument("--n-samples", type=int, default=250, help="Total LHS samples (default: 250)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--mesh-size", type=float, default=5.8, help="Default mesh size in mm (default: 5.8)")
    parser.add_argument("--limit", type=int, default=0, help="Max new samples to run in this invocation (0 = all)")
    parser.add_argument("--keep-files", action="store_true", help="Keep per-sample Abaqus run directories")
    args = parser.parse_args()

    abaqus_exe = get_abaqus_executable()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    plan_path = DATA_DIR / "lhs_plan.csv"
    dataset_path = DATA_DIR / "dataset.csv"
    error_log_path = DATA_DIR / "lhs_errors.jsonl"
    work_root = RUNS_DIR / "lhs_batch"

    plan = load_or_create_plan(plan_path, n_samples=args.n_samples, seed=args.seed)
    completed = load_completed_ids(dataset_path)
    pending = [row for row in plan if int(row["sample_id"]) not in completed]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(f"Abaqus executable : {abaqus_exe}")
    print(f"LHS plan          : {plan_path} ({len(plan)} total)")
    print(f"Already completed : {len(completed)}")
    print(f"To run now        : {len(pending)}")
    if not pending:
        print("All samples already completed!")
        return

    file_exists = dataset_path.exists() and dataset_path.stat().st_size > 0
    t0 = time.time()
    n_ok = 0
    n_err = 0

    with dataset_path.open("a", encoding="utf-8", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=DATASET_COLUMNS)
        if not file_exists:
            writer.writeheader()
            f_csv.flush()

        for i, item in enumerate(pending, start=1):
            sid = int(item["sample_id"])
            res = run_abaqus_sample(
                abaqus_exe=abaqus_exe,
                sample_id=sid,
                sample_params=item,
                mesh_size=args.mesh_size,
                work_root=work_root,
                keep_files=args.keep_files,
            )

            if res.get("status") == "OK":
                m = res["metrics"]
                p = res["params"]
                row = {
                    "sample_id": sid,
                    "W": p["W"],
                    "t_flange": p["t_flange"],
                    "t_rib": p["t_rib"],
                    "L_rib": p["L_rib"],
                    "H_rib": p["H_rib"],
                    "R_hole": p["R_hole"],
                    "x_hole": round(float(p["x_hole"]), 3),
                    "mesh_size_used": p["mesh_size_used"],
                    "node_count": m["node_count"],
                    "elem_count": m["elem_count"],
                    "max_mises_MPa": m["max_mises_MPa"],
                    "max_disp_mm": m["max_disp_mm"],
                    "freq1_Hz": m["freq1_Hz"],
                    "mass_kg": m["mass_kg"],
                    "elapsed_sec": res["elapsed_sec"],
                }
                writer.writerow(row)
                f_csv.flush()
                n_ok += 1

                if i == 1 or i % 10 == 0 or i == len(pending):
                    elapsed_total = time.time() - t0
                    avg_s = elapsed_total / i
                    eta_min = avg_s * (len(pending) - i) / 60.0
                    print(
                        f"[{i:3d}/{len(pending)}] sid={sid:04d} | nodes={m['node_count']:3d} "
                        f"| mises={m['max_mises_MPa']:7.2f} MPa | disp={m['max_disp_mm']:6.3f} mm "
                        f"| f1={m['freq1_Hz']:6.1f} Hz | m={m['mass_kg']:.4f} kg "
                        f"| avg={avg_s:.2f}s/run | ETA={eta_min:.1f} min",
                        flush=True,
                    )
            else:
                n_err += 1
                with error_log_path.open("a", encoding="utf-8") as f_err:
                    f_err.write(json.dumps({"sample_id": sid, **res}) + "\n")
                print(f"[{i:3d}/{len(pending)}] sid={sid:04d} | ERROR: {res.get('error')}", flush=True)

    total_min = (time.time() - t0) / 60.0
    print(f"\nBatch finished in {total_min:.2f} min: {n_ok} OK, {n_err} ERROR.")
    print(f"Dataset saved to: {dataset_path}")


if __name__ == "__main__":
    main()
