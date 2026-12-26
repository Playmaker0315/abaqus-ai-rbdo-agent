"""Constrained lightweight optimization using the PyTorch surrogate + Abaqus truth verification.

Objective:
  Minimize bracket mass_kg
Subject to (S355 steel, F = 400 N):
  - max_mises_MPa <= 200.0 MPa  (with conservative UQ margin)
  - max_disp_mm   <= 2.0 mm     (with conservative UQ margin)
  - freq1_Hz      >= 150.0 Hz   (with conservative UQ margin)

Then submits the optimal design back to Abaqus 2026LE to verify true FEA performance.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.optimize import differential_evolution, minimize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ABAQUS_SCRIPTS_DIR, DATA_DIR, RUNS_DIR, get_abaqus_executable
from surrogate.model import (
    FEATURE_NAMES,
    PARAM_BOUNDS,
    SurrogateEnsemble,
    analytical_mass_kg,
)


def optimize_bracket(
    ensemble: SurrogateEnsemble,
    max_mises_limit: float = 200.0,
    max_disp_limit: float = 2.0,
    min_freq1_limit: float = 150.0,
    uq_sigma: float = 1.0,
) -> Dict[str, object]:
    """Run global Differential Evolution + local SLSQP refinement on the surrogate."""
    bounds = [PARAM_BOUNDS[k] for k in FEATURE_NAMES]

    # Exact mass + smooth penalty for global DE search
    def penalized_objective(x: np.ndarray) -> float:
        mean, std = ensemble.predict_batch(x)
        mises_hi = float(mean[0, 0] + uq_sigma * std[0, 0])
        disp_hi = float(mean[0, 1] + uq_sigma * std[0, 1])
        freq_lo = float(mean[0, 2] - uq_sigma * std[0, 2])
        mass = analytical_mass_kg(*[float(v) for v in x])

        pen = 0.0
        if mises_hi > max_mises_limit:
            pen += 20.0 * ((mises_hi - max_mises_limit) / max_mises_limit) ** 2 + 0.5 * (
                (mises_hi - max_mises_limit) / max_mises_limit
            )
        if disp_hi > max_disp_limit:
            pen += 20.0 * ((disp_hi - max_disp_limit) / max_disp_limit) ** 2 + 0.5 * (
                (disp_hi - max_disp_limit) / max_disp_limit
            )
        if freq_lo < min_freq1_limit:
            pen += 20.0 * ((min_freq1_limit - freq_lo) / min_freq1_limit) ** 2 + 0.5 * (
                (min_freq1_limit - freq_lo) / min_freq1_limit
            )
        return mass + pen

    t0 = time.time()
    de_res = differential_evolution(
        penalized_objective,
        bounds=bounds,
        seed=42,
        maxiter=120,
        popsize=20,
        tol=1e-5,
        polish=False,
    )

    # Local SLSQP refinement with explicit inequality constraints (c(x) >= 0)
    def mass_obj(x: np.ndarray) -> float:
        return analytical_mass_kg(*[float(v) for v in x])

    def c_mises(x: np.ndarray) -> float:
        mean, std = ensemble.predict_batch(x)
        return max_mises_limit - float(mean[0, 0] + uq_sigma * std[0, 0])

    def c_disp(x: np.ndarray) -> float:
        mean, std = ensemble.predict_batch(x)
        return max_disp_limit - float(mean[0, 1] + uq_sigma * std[0, 1])

    def c_freq(x: np.ndarray) -> float:
        mean, std = ensemble.predict_batch(x)
        return float(mean[0, 2] - uq_sigma * std[0, 2]) - min_freq1_limit

    slsqp_res = minimize(
        mass_obj,
        x0=de_res.x,
        method="SLSQP",
        bounds=bounds,
        constraints=[
            {"type": "ineq", "fun": c_mises},
            {"type": "ineq", "fun": c_disp},
            {"type": "ineq", "fun": c_freq},
        ],
        options={"maxiter": 200, "ftol": 1e-6},
    )

    best_x = slsqp_res.x if slsqp_res.success else de_res.x
    best_params = {k: round(float(best_x[i]), 3) for i, k in enumerate(FEATURE_NAMES)}
    pred = ensemble.predict(best_params)
    elapsed = round(time.time() - t0, 2)

    return {
        "constraints": {
            "max_mises_MPa": max_mises_limit,
            "max_disp_mm": max_disp_limit,
            "min_freq1_Hz": min_freq1_limit,
            "uq_sigma": uq_sigma,
        },
        "optimal_params": best_params,
        "surrogate_prediction": pred,
        "optimizer_elapsed_sec": elapsed,
        "slsqp_success": bool(slsqp_res.success),
    }


def verify_in_abaqus(best_params: Dict[str, float], job_name: str = "opt_verify") -> dict:
    abaqus_exe = get_abaqus_executable()
    case_dir = RUNS_DIR / "opt_verify"
    case_dir.mkdir(parents=True, exist_ok=True)
    params_file = case_dir / "params.json"
    result_file = case_dir / "result.json"

    abq_params = {
        "job_name": job_name,
        "mesh_size": 5.8,
        "auto_adjust_mesh": True,
        "max_nodes_limit": 960,
        **best_params,
    }
    params_file.write_text(json.dumps(abq_params, indent=2), encoding="utf-8")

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
        raise RuntimeError(f"Abaqus verification failed (rc={proc.returncode}): {proc.stderr}")
    return json.loads(result_file.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize bracket with surrogate and verify in Abaqus.")
    parser.add_argument("--max-mises", type=float, default=200.0)
    parser.add_argument("--max-disp", type=float, default=2.0)
    parser.add_argument("--min-freq1", type=float, default=150.0)
    parser.add_argument("--uq-sigma", type=float, default=1.0)
    args = parser.parse_args()

    ckpt_path = PROJECT_ROOT / "models" / "surrogate_ensemble.pt"
    ensemble = SurrogateEnsemble.load(ckpt_path)

    print("Running global DE + SLSQP constrained lightweight optimization on PyTorch surrogate...")
    opt = optimize_bracket(
        ensemble,
        max_mises_limit=args.max_mises,
        max_disp_limit=args.max_disp,
        min_freq1_limit=args.min_freq1,
        uq_sigma=args.uq_sigma,
    )
    best_p = opt["optimal_params"]
    pred = opt["surrogate_prediction"]
    print(f"Optimization finished in {opt['optimizer_elapsed_sec']}s (SLSQP success={opt['slsqp_success']})")
    print("Optimal geometry (mm):", json.dumps(best_p))

    print("\nSubmitting optimal design back to Abaqus 2026LE for ground-truth verification...")
    abq_res = verify_in_abaqus(best_p)
    if abq_res.get("status") != "OK":
        raise RuntimeError(f"Abaqus verification error: {abq_res.get('error')}")
    truth = abq_res["metrics"]

    # Compare against lightest feasible LHS sample in dataset.csv
    dataset_path = DATA_DIR / "dataset.csv"
    with dataset_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    feas_lhs = [
        r
        for r in rows
        if float(r["max_mises_MPa"]) <= args.max_mises
        and float(r["max_disp_mm"]) <= args.max_disp
        and float(r["freq1_Hz"]) >= args.min_freq1
    ]
    best_lhs = min(feas_lhs, key=lambda r: float(r["mass_kg"])) if feas_lhs else None

    comparison = {}
    print("\n=== Surrogate Prediction vs Abaqus Ground Truth ===")
    print(f"{'Metric':<16} {'Surrogate (mean±std)':>24} {'Abaqus Truth':>14} {'Rel Err %':>10} {'Constraint':>14}")
    print("-" * 82)
    checks = [
        ("max_mises_MPa", f"<= {args.max_mises:.1f}", truth["max_mises_MPa"] <= args.max_mises),
        ("max_disp_mm", f"<= {args.max_disp:.2f}", truth["max_disp_mm"] <= args.max_disp),
        ("freq1_Hz", f">= {args.min_freq1:.1f}", truth["freq1_Hz"] >= args.min_freq1),
        ("mass_kg", "minimize", True),
    ]
    all_pass = True
    for key, c_str, ok in checks:
        p_m = pred[key]["mean"]
        p_s = pred[key]["std"]
        t_v = truth[key]
        err_pct = abs(p_m - t_v) / t_v * 100.0
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False
        comparison[key] = {
            "surrogate_mean": round(p_m, 4),
            "surrogate_std": round(p_s, 4),
            "abaqus_truth": round(t_v, 4),
            "rel_error_pct": round(err_pct, 2),
            "constraint_pass": ok,
        }
        print(f"{key:<16} {p_m:12.4f} ± {p_s:<9.4f} {t_v:14.4f} {err_pct:9.2f}% {c_str:>10} [{status}]")

    print(f"\nAbaqus mesh: {truth['node_count']} nodes, {truth['elem_count']} elems, solved in {abq_res['elapsed_sec']}s")
    if best_lhs:
        lhs_mass = float(best_lhs["mass_kg"])
        opt_mass = truth["mass_kg"]
        red_pct = (lhs_mass - opt_mass) / lhs_mass * 100.0
        print(
            f"Weight vs lightest feasible LHS sample (sid={best_lhs['sample_id']}, {lhs_mass:.4f} kg): "
            f"{opt_mass:.4f} kg ({red_pct:+.2f}% reduction)"
        )

    out_report = {
        "optimization": opt,
        "abaqus_verification": abq_res,
        "comparison": comparison,
        "all_constraints_passed": all_pass,
        "best_lhs_reference": {
            "sample_id": int(best_lhs["sample_id"]),
            "mass_kg": float(best_lhs["mass_kg"]),
            "max_mises_MPa": float(best_lhs["max_mises_MPa"]),
            "max_disp_mm": float(best_lhs["max_disp_mm"]),
            "freq1_Hz": float(best_lhs["freq1_Hz"]),
        }
        if best_lhs
        else None,
    }
    report_path = DATA_DIR / "optimization_verification.json"
    report_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print(f"\nSaved verification report to: {report_path}")


if __name__ == "__main__":
    main()
