"""Active Learning (Infill) closed-loop optimization with PyTorch Ensemble + Abaqus 2026LE.

Workflow per round (3 rounds):
  1. Optimize lightweight bracket on current PyTorch ensemble (RBDO with UQ margin).
  2. Select 3 infill points:
       - Point A: Current global optimum x_opt
       - Points B & C: Highest-uncertainty feasible/near-boundary candidates near x_opt
  3. Run Abaqus 2026LE ground-truth FEA on all 3 infill points (~8s total).
  4. Append ground-truth points to data/dataset_al.csv and retrain ensemble
     (keeping the exact same 50-sample held-out test set for leak-free evaluation).
  5. Save refined checkpoint models/surrogate_ensemble_al.pt and data/active_learning_history.json.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ABAQUS_SCRIPTS_DIR, DATA_DIR, RUNS_DIR, get_abaqus_executable
from scripts.optimize_and_verify import optimize_bracket
from scripts.train_surrogate import compute_metrics, load_dataset, train_single_member
from surrogate.model import (
    FEATURE_NAMES,
    PARAM_BOUNDS,
    TARGET_NAMES,
    SurrogateEnsemble,
    analytical_mass_kg,
)


def run_abaqus_point(params: Dict[str, float], job_name: str, workdir: Path) -> dict:
    abaqus_exe = get_abaqus_executable()
    workdir.mkdir(parents=True, exist_ok=True)
    params_file = workdir / "params.json"
    result_file = workdir / "result.json"

    abq_params = {
        "job_name": job_name,
        "mesh_size": 5.8,
        "auto_adjust_mesh": True,
        "max_nodes_limit": 960,
        **{k: float(params[k]) for k in FEATURE_NAMES},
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
        str(workdir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if not result_file.exists():
        raise RuntimeError(f"Abaqus failed for {job_name} (rc={proc.returncode}): {proc.stderr[-300:]}")
    res = json.loads(result_file.read_text(encoding="utf-8"))
    # Clean heavy solver files to save disk space
    shutil.rmtree(workdir, ignore_errors=True)
    return res


def select_local_uncertainty_points(
    ensemble: SurrogateEnsemble,
    x_opt: Dict[str, float],
    n_points: int = 2,
    seed: int = 0,
) -> List[Dict[str, float]]:
    """Sample candidates around x_opt and pick highest relative Mises uncertainty near feasible boundary."""
    rng = np.random.default_rng(seed)
    n_cand = 1500
    center = np.array([x_opt[k] for k in FEATURE_NAMES], dtype=np.float32)
    lo = np.array([PARAM_BOUNDS[k][0] for k in FEATURE_NAMES], dtype=np.float32)
    hi = np.array([PARAM_BOUNDS[k][1] for k in FEATURE_NAMES], dtype=np.float32)
    span = hi - lo

    # Local Gaussian perturbation (12% of range) clipped to bounds
    cand = center[None, :] + rng.normal(0.0, 0.12, size=(n_cand, len(FEATURE_NAMES))) * span[None, :]
    cand = np.clip(cand, lo[None, :], hi[None, :])

    mean, std = ensemble.predict_batch(cand)
    # Focus on candidates near the feasible boundary (Mises in [165, 225], Disp <= 2.3, Freq1 >= 140)
    mask = (mean[:, 0] >= 165.0) & (mean[:, 0] <= 225.0) & (mean[:, 1] <= 2.3) & (mean[:, 2] >= 140.0)
    if np.sum(mask) < 10:
        mask = np.ones(n_cand, dtype=bool)

    # Acquisition score: normalized sum of Mises & Disp uncertainty
    score = (std[:, 0] / np.maximum(mean[:, 0], 1.0)) + (std[:, 1] / np.maximum(mean[:, 1], 0.1))
    score = np.where(mask, score, -1.0)

    picked: List[np.ndarray] = []
    order = np.argsort(-score)
    for idx in order:
        pt = cand[idx]
        # Ensure diversity between picked points (normalized L2 distance > 0.12)
        if all(np.linalg.norm((pt - p) / span) > 0.12 for p in picked):
            picked.append(pt)
        if len(picked) >= n_points:
            break

    return [{k: round(float(pt[i]), 3) for i, k in enumerate(FEATURE_NAMES)} for pt in picked]


def train_ensemble_from_arrays(
    X_train_pool: np.ndarray,
    Y_train_pool: np.ndarray,
    hidden_dim: int = 96,
    epochs: int = 1000,
) -> Tuple[SurrogateEnsemble, dict]:
    x_mean = X_train_pool.mean(axis=0)
    x_std = X_train_pool.std(axis=0)
    Y_log = np.log(Y_train_pool)
    y_log_mean = Y_log.mean(axis=0)
    y_log_std = Y_log.std(axis=0)

    X_n = (X_train_pool - x_mean) / x_std
    Y_n = (Y_log - y_log_mean) / y_log_std

    n_members = 5
    fold_size = len(X_train_pool) // n_members
    models = []
    for k in range(n_members):
        va_start = k * fold_size
        va_end = va_start + fold_size if k < n_members - 1 else len(X_train_pool)
        va_mask = np.zeros(len(X_train_pool), dtype=bool)
        va_mask[va_start:va_end] = True
        tr_mask = ~va_mask
        m, _ = train_single_member(
            X_n[tr_mask],
            Y_n[tr_mask],
            X_n[va_mask],
            Y_n[va_mask],
            seed=200 + k,
            hidden_dim=hidden_dim,
            epochs=epochs,
            lr=3e-3,
        )
        models.append(m)

    ensemble = SurrogateEnsemble(models, x_mean, x_std, y_log_mean, y_log_std)
    ckpt = {
        "hidden_dim": hidden_dim,
        "feature_names": FEATURE_NAMES,
        "target_names": TARGET_NAMES,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_log_mean": y_log_mean,
        "y_log_std": y_log_std,
        "state_dicts": [m.state_dict() for m in models],
    }
    return ensemble, ckpt


def main() -> None:
    t_total = time.time()
    base_csv = DATA_DIR / "dataset.csv"
    al_csv = DATA_DIR / "dataset_al.csv"
    shutil.copyfile(base_csv, al_csv)

    X_all, Y_all = load_dataset(base_csv)
    # Exact same 50-sample held-out test split as train_surrogate.py
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X_all))
    test_idx = indices[:50]
    train_idx = indices[50:]

    X_test, Y_test = X_all[test_idx], Y_all[test_idx]
    X_train = X_all[train_idx].copy()
    Y_train = Y_all[train_idx].copy()

    # Load Round-0 baseline ensemble
    ensemble = SurrogateEnsemble.load(PROJECT_ROOT / "models" / "surrogate_ensemble.pt")

    # Read existing CSV fieldnames for appending infill rows
    with al_csv.open("r", encoding="utf-8", newline="") as f:
        fieldnames = list(csv.DictReader(f).fieldnames or [])
    next_sid = len(X_all)

    history = []
    best_verified = None

    # 3 Active Learning rounds (Round 0 = initial optimization + infill, Rounds 1..2 = retrained)
    # Schedule: uq_sigma gradually relaxes from 2.0 -> 1.5 -> 1.2 as local variance shrinks
    sigma_schedule = [2.0, 1.5, 1.2]

    for rnd, sigma in enumerate(sigma_schedule):
        print(f"\n================ Active Learning Round {rnd} (uq_sigma={sigma}) ================", flush=True)
        opt = optimize_bracket(
            ensemble,
            max_mises_limit=200.0,
            max_disp_limit=2.0,
            min_freq1_limit=150.0,
            uq_sigma=sigma,
        )
        x_opt = opt["optimal_params"]
        pred_opt = opt["surrogate_prediction"]

        # Pick 2 additional local high-uncertainty exploration points
        explore_pts = select_local_uncertainty_points(ensemble, x_opt, n_points=2, seed=100 + rnd)
        infill_batch = [("opt", x_opt)] + [(f"uq{j+1}", pt) for j, pt in enumerate(explore_pts)]

        new_X_rows = []
        new_Y_rows = []
        opt_truth = None

        with al_csv.open("a", encoding="utf-8", newline="") as f_csv:
            writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
            for tag, pt in infill_batch:
                job_name = f"al_r{rnd}_{tag}_{next_sid:04d}"
                res = run_abaqus_point(pt, job_name=job_name, workdir=RUNS_DIR / "active_learning" / job_name)
                if res.get("status") != "OK":
                    print(f"  [WARN] Infill {job_name} failed: {res.get('error')}")
                    continue
                m = res["metrics"]
                p = res["params"]
                if tag == "opt":
                    opt_truth = m

                writer.writerow(
                    {
                        "sample_id": next_sid,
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
                )
                f_csv.flush()
                new_X_rows.append([float(p[k]) for k in FEATURE_NAMES])
                new_Y_rows.append([float(m[k]) for k in TARGET_NAMES])
                print(
                    f"  Infill {job_name} | nodes={m['node_count']} | mises={m['max_mises_MPa']:.2f} MPa "
                    f"| disp={m['max_disp_mm']:.4f} mm | f1={m['freq1_Hz']:.2f} Hz | m={m['mass_kg']:.4f} kg",
                    flush=True,
                )
                next_sid += 1

        # Evaluate current ensemble on held-out test set
        y_test_pred, _ = ensemble.predict_batch(X_test)
        test_metrics = compute_metrics(Y_test, y_test_pred)

        mises_err_pct = abs(pred_opt["max_mises_MPa"]["mean"] - opt_truth["max_mises_MPa"]) / opt_truth["max_mises_MPa"] * 100.0
        disp_err_pct = abs(pred_opt["max_disp_mm"]["mean"] - opt_truth["max_disp_mm"]) / opt_truth["max_disp_mm"] * 100.0
        freq_err_pct = abs(pred_opt["freq1_Hz"]["mean"] - opt_truth["freq1_Hz"]) / opt_truth["freq1_Hz"] * 100.0
        feasible = (
            opt_truth["max_mises_MPa"] <= 200.0
            and opt_truth["max_disp_mm"] <= 2.0
            and opt_truth["freq1_Hz"] >= 150.0
        )

        round_record = {
            "round": rnd,
            "n_train": int(len(X_train)),
            "uq_sigma": sigma,
            "optimal_params": x_opt,
            "surrogate_pred": pred_opt,
            "abaqus_truth": opt_truth,
            "mises_rel_err_pct": round(mises_err_pct, 2),
            "disp_rel_err_pct": round(disp_err_pct, 2),
            "freq1_rel_err_pct": round(freq_err_pct, 2),
            "mises_std_MPa": round(pred_opt["max_mises_MPa"]["std"], 3),
            "feasible": feasible,
            "test_mises_R2": test_metrics["max_mises_MPa"]["R2"],
            "test_mises_MAPE_pct": test_metrics["max_mises_MPa"]["MAPE_pct"],
        }
        history.append(round_record)
        print(
            f"  >> Round {rnd} Summary: mass={opt_truth['mass_kg']:.4f} kg | feasible={feasible} "
            f"| Mises err={mises_err_pct:.2f}% (std={pred_opt['max_mises_MPa']['std']:.2f} MPa) "
            f"| Disp err={disp_err_pct:.2f}% | Freq1 err={freq_err_pct:.2f}%",
            flush=True,
        )

        if feasible and (best_verified is None or opt_truth["mass_kg"] < best_verified["abaqus_truth"]["mass_kg"]):
            best_verified = round_record

        # Append infill data to training pool and retrain ensemble
        if new_X_rows:
            X_train = np.vstack([X_train, np.array(new_X_rows, dtype=np.float32)])
            Y_train = np.vstack([Y_train, np.array(new_Y_rows, dtype=np.float32)])
            print(f"  Retraining 5-member ensemble on {len(X_train)} training samples...", flush=True)
            ensemble, ckpt = train_ensemble_from_arrays(X_train, Y_train, hidden_dim=96, epochs=1000)

    # Final evaluation after last retrain
    y_test_pred_final, _ = ensemble.predict_batch(X_test)
    final_test_metrics = compute_metrics(Y_test, y_test_pred_final)

    al_ckpt_path = PROJECT_ROOT / "models" / "surrogate_ensemble_al.pt"
    torch.save(ckpt, str(al_ckpt_path))

    out_summary = {
        "total_elapsed_sec": round(time.time() - t_total, 2),
        "initial_train_samples": 200,
        "final_train_samples": int(len(X_train)),
        "infill_samples_added": int(len(X_train) - 200),
        "rounds": history,
        "best_verified_design": best_verified,
        "final_test_metrics": final_test_metrics,
    }
    hist_path = DATA_DIR / "active_learning_history.json"
    hist_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    print(f"\nActive Learning completed in {out_summary['total_elapsed_sec']:.1f}s.")
    if best_verified:
        bt = best_verified["abaqus_truth"]
        print(
            f"Best Abaqus-verified feasible design (Round {best_verified['round']}): "
            f"mass={bt['mass_kg']:.4f} kg, mises={bt['max_mises_MPa']:.2f} MPa, "
            f"disp={bt['max_disp_mm']:.4f} mm, freq1={bt['freq1_Hz']:.2f} Hz"
        )
    print(f"Saved refined model : {al_ckpt_path}")
    print(f"Saved AL history    : {hist_path}")


if __name__ == "__main__":
    main()
