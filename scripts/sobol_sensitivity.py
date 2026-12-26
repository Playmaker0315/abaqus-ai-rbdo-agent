"""Sobol Global Sensitivity Analysis (Saltelli estimator) using the trained PyTorch surrogate.

Computes First-Order (S1) and Total-Order (ST) Sobol sensitivity indices for all 6 design
variables across all 4 physical outputs (max_mises_MPa, max_disp_mm, freq1_Hz, mass_kg).
Saves results to data/sobol_indices.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.stats import qmc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR
from surrogate.model import FEATURE_NAMES, PARAM_BOUNDS, TARGET_NAMES, SurrogateEnsemble


def sobol_saltelli(ensemble: SurrogateEnsemble, n_base: int = 2048) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compute S1 and ST via Saltelli (2010) / Jansen (1999) estimators on Sobol sequence."""
    d = len(FEATURE_NAMES)
    sampler = qmc.Sobol(d=2 * d, scramble=True, seed=42)
    u = sampler.random(n=n_base)  # (N, 2d)
    A_u = u[:, :d]
    B_u = u[:, d:]

    lo = np.array([PARAM_BOUNDS[k][0] for k in FEATURE_NAMES], dtype=np.float32)
    hi = np.array([PARAM_BOUNDS[k][1] for k in FEATURE_NAMES], dtype=np.float32)
    A = lo + A_u * (hi - lo)
    B = lo + B_u * (hi - lo)

    # Evaluate A, B, and d mixed matrices AB_i (A with column i from B)
    fA, _ = ensemble.predict_batch(A)  # (N, 4)
    fB, _ = ensemble.predict_batch(B)  # (N, 4)

    fAB = []
    for i in range(d):
        AB_i = A.copy()
        AB_i[:, i] = B[:, i]
        f_i, _ = ensemble.predict_batch(AB_i)
        fAB.append(f_i)

    # Total variance using combined A and B samples
    f_all = np.vstack([fA, fB])
    var_y = np.var(f_all, axis=0, ddof=1)  # (4,)

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for t_idx, target in enumerate(TARGET_NAMES):
        v = float(var_y[t_idx])
        s1_dict: Dict[str, float] = {}
        st_dict: Dict[str, float] = {}
        for i, feat in enumerate(FEATURE_NAMES):
            # Saltelli (2010) first-order estimator
            s1 = float(np.mean(fB[:, t_idx] * (fAB[i][:, t_idx] - fA[:, t_idx])) / v)
            # Jansen (1999) total-order estimator
            st = float(0.5 * np.mean((fA[:, t_idx] - fAB[i][:, t_idx]) ** 2) / v)
            s1_dict[feat] = round(max(0.0, s1), 4)
            st_dict[feat] = round(max(0.0, st), 4)
        results[target] = {"S1": s1_dict, "ST": st_dict}
    return results


def main() -> None:
    t0 = time.time()
    al_ckpt = PROJECT_ROOT / "models" / "surrogate_ensemble_al.pt"
    ckpt = al_ckpt if al_ckpt.exists() else (PROJECT_ROOT / "models" / "surrogate_ensemble.pt")
    ensemble = SurrogateEnsemble.load(ckpt)

    n_base = 2048
    n_evals = n_base * (len(FEATURE_NAMES) + 2)
    print(f"Running Sobol Global Sensitivity Analysis ({n_evals:,} surrogate evaluations) using {ckpt.name}...")
    res = sobol_saltelli(ensemble, n_base=n_base)
    elapsed = round(time.time() - t0, 2)

    out_path = DATA_DIR / "sobol_indices.json"
    out_path.write_text(
        json.dumps(
            {
                "model_used": ckpt.name,
                "n_base": n_base,
                "n_total_evaluations": n_evals,
                "elapsed_sec": elapsed,
                "indices": res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n=== Sobol Global Sensitivity Indices (computed in {elapsed:.2f}s) ===")
    for target in TARGET_NAMES:
        print(f"\nTarget: {target}")
        print(f"  {'Param':<12} {'S1 (Main)':>10} {'ST (Total)':>11}")
        for feat in FEATURE_NAMES:
            s1 = res[target]["S1"][feat]
            st = res[target]["ST"][feat]
            print(f"  {feat:<12} {s1:10.4f} {st:11.4f}")
    print(f"\nSaved Sobol indices to: {out_path}")


if __name__ == "__main__":
    main()
