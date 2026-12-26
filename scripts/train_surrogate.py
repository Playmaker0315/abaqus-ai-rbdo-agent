"""Train a 5-member PyTorch Residual MLP Ensemble surrogate on data/dataset.csv.

Outputs:
  - models/surrogate_ensemble.pt
  - models/surrogate_metrics.json
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR
from surrogate.model import FEATURE_NAMES, TARGET_NAMES, BracketMLP, SurrogateEnsemble


def load_dataset(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[k]) for k in FEATURE_NAMES] for r in rows], dtype=np.float32)
    Y = np.array([[float(r[k]) for k in TARGET_NAMES] for r in rows], dtype=np.float32)
    return X, Y


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(TARGET_NAMES):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = 1.0 - ss_res / ss_tot
        mae = float(np.mean(np.abs(yt - yp)))
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        mape = float(np.mean(np.abs((yt - yp) / yt)) * 100.0)
        max_err_pct = float(np.max(np.abs((yt - yp) / yt)) * 100.0)
        metrics[name] = {
            "R2": round(r2, 5),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "MAPE_pct": round(mape, 3),
            "MaxErr_pct": round(max_err_pct, 2),
        }
    return metrics


def train_single_member(
    X_train_n: np.ndarray,
    Y_train_n: np.ndarray,
    X_val_n: np.ndarray,
    Y_val_n: np.ndarray,
    seed: int,
    hidden_dim: int = 96,
    epochs: int = 1200,
    lr: float = 3e-3,
) -> Tuple[BracketMLP, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = BracketMLP(in_dim=X_train_n.shape[1], out_dim=Y_train_n.shape[1], hidden_dim=hidden_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.SmoothL1Loss(beta=0.05)

    x_tr = torch.from_numpy(X_train_n)
    y_tr = torch.from_numpy(Y_train_n)
    x_va = torch.from_numpy(X_val_n)
    y_va = torch.from_numpy(Y_val_n)

    best_val = float("inf")
    best_state = None
    batch_size = 32
    n_tr = x_tr.shape[0]

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            pred = model(x_tr[idx])
            loss = loss_fn(pred, y_tr[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        if (epoch + 1) % 20 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_loss = float(nn.functional.mse_loss(model(x_va), y_va).item())
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def main() -> None:
    t0 = time.time()
    dataset_path = DATA_DIR / "dataset.csv"
    X, Y = load_dataset(dataset_path)
    n_total = X.shape[0]
    print(f"Loaded {n_total} samples from {dataset_path}")

    # Fixed 80/20 train/test split (200 train / 50 test)
    rng = np.random.default_rng(42)
    indices = rng.permutation(n_total)
    n_test = 50
    test_idx = indices[:n_test]
    train_pool_idx = indices[n_test:]

    X_train_pool, Y_train_pool = X[train_pool_idx], Y[train_pool_idx]
    X_test, Y_test = X[test_idx], Y[test_idx]

    # Fit scalers strictly on training pool (no test leakage!)
    x_mean = X_train_pool.mean(axis=0)
    x_std = X_train_pool.std(axis=0)
    Y_log_pool = np.log(Y_train_pool)
    y_log_mean = Y_log_pool.mean(axis=0)
    y_log_std = Y_log_pool.std(axis=0)

    X_pool_n = (X_train_pool - x_mean) / x_std
    Y_pool_n = (Y_log_pool - y_log_mean) / y_log_std

    # 5-fold ensemble over the 200 training samples (each member uses 160 train / 40 val)
    n_members = 5
    hidden_dim = 96
    fold_size = len(train_pool_idx) // n_members
    models: List[BracketMLP] = []

    print(f"Training {n_members}-member PyTorch Residual MLP Ensemble (hidden_dim={hidden_dim})...")
    for k in range(n_members):
        va_start = k * fold_size
        va_end = va_start + fold_size
        va_mask = np.zeros(len(train_pool_idx), dtype=bool)
        va_mask[va_start:va_end] = True
        tr_mask = ~va_mask

        m, val_mse = train_single_member(
            X_pool_n[tr_mask],
            Y_pool_n[tr_mask],
            X_pool_n[va_mask],
            Y_pool_n[va_mask],
            seed=100 + k,
            hidden_dim=hidden_dim,
            epochs=1200,
            lr=3e-3,
        )
        models.append(m)
        print(f"  Member {k + 1}/{n_members} | best val MSE (norm log-space) = {val_mse:.6f}", flush=True)

    ensemble = SurrogateEnsemble(models, x_mean, x_std, y_log_mean, y_log_std)

    # Evaluate on held-out 50-sample test set
    y_pred_mean, y_pred_std = ensemble.predict_batch(X_test)
    test_metrics = compute_metrics(Y_test, y_pred_mean)

    # Also check train pool fit
    y_tr_pred, _ = ensemble.predict_batch(X_train_pool)
    train_metrics = compute_metrics(Y_train_pool, y_tr_pred)

    # Save checkpoint & metrics
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / "surrogate_ensemble.pt"
    torch.save(
        {
            "hidden_dim": hidden_dim,
            "feature_names": FEATURE_NAMES,
            "target_names": TARGET_NAMES,
            "x_mean": x_mean,
            "x_std": x_std,
            "y_log_mean": y_log_mean,
            "y_log_std": y_log_std,
            "state_dicts": [m.state_dict() for m in models],
        },
        str(ckpt_path),
    )

    elapsed = round(time.time() - t0, 2)
    report = {
        "n_total": n_total,
        "n_train_pool": int(len(train_pool_idx)),
        "n_test": int(n_test),
        "n_ensemble_members": n_members,
        "hidden_dim": hidden_dim,
        "training_time_sec": elapsed,
        "test_metrics": test_metrics,
        "train_metrics": train_metrics,
    }
    metrics_path = models_dir / "surrogate_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== Held-out Test Set Evaluation (N = {n_test}, trained in {elapsed:.1f}s) ===")
    header = f"{'Target':<16} {'R2':>9} {'MAE':>9} {'RMSE':>9} {'MAPE%':>8} {'MaxErr%':>9}"
    print(header)
    print("-" * len(header))
    for name, m in test_metrics.items():
        print(
            f"{name:<16} {m['R2']:9.5f} {m['MAE']:9.4f} {m['RMSE']:9.4f} "
            f"{m['MAPE_pct']:8.3f} {m['MaxErr_pct']:9.2f}"
        )
    print(f"\nSaved model   : {ckpt_path}")
    print(f"Saved metrics : {metrics_path}")


if __name__ == "__main__":
    main()
