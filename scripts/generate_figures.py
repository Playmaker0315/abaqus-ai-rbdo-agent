"""Generate 4 publication-quality figures (300 DPI) for README & portfolio.

Outputs in figures/:
  1. fig1_mesh_convergence.png  - Mesh convergence study & 1,000-node LE cap
  2. fig2_surrogate_parity.png  - 2x2 Parity plots with +/-2sigma UQ error bars (N=50 test set)
  3. fig3_sobol_sensitivity.png - 2x2 Sobol S1 & ST global sensitivity bar charts
  4. fig4_al_optimization.png   - Active Learning convergence & Baseline vs LHS vs AL-Opt comparison
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR
from scripts.train_surrogate import compute_metrics, load_dataset
from surrogate.model import FEATURE_NAMES, TARGET_NAMES, SurrogateEnsemble

FIG_DIR = PROJECT_ROOT / "figures"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
    }
)


def plot_mesh_convergence() -> None:
    rows = list(csv.DictReader((DATA_DIR / "mesh_convergence.csv").open("r", encoding="utf-8")))
    nodes = [int(r["node_count"]) for r in rows]
    mises = [float(r["max_mises_MPa"]) for r in rows]
    disp = [float(r["max_disp_mm"]) for r in rows]
    freq1 = [float(r["freq1_Hz"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Left: Von Mises Stress vs Node Count
    ax1.plot(nodes, mises, "o-", color="#1f77b4", lw=2, markersize=6, label="Max Von Mises Stress")
    ax1.axvline(695, color="#2ca02c", ls="--", lw=1.4, label="Selected Mesh (5.8 mm, 695 nodes)")
    ax1.axvline(1000, color="#d62728", ls=":", lw=1.6, label="Abaqus LE Limit (1,000 nodes)")
    ax1.set_xlabel("Node Count")
    ax1.set_ylabel("Max Von Mises Stress (MPa)")
    ax1.set_title("(a) Static Stress Convergence")
    ax1.set_xlim(180, 1050)
    ax1.legend(loc="lower right")

    # Right: Displacement & 1st Natural Frequency
    l1 = ax2.plot(nodes, disp, "s-", color="#ff7f0e", lw=2, markersize=6, label="Max Displacement (mm)")
    ax2.set_xlabel("Node Count")
    ax2.set_ylabel("Max Displacement (mm)", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax2.set_xlim(180, 1050)
    ax2.axvline(695, color="#2ca02c", ls="--", lw=1.4)
    ax2.axvline(1000, color="#d62728", ls=":", lw=1.6)

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(nodes, freq1, "^-", color="#9467bd", lw=2, markersize=6, label="1st Natural Freq (Hz)")
    ax2_r.set_ylabel("1st Natural Frequency (Hz)", color="#9467bd")
    ax2_r.tick_params(axis="y", labelcolor="#9467bd")
    ax2_r.grid(False)
    ax2.set_title("(b) Stiffness & Modal Convergence")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="center right")

    fig.suptitle("Mesh Convergence Study (S4R Shell L-Bracket, S355 Steel, F = 400 N)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_mesh_convergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_surrogate_parity() -> None:
    X, Y = load_dataset(DATA_DIR / "dataset.csv")
    rng = np.random.default_rng(42)
    test_idx = rng.permutation(len(X))[:50]
    X_test, Y_test = X[test_idx], Y[test_idx]

    al_ckpt = PROJECT_ROOT / "models" / "surrogate_ensemble_al.pt"
    ckpt = al_ckpt if al_ckpt.exists() else (PROJECT_ROOT / "models" / "surrogate_ensemble.pt")
    ensemble = SurrogateEnsemble.load(ckpt)
    y_mean, y_std = ensemble.predict_batch(X_test)
    metrics = compute_metrics(Y_test, y_mean)

    titles = [
        ("max_mises_MPa", "Max Von Mises Stress (MPa)", "#1f77b4"),
        ("max_disp_mm", "Max Displacement (mm)", "#ff7f0e"),
        ("freq1_Hz", "1st Natural Frequency (Hz)", "#2ca02c"),
        ("mass_kg", "Bracket Mass (kg)", "#9467bd"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2))
    for i, (key, label, color) in enumerate(titles):
        ax = axes[i // 2, i % 2]
        yt = Y_test[:, i]
        yp = y_mean[:, i]
        ys = 2.0 * y_std[:, i]

        lo = min(yt.min(), yp.min()) * 0.94
        hi = max(yt.max(), yp.max()) * 1.05
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, alpha=0.7, label="Ideal y = x")
        ax.errorbar(yt, yp, yerr=ys, fmt="o", color=color, ecolor=color, alpha=0.75, markersize=4.5, elinewidth=1.0, capsize=2, label="Pred ± 2σ")
        m = metrics[key]
        ax.text(
            0.05,
            0.84,
            f"$R^2$ = {m['R2']:.4f}\nMAPE = {m['MAPE_pct']:.2f}%",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="#cccccc"),
            fontsize=9,
        )
        ax.set_xlabel(f"Abaqus Truth: {label}")
        ax.set_ylabel(f"Surrogate Pred: {label}")
        ax.set_title(label)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.legend(loc="lower right")

    fig.suptitle("PyTorch 5-Member Residual MLP Ensemble: Held-Out Test Set Parity (N = 50)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_surrogate_parity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sobol_sensitivity() -> None:
    data = json.loads((DATA_DIR / "sobol_indices.json").read_text(encoding="utf-8"))["indices"]
    titles = [
        ("max_mises_MPa", "Max Von Mises Stress"),
        ("max_disp_mm", "Max Displacement"),
        ("freq1_Hz", "1st Natural Frequency"),
        ("mass_kg", "Bracket Mass"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.6))
    y_pos = np.arange(len(FEATURE_NAMES))
    bar_h = 0.36

    for i, (key, title) in enumerate(titles):
        ax = axes[i // 2, i % 2]
        s1 = [data[key]["S1"][f] for f in FEATURE_NAMES]
        st = [data[key]["ST"][f] for f in FEATURE_NAMES]

        ax.barh(y_pos + bar_h / 2, s1, height=bar_h, color="#1f77b4", alpha=0.9, label="First-order ($S_1$)")
        ax.barh(y_pos - bar_h / 2, st, height=bar_h, color="#ff7f0e", alpha=0.85, label="Total-order ($S_T$)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(FEATURE_NAMES)
        ax.invert_yaxis()
        ax.set_xlabel("Sobol Sensitivity Index")
        ax.set_title(title)
        ax.set_xlim(0, max(max(st) * 1.18, 0.1))
        ax.legend(loc="lower right")

    fig.suptitle("Global Sensitivity Analysis (Sobol Saltelli, 16,384 Surrogate Evaluations)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_sobol_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_al_and_comparison() -> None:
    al = json.loads((DATA_DIR / "active_learning_history.json").read_text(encoding="utf-8"))
    rounds = al["rounds"]
    best = al["best_verified_design"]

    # Reference baseline (5.8mm convergence case) & lightest feasible LHS sample
    conv_rows = list(csv.DictReader((DATA_DIR / "mesh_convergence.csv").open("r", encoding="utf-8")))
    baseline = next(r for r in conv_rows if abs(float(r["mesh_size_mm"]) - 5.8) < 0.05)

    lhs_rows = list(csv.DictReader((DATA_DIR / "dataset.csv").open("r", encoding="utf-8")))
    feas_lhs = [
        r
        for r in lhs_rows
        if float(r["max_mises_MPa"]) <= 200.0
        and float(r["max_disp_mm"]) <= 2.0
        and float(r["freq1_Hz"]) >= 150.0
    ]
    best_lhs = min(feas_lhs, key=lambda r: float(r["mass_kg"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Left: Active Learning convergence across rounds
    r_ids = [r["round"] for r in rounds]
    r_mass = [r["abaqus_truth"]["mass_kg"] for r in rounds]
    r_err = [r["mises_rel_err_pct"] for r in rounds]
    r_std = [r["mises_std_MPa"] for r in rounds]

    l1 = ax1.plot(r_ids, r_mass, "o-", color="#2ca02c", lw=2.2, markersize=7, label="Abaqus-Verified Mass (kg)")
    ax1.axhline(float(best_lhs["mass_kg"]), color="#7f7f7f", ls="--", lw=1.3, label=f"Best LHS ({float(best_lhs['mass_kg']):.4f} kg)")
    ax1.set_xlabel("Active Learning Round")
    ax1.set_ylabel("Verified Bracket Mass (kg)", color="#2ca02c")
    ax1.tick_params(axis="y", labelcolor="#2ca02c")
    ax1.set_xticks(r_ids)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(r_ids, r_err, "s--", color="#d62728", lw=1.8, markersize=6, label="Optimum Mises Error (%)")
    ax1_r.set_ylabel("Surrogate Mises Error at Optimum (%)", color="#d62728")
    ax1_r.tick_params(axis="y", labelcolor="#d62728")
    ax1_r.grid(False)
    ax1.set_title("(a) Active Learning Infill Loop")
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right")

    # Right: Normalized Engineering Metrics Comparison (all Abaqus Ground Truth)
    metrics_labels = ["Mass\n(vs 0.65 kg)", "Max Mises\n(vs 200 MPa)", "Max Disp\n(vs 2.0 mm)", "1st Freq\n(vs 150 Hz)"]
    norms = [0.65, 200.0, 2.0, 150.0]

    base_vals = [
        float(baseline["mass_kg"]) / norms[0],
        float(baseline["max_mises_MPa"]) / norms[1],
        float(baseline["max_disp_mm"]) / norms[2],
        float(baseline["freq1_Hz"]) / norms[3],
    ]
    lhs_vals = [
        float(best_lhs["mass_kg"]) / norms[0],
        float(best_lhs["max_mises_MPa"]) / norms[1],
        float(best_lhs["max_disp_mm"]) / norms[2],
        float(best_lhs["freq1_Hz"]) / norms[3],
    ]
    opt_t = best["abaqus_truth"]
    opt_vals = [
        opt_t["mass_kg"] / norms[0],
        opt_t["max_mises_MPa"] / norms[1],
        opt_t["max_disp_mm"] / norms[2],
        opt_t["freq1_Hz"] / norms[3],
    ]

    x = np.arange(len(metrics_labels))
    w = 0.25
    ax2.bar(x - w, base_vals, width=w, color="#aec7e8", label="Baseline (Infeasible)")
    ax2.bar(x, lhs_vals, width=w, color="#ffbb78", label=f"Best LHS (#{best_lhs['sample_id']})")
    ax2.bar(x + w, opt_vals, width=w, color="#2ca02c", label="AL-RBDO Optimal")
    ax2.axhline(1.0, color="#d62728", ls="--", lw=1.3, label="Design Limit (= 1.0)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_labels)
    ax2.set_ylabel("Normalized Ratio (Value / Limit)")
    ax2.set_title("(b) Abaqus-Verified Design Comparison")
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle("Active Learning Optimization & Abaqus Ground-Truth Verification", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_al_optimization.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_mesh_convergence()
    plot_surrogate_parity()
    plot_sobol_sensitivity()
    plot_al_and_comparison()
    print(f"Generated 4 figures in {FIG_DIR}:")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
