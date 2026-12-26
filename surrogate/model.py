"""PyTorch Deep Ensemble Surrogate for L-bracket Static + Modal FEA."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

FEATURE_NAMES: List[str] = ["W", "t_flange", "t_rib", "L_rib", "H_rib", "R_hole"]
TARGET_NAMES: List[str] = ["max_mises_MPa", "max_disp_mm", "freq1_Hz", "mass_kg"]

PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "W": (60.0, 100.0),
    "t_flange": (2.0, 8.0),
    "t_rib": (2.0, 8.0),
    "L_rib": (30.0, 75.0),
    "H_rib": (30.0, 78.0),
    "R_hole": (4.0, 15.0),
}


def analytical_mass_kg(
    W: float,
    t_flange: float,
    t_rib: float,
    L_rib: float,
    H_rib: float,
    R_hole: float,
    L: float = 120.0,
    H: float = 100.0,
    rho: float = 7.85e-9,
) -> float:
    """Exact analytical shell mass (kg) for the parametric L-bracket."""
    area_flange = (L * W + H * W) - math.pi * (R_hole ** 2)
    area_rib = 0.5 * L_rib * H_rib
    return float((area_flange * t_flange + area_rib * t_rib) * rho * 1000.0)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class BracketMLP(nn.Module):
    """Smooth SiLU Residual MLP mapping 6 normalized geometric features to 4 log-targets."""

    def __init__(self, in_dim: int = 6, out_dim: int = 4, hidden_dim: int = 96) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
        )
        self.block1 = ResidualBlock(hidden_dim)
        self.block2 = ResidualBlock(hidden_dim)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        h = self.block1(h)
        h = self.block2(h)
        return self.head(h)


class SurrogateEnsemble:
    """Inference wrapper for a trained PyTorch MLP ensemble with uncertainty quantification."""

    def __init__(
        self,
        models: List[BracketMLP],
        x_mean: np.ndarray,
        x_std: np.ndarray,
        y_log_mean: np.ndarray,
        y_log_std: np.ndarray,
    ) -> None:
        self.models = models
        for m in self.models:
            m.eval()
        self.x_mean = np.asarray(x_mean, dtype=np.float32)
        self.x_std = np.asarray(x_std, dtype=np.float32)
        self.y_log_mean = np.asarray(y_log_mean, dtype=np.float32)
        self.y_log_std = np.asarray(y_log_std, dtype=np.float32)

    @classmethod
    def load(cls, checkpoint_path: str | Path) -> "SurrogateEnsemble":
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        hidden_dim = int(ckpt["hidden_dim"])
        models: List[BracketMLP] = []
        for state_dict in ckpt["state_dicts"]:
            m = BracketMLP(
                in_dim=len(FEATURE_NAMES),
                out_dim=len(TARGET_NAMES),
                hidden_dim=hidden_dim,
            )
            m.load_state_dict(state_dict)
            m.eval()
            models.append(m)
        return cls(
            models=models,
            x_mean=ckpt["x_mean"],
            x_std=ckpt["x_std"],
            y_log_mean=ckpt["y_log_mean"],
            y_log_std=ckpt["y_log_std"],
        )

    @torch.no_grad()
    def predict_batch(self, x_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict (mean, std) in physical units for array of shape (N, 6)."""
        x_arr = np.asarray(x_raw, dtype=np.float32)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        x_norm = (x_arr - self.x_mean) / self.x_std
        x_t = torch.from_numpy(x_norm)

        preds_phys = []
        for m in self.models:
            y_norm = m(x_t).numpy()
            y_log = y_norm * self.y_log_std + self.y_log_mean
            preds_phys.append(np.exp(y_log))

        stack = np.stack(preds_phys, axis=0)  # (M, N, 4)
        return stack.mean(axis=0), stack.std(axis=0)

    def predict(self, params: Dict[str, float]) -> Dict[str, Dict[str, float]]:
        """Predict physical metrics + ensemble uncertainty for a single parameter dict."""
        x = np.array([[float(params[k]) for k in FEATURE_NAMES]], dtype=np.float32)
        mean, std = self.predict_batch(x)
        out: Dict[str, Dict[str, float]] = {}
        for i, name in enumerate(TARGET_NAMES):
            out[name] = {
                "mean": float(mean[0, i]),
                "std": float(std[0, i]),
            }
        out["mass_analytical_kg"] = {
            "mean": analytical_mass_kg(**{k: float(params[k]) for k in FEATURE_NAMES}),
            "std": 0.0,
        }
        return out
