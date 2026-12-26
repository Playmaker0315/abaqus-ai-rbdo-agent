"""PyTorch surrogate model package for L-bracket FEA prediction."""

from surrogate.model import (
    FEATURE_NAMES,
    PARAM_BOUNDS,
    TARGET_NAMES,
    BracketMLP,
    SurrogateEnsemble,
    analytical_mass_kg,
)

__all__ = [
    "FEATURE_NAMES",
    "PARAM_BOUNDS",
    "TARGET_NAMES",
    "BracketMLP",
    "SurrogateEnsemble",
    "analytical_mass_kg",
]
