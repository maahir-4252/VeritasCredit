"""Input perturbation engine for stress-testing XAI reliability."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


PERTURBATION_MODES = {
    "type_aware": "Type-Aware Realistic Stress (respects Binary/Discrete/Skewed)",
    "gaussian": "Uniform Gaussian Noise (std-scaled continuous jitter)",
    "boundary_preserving": "Prediction-Preserving Micro-Stress (finds same-class neighbor)",
}


def perturb_dataframe(
    X: pd.DataFrame,
    X_train_ref: pd.DataFrame,
    feature_types: Dict[str, str],
    sigma: float,
    mode: str = "type_aware",
    target_feature_type: Optional[str] = None,
    seed: int = 42,
    predict_fn=None,
) -> pd.DataFrame:
    """Perturb rows of X according to perturbation strength sigma and mode.

    Parameters
    ----------
    X : DataFrame to perturb.
    X_train_ref : Training reference DataFrame for std, min, max, and integer bounds.
    feature_types : Mapping of feature name -> feature type.
    sigma : Perturbation strength in [0.0, 1.0] (standardized units).
    mode : 'type_aware', 'gaussian', or 'boundary_preserving'.
    target_feature_type : If provided (not None and != 'All'), perturb ONLY features of this type.
    seed : RNG seed.
    predict_fn : Callable returning binary predictions for 'boundary_preserving' mode.
    """
    if sigma <= 0.0:
        return X.copy()

    rng = np.random.default_rng(seed)
    X_pert = X.copy().astype(float)

    stds = X_train_ref.std(axis=0).replace(0, 1.0)
    mins = X_train_ref.min(axis=0)
    maxs = X_train_ref.max(axis=0)

    cols_to_perturb: List[str] = [
        col
        for col in X.columns
        if target_feature_type is None
        or target_feature_type == "All"
        or feature_types.get(col, "Continuous") == target_feature_type
    ]

    if mode == "gaussian":
        for col in cols_to_perturb:
            noise = rng.normal(0.0, sigma * float(stds[col]), size=len(X_pert))
            X_pert[col] = np.clip(X_pert[col].values + noise, float(mins[col]), float(maxs[col]))
        return X_pert

    if mode == "type_aware":
        for col in cols_to_perturb:
            ftype = feature_types.get(col, "Continuous")
            vals = X_pert[col].values.copy()
            if ftype == "Binary":
                # Realistic discrete bit-flip probability proportional to pressure
                flip_prob = float(np.clip(sigma * 0.65, 0.0, 0.45))
                flips = rng.random(len(vals)) < flip_prob
                vals = np.where(flips, 1.0 - np.round(vals), vals)
            elif ftype == "Discrete":
                # Integer-preserving count jitter
                step_scale = max(1.0, float(stds[col])) * sigma
                delta = np.round(rng.normal(0.0, step_scale, size=len(vals)))
                vals = np.clip(np.round(vals + delta), float(mins[col]), float(maxs[col]))
            elif ftype == "Skewed":
                # Multiplicative log-space perturbation for heavy-tailed positive quantities
                mult = np.exp(rng.normal(0.0, sigma * 0.65, size=len(vals)))
                vals = np.clip(vals * mult, float(mins[col]), float(maxs[col]))
            else:
                # Continuous or Correlated
                noise = rng.normal(0.0, sigma * float(stds[col]), size=len(vals))
                vals = np.clip(vals + noise, float(mins[col]), float(maxs[col]))
            X_pert[col] = vals
        return X_pert

    if mode == "boundary_preserving":
        if predict_fn is None:
            return perturb_dataframe(
                X, X_train_ref, feature_types, sigma, mode="type_aware",
                target_feature_type=target_feature_type, seed=seed
            )
        y_orig = np.asarray(predict_fn(X))
        X_best = X_pert.copy()
        best_found = np.zeros(len(X), dtype=bool)
        # Try shrinking noise candidates up to 6 attempts per instance to preserve predicted label
        for attempt in range(6):
            scale = sigma * (0.72 ** attempt)
            cand = perturb_dataframe(
                X, X_train_ref, feature_types, scale, mode="type_aware",
                target_feature_type=target_feature_type, seed=seed + 101 * (attempt + 1)
            )
            y_cand = np.asarray(predict_fn(cand))
            matched = (y_cand == y_orig) & (~best_found)
            if np.any(matched):
                X_best.loc[matched] = cand.loc[matched]
                best_found[matched] = True
            if np.all(best_found):
                break
        return X_best

    raise ValueError(f"Unknown perturbation mode: {mode}")
