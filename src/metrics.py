"""Quantitative explanation stability metrics for Trustworthy AI evaluation."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.stats import kendalltau, spearmanr


EPS = 1e-8


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two attribution vectors in [-1, 1]."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < EPS and nb < EPS:
        return 1.0
    if na < EPS or nb < EPS:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def spearman_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation of absolute feature importances |phi|."""
    abs_a = np.abs(a)
    abs_b = np.abs(b)
    if np.std(abs_a) < EPS or np.std(abs_b) < EPS:
        return 1.0 if np.allclose(abs_a, abs_b, atol=EPS) else 0.0
    corr, _ = spearmanr(abs_a, abs_b)
    return 0.0 if np.isnan(corr) else float(corr)


def kendall_tau_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Kendall's tau rank correlation of absolute feature importances |phi|."""
    abs_a = np.abs(a)
    abs_b = np.abs(b)
    if np.std(abs_a) < EPS or np.std(abs_b) < EPS:
        return 1.0 if np.allclose(abs_a, abs_b, atol=EPS) else 0.0
    corr, _ = kendalltau(abs_a, abs_b)
    return 0.0 if np.isnan(corr) else float(corr)


def top_k_jaccard(a: np.ndarray, b: np.ndarray, k: int = 3) -> float:
    """Jaccard similarity of the top-k features ranked by |phi|."""
    k_eff = min(k, len(a))
    if k_eff <= 0:
        return 1.0
    top_a = set(np.argsort(-np.abs(a))[:k_eff].tolist())
    top_b = set(np.argsort(-np.abs(b))[:k_eff].tolist())
    union = len(top_a | top_b)
    return float(len(top_a & top_b) / union) if union > 0 else 1.0


def normalized_l2_instability(a: np.ndarray, b: np.ndarray) -> float:
    """Relative L2 shift: ||phi(x) - phi(x')||_2 / (||phi(x)||_2 + eps)."""
    denom = np.linalg.norm(a) + EPS
    return float(np.linalg.norm(a - b) / denom)


def local_lipschitz_estimate(
    phi_base: np.ndarray,
    phi_pert: np.ndarray,
    x_base_scaled: np.ndarray,
    x_pert_scaled: np.ndarray,
) -> float:
    """Local Lipschitz ratio ||phi(x) - phi(x')||_2 / ||x_scaled - x'_scaled||_2."""
    dx = float(np.linalg.norm(x_base_scaled - x_pert_scaled))
    if dx < EPS:
        return 0.0
    dphi = float(np.linalg.norm(phi_base - phi_pert))
    return dphi / dx


def sign_flip_rate(a: np.ndarray, b: np.ndarray, top_k: int = 5) -> float:
    """Fraction of baseline top-k features whose attribution sign (+ / -) flips."""
    k_eff = min(top_k, len(a))
    if k_eff <= 0:
        return 0.0
    top_idx = np.argsort(-np.abs(a))[:k_eff]
    flips = 0
    active = 0
    for idx in top_idx:
        if abs(a[idx]) > EPS:
            active += 1
            if (a[idx] * b[idx]) < 0:
                flips += 1
    return float(flips / active) if active > 0 else 0.0


def compute_pair_metrics(
    phi_base: np.ndarray,
    phi_pert: np.ndarray,
    x_base_scaled: np.ndarray | None = None,
    x_pert_scaled: np.ndarray | None = None,
    top_k: int = 3,
) -> Dict[str, float]:
    """Compute all pairwise stability metrics between baseline and perturbed explanations."""
    metrics = {
        "cosine_similarity": cosine_similarity(phi_base, phi_pert),
        "spearman_corr": spearman_rank_corr(phi_base, phi_pert),
        "kendall_tau": kendall_tau_corr(phi_base, phi_pert),
        "top3_jaccard": top_k_jaccard(phi_base, phi_pert, k=min(3, len(phi_base))),
        "top5_jaccard": top_k_jaccard(phi_base, phi_pert, k=min(5, len(phi_base))),
        "rel_l2_shift": normalized_l2_instability(phi_base, phi_pert),
        "sign_flip_rate": sign_flip_rate(phi_base, phi_pert, top_k=min(5, len(phi_base))),
    }
    if x_base_scaled is not None and x_pert_scaled is not None:
        metrics["local_lipschitz"] = local_lipschitz_estimate(
            phi_base, phi_pert, x_base_scaled, x_pert_scaled
        )
    else:
        metrics["local_lipschitz"] = 0.0
    return metrics


def compute_per_feature_instability(
    attrs_base: np.ndarray,
    attrs_pert: np.ndarray,
    feature_names: List[str],
    feature_types: Dict[str, str],
) -> List[Dict[str, object]]:
    """Compute per-feature attribution instability aggregated across evaluation instances.

    Parameters
    ----------
    attrs_base : np.ndarray of shape (n_instances, n_features)
    attrs_pert : np.ndarray of shape (n_instances, n_features)
    """
    rows: List[Dict[str, object]] = []
    # Normalize each instance's attribution vector by its L1 norm so magnitudes are comparable across explainers
    base_norm = np.sum(np.abs(attrs_base), axis=1, keepdims=True) + EPS
    pert_norm = np.sum(np.abs(attrs_pert), axis=1, keepdims=True) + EPS
    b_rel = attrs_base / base_norm
    p_rel = attrs_pert / pert_norm

    for j, fname in enumerate(feature_names):
        diff = np.abs(b_rel[:, j] - p_rel[:, j])
        mean_abs_base = float(np.mean(np.abs(b_rel[:, j])))
        mean_abs_shift = float(np.mean(diff))
        rel_shift = float(mean_abs_shift / (mean_abs_base + 1e-4))
        sign_flips = float(np.mean((attrs_base[:, j] * attrs_pert[:, j]) < 0))
        rows.append(
            {
                "feature": fname,
                "feature_type": feature_types.get(fname, "Continuous"),
                "mean_norm_importance": mean_abs_base,
                "mean_norm_shift": mean_abs_shift,
                "relative_instability": rel_shift,
                "sign_flip_prob": sign_flips,
            }
        )
    return rows
