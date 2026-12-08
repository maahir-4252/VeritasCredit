"""Real-time Decision & Explanation Reliability Auditor, Counterfactual Recourse, and Batch Screening."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from src.datasets import DatasetBundle
from src.explainers import UnifiedExplainer
from src.metrics import compute_pair_metrics
from src.models import TrainedModelBundle
from src.perturbations import perturb_dataframe


@dataclass
class InstanceAuditResult:
    """Comprehensive reliability certificate for a single model decision."""

    pred_label: int
    pred_name: str
    prob_positive: float
    trust_score: float
    verdict: str  # "CERTIFIED STABLE", "CAUTION: FRAGILE", "UNRELIABLE"
    pred_preservation_rate: float
    shap_summary: Dict[str, float]
    lime_summary: Dict[str, float]
    shap_probes: np.ndarray  # (n_probes, n_features)
    lime_probes: np.ndarray  # (n_probes, n_features)
    shap_base: np.ndarray
    lime_base: np.ndarray
    feature_audit_df: pd.DataFrame
    probe_metrics_df: pd.DataFrame
    stable_reasons: List[str]
    fragile_reasons: List[str]


def audit_instance_reliability(
    dataset: DatasetBundle,
    model: TrainedModelBundle,
    shap_exp: UnifiedExplainer,
    lime_exp: UnifiedExplainer,
    x_row: pd.DataFrame,
    sigma: float = 0.12,
    n_probes: int = 8,
    seed: int = 42,
) -> InstanceAuditResult:
    """Run N realistic perturbations around x_row and certify explanation stability."""
    x_single = x_row.iloc[[0]].copy()
    p_base = float(model.predict_proba_positive(x_single)[0])
    y_base = int(p_base >= 0.5)

    phi_shap_base = shap_exp.explain_batch(x_single, seed=seed)[0]
    phi_lime_base = lime_exp.explain_batch(x_single, seed=seed)[0]

    feat_std = dataset.X_train.std(axis=0).replace(0, 1.0).values
    feat_mean = dataset.X_train.mean(axis=0).values
    x_base_scaled = (x_single.values[0] - feat_mean) / feat_std

    # Generate n_probes perturbed instances
    probe_frames = []
    for k in range(n_probes):
        xp = perturb_dataframe(
            x_single,
            dataset.X_train,
            dataset.feature_types,
            sigma=sigma,
            mode="type_aware",
            seed=seed + 31 * (k + 1),
        )
        probe_frames.append(xp)
    X_probes = pd.concat(probe_frames, ignore_index=True)

    y_probes = model.predict(X_probes)
    pred_pres = float(np.mean(y_probes == y_base))

    shap_probes = shap_exp.explain_batch(X_probes, seed=seed)
    lime_probes = np.zeros((n_probes, len(dataset.feature_names)), dtype=float)
    for k in range(n_probes):
        # Vary LIME seed realistically across probes as happens in production
        lime_probes[k] = lime_exp.explain_batch(X_probes.iloc[[k]], seed=seed + 17 * (k + 1))[0]

    probe_rows = []
    for k in range(n_probes):
        xp_scaled = (X_probes.iloc[k].values - feat_mean) / feat_std
        ms = compute_pair_metrics(phi_shap_base, shap_probes[k], x_base_scaled, xp_scaled)
        ml = compute_pair_metrics(phi_lime_base, lime_probes[k], x_base_scaled, xp_scaled)
        probe_rows.append({"probe": k + 1, "explainer": "SHAP", "same_pred": bool(y_probes[k] == y_base), **ms})
        probe_rows.append({"probe": k + 1, "explainer": "LIME", "same_pred": bool(y_probes[k] == y_base), **ml})

    probe_metrics_df = pd.DataFrame(probe_rows)
    shap_summary = (
        probe_metrics_df[probe_metrics_df["explainer"] == "SHAP"]
        [["cosine_similarity", "spearman_corr", "top3_jaccard", "sign_flip_rate", "rel_l2_shift"]]
        .mean()
        .to_dict()
    )
    lime_summary = (
        probe_metrics_df[probe_metrics_df["explainer"] == "LIME"]
        [["cosine_similarity", "spearman_corr", "top3_jaccard", "sign_flip_rate", "rel_l2_shift"]]
        .mean()
        .to_dict()
    )

    # Per-feature stability breakdown across probes
    fa_rows = []
    for j, fname in enumerate(dataset.feature_names):
        s_vals = shap_probes[:, j]
        l_vals = lime_probes[:, j]
        s_base = float(phi_shap_base[j])
        l_base = float(phi_lime_base[j])

        s_flip = float(np.mean((s_vals * s_base) < 0)) if abs(s_base) > 1e-8 else 0.0
        l_flip = float(np.mean((l_vals * l_base) < 0)) if abs(l_base) > 1e-8 else 0.0
        s_cv = float(np.std(s_vals) / (abs(s_base) + 1e-4))
        l_cv = float(np.std(l_vals) / (abs(l_base) + 1e-4))

        fa_rows.append(
            {
                "Feature": fname,
                "Type": dataset.feature_types.get(fname, "Continuous"),
                "Input Value": float(x_single[fname].iloc[0]),
                "SHAP Base": s_base,
                "SHAP Std (Pressure)": float(np.std(s_vals)),
                "SHAP Sign Flips": s_flip,
                "LIME Base": l_base,
                "LIME Std (Pressure)": float(np.std(l_vals)),
                "LIME Sign Flips": l_flip,
                "Combined Instability": 0.5 * (s_cv + l_cv) + (s_flip + l_flip),
            }
        )
    feature_audit_df = pd.DataFrame(fa_rows).sort_values(
        by="SHAP Base", key=lambda c: np.abs(c), ascending=False
    ).reset_index(drop=True)

    # Identify top reasons that stayed stable vs fragile
    top5 = feature_audit_df.head(5)
    stable_reasons = [
        row["Feature"]
        for _, row in top5.iterrows()
        if row["SHAP Sign Flips"] == 0.0 and row["LIME Sign Flips"] <= 0.15
    ]
    fragile_reasons = [
        row["Feature"]
        for _, row in top5.iterrows()
        if row["SHAP Sign Flips"] > 0.0 or row["LIME Sign Flips"] > 0.20
    ]

    # Composite Trustworthiness Score (0 - 100)
    combined_cos = 0.55 * shap_summary["cosine_similarity"] + 0.45 * lime_summary["cosine_similarity"]
    combined_jacc = 0.55 * shap_summary["top3_jaccard"] + 0.45 * lime_summary["top3_jaccard"]
    combined_flip = 0.55 * shap_summary["sign_flip_rate"] + 0.45 * lime_summary["sign_flip_rate"]
    raw_score = 100.0 * (0.45 * combined_cos + 0.35 * combined_jacc + 0.20 * pred_pres - 0.50 * combined_flip)
    trust_score = float(np.clip(raw_score, 0.0, 100.0))

    if trust_score >= 82.0 and pred_pres >= 0.85:
        verdict = "CERTIFIED STABLE"
    elif trust_score >= 65.0:
        verdict = "CAUTION: FRAGILE EXPLANATION"
    else:
        verdict = "UNRELIABLE UNDER PRESSURE"

    return InstanceAuditResult(
        pred_label=y_base,
        pred_name=dataset.target_names[y_base],
        prob_positive=p_base,
        trust_score=trust_score,
        verdict=verdict,
        pred_preservation_rate=pred_pres,
        shap_summary=shap_summary,
        lime_summary=lime_summary,
        shap_probes=shap_probes,
        lime_probes=lime_probes,
        shap_base=phi_shap_base,
        lime_base=phi_lime_base,
        feature_audit_df=feature_audit_df,
        probe_metrics_df=probe_metrics_df,
        stable_reasons=stable_reasons,
        fragile_reasons=fragile_reasons,
    )


def find_counterfactual_recourse(
    dataset: DatasetBundle,
    model: TrainedModelBundle,
    x_row: pd.DataFrame,
    immutable_features: List[str] | None = None,
    n_candidates: int = 400,
    seed: int = 42,
) -> Dict[str, object]:
    """Search for realistic, minimal actionable changes that flip the model decision."""
    if immutable_features is None:
        immutable_features = [f for f in dataset.feature_names if f in ("age", "sex")]

    x_orig = x_row.iloc[0].copy()
    p_orig = float(model.predict_proba_positive(x_row.iloc[[0]])[0])
    y_orig = int(p_orig >= 0.5)
    desired = 1 - y_orig

    rng = np.random.default_rng(seed)
    stds = dataset.X_train.std(axis=0).replace(0, 1.0)
    mins = dataset.X_train.min(axis=0)
    maxs = dataset.X_train.max(axis=0)

    mutable = [f for f in dataset.feature_names if f not in immutable_features]
    cands = pd.DataFrame(np.repeat(x_orig.values[None, :], n_candidates, axis=0), columns=dataset.feature_names)

    for i in range(n_candidates):
        # Change only 1 to 3 mutable features sparsely per candidate
        k_change = int(rng.integers(1, min(4, len(mutable) + 1)))
        chosen = rng.choice(mutable, size=k_change, replace=False)
        for col in chosen:
            ftype = dataset.feature_types.get(col, "Continuous")
            val = float(cands.loc[i, col])
            if ftype == "Binary":
                cands.loc[i, col] = 1.0 - round(val)
            elif ftype == "Discrete":
                step = float(rng.choice([-3, -2, -1, 1, 2, 3]))
                cands.loc[i, col] = float(np.clip(round(val + step), mins[col], maxs[col]))
            else:
                delta = float(rng.normal(0.0, 0.9 * stds[col]))
                cands.loc[i, col] = float(np.clip(val + delta, mins[col], maxs[col]))

    probs = model.predict_proba_positive(cands)
    preds = (probs >= 0.5).astype(int)
    valid_mask = preds == desired

    if not np.any(valid_mask):
        return {
            "found": False,
            "orig_class": dataset.target_names[y_orig],
            "target_class": dataset.target_names[desired],
            "orig_prob": p_orig,
            "message": "No sparse recourse found within 1-3 realistic feature adjustments.",
        }

    # Pick candidate with smallest standardized L1 distance from original
    diffs_scaled = np.abs(cands.values[valid_mask] - x_orig.values[None, :]) / stds.values[None, :]
    l1_dists = diffs_scaled.sum(axis=1)
    best_local = int(np.argmin(l1_dists))
    valid_indices = np.where(valid_mask)[0]
    best_idx = int(valid_indices[best_local])
    best_row = cands.iloc[[best_idx]].copy()
    best_prob = float(probs[best_idx])

    changes = []
    for col in dataset.feature_names:
        v0 = float(x_orig[col])
        v1 = float(best_row[col].iloc[0])
        if abs(v1 - v0) > 1e-6:
            changes.append(
                {
                    "Feature": col,
                    "Type": dataset.feature_types.get(col, "Continuous"),
                    "Current": round(v0, 3),
                    "Recommended": round(v1, 3),
                    "Delta": round(v1 - v0, 3),
                }
            )

    return {
        "found": True,
        "orig_class": dataset.target_names[y_orig],
        "target_class": dataset.target_names[desired],
        "orig_prob": p_orig,
        "new_prob": best_prob,
        "l1_cost": float(l1_dists[best_local]),
        "changes_df": pd.DataFrame(changes),
        "counterfactual_row": best_row,
    }


def audit_portfolio_batch(
    dataset: DatasetBundle,
    model: TrainedModelBundle,
    shap_exp: UnifiedExplainer,
    lime_exp: UnifiedExplainer,
    X_batch: pd.DataFrame,
    sigma: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Screen a batch of cases and flag decisions whose explanations break under pressure."""
    X_b = X_batch.reset_index(drop=True)
    p_base = model.predict_proba_positive(X_b)
    y_base = (p_base >= 0.5).astype(int)

    X_pert = perturb_dataframe(
        X_b, dataset.X_train, dataset.feature_types, sigma=sigma, mode="type_aware", seed=seed
    )
    p_pert = model.predict_proba_positive(X_pert)
    y_pert = (p_pert >= 0.5).astype(int)

    phi_s_base = shap_exp.explain_batch(X_b, seed=seed)
    phi_s_pert = shap_exp.explain_batch(X_pert, seed=seed + 7)
    phi_l_base = lime_exp.explain_batch(X_b, seed=seed)
    phi_l_pert = lime_exp.explain_batch(X_pert, seed=seed + 19)

    rows = []
    for i in range(len(X_b)):
        ms = compute_pair_metrics(phi_s_base[i], phi_s_pert[i])
        ml = compute_pair_metrics(phi_l_base[i], phi_l_pert[i])
        same_pred = bool(y_base[i] == y_pert[i])
        trust = float(
            np.clip(
                100.0
                * (
                    0.45 * (0.55 * ms["cosine_similarity"] + 0.45 * ml["cosine_similarity"])
                    + 0.35 * (0.55 * ms["top3_jaccard"] + 0.45 * ml["top3_jaccard"])
                    + 0.20 * float(same_pred)
                    - 0.45 * (0.55 * ms["sign_flip_rate"] + 0.45 * ml["sign_flip_rate"])
                ),
                0.0,
                100.0,
            )
        )
        if trust >= 80.0 and same_pred:
            status = "Certified"
        elif trust >= 65.0:
            status = "Review Recommended"
        else:
            status = "FLAGGED: Fragile XAI"

        rows.append(
            {
                "Case ID": i,
                "Decision": dataset.target_names[int(y_base[i])],
                "P(Risk)": round(float(p_base[i]), 3),
                "Pred Preserved": same_pred,
                "SHAP Cosine": round(ms["cosine_similarity"], 3),
                "LIME Cosine": round(ml["cosine_similarity"], 3),
                "SHAP Top3": round(ms["top3_jaccard"], 3),
                "LIME Top3": round(ml["top3_jaccard"], 3),
                "LIME Sign Flips": round(ml["sign_flip_rate"], 3),
                "Trust Score": round(trust, 1),
                "Audit Status": status,
            }
        )
    return pd.DataFrame(rows)
