"""Publication-grade Matplotlib and Seaborn visualizations for Explainability Under Pressure."""

from __future__ import annotations

from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Cohesive, colorblind-safe research palette
EXPLAINER_PALETTE = {
    "shap": "#1f6feb",   # Crisp cobalt blue
    "lime": "#e85d04",   # Vivid burnt orange
    "SHAP": "#1f6feb",
    "LIME": "#e85d04",
}

MODEL_ORDER = ["logistic", "mlp", "gradient_boosting", "random_forest"]
MODEL_LABELS = {
    "logistic": "Logistic Regression",
    "mlp": "MLP Neural Net",
    "gradient_boosting": "Gradient Boosting",
    "random_forest": "Random Forest",
}

FTYPE_PALETTE = {
    "Continuous": "#2a9d8f",
    "Skewed": "#e9c46a",
    "Discrete": "#457b9d",
    "Binary": "#e76f51",
    "Correlated": "#9b5de5",
}


def apply_research_style() -> None:
    """Configure clean Matplotlib + Seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#eef2f6",
            "grid.linestyle": "-",
            "grid.linewidth": 0.8,
            "font.family": "sans-serif",
            "axes.titleweight": "bold",
            "axes.labelweight": "normal",
            "text.color": "#0f172a",
            "axes.labelcolor": "#334155",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
        }
    )


def plot_stability_curves(
    df: pd.DataFrame,
    metric: str = "cosine_similarity",
    metric_label: str = "Cosine Similarity",
    dataset_name: str = "All Datasets",
    same_pred_only: bool = False,
) -> plt.Figure:
    """Plot stability decay curves across perturbation strength sigma by model and explainer."""
    apply_research_style()
    sub = df.copy()
    if same_pred_only and "same_prediction" in sub.columns:
        sub = sub[sub["same_prediction"] == True]  # noqa: E712

    sub["Explainer"] = sub["explainer"].str.upper()
    present_models = [m for m in MODEL_ORDER if m in sub["model"].unique()]

    n_cols = 2
    n_rows = int(np.ceil(len(present_models) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12.5, 4.4 * n_rows), sharex=True, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, mkey in zip(axes_flat, present_models):
        mdf = sub[sub["model"] == mkey]
        sns.lineplot(
            data=mdf,
            x="sigma",
            y=metric,
            hue="Explainer",
            style="Explainer",
            markers=True,
            dashes=False,
            linewidth=2.4,
            markersize=7,
            errorbar=("ci", 95),
            palette={"SHAP": "#1f6feb", "LIME": "#e85d04"},
            ax=ax,
        )
        ax.set_title(MODEL_LABELS.get(mkey, mkey), fontsize=12)
        ax.set_xlabel("Perturbation Strength (sigma, std units)", fontsize=10)
        ax.set_ylabel(metric_label, fontsize=10)
        if metric in ("cosine_similarity", "spearman_corr", "top3_jaccard", "top5_jaccard"):
            ax.set_ylim(-0.05, 1.05)
            ax.axhline(0.80, color="#6e7781", linestyle=":", linewidth=1.0, alpha=0.8)
        ax.legend(title="", frameon=True, loc="lower left")

    for idx in range(len(present_models), len(axes_flat)):
        axes_flat[idx].axis("off")

    filter_tag = "Prediction-Preserving Only (y_hat' = y_hat)" if same_pred_only else "All Perturbed Samples"
    fig.suptitle(
        f"Explanation Stability Under Pressure: {metric_label}\n{dataset_name} — {filter_tag}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    return fig


def plot_model_explainer_heatmap(
    df: pd.DataFrame,
    metric: str = "spearman_corr",
    metric_label: str = "Spearman Rank Correlation",
    sigma_focus: float = 0.20,
) -> plt.Figure:
    """Heatmap comparing (Model x Explainer) stability at a chosen pressure level."""
    apply_research_style()
    sub = df[np.isclose(df["sigma"], sigma_focus)].copy()
    sub["Model"] = sub["model"].map(lambda k: MODEL_LABELS.get(k, k))
    sub["Explainer"] = sub["explainer"].str.upper()

    pivot = sub.pivot_table(index="Model", columns="Explainer", values=metric, aggfunc="mean")
    ordered_rows = [MODEL_LABELS[m] for m in MODEL_ORDER if MODEL_LABELS[m] in pivot.index]
    pivot = pivot.reindex(ordered_rows)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    cmap = "RdYlGn" if metric not in ("rel_l2_shift", "sign_flip_rate", "local_lipschitz") else "RdYlGn_r"
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap=cmap,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": metric_label},
        ax=ax,
    )
    ax.set_title(f"{metric_label} at Perturbation Strength sigma = {sigma_focus:.2f}", fontsize=13, pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.tight_layout()
    return fig


def plot_feature_type_vulnerability(
    feature_df: pd.DataFrame,
    sigma_focus: float | None = None,
) -> plt.Figure:
    """Compare attribution instability and sign-flip probability across feature types."""
    apply_research_style()
    sub = feature_df.copy()
    if sigma_focus is not None and "sigma" in sub.columns:
        sub = sub[np.isclose(sub["sigma"], sigma_focus)]

    sub["Explainer"] = sub["explainer"].str.upper()
    order = [t for t in ["Continuous", "Skewed", "Discrete", "Binary", "Correlated"] if t in sub["feature_type"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    sns.barplot(
        data=sub,
        x="feature_type",
        y="relative_instability",
        hue="Explainer",
        order=order,
        palette={"SHAP": "#1f6feb", "LIME": "#e85d04"},
        errorbar=("ci", 95),
        ax=axes[0],
    )
    axes[0].set_title("Relative Attribution Shift by Feature Type", fontsize=12)
    axes[0].set_xlabel("Input Feature Type", fontsize=10)
    axes[0].set_ylabel("Mean Relative Shift |d_phi| / |phi|", fontsize=10)
    axes[0].tick_params(axis="x", rotation=15)

    sns.barplot(
        data=sub,
        x="feature_type",
        y="sign_flip_prob",
        hue="Explainer",
        order=order,
        palette={"SHAP": "#1f6feb", "LIME": "#e85d04"},
        errorbar=("ci", 95),
        ax=axes[1],
    )
    axes[1].set_title("Attribution Sign-Flip Rate by Feature Type", fontsize=12)
    axes[1].set_xlabel("Input Feature Type", fontsize=10)
    axes[1].set_ylabel("Sign-Flip Probability", fontsize=10)
    axes[1].tick_params(axis="x", rotation=15)

    title_suffix = f" (sigma = {sigma_focus:.2f})" if sigma_focus is not None else " (Aggregated Across Stress Levels)"
    fig.suptitle(f"Feature-Type Vulnerability Analysis{title_suffix}", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig


def plot_prediction_vs_explanation_drift(df: pd.DataFrame) -> plt.Figure:
    """Show the Trustworthy AI Gap: prediction stays consistent while explanations drift."""
    apply_research_style()
    sub = df.copy()
    sub["Explainer"] = sub["explainer"].str.upper()
    agg = (
        sub.groupby(["sigma", "Explainer"], as_index=False)
        .agg(
            pred_consistency=("same_prediction", "mean"),
            cosine_similarity=("cosine_similarity", "mean"),
            top3_jaccard=("top3_jaccard", "mean"),
            sign_flip_rate=("sign_flip_rate", "mean"),
        )
    )

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    pred_curve = agg.groupby("sigma", as_index=False)["pred_consistency"].mean()
    ax.plot(
        pred_curve["sigma"],
        pred_curve["pred_consistency"],
        color="#111827",
        linestyle="--",
        marker="s",
        linewidth=2.5,
        label="Model Prediction Consistency P(y_hat' = y_hat)",
    )
    for exp_name, color in [("SHAP", "#1f6feb"), ("LIME", "#e85d04")]:
        edf = agg[agg["Explainer"] == exp_name]
        ax.plot(
            edf["sigma"],
            edf["top3_jaccard"],
            color=color,
            marker="o",
            linewidth=2.4,
            label=f"{exp_name} Top-3 Feature Agreement (Jaccard)",
        )

    ax.fill_between(
        pred_curve["sigma"],
        agg[agg["Explainer"] == "LIME"]["top3_jaccard"].values,
        pred_curve["pred_consistency"].values,
        color="#e85d04",
        alpha=0.10,
        label="Trustworthiness Gap (Stable Prediction, Unstable Explanation)",
    )
    ax.set_title("The Trustworthy AI Gap: Predictions Hold While Explanations Shift", fontsize=13)
    ax.set_xlabel("Perturbation Strength (sigma)", fontsize=10)
    ax.set_ylabel("Consistency / Agreement Score (0 to 1)", fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=True, loc="lower left", fontsize=9)
    plt.tight_layout()
    return fig


def plot_stochasticity_comparison(stoch_df: pd.DataFrame) -> plt.Figure:
    """Compare zero-perturbation (sigma = 0) multi-seed stability of LIME vs SHAP."""
    apply_research_style()
    sub = stoch_df.copy()
    sub["Model"] = sub["model"].map(lambda k: MODEL_LABELS.get(k, k))
    sub["Explainer"] = sub["explainer"].str.upper()

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    sns.boxplot(
        data=sub,
        x="Model",
        y="cosine_similarity",
        hue="Explainer",
        palette={"SHAP": "#1f6feb", "LIME": "#e85d04"},
        ax=axes[0],
    )
    axes[0].set_title("Zero-Noise Seed Stability (Cosine Similarity)", fontsize=12)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Cosine Similarity Across Seeds")
    axes[0].set_ylim(0.4, 1.03)
    axes[0].tick_params(axis="x", rotation=15)

    sns.boxplot(
        data=sub,
        x="Model",
        y="spearman_corr",
        hue="Explainer",
        palette={"SHAP": "#1f6feb", "LIME": "#e85d04"},
        ax=axes[1],
    )
    axes[1].set_title("Zero-Noise Rank Stability (Spearman Correlation)", fontsize=12)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Spearman Rank Correlation Across Seeds")
    axes[1].set_ylim(0.4, 1.03)
    axes[1].tick_params(axis="x", rotation=15)

    fig.suptitle(
        "Intra-Method Stochasticity Test (sigma = 0.0, Identical Input, Different Random Seeds)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    return fig


def plot_instance_comparison(
    feature_names: List[str],
    feature_types: dict[str, str],
    phi_base: np.ndarray,
    phi_pert: np.ndarray,
    explainer_label: str,
    top_n: int = 10,
) -> plt.Figure:
    """Side-by-side horizontal attribution plot for Baseline vs Perturbed instance."""
    apply_research_style()
    # Select top_n features by max(|base|, |pert|)
    max_abs = np.maximum(np.abs(phi_base), np.abs(phi_pert))
    idx = np.argsort(-max_abs)[:top_n][::-1]

    names = [f"{feature_names[i]} [{feature_types.get(feature_names[i], '')[:4]}]" for i in idx]
    b_vals = phi_base[idx]
    p_vals = phi_pert[idx]

    y = np.arange(len(idx))
    height = 0.36

    fig, ax = plt.subplots(figsize=(7.2, max(4.2, 0.45 * len(idx))))
    ax.barh(y + height / 2, b_vals, height=height, color="#1f6feb", alpha=0.90, label="Baseline (Clean)")
    ax.barh(y - height / 2, p_vals, height=height, color="#e85d04", alpha=0.88, label="Under Pressure (Perturbed)")
    ax.axvline(0.0, color="#374151", linewidth=1.0)

    # Mark sign flips with a clear star annotation
    for k, (bv, pv) in enumerate(zip(b_vals, p_vals)):
        if bv * pv < 0:
            x_pos = max(bv, pv, 0.0)
            ax.text(x_pos, y[k], "  [SIGN FLIP]", color="#b91c1c", fontsize=8.5, fontweight="bold", va="center")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlabel("Feature Attribution (Class 1 Risk Contribution)", fontsize=10)
    ax.set_title(f"{explainer_label}: Baseline vs Under Pressure", fontsize=12)
    ax.legend(frameon=True, loc="best", fontsize=9)
    plt.tight_layout()
    return fig


def plot_probe_stability_bands(
    feature_names: List[str],
    feature_types: dict[str, str],
    shap_base: np.ndarray,
    shap_probes: np.ndarray,
    lime_base: np.ndarray,
    lime_probes: np.ndarray,
    top_n: int = 10,
) -> plt.Figure:
    """Compare clean attributions against Monte-Carlo stress probe distributions (mean +/- std)."""
    apply_research_style()
    importance = np.maximum(np.abs(shap_base), np.abs(lime_base))
    idx = np.argsort(-importance)[:top_n][::-1]
    names = [
        f"{feature_names[i].replace('_', ' ').title()} ({feature_types.get(feature_names[i], '')})"
        for i in idx
    ]
    y = np.arange(len(idx))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, max(4.5, 0.46 * len(idx))), sharey=True)

    for ax, base_vec, probe_mat, title, color in [
        (axes[0], shap_base, shap_probes, "SHAP Under N Pressure Probes", "#1f6feb"),
        (axes[1], lime_base, lime_probes, "LIME Under N Pressure Probes", "#e85d04"),
    ]:
        b_vals = base_vec[idx]
        p_mean = probe_mat[:, idx].mean(axis=0)
        p_std = probe_mat[:, idx].std(axis=0)

        ax.barh(y, b_vals, height=0.52, color=color, alpha=0.28, label="Clean Attribution")
        ax.errorbar(
            p_mean,
            y,
            xerr=p_std,
            fmt="o",
            color=color,
            ecolor="#1f2937",
            elinewidth=1.6,
            capsize=3.5,
            markersize=6,
            label="Pressure Probe Mean ± 1 SD",
        )
        ax.axvline(0.0, color="#374151", linewidth=1.0)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Attribution Value (Class 1 Risk)", fontsize=10)
        ax.legend(frameon=True, loc="best", fontsize=8.8)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=9.5)
    fig.suptitle("Decision Attribution Stability Certificate (Clean vs Stress Envelope)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig


def plot_portfolio_audit_scatter(audit_df: pd.DataFrame) -> plt.Figure:
    """Plot portfolio risk confidence vs XAI Trust Score highlighting flagged review cases."""
    apply_research_style()
    fig, ax = plt.subplots(figsize=(9.5, 4.8))

    status_palette = {
        "Certified": "#16a34a",
        "Review Recommended": "#d97706",
        "FLAGGED: Fragile XAI": "#dc2626",
    }
    sns.scatterplot(
        data=audit_df,
        x="P(Risk)",
        y="Trust Score",
        hue="Audit Status",
        style="Pred Preserved",
        palette=status_palette,
        s=95,
        alpha=0.88,
        ax=ax,
    )
    ax.axhspan(0, 65, color="#dc2626", alpha=0.07, label="Unreliable XAI Zone (<65)")
    ax.axhspan(80, 102, color="#16a34a", alpha=0.06, label="Certified Zone (>=80)")
    ax.axhline(65, color="#dc2626", linestyle="--", linewidth=1.1)
    ax.axhline(80, color="#16a34a", linestyle=":", linewidth=1.1)
    ax.axvline(0.50, color="#64748b", linestyle="-.", linewidth=1.0)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 103)
    ax.set_title("Portfolio Compliance Screen: Decision Probability vs Explanation Trust Score", fontsize=12.5)
    ax.set_xlabel("Model Predicted Risk Probability P(y=1)", fontsize=10)
    ax.set_ylabel("Composite Explanation Trust Score (0-100)", fontsize=10)
    ax.legend(frameon=True, loc="lower left", fontsize=8.5, ncol=2)
    plt.tight_layout()
    return fig
