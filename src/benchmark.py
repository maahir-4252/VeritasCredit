"""Reproducible benchmark runner for Explainability Under Pressure."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.datasets import load_dataset
from src.explainers import UnifiedExplainer
from src.metrics import compute_pair_metrics, compute_per_feature_instability
from src.models import MODEL_CATALOG, train_model
from src.perturbations import perturb_dataframe
from src.plots import (
    plot_feature_type_vulnerability,
    plot_model_explainer_heatmap,
    plot_prediction_vs_explanation_drift,
    plot_stability_curves,
    plot_stochasticity_comparison,
)


SIGMA_GRID = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50]


def run_full_benchmark(
    output_dir: Path,
    dataset_keys: List[str] | None = None,
    model_keys: List[str] | None = None,
    sigma_grid: List[float] | None = None,
    n_instances: int = 16,
    seed: int = 42,
) -> Dict[str, Path]:
    """Run the full factorial experiment and save CSVs, summary JSON, and Matplotlib/Seaborn figures."""
    if dataset_keys is None:
        dataset_keys = ["credit_risk", "breast_cancer", "diabetes_risk"]
    if model_keys is None:
        model_keys = list(MODEL_CATALOG.keys())
    if sigma_grid is None:
        sigma_grid = SIGMA_GRID

    results_dir = output_dir / "results"
    figures_dir = output_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    pair_rows: List[dict] = []
    feature_rows: List[dict] = []
    stoch_rows: List[dict] = []
    model_perf_rows: List[dict] = []

    for dkey in dataset_keys:
        ds = load_dataset(dkey, seed=seed)
        eval_n = min(n_instances, len(ds.X_test))
        rng = np.random.default_rng(seed)
        eval_idx = rng.choice(len(ds.X_test), size=eval_n, replace=False)
        X_eval = ds.X_test.iloc[eval_idx].reset_index(drop=True)

        # Standardize eval inputs for Lipschitz distance denominator
        feat_std = ds.X_train.std(axis=0).replace(0, 1.0).values
        X_eval_scaled = (X_eval.values - ds.X_train.mean(axis=0).values) / feat_std

        for mkey in model_keys:
            model_bundle = train_model(ds, mkey, seed=seed)
            model_perf_rows.append(
                {
                    "dataset": dkey,
                    "dataset_name": ds.name,
                    "model": mkey,
                    "model_name": model_bundle.name,
                    "train_accuracy": model_bundle.train_accuracy,
                    "test_accuracy": model_bundle.test_accuracy,
                    "test_roc_auc": model_bundle.test_roc_auc,
                }
            )
            y_base = model_bundle.predict(X_eval)
            p_base = model_bundle.predict_proba_positive(X_eval)

            for ekey in ["shap", "lime"]:
                explainer = UnifiedExplainer(
                    dataset=ds,
                    model_bundle=model_bundle,
                    explainer_key=ekey,
                    seed=seed,
                    background_size=50,
                    lime_num_samples=550,
                    shap_nsamples=75,
                )
                phi_base = explainer.explain_batch(X_eval, seed=seed)

                # Experiment 1 & 2: Stress sweep over sigma
                for sigma in sigma_grid:
                    X_pert = perturb_dataframe(
                        X_eval,
                        ds.X_train,
                        ds.feature_types,
                        sigma=sigma,
                        mode="type_aware",
                        seed=seed + int(round(sigma * 1000)),
                    )
                    X_pert_scaled = (X_pert.values - ds.X_train.mean(axis=0).values) / feat_std
                    y_pert = model_bundle.predict(X_pert)
                    p_pert = model_bundle.predict_proba_positive(X_pert)
                    phi_pert = explainer.explain_batch(X_pert, seed=seed)

                    for i in range(eval_n):
                        pm = compute_pair_metrics(
                            phi_base[i],
                            phi_pert[i],
                            x_base_scaled=X_eval_scaled[i],
                            x_pert_scaled=X_pert_scaled[i],
                        )
                        pair_rows.append(
                            {
                                "dataset": dkey,
                                "dataset_name": ds.name,
                                "model": mkey,
                                "explainer": ekey,
                                "sigma": float(sigma),
                                "instance_id": int(i),
                                "y_base": int(y_base[i]),
                                "y_pert": int(y_pert[i]),
                                "same_prediction": bool(y_base[i] == y_pert[i]),
                                "prob_shift": float(abs(p_base[i] - p_pert[i])),
                                **pm,
                            }
                        )

                    # Feature-type breakdown at representative stress levels
                    if sigma in (0.10, 0.20, 0.35):
                        f_stats = compute_per_feature_instability(
                            phi_base, phi_pert, ds.feature_names, ds.feature_types
                        )
                        for row in f_stats:
                            feature_rows.append(
                                {
                                    "dataset": dkey,
                                    "model": mkey,
                                    "explainer": ekey,
                                    "sigma": float(sigma),
                                    **row,
                                }
                            )

                # Experiment 3: Zero-pressure stochasticity (sigma = 0.0 across 5 seeds) on credit_risk
                if dkey == "credit_risk":
                    for alt_seed in [101, 202, 303, 404, 505]:
                        phi_alt = explainer.explain_batch(X_eval.iloc[:10], seed=alt_seed)
                        for i in range(10):
                            sm = compute_pair_metrics(phi_base[i], phi_alt[i])
                            stoch_rows.append(
                                {
                                    "dataset": dkey,
                                    "model": mkey,
                                    "explainer": ekey,
                                    "seed": alt_seed,
                                    "instance_id": i,
                                    "cosine_similarity": sm["cosine_similarity"],
                                    "spearman_corr": sm["spearman_corr"],
                                    "top3_jaccard": sm["top3_jaccard"],
                                    "sign_flip_rate": sm["sign_flip_rate"],
                                }
                            )

    pair_df = pd.DataFrame(pair_rows)
    feature_df = pd.DataFrame(feature_rows)
    stoch_df = pd.DataFrame(stoch_rows)
    perf_df = pd.DataFrame(model_perf_rows)

    pair_path = results_dir / "stability_benchmark.csv"
    feat_path = results_dir / "feature_type_vulnerability.csv"
    stoch_path = results_dir / "zero_noise_stochasticity.csv"
    perf_path = results_dir / "model_performance.csv"

    pair_df.to_csv(pair_path, index=False)
    feature_df.to_csv(feat_path, index=False)
    stoch_df.to_csv(stoch_path, index=False)
    perf_df.to_csv(perf_path, index=False)

    # Generate high-resolution Matplotlib/Seaborn figures for slides & app
    fig_paths: Dict[str, Path] = {}

    fig1 = plot_stability_curves(
        pair_df[pair_df["dataset"] == "credit_risk"],
        metric="cosine_similarity",
        metric_label="Cosine Similarity",
        dataset_name="Credit Risk & Loan Default",
    )
    p1 = figures_dir / "fig1_stability_curves_cosine.png"
    fig1.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig1)
    fig_paths["fig1"] = p1

    fig2 = plot_model_explainer_heatmap(
        pair_df, metric="spearman_corr", metric_label="Spearman Rank Correlation", sigma_focus=0.20
    )
    p2 = figures_dir / "fig2_model_explainer_heatmap.png"
    fig2.savefig(p2, dpi=220, bbox_inches="tight")
    plt.close(fig2)
    fig_paths["fig2"] = p2

    fig3 = plot_feature_type_vulnerability(
        feature_df[feature_df["dataset"] == "credit_risk"], sigma_focus=0.20
    )
    p3 = figures_dir / "fig3_feature_type_vulnerability.png"
    fig3.savefig(p3, dpi=220, bbox_inches="tight")
    plt.close(fig3)
    fig_paths["fig3"] = p3

    fig4 = plot_prediction_vs_explanation_drift(pair_df)
    p4 = figures_dir / "fig4_trustworthy_ai_gap.png"
    fig4.savefig(p4, dpi=220, bbox_inches="tight")
    plt.close(fig4)
    fig_paths["fig4"] = p4

    fig5 = plot_stochasticity_comparison(stoch_df)
    p5 = figures_dir / "fig5_zero_noise_stochasticity.png"
    fig5.savefig(p5, dpi=220, bbox_inches="tight")
    plt.close(fig5)
    fig_paths["fig5"] = p5

    # Executive summary JSON
    summary = {
        "n_total_evaluations": int(len(pair_df)),
        "datasets": dataset_keys,
        "models": model_keys,
        "sigma_grid": sigma_grid,
        "overall_by_explainer": (
            pair_df.groupby("explainer")[
                ["cosine_similarity", "spearman_corr", "top3_jaccard", "sign_flip_rate", "rel_l2_shift"]
            ]
            .mean()
            .round(4)
            .to_dict(orient="index")
        ),
        "at_sigma_020_same_pred": (
            pair_df[(np.isclose(pair_df["sigma"], 0.20)) & (pair_df["same_prediction"])]
            .groupby(["model", "explainer"])[["cosine_similarity", "top3_jaccard", "sign_flip_rate"]]
            .mean()
            .round(4)
            .reset_index()
            .to_dict(orient="records")
        ),
    }
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "pair_csv": pair_path,
        "feature_csv": feat_path,
        "stoch_csv": stoch_path,
        "perf_csv": perf_path,
        "summary_json": summary_path,
        **fig_paths,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    outputs = run_full_benchmark(root / "outputs")
    for k, v in outputs.items():
        print(f"{k}: {v}")
