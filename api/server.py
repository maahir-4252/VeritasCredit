"""FastAPI backend serving FinTrust Underwrite React UI and Explainability-Under-Pressure APIs."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.auditor import audit_portfolio_batch
from src.benchmark import run_full_benchmark
from src.custom_data import build_dataset_from_csv
from src.datasets import get_dataset_catalog, load_dataset
from src.explainers import UnifiedExplainer
from src.models import MODEL_CATALOG, train_model
from src.plots import (
    plot_feature_type_vulnerability,
    plot_model_explainer_heatmap,
    plot_portfolio_audit_scatter,
    plot_prediction_vs_explanation_drift,
    plot_probe_stability_bands,
    plot_stability_curves,
    plot_stochasticity_comparison,
)
from src.underwriting import (
    build_improvement_plan,
    evaluate_loan_application,
    generate_initial_loan_queue,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"
FRONTEND_DIST = ROOT_DIR / "dist" if (ROOT_DIR / "dist").exists() else ROOT_DIR / "frontend" / "dist"

app = FastAPI(title="VeritasCredit API — Explainability Under Pressure", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cached domain pipelines & in-memory loan queue
_ENGINE_CACHE: Dict[tuple[str, str], tuple] = {}
_QUEUE_CACHE: Dict[tuple[str, float], List[Dict[str, object]]] = {}


def _get_engine(dataset_key: str, model_key: str):
    key = (dataset_key, model_key)
    if key not in _ENGINE_CACHE:
        ds = load_dataset(dataset_key, seed=42)
        mb = train_model(ds, model_key, seed=42)
        shap_e = UnifiedExplainer(ds, mb, "shap", seed=42, background_size=60, lime_num_samples=450, shap_nsamples=75)
        lime_e = UnifiedExplainer(ds, mb, "lime", seed=42, background_size=60, lime_num_samples=450, shap_nsamples=75)
        _ENGINE_CACHE[key] = (ds, mb, shap_e, lime_e)
    return _ENGINE_CACHE[key]


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _serialize_loan_record(rec: Dict[str, object], include_details: bool = False) -> Dict[str, object]:
    out = {
        "loan_id": rec["loan_id"],
        "applicant_name": rec["applicant_name"],
        "loan_purpose": rec["loan_purpose"],
        "decision": rec["decision"],
        "pred_label": int(rec["pred_label"]),
        "prob_default": float(rec["prob_default"]),
        "trust_score": float(rec["trust_score"]),
        "verdict": rec["verdict"],
        "pred_preservation": float(rec["pred_preservation"]),
        "shap_cos": float(rec["shap_cos"]),
        "lime_cos": float(rec["lime_cos"]),
        "shap_top3": float(rec["shap_top3"]),
        "lime_top3": float(rec["lime_top3"]),
        "lime_flips": float(rec["lime_flips"]),
        "gate_passed": bool(rec["gate_passed"]),
        "compliance_status": rec["compliance_status"],
        "gate_reason": rec["gate_reason"],
        "reason_codes": rec["reason_codes"],
        "stable_reasons": rec["stable_reasons"],
        "fragile_reasons": rec["fragile_reasons"],
        "features": {k: float(v) for k, v in rec["features_df"].iloc[0].to_dict().items()},
    }
    if include_details:
        audit = rec["audit"]
        out["feature_audit"] = audit.feature_audit_df.round(4).to_dict(orient="records")
    return out


class UnderwriteRequest(BaseModel):
    applicant_name: str
    loan_purpose: str
    model_key: str = "random_forest"
    sigma: float = 0.14
    n_probes: int = 6
    log_to_queue: bool = True
    features: Dict[str, float]


class ResolveRequest(BaseModel):
    action: str  # "approve" or "deny"
    officer_note: str
    model_key: str = "random_forest"
    sigma: float = 0.14


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/underwrite/config")
def get_underwrite_config(model_key: str = "random_forest"):
    ds, mb, _, _ = _get_engine("credit_risk", model_key)
    probs = mb.predict_proba_positive(ds.X_test)
    borderline_idx = int(np.where((probs >= 0.42) & (probs <= 0.58))[0][0])
    denied_idx = int(np.where(probs > 0.78)[0][0])
    approved_idx = int(np.where(probs < 0.22)[0][0])

    presets = {
        "borderline": {
            "label": "Borderline Case",
            "applicant_name": "Rohan Kulkarni",
            "loan_purpose": "Small Business Expansion",
            "features": {k: round(float(v), 3) for k, v in ds.X_test.iloc[borderline_idx].to_dict().items()},
        },
        "high_risk": {
            "label": "High-Risk Case",
            "applicant_name": "Vikram Desai",
            "loan_purpose": "Debt Consolidation",
            "features": {k: round(float(v), 3) for k, v in ds.X_test.iloc[denied_idx].to_dict().items()},
        },
        "prime": {
            "label": "Prime Approved",
            "applicant_name": "Priya Nair",
            "loan_purpose": "Home Renovation",
            "features": {k: round(float(v), 3) for k, v in ds.X_test.iloc[approved_idx].to_dict().items()},
        },
    }

    schema = []
    for col in ds.feature_names:
        schema.append(
            {
                "name": col,
                "type": ds.feature_types[col],
                "description": ds.feature_descriptions[col],
                "min": round(float(ds.X_train[col].min()), 3),
                "max": round(float(ds.X_train[col].max()), 3),
            }
        )

    return {
        "models": [{"key": k, "name": v} for k, v in MODEL_CATALOG.items()],
        "active_model": {"key": model_key, "name": mb.name, "accuracy": round(mb.test_accuracy, 4), "auc": round(mb.test_roc_auc, 4)},
        "presets": presets,
        "schema": schema,
    }


@app.post("/api/underwrite/evaluate")
def evaluate_application(req: UnderwriteRequest):
    ds, mb, shap_e, lime_e = _get_engine("credit_risk", req.model_key)
    ordered = {col: float(req.features.get(col, ds.X_train[col].median())) for col in ds.feature_names}
    app_df = pd.DataFrame([ordered], columns=ds.feature_names)

    q_key = (req.model_key, round(req.sigma, 2))
    if q_key not in _QUEUE_CACHE:
        _QUEUE_CACHE[q_key] = generate_initial_loan_queue(
            ds, mb, shap_e, lime_e, sigma=req.sigma, n_probes=req.n_probes, seed=42
        )
    queue = _QUEUE_CACHE[q_key]
    loan_id = f"LN-2026-{1001 + len(queue)}"

    rec = evaluate_loan_application(
        loan_id=loan_id,
        applicant_name=req.applicant_name,
        loan_purpose=req.loan_purpose,
        features_df=app_df,
        dataset=ds,
        model=mb,
        shap_exp=shap_e,
        lime_exp=lime_e,
        sigma=req.sigma,
        n_probes=req.n_probes,
        seed=42,
    )
    if req.log_to_queue:
        queue.insert(0, rec)

    plan = build_improvement_plan(ds, mb, app_df, seed=42)
    plan_out = {"found": bool(plan["found"])}
    if plan["found"]:
        plan_out.update(
            {
                "orig_prob": round(float(plan["orig_prob"]), 4),
                "new_prob": round(float(plan["new_prob"]), 4),
                "changes": plan["changes_df"].to_dict(orient="records"),
                "recommended_features": {
                    k: round(float(v), 3) for k, v in plan["counterfactual_row"].iloc[0].to_dict().items()
                },
            }
        )
    else:
        plan_out["message"] = plan.get("message", "")

    audit = rec["audit"]
    fig = plot_probe_stability_bands(
        ds.feature_names,
        ds.feature_types,
        audit.shap_base,
        audit.shap_probes,
        audit.lime_base,
        audit.lime_probes,
    )
    envelope_png = _fig_to_base64(fig)

    payload = _serialize_loan_record(rec, include_details=True)
    payload["improvement_plan"] = plan_out
    payload["stability_chart_b64"] = envelope_png
    return payload


@app.get("/api/queue")
def get_queue(model_key: str = "random_forest", sigma: float = 0.14):
    ds, mb, shap_e, lime_e = _get_engine("credit_risk", model_key)
    q_key = (model_key, round(sigma, 2))
    if q_key not in _QUEUE_CACHE:
        _QUEUE_CACHE[q_key] = generate_initial_loan_queue(
            ds, mb, shap_e, lime_e, sigma=sigma, n_probes=6, seed=42
        )
    queue = _QUEUE_CACHE[q_key]
    return {"items": [_serialize_loan_record(r, include_details=True) for r in queue]}


@app.post("/api/queue/{loan_id}/resolve")
def resolve_queue_item(loan_id: str, req: ResolveRequest):
    q_key = (req.model_key, round(req.sigma, 2))
    if q_key not in _QUEUE_CACHE:
        raise HTTPException(status_code=404, detail="Queue not initialized.")
    for rec in _QUEUE_CACHE[q_key]:
        if rec["loan_id"] == loan_id:
            if req.action == "approve":
                rec["decision"] = "APPROVED (Officer)"
                rec["compliance_status"] = "Human-Approved"
            else:
                rec["decision"] = "DENIED (Officer)"
                rec["compliance_status"] = "Human-Denied"
            rec["gate_reason"] = req.officer_note
            return _serialize_loan_record(rec, include_details=True)
    raise HTTPException(status_code=404, detail=f"Loan {loan_id} not found.")


@app.post("/api/domain/audit")
def audit_domain(dataset_key: str = "breast_cancer", model_key: str = "random_forest", sigma: float = 0.14):
    ds, mb, shap_e, lime_e = _get_engine(dataset_key, model_key)
    batch_df = audit_portfolio_batch(ds, mb, shap_e, lime_e, ds.X_test.iloc[:min(24, len(ds.X_test))], sigma=sigma, seed=42)
    fig = plot_portfolio_audit_scatter(batch_df)
    return {
        "dataset_name": ds.name,
        "model_name": mb.name,
        "test_accuracy": round(mb.test_accuracy, 4),
        "test_roc_auc": round(mb.test_roc_auc, 4),
        "rows": batch_df.to_dict(orient="records"),
        "scatter_chart_b64": _fig_to_base64(fig),
    }


@app.post("/api/custom-csv/audit")
async def audit_custom_csv(
    file: UploadFile = File(...),
    target_col: Optional[str] = Form(None),
    model_key: str = Form("random_forest"),
    sigma: float = Form(0.14),
):
    content = await file.read()
    try:
        raw_df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    chosen_target = target_col if (target_col and target_col in raw_df.columns) else raw_df.columns[-1]
    try:
        c_ds = build_dataset_from_csv(raw_df, target_col=chosen_target, dataset_name=file.filename or "Uploaded CSV")
        c_mb = train_model(c_ds, model_key, seed=42)
        c_sh = UnifiedExplainer(c_ds, c_mb, "shap", seed=42, background_size=40, lime_num_samples=350, shap_nsamples=60)
        c_lm = UnifiedExplainer(c_ds, c_mb, "lime", seed=42, background_size=40, lime_num_samples=350, shap_nsamples=60)
        batch_df = audit_portfolio_batch(
            c_ds, c_mb, c_sh, c_lm, c_ds.X_test.iloc[:min(24, len(c_ds.X_test))], sigma=sigma, seed=42
        )
        fig = plot_portfolio_audit_scatter(batch_df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {
        "dataset_name": c_ds.name,
        "columns": list(raw_df.columns),
        "target_col": chosen_target,
        "model_name": c_mb.name,
        "test_accuracy": round(c_mb.test_accuracy, 4),
        "test_roc_auc": round(c_mb.test_roc_auc, 4),
        "feature_schema": [
            {"feature": col, "type": c_ds.feature_types[col], "std": round(float(c_ds.X_train[col].std()), 3)}
            for col in c_ds.feature_names
        ],
        "rows": batch_df.to_dict(orient="records"),
        "scatter_chart_b64": _fig_to_base64(fig),
    }


@app.get("/api/governance/summary")
def governance_summary():
    pair_path = RESULTS_DIR / "stability_benchmark.csv"
    if not pair_path.exists():
        run_full_benchmark(OUTPUT_DIR)

    pair_df = pd.read_csv(pair_path)
    perf_df = pd.read_csv(RESULTS_DIR / "model_performance.csv")
    summary_json = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))

    sub_020 = pair_df[np.isclose(pair_df["sigma"], 0.20)]
    same_020 = sub_020[sub_020["same_prediction"] == True]  # noqa: E712
    shap_020 = same_020[same_020["explainer"] == "shap"]
    lime_020 = same_020[same_020["explainer"] == "lime"]

    return {
        "n_evaluations": int(len(pair_df)),
        "pred_preservation_020": round(float(sub_020["same_prediction"].mean()), 4),
        "shap_020": {
            "cosine": round(float(shap_020["cosine_similarity"].mean()), 4),
            "top3": round(float(shap_020["top3_jaccard"].mean()), 4),
            "sign_flip": round(float(shap_020["sign_flip_rate"].mean()), 4),
        },
        "lime_020": {
            "cosine": round(float(lime_020["cosine_similarity"].mean()), 4),
            "top3": round(float(lime_020["top3_jaccard"].mean()), 4),
            "sign_flip": round(float(lime_020["sign_flip_rate"].mean()), 4),
        },
        "datasets": [{"key": k, "name": v} for k, v in get_dataset_catalog().items()],
        "model_performance": perf_df.round(4).to_dict(orient="records"),
        "summary": summary_json,
    }


@app.get("/api/governance/plot")
def governance_plot(
    kind: str = Query("curves"),
    dataset: str = Query("all"),
    metric: str = Query("cosine_similarity"),
    sigma: float = Query(0.20),
    same_pred_only: bool = Query(True),
):
    pair_df = pd.read_csv(RESULTS_DIR / "stability_benchmark.csv")
    feat_df = pd.read_csv(RESULTS_DIR / "feature_type_vulnerability.csv")
    stoch_df = pd.read_csv(RESULTS_DIR / "zero_noise_stochasticity.csv")

    catalog = get_dataset_catalog()
    sub_df = pair_df if dataset == "all" else pair_df[pair_df["dataset"] == dataset]
    ds_title = "All 3 Datasets Combined" if dataset == "all" else catalog.get(dataset, dataset)
    metric_labels = {
        "cosine_similarity": "Cosine Similarity",
        "spearman_corr": "Spearman Rank Correlation",
        "top3_jaccard": "Top-3 Feature Jaccard",
        "sign_flip_rate": "Top-5 Sign-Flip Rate",
        "rel_l2_shift": "Relative L2 Shift",
        "local_lipschitz": "Local Lipschitz Estimate",
    }
    m_lbl = metric_labels.get(metric, metric)

    if kind == "curves":
        fig = plot_stability_curves(sub_df, metric=metric, metric_label=m_lbl, dataset_name=ds_title, same_pred_only=same_pred_only)
    elif kind == "heatmap":
        hdf = sub_df[sub_df["same_prediction"] == True] if same_pred_only else sub_df  # noqa: E712
        fig = plot_model_explainer_heatmap(hdf, metric=metric, metric_label=m_lbl, sigma_focus=sigma)
    elif kind == "feature_types":
        fdf = feat_df if dataset == "all" else feat_df[feat_df["dataset"] == dataset]
        fig = plot_feature_type_vulnerability(fdf, sigma_focus=sigma)
    elif kind == "gap":
        fig = plot_prediction_vs_explanation_drift(sub_df)
    elif kind == "stochasticity":
        fig = plot_stochasticity_comparison(stoch_df)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown plot kind: {kind}")

    return Response(content=_fig_to_png_bytes(fig), media_type="image/png")


@app.get("/api/governance/download/{filename}")
def download_artifact(filename: str):
    for folder in (RESULTS_DIR, FIGURES_DIR):
        target = folder / filename
        if target.exists() and target.is_file():
            return FileResponse(path=target, filename=filename)
    raise HTTPException(status_code=404, detail="Artifact not found.")


# Serve compiled React production bundle at /
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
