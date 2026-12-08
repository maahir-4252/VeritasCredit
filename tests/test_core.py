"""Core unit tests for datasets, models, explainers, perturbations, and stability metrics."""

import numpy as np
import pytest

from src.auditor import audit_instance_reliability, audit_portfolio_batch, find_counterfactual_recourse
from src.custom_data import build_dataset_from_csv
from src.datasets import FEATURE_TYPE_ORDER, load_dataset
from src.explainers import UnifiedExplainer
from src.metrics import compute_pair_metrics
from src.models import MODEL_CATALOG, train_model
from src.perturbations import perturb_dataframe
from src.underwriting import (
    build_improvement_plan,
    evaluate_loan_application,
    generate_initial_loan_queue,
)


@pytest.mark.parametrize("dkey", ["credit_risk", "breast_cancer", "diabetes_risk"])
def test_dataset_loading_and_metadata(dkey):
    ds = load_dataset(dkey, seed=42)
    assert len(ds.X_train) > 100
    assert len(ds.X_test) > 50
    assert list(ds.X_train.columns) == ds.feature_names
    for col in ds.feature_names:
        assert ds.feature_types[col] in FEATURE_TYPE_ORDER


@pytest.mark.parametrize("mkey", list(MODEL_CATALOG.keys()))
def test_models_and_both_explainers(mkey):
    ds = load_dataset("credit_risk", seed=42)
    model = train_model(ds, mkey, seed=42)
    assert model.test_accuracy > 0.70

    X_sub = ds.X_test.iloc[:2].copy()
    for ekey in ["shap", "lime"]:
        exp = UnifiedExplainer(
            ds, model, ekey, seed=42, background_size=30, lime_num_samples=200, shap_nsamples=40
        )
        phi = exp.explain_batch(X_sub)
        assert phi.shape == (2, len(ds.feature_names))
        assert np.all(np.isfinite(phi))


def test_type_aware_perturbations_respect_constraints():
    ds = load_dataset("credit_risk", seed=42)
    X_pert = perturb_dataframe(
        ds.X_test.iloc[:20],
        ds.X_train,
        ds.feature_types,
        sigma=0.25,
        mode="type_aware",
        seed=7,
    )
    for col, ftype in ds.feature_types.items():
        if ftype == "Binary":
            assert set(np.unique(X_pert[col])).issubset({0.0, 1.0})
        elif ftype == "Discrete":
            assert np.allclose(X_pert[col], np.round(X_pert[col]))


def test_stability_metrics_identity_and_flip():
    a = np.array([0.8, -0.5, 0.3, 0.1, -0.05])
    same = compute_pair_metrics(a, a)
    assert np.isclose(same["cosine_similarity"], 1.0)
    assert np.isclose(same["top3_jaccard"], 1.0)
    assert np.isclose(same["sign_flip_rate"], 0.0)

    flipped = -a
    opp = compute_pair_metrics(a, flipped)
    assert np.isclose(opp["cosine_similarity"], -1.0)
    assert np.isclose(opp["sign_flip_rate"], 1.0)



def test_auditor_recourse_and_batch():
    ds = load_dataset("credit_risk", seed=42)
    model = train_model(ds, "random_forest", seed=42)
    shap_e = UnifiedExplainer(ds, model, "shap", seed=42, background_size=30, lime_num_samples=200)
    lime_e = UnifiedExplainer(ds, model, "lime", seed=42, background_size=30, lime_num_samples=200)

    audit = audit_instance_reliability(
        ds, model, shap_e, lime_e, ds.X_test.iloc[[0]], sigma=0.15, n_probes=4, seed=42
    )
    assert 0.0 <= audit.trust_score <= 100.0
    assert audit.verdict in ("CERTIFIED STABLE", "CAUTION: FRAGILE EXPLANATION", "UNRELIABLE UNDER PRESSURE")
    assert len(audit.feature_audit_df) == len(ds.feature_names)

    rec = find_counterfactual_recourse(ds, model, ds.X_test.iloc[[0]], n_candidates=250, seed=42)
    assert "found" in rec

    batch = audit_portfolio_batch(ds, model, shap_e, lime_e, ds.X_test.iloc[:5], sigma=0.15, seed=42)
    assert len(batch) == 5
    assert "Audit Status" in batch.columns


def test_custom_csv_auto_profiler():
    ds = load_dataset("credit_risk", seed=42)
    df = ds.X_test.iloc[:120].copy()
    df["default_flag"] = ds.y_test[:120]
    custom_ds = build_dataset_from_csv(df, target_col="default_flag", dataset_name="UnitTest CSV")
    assert len(custom_ds.feature_names) == len(ds.feature_names)
    for ftype in custom_ds.feature_types.values():
        assert ftype in FEATURE_TYPE_ORDER



def test_underwriting_compliance_gate_and_queue():
    ds = load_dataset("credit_risk", seed=42)
    model = train_model(ds, "random_forest", seed=42)
    shap_e = UnifiedExplainer(ds, model, "shap", seed=42, background_size=30, lime_num_samples=200)
    lime_e = UnifiedExplainer(ds, model, "lime", seed=42, background_size=30, lime_num_samples=200)

    rec = evaluate_loan_application(
        loan_id="LN-TEST-01",
        applicant_name="Test Applicant",
        loan_purpose="Debt Consolidation",
        features_df=ds.X_test.iloc[[0]].copy(),
        dataset=ds,
        model=model,
        shap_exp=shap_e,
        lime_exp=lime_e,
        sigma=0.14,
        n_probes=4,
        seed=42,
    )
    assert rec["loan_id"] == "LN-TEST-01"
    assert isinstance(rec["gate_passed"], bool)
    assert len(rec["reason_codes"]) >= 1

    queue = generate_initial_loan_queue(ds, model, shap_e, lime_e, sigma=0.14, n_probes=3, seed=42)
    assert len(queue) >= 10
    plan = build_improvement_plan(ds, model, ds.X_test.iloc[[0]].copy(), seed=42)
    assert "found" in plan



def test_fastapi_endpoints():
    from fastapi.testclient import TestClient
    from api.server import app

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_cfg = client.get("/api/underwrite/config?model_key=random_forest")
    assert r_cfg.status_code == 200
    cfg = r_cfg.json()
    assert "presets" in cfg and "borderline" in cfg["presets"]

    preset = cfg["presets"]["borderline"]
    r_eval = client.post(
        "/api/underwrite/evaluate",
        json={
            "applicant_name": preset["applicant_name"],
            "loan_purpose": preset["loan_purpose"],
            "model_key": "random_forest",
            "sigma": 0.14,
            "n_probes": 4,
            "log_to_queue": False,
            "features": preset["features"],
        },
    )
    assert r_eval.status_code == 200
    body = r_eval.json()
    assert "trust_score" in body and "stability_chart_b64" in body

    r_gov = client.get("/api/governance/summary")
    assert r_gov.status_code == 200
    assert r_gov.json()["n_evaluations"] == 2304
