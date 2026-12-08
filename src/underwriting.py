"""Real-world AI Loan Underwriting & Compliant Adverse-Action Gate powered by Explainability Under Pressure."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src.auditor import audit_instance_reliability, find_counterfactual_recourse
from src.datasets import DatasetBundle
from src.explainers import UnifiedExplainer
from src.models import TrainedModelBundle


APPLICANT_PROFILES = [
    ("Aarav Mehta", "Debt Consolidation"),
    ("Priya Nair", "Small Business Expansion"),
    ("Rohan Kulkarni", "Home Renovation"),
    ("Ananya Sharma", "Medical Emergency Loan"),
    ("Vikram Desai", "Auto Refinance"),
    ("Sneha Iyer", "Education Financing"),
    ("Kabir Malhotra", "Working Capital"),
    ("Neha Verma", "Personal Line of Credit"),
    ("Aditya Joshi", "Home Equity Bridge"),
    ("Meera Krishnan", "Equipment Purchase"),
    ("Siddharth Rao", "Debt Consolidation"),
    ("Kavya Reddy", "Retail Store Upgrade"),
    ("Arjun Patel", "Emergency Liquidity"),
    ("Divya Menon", "Green Home Solar"),
    ("Nikhil Kapoor", "Vehicle Financing"),
]

# Real banking Adverse Action / Approval Reason Codes mapped to features
REASON_CODE_MAP: Dict[str, Dict[str, str]] = {
    "debt_to_income": {
        "code": "RC-101",
        "risk_msg": "Debt-to-income ratio exceeds underwriting comfort threshold",
        "pos_msg": "Healthy debt-to-income ratio supports repayment capacity",
    },
    "credit_utilization": {
        "code": "RC-102",
        "risk_msg": "High revolving credit utilization across open lines",
        "pos_msg": "Low revolving credit utilization indicates strong liquidity",
    },
    "late_payments_2yr": {
        "code": "RC-103",
        "risk_msg": "Recent delinquencies recorded in the past 24 months",
        "pos_msg": "Clean 24-month payment history with minimal delinquencies",
    },
    "credit_score": {
        "code": "RC-104",
        "risk_msg": "Credit bureau score below preferred prime tier",
        "pos_msg": "Strong credit bureau score reduces default likelihood",
    },
    "bureau_risk_index": {
        "code": "RC-105",
        "risk_msg": "Elevated external bureau risk index",
        "pos_msg": "Favorable external bureau risk index",
    },
    "annual_income_k": {
        "code": "RC-106",
        "risk_msg": "Verified annual income is constrained relative to loan size",
        "pos_msg": "Verified annual income strongly supports loan servicing",
    },
    "loan_amount_k": {
        "code": "RC-107",
        "risk_msg": "Requested principal amount increases exposure",
        "pos_msg": "Modest requested loan amount lowers exposure",
    },
    "savings_balance_k": {
        "code": "RC-108",
        "risk_msg": "Limited liquid savings reserve buffer",
        "pos_msg": "Strong liquid savings reserve provides repayment cushion",
    },
    "employment_years": {
        "code": "RC-109",
        "risk_msg": "Short tenure at current employer",
        "pos_msg": "Stable multi-year employment history",
    },
    "has_collateral": {
        "code": "RC-110",
        "risk_msg": "Unsecured facility (no pledged collateral)",
        "pos_msg": "Loan backed by verified collateral asset",
    },
    "is_homeowner": {
        "code": "RC-111",
        "risk_msg": "No primary residence equity on file",
        "pos_msg": "Homeownership stability indicator",
    },
    "num_open_accounts": {
        "code": "RC-112",
        "risk_msg": "Elevated number of active credit accounts",
        "pos_msg": "Well-managed number of active credit lines",
    },
    "monthly_payment_k": {
        "code": "RC-113",
        "risk_msg": "Projected monthly installment burden",
        "pos_msg": "Manageable projected monthly installment",
    },
    "age": {
        "code": "RC-114",
        "risk_msg": "Credit history length / demographic tenure",
        "pos_msg": "Established credit history tenure",
    },
}


def format_reason_text(feature: str, shap_val: float) -> str:
    """Convert raw feature attribution into a customer-facing Reason Code string."""
    meta = REASON_CODE_MAP.get(feature)
    if meta is None:
        direction = "increases risk" if shap_val > 0 else "supports approval"
        return f"{feature}: {direction}"
    text = meta["risk_msg"] if shap_val > 0 else meta["pos_msg"]
    return f"[{meta['code']}] {text}"


def evaluate_loan_application(
    loan_id: str,
    applicant_name: str,
    loan_purpose: str,
    features_df: pd.DataFrame,
    dataset: DatasetBundle,
    model: TrainedModelBundle,
    shap_exp: UnifiedExplainer,
    lime_exp: UnifiedExplainer,
    sigma: float = 0.12,
    n_probes: int = 8,
    seed: int = 42,
) -> Dict[str, object]:
    """Evaluate a loan application and gate automated notices using Explainability Under Pressure."""
    audit = audit_instance_reliability(
        dataset=dataset,
        model=model,
        shap_exp=shap_exp,
        lime_exp=lime_exp,
        x_row=features_df,
        sigma=sigma,
        n_probes=n_probes,
        seed=seed,
    )

    decision = "DENIED (High Default Risk)" if audit.pred_label == 1 else "APPROVED"
    # Automated Compliance Gate:
    # Even if model prediction is confident, if explanations flip signs or Top-3 reasons collapse under
    # realistic income/bureau jitter, block automated adverse-action/approval notice and escalate!
    top_reasons_formatted: List[str] = []
    for _, row in audit.feature_audit_df.head(4).iterrows():
        fname = str(row["Feature"])
        sval = float(row["SHAP Base"])
        # Filter reasons aligned with the final decision direction
        if (audit.pred_label == 1 and sval > 0) or (audit.pred_label == 0 and sval < 0):
            top_reasons_formatted.append(format_reason_text(fname, sval))
    if not top_reasons_formatted:
        for _, row in audit.feature_audit_df.head(3).iterrows():
            top_reasons_formatted.append(format_reason_text(str(row["Feature"]), float(row["SHAP Base"])))

    gate_passed = (
        audit.trust_score >= 76.0
        and audit.pred_preservation_rate >= 0.85
        and len(audit.fragile_reasons) == 0
    )

    if gate_passed:
        compliance_status = "Auto-Issued (Compliant)"
        gate_reason = "Reason codes remained consistent under bureau & income verification stress."
    else:
        compliance_status = "Escalated — Review Required"
        reasons_why = []
        if audit.pred_preservation_rate < 0.85:
            reasons_why.append(
                f"borderline decision flipped in {(1 - audit.pred_preservation_rate)*100:.0f}% of stress probes"
            )
        if audit.fragile_reasons:
            reasons_why.append(f"unstable reason codes ({', '.join(audit.fragile_reasons)})")
        if audit.trust_score < 76.0:
            reasons_why.append(f"low XAI trust score ({audit.trust_score:.1f}/100)")
        gate_reason = "Blocked automated notice due to: " + "; ".join(reasons_why) + "."

    return {
        "loan_id": loan_id,
        "applicant_name": applicant_name,
        "loan_purpose": loan_purpose,
        "features_df": features_df.copy(),
        "decision": decision,
        "pred_label": audit.pred_label,
        "prob_default": round(audit.prob_positive, 4),
        "trust_score": round(audit.trust_score, 1),
        "verdict": audit.verdict,
        "pred_preservation": round(audit.pred_preservation_rate, 3),
        "shap_cos": round(audit.shap_summary["cosine_similarity"], 3),
        "lime_cos": round(audit.lime_summary["cosine_similarity"], 3),
        "shap_top3": round(audit.shap_summary["top3_jaccard"], 3),
        "lime_top3": round(audit.lime_summary["top3_jaccard"], 3),
        "lime_flips": round(audit.lime_summary["sign_flip_rate"], 3),
        "gate_passed": gate_passed,
        "compliance_status": compliance_status,
        "gate_reason": gate_reason,
        "reason_codes": top_reasons_formatted[:3],
        "stable_reasons": audit.stable_reasons,
        "fragile_reasons": audit.fragile_reasons,
        "audit": audit,
    }


def generate_initial_loan_queue(
    dataset: DatasetBundle,
    model: TrainedModelBundle,
    shap_exp: UnifiedExplainer,
    lime_exp: UnifiedExplainer,
    sigma: float = 0.14,
    n_probes: int = 6,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Build an initial queue of realistic loan applications spanning clear and borderline cases."""
    probs = model.predict_proba_positive(dataset.X_test)
    borderline = np.where((probs >= 0.36) & (probs <= 0.64))[0][:6]
    high_risk = np.where(probs > 0.72)[0][:5]
    low_risk = np.where(probs < 0.28)[0][:4]
    chosen_idx = np.concatenate([borderline, high_risk, low_risk])

    records: List[Dict[str, object]] = []
    for i, idx in enumerate(chosen_idx):
        name, purpose = APPLICANT_PROFILES[i % len(APPLICANT_PROFILES)]
        loan_id = f"LN-2026-{1001 + i}"
        rec = evaluate_loan_application(
            loan_id=loan_id,
            applicant_name=name,
            loan_purpose=purpose,
            features_df=dataset.X_test.iloc[[int(idx)]].copy(),
            dataset=dataset,
            model=model,
            shap_exp=shap_exp,
            lime_exp=lime_exp,
            sigma=sigma,
            n_probes=n_probes,
            seed=seed + i,
        )
        records.append(rec)
    return records


def build_improvement_plan(
    dataset: DatasetBundle,
    model: TrainedModelBundle,
    features_df: pd.DataFrame,
    seed: int = 42,
) -> Dict[str, object]:
    """Generate actionable, banking-friendly path-to-approval recommendations."""
    return find_counterfactual_recourse(
        dataset=dataset,
        model=model,
        x_row=features_df,
        immutable_features=["age"],
        n_candidates=450,
        seed=seed,
    )
