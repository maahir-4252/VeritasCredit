"""FinTrust Underwrite — AI Credit Decision & Compliant Adverse-Action Portal."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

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


ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"

st.set_page_config(
    page_title="FinTrust Underwrite | Explainability Under Pressure",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean SaaS-grade styling (responsive CSS grid + hidden deploy/footer clutter)
st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    #MainMenu, footer, [data-testid="stDeployButton"] {
        visibility: hidden !important;
        display: none !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    .stApp {
        background-color: #f4f7fb;
    }
    .block-container {
        padding-top: 2.4rem;
        padding-bottom: 2.4rem;
        max-width: 1320px;
    }
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e5eaf2;
    }
    .topbar {
        background: linear-gradient(125deg, #0f172a 0%, #1e293b 52%, #1d4ed8 100%);
        color: #ffffff;
        padding: 1.25rem 1.65rem;
        border-radius: 16px;
        margin-bottom: 1.05rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.12);
    }
    .topbar-title {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0 0 0.2rem 0;
    }
    .topbar-sub {
        font-size: 0.90rem;
        color: #cbd5e1;
        margin: 0;
    }
    .status-pill {
        background: rgba(16, 185, 129, 0.18);
        border: 1px solid rgba(52, 211, 153, 0.45);
        color: #6ee7b7;
        padding: 0.42rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: 0.85rem;
        margin: 0.65rem 0 0.85rem 0;
    }
    .metric-tile {
        background: #ffffff;
        border: 1px solid #e5eaf2;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }
    .metric-lbl {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .metric-val {
        font-size: 1.42rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
        white-space: nowrap;
    }
    .metric-sub {
        font-size: 0.80rem;
        color: #475569;
        margin-top: 0.22rem;
    }
    .badge-pass {
        display: inline-block;
        background: #ecfdf5;
        color: #047857;
        border: 1px solid #a7f3d0;
        padding: 0.3rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .badge-block {
        display: inline-block;
        background: #fef2f2;
        color: #b91c1c;
        border: 1px solid #fecaca;
        padding: 0.3rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .badge-approved {
        display: inline-block;
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        padding: 0.3rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .notice-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1d4ed8;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-top: 0.75rem;
        color: #0f172a;
    }
    .alert-block {
        background: #fff5f5;
        border: 1px solid #fecaca;
        border-left: 4px solid #dc2626;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        margin-top: 0.75rem;
        color: #7f1d1d;
        font-size: 0.88rem;
    }
    .alert-pass {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 4px solid #16a34a;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        margin-top: 0.75rem;
        color: #14532d;
        font-size: 0.88rem;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        font-size: 0.92rem;
        padding: 0.65rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading underwriting engine...")
def get_domain_engine(dataset_key: str, model_key: str):
    ds = load_dataset(dataset_key, seed=42)
    mb = train_model(ds, model_key, seed=42)
    shap_exp = UnifiedExplainer(ds, mb, "shap", seed=42, background_size=60, lime_num_samples=450, shap_nsamples=75)
    lime_exp = UnifiedExplainer(ds, mb, "lime", seed=42, background_size=60, lime_num_samples=450, shap_nsamples=75)
    return ds, mb, shap_exp, lime_exp


@st.cache_data(show_spinner=False)
def load_benchmark_artifacts():
    pair_path = RESULTS_DIR / "stability_benchmark.csv"
    feat_path = RESULTS_DIR / "feature_type_vulnerability.csv"
    stoch_path = RESULTS_DIR / "zero_noise_stochasticity.csv"
    perf_path = RESULTS_DIR / "model_performance.csv"
    summary_path = RESULTS_DIR / "summary.json"
    if not pair_path.exists():
        return None
    return {
        "pair": pd.read_csv(pair_path),
        "feature": pd.read_csv(feat_path),
        "stoch": pd.read_csv(stoch_path),
        "perf": pd.read_csv(perf_path),
        "summary": json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {},
    }


def render_kpi_strip(items: list[tuple[str, str, str]]) -> None:
    tiles = "".join(
        f"<div class='metric-tile'><div class='metric-lbl'>{lbl}</div>"
        f"<div class='metric-val'>{val}</div><div class='metric-sub'>{sub}</div></div>"
        for lbl, val, sub in items
    )
    st.markdown(f"<div class='kpi-grid'>{tiles}</div>", unsafe_allow_html=True)


# Top Product Bar
st.markdown(
    """
    <div class="topbar">
        <div>
            <div class="topbar-title">FinTrust Underwrite</div>
            <p class="topbar-sub">AI Credit Underwriting &amp; Compliant Adverse-Action System — Powered by Explainability Under Pressure</p>
        </div>
        <div class="status-pill">● Reason-Code Compliance Gate Active</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Clean Sidebar
with st.sidebar:
    st.markdown("### Underwriting Policy")
    underwriting_model_key = st.selectbox(
        "Scoring Model",
        options=list(MODEL_CATALOG.keys()),
        format_func=lambda k: MODEL_CATALOG[k].split(" (")[0],
        index=1,
    )
    policy_sigma = st.slider(
        "Verification Noise Tolerance (σ)",
        min_value=0.04,
        max_value=0.35,
        value=0.14,
        step=0.02,
        help="Simulates realistic bureau lag and self-reported income rounding.",
    )
    policy_probes = st.slider("Stress Probes per Decision", 4, 14, 6, step=2)

    st.divider()
    st.markdown("### Compliance Standard")
    st.caption(
        "Automated Adverse-Action Notices (ECOA / EU AI Act) are **blocked and escalated** whenever "
        "verification jitter leaves the denial unchanged while flipping SHAP/LIME reason codes."
    )

if load_benchmark_artifacts() is None:
    run_full_benchmark(OUTPUT_DIR)
    load_benchmark_artifacts.clear()

artifacts = load_benchmark_artifacts()
pair_df = artifacts["pair"]
feature_df = artifacts["feature"]
stoch_df = artifacts["stoch"]
perf_df = artifacts["perf"]

credit_ds, credit_mb, credit_shap, credit_lime = get_domain_engine("credit_risk", underwriting_model_key)

queue_sig = f"{underwriting_model_key}_{policy_sigma}"
if "loan_queue" not in st.session_state or st.session_state.get("loan_queue_sig") != queue_sig:
    with st.spinner("Evaluating bank loan pipeline..."):
        st.session_state["loan_queue"] = generate_initial_loan_queue(
            credit_ds, credit_mb, credit_shap, credit_lime, sigma=policy_sigma, n_probes=policy_probes, seed=42
        )
        st.session_state["loan_queue_sig"] = queue_sig

loan_queue = st.session_state["loan_queue"]

tabs = st.tabs(
    [
        "🏦 Underwriting",
        "📋 Escalations",
        "📂 Multi-Domain",
        "📊 Governance",
    ]
)

# ==============================================================================
# TAB 1: UNDERWRITING PORTAL (CLEAN RESPONSIVE WORKFLOW)
# ==============================================================================
with tabs[0]:
    probs_pool = credit_mb.predict_proba_positive(credit_ds.X_test)
    borderline_idx = int(np.where((probs_pool >= 0.42) & (probs_pool <= 0.58))[0][0])
    denied_idx = int(np.where(probs_pool > 0.78)[0][0])
    approved_idx = int(np.where(probs_pool < 0.22)[0][0])

    # Top Policy Strip (accessible even with sidebar collapsed!)
    pol_col1, pol_col2, pol_col3 = st.columns([1.2, 1.4, 1.0])
    with pol_col1:
        sample_preset = st.segmented_control(
            "Applicant Profile Preset",
            options=["Borderline", "High-Risk", "Prime Approved"],
            default="Borderline",
        )
    with pol_col2:
        st.caption(
            f"Active Scoring Model: **{credit_mb.name.split(' (')[0]}** &bull; "
            f"Verification Noise: **σ = {policy_sigma:.2f}** &bull; Probes: **{policy_probes}** *(adjust in sidebar)*"
        )
    with pol_col3:
        pass

    if sample_preset == "High-Risk":
        preset_row = credit_ds.X_test.iloc[denied_idx]
        default_name, default_purpose = "Vikram Desai", "Debt Consolidation"
    elif sample_preset == "Prime Approved":
        preset_row = credit_ds.X_test.iloc[approved_idx]
        default_name, default_purpose = "Priya Nair", "Home Renovation"
    else:
        preset_row = credit_ds.X_test.iloc[borderline_idx]
        default_name, default_purpose = "Rohan Kulkarni", "Small Business Expansion"

    with st.container(border=True):
        st.markdown("#### Loan Application Intake")
        with st.form("loan_form", border=False):
            m1, m2, m3 = st.columns([1.3, 1.3, 1.0])
            with m1:
                app_name = st.text_input("Applicant Name", value=default_name)
            with m2:
                app_purpose = st.selectbox(
                    "Loan Purpose",
                    ["Small Business Expansion", "Debt Consolidation", "Home Renovation", "Auto Refinance", "Education Financing"],
                    index=0 if default_purpose == "Small Business Expansion" else (1 if default_purpose == "Debt Consolidation" else 2),
                )
            with m3:
                st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
                add_to_queue = st.checkbox("Log to Escalation Queue", value=True)

            fin_tab, bur_tab = st.tabs(["Financials & Loan Terms", "Credit Bureau & Assets"])
            form_values = {}

            fin_fields = [
                ("annual_income_k", "Annual Income ($k)"),
                ("loan_amount_k", "Loan Amount ($k)"),
                ("savings_balance_k", "Liquid Savings ($k)"),
                ("debt_to_income", "Debt-to-Income Ratio"),
                ("monthly_payment_k", "Monthly Payment ($k)"),
                ("employment_years", "Employment Tenure (Years)"),
            ]
            bur_fields = [
                ("credit_score", "Credit Bureau Score"),
                ("bureau_risk_index", "Bureau Risk Index"),
                ("credit_utilization", "Credit Utilization (%)"),
                ("late_payments_2yr", "Late Payments (24m)"),
                ("num_open_accounts", "Open Credit Lines"),
                ("age", "Applicant Age"),
                ("is_homeowner", "Homeowner"),
                ("has_collateral", "Pledged Collateral"),
            ]

            def _render_field_grid(fields_list, n_cols: int = 3):
                cols = st.columns(n_cols)
                for idx_f, (fname, lbl) in enumerate(fields_list):
                    ftype = credit_ds.feature_types[fname]
                    cmin = float(credit_ds.X_train[fname].min())
                    cmax = float(credit_ds.X_train[fname].max())
                    dval = float(preset_row[fname])
                    with cols[idx_f % n_cols]:
                        if ftype == "Binary":
                            sel = st.selectbox(
                                lbl,
                                options=["No", "Yes"],
                                index=1 if round(dval) >= 1 else 0,
                                key=f"f_{sample_preset}_{fname}",
                            )
                            form_values[fname] = 1.0 if sel == "Yes" else 0.0
                        elif ftype == "Discrete":
                            form_values[fname] = float(
                                st.number_input(
                                    lbl,
                                    min_value=int(cmin),
                                    max_value=int(cmax),
                                    value=int(round(dval)),
                                    step=1,
                                    key=f"f_{sample_preset}_{fname}",
                                )
                            )
                        else:
                            form_values[fname] = float(
                                st.number_input(
                                    lbl,
                                    min_value=cmin,
                                    max_value=cmax,
                                    value=float(np.clip(dval, cmin, cmax)),
                                    format="%.2f" if cmax > 5 else "%.3f",
                                    key=f"f_{sample_preset}_{fname}",
                                )
                            )

            with fin_tab:
                _render_field_grid(fin_fields, n_cols=3)
            with bur_tab:
                _render_field_grid(bur_fields, n_cols=4)

            submitted = st.form_submit_button(
                "Evaluate Loan & Run Reason-Code Compliance Gate",
                type="primary",
                use_container_width=True,
            )

    app_df = pd.DataFrame([form_values], columns=credit_ds.feature_names)
    new_loan_id = f"LN-2026-{1001 + len(loan_queue)}"
    eval_res = evaluate_loan_application(
        loan_id=new_loan_id,
        applicant_name=app_name,
        loan_purpose=app_purpose,
        features_df=app_df,
        dataset=credit_ds,
        model=credit_mb,
        shap_exp=credit_shap,
        lime_exp=credit_lime,
        sigma=policy_sigma,
        n_probes=policy_probes,
        seed=42,
    )

    if submitted and add_to_queue:
        st.session_state["loan_queue"].insert(0, eval_res)
        st.toast(f"Logged {new_loan_id} ({app_name}) to Escalation Queue.")

    with st.container(border=True):
        dec_badge = (
            "<span class='badge-approved'>DECISION: APPROVED</span>"
            if eval_res["pred_label"] == 0
            else "<span class='badge-block'>DECISION: DENIED</span>"
        )
        gate_badge = (
            "<span class='badge-pass'>COMPLIANCE GATE: PASSED</span>"
            if eval_res["gate_passed"]
            else "<span class='badge-block'>GATE: BLOCKED &amp; ESCALATED</span>"
        )
        st.markdown(f"{dec_badge} &nbsp; {gate_badge}", unsafe_allow_html=True)

        render_kpi_strip(
            [
                ("Default Risk", f"{eval_res['prob_default']*100:.1f}%", f"Model: {credit_mb.name.split(' (')[0]}"),
                ("XAI Trust Score", f"{eval_res['trust_score']:.0f} / 100", f"Tested across {policy_probes} probes"),
                ("Decision Stability", f"{eval_res['pred_preservation']*100:.0f}%", f"SHAP {eval_res['shap_cos']:.2f} | LIME {eval_res['lime_cos']:.2f}"),
            ]
        )

        if eval_res["gate_passed"]:
            st.markdown(
                f"<div class='alert-pass'><b>Auto-Issued Compliant Notice:</b> {eval_res['gate_reason']}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='alert-block'><b>Automated Notice Blocked:</b> {eval_res['gate_reason']}</div>",
                unsafe_allow_html=True,
            )

        n_col, p_col = st.columns([1.15, 1.0], gap="large")
        with n_col:
            reasons_html = "".join(f"<li>{rc}</li>" for rc in eval_res["reason_codes"])
            notice_hdr = (
                "Adverse-Action Notice (Held for Underwriter Review)"
                if (eval_res["pred_label"] == 1 and not eval_res["gate_passed"])
                else ("Official Adverse-Action Notice" if eval_res["pred_label"] == 1 else "Loan Approval Summary")
            )
            st.markdown(
                f"""
                <div class="notice-box">
                    <div style="font-weight:700; font-size:0.98rem; margin-bottom:0.35rem;">{notice_hdr}</div>
                    <div style="font-size:0.86rem; color:#475569; margin-bottom:0.45rem;">
                        Applicant: <b>{eval_res['applicant_name']}</b> &bull; Purpose: <b>{eval_res['loan_purpose']}</b>
                    </div>
                    <ul style="margin:0; padding-left:1.15rem; font-size:0.88rem;">{reasons_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p_col:
            st.markdown("##### Recommended Path to Approval")
            if eval_res["pred_label"] == 1:
                plan = build_improvement_plan(credit_ds, credit_mb, app_df, seed=42)
                if plan["found"]:
                    st.caption(f"Minimal adjustments lowering default risk from {plan['orig_prob']:.1%} to {plan['new_prob']:.1%}:")
                    st.dataframe(plan["changes_df"], hide_index=True, use_container_width=True)
                else:
                    st.caption(plan["message"])
            else:
                st.info(
                    f"Application qualifies for **Approval** (Risk {eval_res['prob_default']:.1%}). "
                    f"Buffer below rejection threshold: **{(0.50 - eval_res['prob_default'])*100:.1f} pp**."
                )

    with st.container(border=True):
        st.markdown("#### Reason-Code Stability Envelope (SHAP vs LIME Under Verification Stress)")
        st.caption("Bars show clean attribution; error bars show mean ± 1 SD across realistic input perturbations.")
        fig_env = plot_probe_stability_bands(
            credit_ds.feature_names,
            credit_ds.feature_types,
            eval_res["audit"].shap_base,
            eval_res["audit"].shap_probes,
            eval_res["audit"].lime_base,
            eval_res["audit"].lime_probes,
        )
        st.pyplot(fig_env, use_container_width=True)
        plt.close(fig_env)


# ==============================================================================
# TAB 2: ESCALATION QUEUE & HUMAN REVIEW
# ==============================================================================
with tabs[1]:
    q_df = pd.DataFrame(
        [
            {
                "Loan ID": r["loan_id"],
                "Applicant": r["applicant_name"],
                "Purpose": r["loan_purpose"],
                "Decision": r["decision"],
                "Default Risk": f"{r['prob_default']*100:.1f}%",
                "Trust Score": r["trust_score"],
                "SHAP Cos": r["shap_cos"],
                "LIME Cos": r["lime_cos"],
                "Status": r["compliance_status"],
            }
            for r in loan_queue
        ]
    )

    n_total = len(q_df)
    n_auto = int(q_df["Status"].str.startswith("Auto-Issued").sum())
    n_esc = int(q_df["Status"].str.startswith("Escalated").sum())
    n_human = int(q_df["Status"].str.startswith("Human-").sum())

    render_kpi_strip(
        [
            ("Applications", f"{n_total}", f"Model: {credit_mb.name.split(' (')[0]}"),
            ("Auto-Issued", f"{n_auto} ({n_auto/n_total*100:.0f}%)", "Reason codes certified"),
            ("Escalated", f"{n_esc} ({n_esc/n_total*100:.0f}%)", "Pending officer review"),
            ("Human-Resolved", f"{n_human}", "Manually finalized"),
        ]
    )

    st.markdown("")
    q_left, q_right = st.columns([1.35, 1.0], gap="large")
    with q_left:
        with st.container(border=True):
            st.markdown("#### Active Loan Pipeline")
            st.dataframe(q_df, hide_index=True, use_container_width=True, height=370)
            st.download_button(
                "Export Compliance Ledger (CSV)",
                data=q_df.to_csv(index=False).encode("utf-8"),
                file_name="fintrust_compliance_ledger.csv",
                mime="text/csv",
            )

    with q_right:
        with st.container(border=True):
            st.markdown("#### Officer Case Review")
            escalated_ids = [r["loan_id"] for r in loan_queue if r["compliance_status"].startswith("Escalated")]
            all_ids = [r["loan_id"] for r in loan_queue]
            selected_id = st.selectbox("Select Loan Application", options=escalated_ids if escalated_ids else all_ids)
            selected_rec = next(r for r in loan_queue if r["loan_id"] == selected_id)

            st.markdown(
                f"<div class='alert-block'><b>{selected_rec['loan_id']} — {selected_rec['applicant_name']}</b><br/>{selected_rec['gate_reason']}</div>",
                unsafe_allow_html=True,
            )
            st.markdown("**Provisional Reason Codes:**")
            for rc in selected_rec["reason_codes"]:
                st.markdown(f"- {rc}")
            if selected_rec["fragile_reasons"]:
                st.caption(f"Fragile under jitter: `{', '.join(selected_rec['fragile_reasons'])}`")

            officer_note = st.text_input("Officer Audit Note", value="Verified bank statements & bureau report.", key=f"note_{selected_id}")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Approve Loan", type="primary", use_container_width=True, key=f"app_{selected_id}"):
                    selected_rec["decision"] = "APPROVED (Officer)"
                    selected_rec["compliance_status"] = "Human-Approved"
                    selected_rec["gate_reason"] = officer_note
                    st.rerun()
            with b2:
                if st.button("Confirm Denial", use_container_width=True, key=f"den_{selected_id}"):
                    selected_rec["decision"] = "DENIED (Officer)"
                    selected_rec["compliance_status"] = "Human-Denied"
                    selected_rec["gate_reason"] = officer_note
                    st.rerun()


# ==============================================================================
# TAB 3: MULTI-DOMAIN & CUSTOM CSV AUDITOR
# ==============================================================================
with tabs[2]:
    with st.container(border=True):
        st.markdown("#### Cross-Domain Compliance Screening & Custom CSV Upload")
        domain_mode = st.segmented_control(
            "Select Screening Domain",
            options=["Clinical Oncology (Breast Cancer)", "Diabetes Triage", "Upload Custom CSV"],
            default="Clinical Oncology (Breast Cancer)",
        )

        if domain_mode == "Upload Custom CSV":
            c1, c2 = st.columns([1.2, 1.0])
            with c1:
                up_file = st.file_uploader("Upload Tabular Dataset (.csv)", type=["csv"])
            with c2:
                sample_csv_bytes = credit_ds.X_test.head(80).assign(target=credit_ds.y_test[:80]).to_csv(index=False).encode("utf-8")
                st.markdown("")
                st.download_button(
                    "Download Sample CSV Template",
                    data=sample_csv_bytes,
                    file_name="sample_trustguard_dataset.csv",
                    mime="text/csv",
                )
            if up_file is not None:
                raw_df = pd.read_csv(up_file)
                tcol = st.selectbox("Target Column", options=list(raw_df.columns), index=len(raw_df.columns) - 1)
                if st.button("Auto-Profile Features, Train Model & Screen Portfolio", type="primary"):
                    c_ds = build_dataset_from_csv(raw_df, target_col=tcol, dataset_name=up_file.name)
                    c_mb = train_model(c_ds, underwriting_model_key, seed=42)
                    c_sh = UnifiedExplainer(c_ds, c_mb, "shap", seed=42, background_size=40, lime_num_samples=400, shap_nsamples=60)
                    c_lm = UnifiedExplainer(c_ds, c_mb, "lime", seed=42, background_size=40, lime_num_samples=400, shap_nsamples=60)
                    st.success(f"Trained {c_mb.name.split(' (')[0]} (Accuracy: {c_mb.test_accuracy:.3f} | ROC-AUC: {c_mb.test_roc_auc:.3f})")
                    batch_res = audit_portfolio_batch(c_ds, c_mb, c_sh, c_lm, c_ds.X_test.iloc[:min(24, len(c_ds.X_test))], sigma=policy_sigma)
                    fig_sc = plot_portfolio_audit_scatter(batch_res)
                    st.pyplot(fig_sc, use_container_width=True)
                    plt.close(fig_sc)
                    st.dataframe(batch_res, hide_index=True, use_container_width=True)
        else:
            dkey = "breast_cancer" if domain_mode.startswith("Clinical") else "diabetes_risk"
            d_ds, d_mb, d_sh, d_lm = get_domain_engine(dkey, underwriting_model_key)
            st.caption(f"Model: **{d_mb.name}** | Test Accuracy: `{d_mb.test_accuracy:.3f}` | ROC-AUC: `{d_mb.test_roc_auc:.3f}`")
            batch_d = audit_portfolio_batch(d_ds, d_mb, d_sh, d_lm, d_ds.X_test.iloc[:min(24, len(d_ds.X_test))], sigma=policy_sigma)
            fig_d = plot_portfolio_audit_scatter(batch_d)
            st.pyplot(fig_d, use_container_width=True)
            plt.close(fig_d)
            st.dataframe(batch_d, hide_index=True, use_container_width=True)


# ==============================================================================
# TAB 4: MODEL RISK GOVERNANCE & EMPIRICAL BENCHMARK
# ==============================================================================
with tabs[3]:
    gov_top1, gov_top2 = st.columns([3.0, 1.0])
    with gov_top1:
        st.markdown("#### Model Risk Governance — Empirical Research Benchmark (RQ1–RQ4)")
    with gov_top2:
        if st.button("Re-run Full Benchmark", use_container_width=True):
            with st.spinner("Running 3 datasets × 4 models × 2 explainers × 6 σ..."):
                run_full_benchmark(OUTPUT_DIR)
                load_benchmark_artifacts.clear()
            st.rerun()

    sub_020 = pair_df[np.isclose(pair_df["sigma"], 0.20)]
    same_020 = sub_020[sub_020["same_prediction"] == True]  # noqa: E712
    shap_020 = same_020[same_020["explainer"] == "shap"]
    lime_020 = same_020[same_020["explainer"] == "lime"]
    pred_pres_020 = sub_020["same_prediction"].mean()

    render_kpi_strip(
        [
            ("Evaluations", f"{len(pair_df):,}", "3 domains × 4 models × 6 σ"),
            ("Decision Hold (σ=0.20)", f"{pred_pres_020*100:.1f}%", "Predictions unchanged ŷ' = ŷ"),
            ("SHAP Stability (ŷ'=ŷ)", f"{shap_020['cosine_similarity'].mean():.3f}", f"Top-3: {shap_020['top3_jaccard'].mean():.3f} | Flips: {shap_020['sign_flip_rate'].mean()*100:.1f}%"),
            ("LIME Stability (ŷ'=ŷ)", f"{lime_020['cosine_similarity'].mean():.3f}", f"Top-3: {lime_020['top3_jaccard'].mean():.3f} | Flips: {lime_020['sign_flip_rate'].mean()*100:.1f}%"),
        ]
    )

    st.markdown("")
    g_tabs = st.tabs(["Stability Curves & Heatmaps", "Feature-Type Regimes", "Zero-Noise Stochasticity", "Exports & Model Metrics"])

    dataset_catalog = get_dataset_catalog()
    with g_tabs[0]:
        with st.container(border=True):
            mc1, mc2, mc3, mc4 = st.columns([1.2, 1.1, 0.9, 1.0])
            with mc1:
                ds_filter = st.selectbox(
                    "Dataset Scope",
                    options=["all"] + list(dataset_catalog.keys()),
                    format_func=lambda k: "All 3 Datasets Combined" if k == "all" else dataset_catalog[k],
                )
            with mc2:
                metric_map = {
                    "cosine_similarity": "Cosine Similarity",
                    "spearman_corr": "Spearman Rank Correlation",
                    "top3_jaccard": "Top-3 Feature Jaccard",
                    "sign_flip_rate": "Top-5 Sign-Flip Rate",
                    "rel_l2_shift": "Relative L2 Shift",
                    "local_lipschitz": "Local Lipschitz Estimate",
                }
                sel_metric = st.selectbox("Stability Metric", options=list(metric_map.keys()), format_func=lambda k: metric_map[k])
            with mc3:
                sigma_heat = st.select_slider("Focus σ", options=sorted(pair_df["sigma"].unique()), value=0.20)
            with mc4:
                same_only = st.toggle("Prediction-Preserving Only", value=True)

            sub_df = pair_df if ds_filter == "all" else pair_df[pair_df["dataset"] == ds_filter]
            ds_title = "All 3 Datasets Combined" if ds_filter == "all" else dataset_catalog[ds_filter]

            fig_curves = plot_stability_curves(
                sub_df, metric=sel_metric, metric_label=metric_map[sel_metric], dataset_name=ds_title, same_pred_only=same_only
            )
            st.pyplot(fig_curves, use_container_width=True)
            plt.close(fig_curves)

            heat_df = sub_df[sub_df["same_prediction"] == True] if same_only else sub_df  # noqa: E712
            fig_hm = plot_model_explainer_heatmap(
                heat_df, metric=sel_metric, metric_label=metric_map[sel_metric], sigma_focus=float(sigma_heat)
            )
            st.pyplot(fig_hm, use_container_width=True)
            plt.close(fig_hm)

    with g_tabs[1]:
        with st.container(border=True):
            fc1, fc2 = st.columns(2)
            with fc1:
                ft_ds = st.selectbox(
                    "Feature Analysis Dataset",
                    options=["all"] + list(dataset_catalog.keys()),
                    format_func=lambda k: "All Datasets" if k == "all" else dataset_catalog[k],
                    key="ft_ds_gov",
                )
            with fc2:
                ft_sig = st.select_slider("Perturbation Level σ", options=sorted(feature_df["sigma"].unique()), value=0.20, key="ft_sig_gov")

            fdf = feature_df if ft_ds == "all" else feature_df[feature_df["dataset"] == ft_ds]
            fig_ft = plot_feature_type_vulnerability(fdf, sigma_focus=float(ft_sig))
            st.pyplot(fig_ft, use_container_width=True)
            plt.close(fig_ft)

    with g_tabs[2]:
        with st.container(border=True):
            c1, c2 = st.columns(2)
            with c1:
                fig_gap = plot_prediction_vs_explanation_drift(pair_df)
                st.pyplot(fig_gap, use_container_width=True)
                plt.close(fig_gap)
            with c2:
                fig_st = plot_stochasticity_comparison(stoch_df)
                st.pyplot(fig_st, use_container_width=True)
                plt.close(fig_st)

    with g_tabs[3]:
        with st.container(border=True):
            st.markdown("##### Baseline Classifier Performance")
            perf_display = perf_df[["dataset_name", "model_name", "test_accuracy", "test_roc_auc"]].copy()
            perf_display.columns = ["Dataset", "Model", "Test Accuracy", "ROC-AUC"]
            perf_display["Test Accuracy"] = perf_display["Test Accuracy"].map(lambda v: f"{v:.3f}")
            perf_display["ROC-AUC"] = perf_display["ROC-AUC"].map(lambda v: f"{v:.3f}")
            st.dataframe(perf_display, hide_index=True, use_container_width=True)

            e1, e2 = st.columns(2)
            with e1:
                for fname, label in [
                    ("stability_benchmark.csv", "Download Stability Benchmark CSV"),
                    ("feature_type_vulnerability.csv", "Download Feature-Type Vulnerability CSV"),
                    ("zero_noise_stochasticity.csv", "Download Zero-Noise Stochasticity CSV"),
                ]:
                    fpath = RESULTS_DIR / fname
                    if fpath.exists():
                        st.download_button(label=label, data=fpath.read_bytes(), file_name=fname, mime="text/csv", use_container_width=True)
            with e2:
                if FIGURES_DIR.exists():
                    for png in sorted(FIGURES_DIR.glob("*.png")):
                        st.download_button(label=f"Download {png.name}", data=png.read_bytes(), file_name=png.name, mime="image/png", use_container_width=True)
