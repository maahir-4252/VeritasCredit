"""Datasets and feature-type taxonomy for Explainability Under Pressure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split


FEATURE_TYPE_ORDER = [
    "Continuous",
    "Skewed",
    "Discrete",
    "Binary",
    "Correlated",
]


@dataclass
class DatasetBundle:
    """Container for a tabular classification dataset with feature-type metadata."""

    key: str
    name: str
    description: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    feature_types: Dict[str, str]
    feature_descriptions: Dict[str, str]
    target_names: Tuple[str, str]


def _make_credit_risk_dataset(seed: int = 42, n_samples: int = 2000) -> DatasetBundle:
    """Create a realistic Credit Risk & Loan Default dataset spanning all 5 feature types."""
    rng = np.random.default_rng(seed)

    # Continuous (approx. normal, standardized-friendly)
    age = np.clip(rng.normal(40, 11, n_samples), 21, 75)
    credit_utilization = np.clip(rng.beta(2.3, 3.2, n_samples) * 100.0, 1.0, 99.0)
    debt_to_income = np.clip(rng.normal(0.32, 0.13, n_samples), 0.03, 0.85)

    # Skewed (log-normal / heavy-tailed financial quantities)
    annual_income_k = np.clip(np.exp(rng.normal(4.15, 0.55, n_samples)), 18.0, 420.0)
    loan_amount_k = np.clip(np.exp(rng.normal(2.95, 0.60, n_samples)), 2.5, 160.0)
    savings_balance_k = np.clip(np.exp(rng.normal(2.2, 1.05, n_samples)) - 1.0, 0.0, 250.0)

    # Discrete / Count features
    num_open_accounts = np.clip(rng.poisson(5.2, n_samples), 1, 18).astype(float)
    late_payments_2yr = np.clip(rng.negative_binomial(1.2, 0.55, n_samples), 0, 10).astype(float)
    employment_years = np.clip(rng.poisson(6.5, n_samples), 0, 35).astype(float)

    # Binary / Categorical indicators
    is_homeowner = rng.binomial(1, 0.48, n_samples).astype(float)
    has_collateral = rng.binomial(1, 0.36, n_samples).astype(float)

    # Correlated feature pair: base credit quality drives both credit_score and bureau_risk_index (r ~ -0.91)
    latent_quality = rng.normal(0, 1, n_samples)
    credit_score = np.clip(
        685 + 62 * latent_quality - 18 * late_payments_2yr - 0.55 * (credit_utilization - 40) + rng.normal(0, 14, n_samples),
        380,
        850,
    )
    bureau_risk_index = np.clip(
        50 - 15 * latent_quality + 4.2 * late_payments_2yr + 0.14 * (credit_utilization - 40) + rng.normal(0, 4.0, n_samples),
        5,
        98,
    )

    # Correlated pair #2: monthly_payment_k strongly correlated with loan_amount_k (r ~ 0.92)
    monthly_payment_k = np.clip(
        0.024 * loan_amount_k + 0.008 * debt_to_income * 10 + rng.normal(0, 0.12, n_samples),
        0.08,
        5.5,
    )

    # Nonlinear ground-truth log-odds of default (1 = High Default Risk, 0 = Low Risk)
    loan_to_inc = loan_amount_k / np.maximum(annual_income_k, 1.0)
    logit = (
        -0.55
        + 2.8 * (debt_to_income - 0.32)
        + 0.025 * (credit_utilization - 42.0)
        + 0.42 * late_payments_2yr
        - 0.011 * (credit_score - 670.0)
        + 0.022 * (bureau_risk_index - 50.0)
        + 1.65 * (loan_to_inc - 0.35)
        - 0.014 * np.log1p(savings_balance_k) * 12.0
        - 0.045 * employment_years
        - 0.55 * has_collateral
        - 0.35 * is_homeowner
        + 0.05 * np.maximum(num_open_accounts - 9.0, 0.0)
        - 0.012 * (age - 40.0)
        + 0.45 * ((credit_utilization > 65.0) & (late_payments_2yr >= 2)).astype(float)
        + rng.normal(0, 0.35, n_samples)
    )
    prob_default = 1.0 / (1.0 + np.exp(-logit))
    y = (prob_default >= np.median(prob_default)).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "credit_utilization": credit_utilization,
            "debt_to_income": debt_to_income,
            "annual_income_k": annual_income_k,
            "loan_amount_k": loan_amount_k,
            "savings_balance_k": savings_balance_k,
            "num_open_accounts": num_open_accounts,
            "late_payments_2yr": late_payments_2yr,
            "employment_years": employment_years,
            "is_homeowner": is_homeowner,
            "has_collateral": has_collateral,
            "credit_score": credit_score,
            "bureau_risk_index": bureau_risk_index,
            "monthly_payment_k": monthly_payment_k,
        }
    )

    feature_types = {
        "age": "Continuous",
        "credit_utilization": "Continuous",
        "debt_to_income": "Continuous",
        "annual_income_k": "Skewed",
        "loan_amount_k": "Skewed",
        "savings_balance_k": "Skewed",
        "num_open_accounts": "Discrete",
        "late_payments_2yr": "Discrete",
        "employment_years": "Discrete",
        "is_homeowner": "Binary",
        "has_collateral": "Binary",
        "credit_score": "Correlated",
        "bureau_risk_index": "Correlated",
        "monthly_payment_k": "Correlated",
    }

    feature_descriptions = {
        "age": "Applicant age in years (Continuous)",
        "credit_utilization": "Revolving credit utilization % (Continuous)",
        "debt_to_income": "Monthly debt-to-income ratio (Continuous)",
        "annual_income_k": "Annual gross income in $k (Skewed)",
        "loan_amount_k": "Requested loan principal in $k (Skewed)",
        "savings_balance_k": "Liquid savings in $k (Skewed)",
        "num_open_accounts": "Number of active credit lines (Discrete)",
        "late_payments_2yr": "Delinquencies in past 24 months (Discrete)",
        "employment_years": "Years at current employer (Discrete)",
        "is_homeowner": "Owns primary residence: 0/1 (Binary)",
        "has_collateral": "Backed by collateral: 0/1 (Binary)",
        "credit_score": "FICO-like score (Correlated w/ risk index)",
        "bureau_risk_index": "External bureau risk score (Correlated w/ credit score)",
        "monthly_payment_k": "Estimated monthly installment $k (Correlated w/ loan amount)",
    }

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.25, random_state=seed, stratify=y
    )
    return DatasetBundle(
        key="credit_risk",
        name="Credit Risk & Loan Default",
        description=(
            "High-stakes lending decision dataset engineered with all 5 feature regimes "
            "(Continuous, Skewed, Discrete, Binary, Correlated) to isolate where SHAP & LIME break under pressure."
        ),
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train,
        y_test=y_test,
        feature_names=list(df.columns),
        feature_types=feature_types,
        feature_descriptions=feature_descriptions,
        target_names=("Approved (Low Risk)", "Default Risk (High)"),
    )


def _load_breast_cancer_dataset(seed: int = 42) -> DatasetBundle:
    """Load Breast Cancer Wisconsin dataset with statistical feature-type annotations."""
    raw = load_breast_cancer(as_frame=True)
    # Select 14 representative features covering Continuous, Skewed, and Correlated medical measurements
    selected = [
        "mean radius",
        "mean perimeter",
        "mean area",
        "mean texture",
        "mean smoothness",
        "mean compactness",
        "mean concavity",
        "mean concave points",
        "mean symmetry",
        "area error",
        "concavity error",
        "worst radius",
        "worst texture",
        "worst concavity",
    ]
    df = raw.data[selected].copy()
    # Invert target so 1 = Malignant (Positive risk class), 0 = Benign
    y = (1 - raw.target.values).astype(int)

    feature_types = {
        "mean radius": "Correlated",
        "mean perimeter": "Correlated",
        "mean area": "Correlated",
        "worst radius": "Correlated",
        "mean texture": "Continuous",
        "mean smoothness": "Continuous",
        "mean symmetry": "Continuous",
        "worst texture": "Continuous",
        "mean compactness": "Skewed",
        "mean concavity": "Skewed",
        "mean concave points": "Skewed",
        "area error": "Skewed",
        "concavity error": "Skewed",
        "worst concavity": "Skewed",
    }
    feature_descriptions = {col: f"Cell nucleus {col} ({feature_types[col]})" for col in selected}

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.25, random_state=seed, stratify=y
    )
    return DatasetBundle(
        key="breast_cancer",
        name="Breast Cancer Wisconsin (Clinical)",
        description=(
            "Real clinical biopsy measurements (UCI/sklearn) exhibiting strong geometric collinearity "
            "(radius/perimeter/area) alongside skewed irregularity errors."
        ),
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train,
        y_test=y_test,
        feature_names=selected,
        feature_types=feature_types,
        feature_descriptions=feature_descriptions,
        target_names=("Benign", "Malignant"),
    )


def _load_diabetes_risk_dataset(seed: int = 42) -> DatasetBundle:
    """Load Diabetes Progression dataset binarized into High vs Low progression risk."""
    raw = load_diabetes(as_frame=True)
    df = raw.data.copy()
    # Convert standardized binary sex column back to clean 0/1 indicator
    df["sex"] = (df["sex"] > 0).astype(float)
    y = (raw.target.values >= np.median(raw.target.values)).astype(int)

    feature_types = {
        "age": "Continuous",
        "sex": "Binary",
        "bmi": "Continuous",
        "bp": "Continuous",
        "s1": "Correlated",  # Total serum cholesterol
        "s2": "Correlated",  # LDL cholesterol (r ~ 0.90 with s1)
        "s3": "Skewed",      # HDL
        "s4": "Discrete",    # Total cholesterol / HDL ratio-like stepped metric
        "s5": "Continuous",  # Log triglycerides
        "s6": "Continuous",  # Blood sugar
    }
    readable_desc = {
        "age": "Patient age (standardized, Continuous)",
        "sex": "Biological sex indicator 0/1 (Binary)",
        "bmi": "Body mass index (Continuous)",
        "bp": "Average blood pressure (Continuous)",
        "s1": "Total serum cholesterol TC (Correlated w/ LDL)",
        "s2": "Low-density lipoproteins LDL (Correlated w/ TC)",
        "s3": "High-density lipoproteins HDL (Skewed)",
        "s4": "Total cholesterol / HDL index (Discrete-stepped)",
        "s5": "Log serum triglycerides LTG (Continuous)",
        "s6": "Blood glucose level GLU (Continuous)",
    }

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.25, random_state=seed, stratify=y
    )
    return DatasetBundle(
        key="diabetes_risk",
        name="Diabetes Progression Risk (Medical)",
        description=(
            "Clinical biomarker dataset (UCI/sklearn) combining binary sex, continuous vitals, "
            "and strongly collinear cholesterol biomarkers (s1/s2)."
        ),
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train,
        y_test=y_test,
        feature_names=list(df.columns),
        feature_types=feature_types,
        feature_descriptions=readable_desc,
        target_names=("Low Progression", "High Risk Progression"),
    )


DATASET_LOADERS = {
    "credit_risk": _make_credit_risk_dataset,
    "breast_cancer": _load_breast_cancer_dataset,
    "diabetes_risk": _load_diabetes_risk_dataset,
}


def load_dataset(key: str, seed: int = 42) -> DatasetBundle:
    """Load one of the registered benchmark datasets by key."""
    if key not in DATASET_LOADERS:
        raise ValueError(f"Unknown dataset '{key}'. Choose from {list(DATASET_LOADERS.keys())}.")
    return DATASET_LOADERS[key](seed=seed)


def get_dataset_catalog() -> Dict[str, str]:
    """Return mapping of dataset keys to human-readable display names."""
    return {
        "credit_risk": "Credit Risk & Loan Default (Mixed 5-Type Benchmark)",
        "breast_cancer": "Breast Cancer Wisconsin (Clinical Biopsy)",
        "diabetes_risk": "Diabetes Progression Risk (Medical Biomarkers)",
    }
