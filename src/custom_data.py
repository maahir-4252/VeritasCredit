"""Bring-Your-Own-CSV dataset loader with automatic feature-type profiling."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.datasets import DatasetBundle


def build_dataset_from_csv(
    df: pd.DataFrame,
    target_col: str,
    positive_label: object | None = None,
    dataset_name: str = "Uploaded Custom Dataset",
    seed: int = 42,
) -> DatasetBundle:
    """Profile numeric features into Continuous/Skewed/Discrete/Binary/Correlated and build a DatasetBundle."""
    work = df.copy().dropna(axis=0, how="any")
    if target_col not in work.columns:
        raise ValueError(f"Target column '{target_col}' not found in uploaded CSV.")

    y_raw = work[target_col]
    X_raw = work.drop(columns=[target_col])

    # Keep numeric columns; encode low-cardinality non-numeric columns if binary/categorical
    numeric_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
    X_num = X_raw[numeric_cols].copy()
    if X_num.shape[1] < 3:
        # Attempt simple label encoding on categorical columns
        for col in X_raw.columns:
            if col not in numeric_cols and X_raw[col].nunique() <= 10:
                X_num[col] = X_raw[col].astype("category").cat.codes.astype(float)

    if X_num.shape[1] < 3:
        raise ValueError("Uploaded dataset must have at least 3 usable numeric/categorical feature columns.")

    # Binary target encoding
    unique_vals = pd.Series(y_raw).unique()
    if len(unique_vals) < 2:
        raise ValueError("Target column must contain at least 2 distinct values.")
    if positive_label is None:
        # Pick the sorted second value or median split if continuous
        if len(unique_vals) > 2 and pd.api.types.is_numeric_dtype(y_raw):
            med = float(np.median(y_raw))
            y = (y_raw.values >= med).astype(int)
            target_names: Tuple[str, str] = (f"< {med:.2f}", f">= {med:.2f}")
        else:
            pos = sorted(unique_vals, key=lambda x: str(x))[-1]
            y = (y_raw.values == pos).astype(int)
            target_names = ("Class 0", f"{pos}")
    else:
        y = (y_raw.values == positive_label).astype(int)
        target_names = ("Negative (0)", f"Positive ({positive_label})")

    # Auto-detect feature types
    corr_raw = X_num.corr().abs().fillna(0.0)
    corr_arr = corr_raw.to_numpy(copy=True)
    np.fill_diagonal(corr_arr, 0.0)
    corr_matrix = pd.DataFrame(corr_arr, index=corr_raw.index, columns=corr_raw.columns)

    feature_types: Dict[str, str] = {}
    for col in X_num.columns:
        vals = X_num[col].values
        nunique = int(X_num[col].nunique())
        is_int_like = bool(np.allclose(vals, np.round(vals)))
        max_corr = float(corr_matrix[col].max()) if len(X_num.columns) > 1 else 0.0

        if nunique <= 2:
            feature_types[col] = "Binary"
        elif max_corr >= 0.80:
            feature_types[col] = "Correlated"
        elif is_int_like and nunique <= 30:
            feature_types[col] = "Discrete"
        elif abs(float(pd.Series(vals).skew())) >= 1.0:
            feature_types[col] = "Skewed"
        else:
            feature_types[col] = "Continuous"

    feature_descriptions = {
        col: f"Auto-profiled as {ftype} (std={X_num[col].std():.2f})"
        for col, ftype in feature_types.items()
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X_num.astype(float), y, test_size=0.25, random_state=seed, stratify=y
    )

    return DatasetBundle(
        key="custom_csv",
        name=dataset_name,
        description="User-uploaded tabular dataset with automatic feature-regime profiling.",
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train,
        y_test=y_test,
        feature_names=list(X_num.columns),
        feature_types=feature_types,
        feature_descriptions=feature_descriptions,
        target_names=target_names,
    )
