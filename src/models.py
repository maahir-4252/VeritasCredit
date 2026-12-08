"""Model training and standardized prediction wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.datasets import DatasetBundle


MODEL_CATALOG: Dict[str, str] = {
    "logistic": "Logistic Regression (Linear Smooth)",
    "random_forest": "Random Forest (Axis-Aligned Steps)",
    "gradient_boosting": "Gradient Boosting (Additive Trees)",
    "mlp": "MLP Neural Network (Smooth Nonlinear)",
}


@dataclass
class TrainedModelBundle:
    """Trained classifier paired with its feature scaler and evaluation metrics."""

    key: str
    name: str
    estimator: object
    scaler: StandardScaler
    uses_scaler: bool
    train_accuracy: float
    test_accuracy: float
    test_roc_auc: float
    feature_names: list[str]

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Transform input features into the representation expected by the estimator."""
        arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        if self.uses_scaler:
            return self.scaler.transform(arr)
        return arr

    def predict_proba_positive(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return P(y = 1 | x) for each row."""
        X_in = self.transform(X)
        return self.estimator.predict_proba(X_in)[:, 1]

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return binary class predictions {0, 1}."""
        return (self.predict_proba_positive(X) >= 0.5).astype(int)

    def predict_proba_2col(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return 2-column probability matrix [P(y=0), P(y=1)] for LIME/SHAP."""
        X_in = self.transform(X)
        return self.estimator.predict_proba(X_in)


def train_model(dataset: DatasetBundle, model_key: str, seed: int = 42) -> TrainedModelBundle:
    """Train a specified model family on a DatasetBundle."""
    if model_key not in MODEL_CATALOG:
        raise ValueError(f"Unknown model '{model_key}'. Choose from {list(MODEL_CATALOG.keys())}.")

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(dataset.X_train.values)
    X_te_scaled = scaler.transform(dataset.X_test.values)

    if model_key == "logistic":
        est = LogisticRegression(max_iter=1500, C=1.0, random_state=seed)
        uses_scaler = True
    elif model_key == "random_forest":
        est = RandomForestClassifier(
            n_estimators=160, max_depth=8, min_samples_leaf=4, random_state=seed, n_jobs=-1
        )
        uses_scaler = False
    elif model_key == "gradient_boosting":
        est = GradientBoostingClassifier(
            n_estimators=140, learning_rate=0.07, max_depth=3, random_state=seed
        )
        uses_scaler = False
    elif model_key == "mlp":
        est = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=0.01,
            max_iter=600,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=seed,
        )
        uses_scaler = True
    else:
        raise ValueError(model_key)

    X_fit = X_tr_scaled if uses_scaler else dataset.X_train.values
    X_eval = X_te_scaled if uses_scaler else dataset.X_test.values

    est.fit(X_fit, dataset.y_train)
    train_acc = float(accuracy_score(dataset.y_train, est.predict(X_fit)))
    probs = est.predict_proba(X_eval)[:, 1]
    preds = (probs >= 0.5).astype(int)
    test_acc = float(accuracy_score(dataset.y_test, preds))
    test_auc = float(roc_auc_score(dataset.y_test, probs))

    return TrainedModelBundle(
        key=model_key,
        name=MODEL_CATALOG[model_key],
        estimator=est,
        scaler=scaler,
        uses_scaler=uses_scaler,
        train_accuracy=train_acc,
        test_accuracy=test_acc,
        test_roc_auc=test_auc,
        feature_names=dataset.feature_names,
    )
