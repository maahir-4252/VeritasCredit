"""Unified SHAP and LIME explainer interfaces for attribution stability testing."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.datasets import DatasetBundle
from src.models import TrainedModelBundle


EXPLAINER_CATALOG: Dict[str, str] = {
    "shap": "SHAP (Exact/Tree/Kernel Shapley Values)",
    "lime": "LIME (Local Linear Surrogate w/ Kernel Sampling)",
}


def _extract_positive_class_shap(values, n_samples: int, n_features: int) -> np.ndarray:
    """Normalize SHAP output formats across SHAP versions and model types to (n_samples, n_features)."""
    if isinstance(values, list):
        # Binary list [class_0_arr, class_1_arr]
        arr = np.asarray(values[-1], dtype=float)
    else:
        arr = np.asarray(values, dtype=float)

    if arr.ndim == 3:
        # Shape (n_samples, n_features, n_classes)
        arr = arr[:, :, -1]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)

    if arr.shape != (n_samples, n_features):
        arr = arr.reshape(n_samples, n_features)
    return arr


class UnifiedExplainer:
    """Computes feature attribution vectors for SHAP or LIME on a trained model."""

    def __init__(
        self,
        dataset: DatasetBundle,
        model_bundle: TrainedModelBundle,
        explainer_key: str,
        seed: int = 42,
        background_size: int = 60,
        lime_num_samples: int = 800,
        shap_nsamples: int = 120,
    ) -> None:
        self.dataset = dataset
        self.model = model_bundle
        self.explainer_key = explainer_key
        self.seed = seed
        self.lime_num_samples = lime_num_samples
        self.shap_nsamples = shap_nsamples
        self.n_features = len(dataset.feature_names)

        # Representative background set
        rng = np.random.default_rng(seed)
        n_bg = min(background_size, len(dataset.X_train))
        bg_idx = rng.choice(len(dataset.X_train), size=n_bg, replace=False)
        self.bg_df = dataset.X_train.iloc[bg_idx].copy()

        if explainer_key == "shap":
            self._init_shap()
        elif explainer_key == "lime":
            self._init_lime(seed=seed)
        else:
            raise ValueError(f"Unknown explainer '{explainer_key}'.")

    def _init_shap(self) -> None:
        mkey = self.model.key
        if mkey == "logistic":
            bg_in = self.model.transform(self.bg_df)
            self._shap_mode = "linear"
            self._shap_explainer = shap.LinearExplainer(self.model.estimator, bg_in)
        elif mkey in ("random_forest", "gradient_boosting"):
            self._shap_mode = "tree"
            self._shap_explainer = shap.TreeExplainer(self.model.estimator)
        else:
            # MLP or general black-box -> KernelExplainer on probability of positive class
            bg_summary = shap.kmeans(self.bg_df.values, min(25, len(self.bg_df)))
            self._shap_mode = "kernel"
            self._shap_explainer = shap.KernelExplainer(
                lambda x: self.model.predict_proba_positive(x),
                bg_summary,
            )

    def _init_lime(self, seed: int) -> None:
        cat_indices: List[int] = [
            i
            for i, col in enumerate(self.dataset.feature_names)
            if self.dataset.feature_types.get(col) == "Binary"
        ]
        self._lime_explainer = LimeTabularExplainer(
            training_data=self.dataset.X_train.values,
            feature_names=self.dataset.feature_names,
            class_names=list(self.dataset.target_names),
            categorical_features=cat_indices if cat_indices else None,
            mode="classification",
            discretize_continuous=True,
            random_state=seed,
        )

    def explain_batch(
        self,
        X: pd.DataFrame,
        seed: int | None = None,
    ) -> np.ndarray:
        """Return attribution matrix of shape (len(X), n_features) for positive class."""
        if len(X) == 0:
            return np.zeros((0, self.n_features), dtype=float)

        if self.explainer_key == "shap":
            if self._shap_mode in ("linear", "tree"):
                X_in = self.model.transform(X)
                vals = self._shap_explainer.shap_values(X_in)
                return _extract_positive_class_shap(vals, len(X), self.n_features)
            else:
                # KernelExplainer takes original feature space (predict_proba_positive scales internally)
                vals = self._shap_explainer.shap_values(
                    X.values, nsamples=self.shap_nsamples, silent=True
                )
                return _extract_positive_class_shap(vals, len(X), self.n_features)

        # LIME
        if seed is not None and seed != self.seed:
            self._init_lime(seed=seed)
            self.seed = seed

        attrs = np.zeros((len(X), self.n_features), dtype=float)
        arr = X.values
        for i in range(len(arr)):
            exp = self._lime_explainer.explain_instance(
                data_row=arr[i],
                predict_fn=lambda data: self.model.predict_proba_2col(data),
                num_features=self.n_features,
                num_samples=self.lime_num_samples,
                labels=(1,),
            )
            label_key = 1 if 1 in exp.local_exp else list(exp.local_exp.keys())[0]
            for feat_idx, weight in exp.local_exp[label_key]:
                attrs[i, int(feat_idx)] = float(weight)
        return attrs
