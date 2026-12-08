# Explainability Under Pressure — Trustworthy AI Research Project

An empirical, experiment-driven **Trustworthy AI** research project and interactive **Streamlit** laboratory investigating whether **SHAP** and **LIME** explanations remain reliable when input features experience realistic pressure.

## Research Questions

1. **RQ1 — Perturbation Strength ($\sigma$)**: How rapidly do attribution rankings, cosine similarity, and attribution signs degrade as input noise increases ($\sigma \in [0.02, 0.50]$), especially when the **model prediction stays identical** ($\hat{y}(x') = \hat{y}(x)$)?
2. **RQ2 — Model Architecture & Boundary Geometry**: Does explanation stability differ across **Logistic Regression** (linear smooth), **Random Forest** (axis-aligned piecewise step boundaries), **Gradient Boosting** (additive trees), and **MLP Neural Networks** (smooth nonlinear surfaces)?
3. **RQ3 — Explainer Comparison & Stochasticity**: How does deterministic/exact **SHAP** compare against stochastic **LIME**—both under input pressure and under **zero pressure** ($\sigma = 0.0$, varying random seeds)?
4. **RQ4 — Feature-Type Sensitivity**: Do **Continuous**, **Skewed**, **Discrete**, **Binary**, and **Correlated** features exhibit different levels of attribution instability and sign-flip risk?

## Project Structure

- `app.py` — Multi-tab Streamlit research dashboard & live interactive perturbation demo
- `src/datasets.py` — 3 benchmark datasets (`credit_risk`, `breast_cancer`, `diabetes_risk`) with feature-type annotations
- `src/models.py` — Standardized training & inference wrappers for 4 classifier families
- `src/explainers.py` — Unified SHAP (`LinearExplainer`, `TreeExplainer`, `KernelExplainer`) & LIME (`LimeTabularExplainer`) interface
- `src/perturbations.py` — Type-aware, Gaussian, and Prediction-Preserving perturbation engine
- `src/metrics.py` — Cosine similarity, Spearman $\rho$, Kendall $\tau$, Top-$k$ Jaccard, Relative $L_2$ Shift, Sign-Flip Rate, Local Lipschitz estimate
- `src/plots.py` — Publication-quality Matplotlib & Seaborn visualizations
- `src/benchmark.py` — Reproducible CLI benchmark generating CSVs, summary JSON, and PNG figures
- `tests/test_core.py` — Automated pytest suite

## How to Run

```powershell
# Activate environment & launch Streamlit dashboard
.\.venv\Scripts\streamlit.exe run app.py

# Re-run full benchmark & regenerate figures
.\.venv\Scripts\python.exe -m src.benchmark

# Run unit tests
.\.venv\Scripts\python.exe -m pytest tests/test_core.py -v
```
