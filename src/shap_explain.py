import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from evaluate import prepare_dataset

"""
Note on calibration and correlated features:
1. Calibration wrapper: `models/churn_model.pkl` wraps scaled Logistic Regression
   in `CalibratedClassifierCV(method="sigmoid", cv=5)`. SHAP (`LinearExplainer`)
   explains the base Logistic Regression model in log-odds space (averaged across
   the calibrated folds' base estimators), prior to the sigmoid calibration layer.
2. Correlated features: `tenure`, `TotalCharges` (~ tenure * MonthlyCharges), and
   `charges_per_tenure` (`MonthlyCharges / (tenure + 1)`) are strongly correlated.
   In linear models, collinearity splits regression weights across correlated
   predictors, so individual SHAP values reflect association in log-odds space
   and should not be interpreted as independent causal effects.
"""


def _get_base_pipelines(model) -> list:
    if hasattr(model, "calibrated_classifiers_"):
        return [cc.estimator for cc in model.calibrated_classifiers_]
    return [model]


def compute_shap_values(model, background_scaled: np.ndarray, X: pd.DataFrame) -> np.ndarray:
    """Compute base-model SHAP values in log-odds space (averaged across CV folds)."""
    fold_shap = []
    for pipe in _get_base_pipelines(model):
        explainer = shap.LinearExplainer(pipe.named_steps["clf"], background_scaled)
        X_scaled = pipe.named_steps["scaler"].transform(X)
        fold_shap.append(np.asarray(explainer.shap_values(X_scaled), dtype=float))
    return np.mean(fold_shap, axis=0)


def plot_summary(shap_values: np.ndarray, X: pd.DataFrame, out_path: Path) -> None:
    """Save global SHAP beeswarm summary plot."""
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def get_top_reasons(
    shap_values: np.ndarray, feature_names: list[str], index: int = 0, top_n: int = 5
) -> list[tuple[str, float]]:
    """Return top N features by absolute SHAP value for a single customer."""
    sv = shap_values[index]
    pairs = sorted(zip(feature_names, sv), key=lambda x: abs(x[1]), reverse=True)
    return [(feat, float(val)) for feat, val in pairs[:top_n]]


if __name__ == "__main__":
    model = joblib.load(ROOT_DIR / "models" / "churn_model.pkl")
    background_scaled = np.load(ROOT_DIR / "models" / "shap_background.npy")
    X, _ = prepare_dataset(use_engineered=True)

    shap_values = compute_shap_values(model, background_scaled, X)

    out_path = ROOT_DIR / "models" / "shap_summary.png"
    plot_summary(shap_values, X, out_path)
    print(f"SHAP values shape: {shap_values.shape}")
    print(f"Summary plot saved to {out_path}")

    top_reasons = get_top_reasons(shap_values, list(X.columns), index=0)
    print("\nTop SHAP reasons for customer 0:")
    for feature, value in top_reasons:
        direction = "increases" if value > 0 else "decreases"
        print(f"  {feature}: {value:.4f} ({direction} churn risk)")
