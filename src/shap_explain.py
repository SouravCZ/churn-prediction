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
Note on correlated features and SHAP attribution:
`tenure`, `TotalCharges` (~ tenure * MonthlyCharges), and `charges_per_tenure`
(`MonthlyCharges / (tenure + 1)`) are strongly correlated. In tree ensembles,
SHAP distributes credit across collinear features depending on which split
appears in each tree, which dilutes individual feature attributions and can
make any single feature's SHAP value look smaller than the joint tenure/spend
effect. SHAP values here reflect association with the uncalibrated RF log-odds/
probability margin, not causal effects.
"""


def _extract_class1_shap(explainer: shap.TreeExplainer, X: pd.DataFrame) -> np.ndarray:
    """Return 2D array (n_samples, n_features) of class-1 SHAP values."""
    values = explainer.shap_values(X)
    if isinstance(values, list):
        return np.asarray(values[1], dtype=float)
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def build_explainers(model) -> list[shap.TreeExplainer]:
    """Build TreeExplainers for a raw tree model or CalibratedClassifierCV."""
    if hasattr(model, "calibrated_classifiers_"):
        return [shap.TreeExplainer(cc.estimator) for cc in model.calibrated_classifiers_]
    return [shap.TreeExplainer(model)]


def compute_shap_values(explainers: list[shap.TreeExplainer], X: pd.DataFrame) -> np.ndarray:
    """Average class-1 SHAP values across base estimators."""
    stacked = [_extract_class1_shap(exp, X) for exp in explainers]
    return np.mean(stacked, axis=0)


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
    model = joblib.load(ROOT_DIR / "models" / "rf_model.pkl")
    X, _ = prepare_dataset(use_engineered=True)
    explainers = build_explainers(model)
    shap_values = compute_shap_values(explainers, X)

    out_path = ROOT_DIR / "models" / "shap_summary.png"
    plot_summary(shap_values, X, out_path)
    print(f"SHAP values shape: {shap_values.shape}")
    print(f"Summary plot saved to {out_path}")

    top_reasons = get_top_reasons(shap_values, list(X.columns), index=0)
    print("\nTop SHAP reasons for customer 0:")
    for feature, value in top_reasons:
        direction = "increases" if value > 0 else "decreases"
        print(f"  {feature}: {value:.4f} ({direction} churn risk)")
