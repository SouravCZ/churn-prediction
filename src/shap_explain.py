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
(`MonthlyCharges / (tenure + 1)`) are strongly correlated. In linear models,
collinearity splits regression weights across correlated predictors (and can
even flip individual signs depending on regularization), so individual SHAP
values from `shap.LinearExplainer` reflect association in log-odds space and
should not be interpreted as independent causal effects.
"""


def build_explainer(model, background_scaled: np.ndarray) -> shap.LinearExplainer:
    """Build a LinearExplainer for the logistic regression classifier."""
    clf = model.named_steps["clf"]
    return shap.LinearExplainer(clf, background_scaled)


def compute_shap_values(
    explainer: shap.LinearExplainer, model, X: pd.DataFrame
) -> np.ndarray:
    """Compute SHAP values in log-odds space for scaled features."""
    X_scaled = model.named_steps["scaler"].transform(X)
    values = explainer.shap_values(X_scaled)
    return np.asarray(values, dtype=float)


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

    explainer = build_explainer(model, background_scaled)
    shap_values = compute_shap_values(explainer, model, X)

    out_path = ROOT_DIR / "models" / "shap_summary.png"
    plot_summary(shap_values, X, out_path)
    print(f"SHAP values shape: {shap_values.shape}")
    print(f"Summary plot saved to {out_path}")

    top_reasons = get_top_reasons(shap_values, list(X.columns), index=0)
    print("\nTop SHAP reasons for customer 0:")
    for feature, value in top_reasons:
        direction = "increases" if value > 0 else "decreases"
        print(f"  {feature}: {value:.4f} ({direction} churn risk)")
