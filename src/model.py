import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from evaluate import get_train_test_split


def build_final_model() -> Pipeline:
    """Build the final scaled Logistic Regression model."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def train_and_save(compress: int = 3) -> Path:
    """Train the final model on the 80% training split and save artifacts."""
    X_train, _, y_train, _ = get_train_test_split(use_engineered=True)
    model = build_final_model()
    model.fit(X_train, y_train)

    model_path = ROOT_DIR / "models" / "churn_model.pkl"
    joblib.dump(model, model_path, compress=compress)

    # Save scaled training background for shap.LinearExplainer at inference
    X_train_scaled = model.named_steps["scaler"].transform(X_train)
    np.save(ROOT_DIR / "models" / "shap_background.npy", X_train_scaled)

    cols_path = ROOT_DIR / "models" / "feature_cols.json"
    cols_path.write_text(
        json.dumps(list(X_train.columns), indent=2), encoding="utf-8"
    )
    return model_path


if __name__ == "__main__":
    path = train_and_save(compress=3)
    size_kb = path.stat().st_size / 1024
    print(f"Saved model to {path} ({size_kb:.2f} KB)")
