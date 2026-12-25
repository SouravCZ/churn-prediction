import json
from pathlib import Path
import sys

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from evaluate import get_train_test_split


def build_final_model() -> CalibratedClassifierCV:
    """Build the final isotonic-calibrated regularized Random Forest model."""
    base_rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1,
    )
    return CalibratedClassifierCV(estimator=base_rf, method="isotonic", cv=5)


def train_and_save(compress: int = 3) -> Path:
    """Train the final calibrated model on the 80% training split and save it."""
    X_train, _, y_train, _ = get_train_test_split(use_engineered=True)
    model = build_final_model()
    model.fit(X_train, y_train)

    model_path = ROOT_DIR / "models" / "rf_model.pkl"
    joblib.dump(model, model_path, compress=compress)

    cols_path = ROOT_DIR / "models" / "feature_cols.json"
    cols_path.write_text(
        json.dumps(list(X_train.columns), indent=2), encoding="utf-8"
    )
    return model_path


if __name__ == "__main__":
    path = train_and_save(compress=3)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Saved calibrated model to {path} ({size_mb:.2f} MB)")
