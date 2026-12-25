import json
import math
from pathlib import Path
import sys

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import shap
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from clean import clean_data
from features import encode_features, engineer_features

app = Flask(__name__)
CORS(app)

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as config_file:
    CONFIG = yaml.safe_load(config_file)

THRESHOLD_CFG = CONFIG.get("threshold", {})
DECISION_THRESHOLD = float(THRESHOLD_CFG.get("decision_threshold", 0.5))
RISK_BANDS = THRESHOLD_CFG.get("risk_bands", {"low_max": 0.17, "high_min": 0.5})
LOW_MAX = float(RISK_BANDS.get("low_max", DECISION_THRESHOLD))
HIGH_MIN = float(RISK_BANDS.get("high_min", 0.5))

model = joblib.load(ROOT_DIR / "models" / "rf_model.pkl")
if hasattr(model, "calibrated_classifiers_"):
    EXPLAINERS = [shap.TreeExplainer(cc.estimator) for cc in model.calibrated_classifiers_]
else:
    EXPLAINERS = [shap.TreeExplainer(model)]

FEATURE_COLS = json.loads(
    (ROOT_DIR / "models" / "feature_cols.json").read_text(encoding="utf-8")
)

ALLOWED_CATEGORIES = {
    "gender": {"Female", "Male"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"Fiber optic", "DSL", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
}

REQUIRED_FIELDS = {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"} | set(
    ALLOWED_CATEGORIES.keys()
)


def _extract_class1_shap(explainer: shap.TreeExplainer, features: pd.DataFrame) -> np.ndarray:
    """Return 1D class-1 SHAP values for a single-row DataFrame."""
    values = explainer.shap_values(features)
    if isinstance(values, list):
        return np.asarray(values[1], dtype=float)[0]
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 3:
        return arr[0, :, 1]
    return arr[0]


def get_shap_values(features: pd.DataFrame) -> np.ndarray:
    """Average class-1 SHAP values across base estimators for a single row."""
    return np.mean([_extract_class1_shap(exp, features) for exp in EXPLAINERS], axis=0)


def classify_risk_band(probability: float) -> str:
    """Map calibrated probability to Low / Medium / High risk band from config."""
    if probability < LOW_MAX:
        return "Low"
    if probability < HIGH_MIN:
        return "Medium"
    return "High"


def validate_payload(payload: dict) -> str | None:
    """Validate customer payload types, numeric bounds, and allowed categories."""
    missing = sorted(REQUIRED_FIELDS - payload.keys())
    if missing:
        return f"Missing required customer fields: {', '.join(missing)}"

    # Numeric checks
    try:
        senior = int(payload["SeniorCitizen"])
        if isinstance(payload["SeniorCitizen"], bool) or senior not in (0, 1):
            return "SeniorCitizen must be 0 or 1."
    except (TypeError, ValueError):
        return "SeniorCitizen must be 0 or 1."

    try:
        tenure = float(payload["tenure"])
        if not math.isfinite(tenure) or tenure < 0 or tenure > 72:
            return "tenure must be a number between 0 and 72."
    except (TypeError, ValueError):
        return "tenure must be a number between 0 and 72."

    for charge_field in ("MonthlyCharges", "TotalCharges"):
        try:
            val = float(payload[charge_field])
            if not math.isfinite(val) or val < 0:
                return f"{charge_field} must be a non-negative number."
        except (TypeError, ValueError):
            return f"{charge_field} must be a non-negative number."

    # Categorical checks
    for field, allowed in ALLOWED_CATEGORIES.items():
        val = payload.get(field)
        if val not in allowed:
            return f"Invalid value for {field}: {val!r}. Allowed: {sorted(allowed)}"

    return None


@app.get("/")
def index():
    model_cfg = CONFIG.get("model", {})
    return render_template(
        "index.html",
        model_display_name=model_cfg.get("display_name", "Churn model"),
        model_detail=model_cfg.get("detail", "5 SHAP drivers"),
        decision_threshold=DECISION_THRESHOLD,
    )


@app.get("/health")
def health():
    return jsonify(
        status="ok",
        model_loaded=model is not None,
        threshold=DECISION_THRESHOLD,
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Request body must be a JSON customer object."), 400

    validation_error = validate_payload(payload)
    if validation_error:
        return jsonify(error=validation_error), 400

    try:
        customer = pd.DataFrame([payload])
        customer = clean_data(customer)
        if customer.empty:
            raise ValueError("TotalCharges must be a valid non-negative number.")
        customer = engineer_features(customer)
        customer = encode_features(customer).reindex(columns=FEATURE_COLS, fill_value=0)
        customer = customer.astype(float)

        churn_probability = float(model.predict_proba(customer)[0][1])
        shap_values = get_shap_values(customer)
    except (KeyError, TypeError, ValueError) as error:
        return jsonify(error=str(error)), 400

    ranked = sorted(
        zip(FEATURE_COLS, shap_values), key=lambda item: abs(item[1]), reverse=True
    )
    top_reasons = [
        {"feature": feature, "shap_value": round(float(value), 4)}
        for feature, value in ranked[:5]
    ]

    return jsonify(
        churn_probability=round(churn_probability, 4),
        churn_risk=classify_risk_band(churn_probability),
        churn_predicted=bool(churn_probability >= DECISION_THRESHOLD),
        decision_threshold=DECISION_THRESHOLD,
        risk_bands={"low_max": LOW_MAX, "high_min": HIGH_MIN},
        top_reasons=top_reasons,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
