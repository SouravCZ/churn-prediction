from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import shap
import yaml
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from clean import clean_data
from features import encode_features, engineer_features

app = Flask(__name__)
CORS(app)

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as config_file:
    CONFIG = yaml.safe_load(config_file)

model = joblib.load(ROOT_DIR / "models" / "rf_model.pkl")
explainer = shap.TreeExplainer(model)
featured_df = pd.read_csv(ROOT_DIR / "data" / "featured_churn.csv")
FEATURE_COLS = [column for column in featured_df.columns if column != "Churn"]


def get_shap_values(features):
    """Return class-1 SHAP values across SHAP's supported output formats."""
    values = explainer.shap_values(features)
    if isinstance(values, list):
        return np.asarray(values[1])[0]

    values = np.asarray(values)
    if values.ndim == 3:
        return values[0, :, 1]
    return values[0]


@app.get("/")
def index():
    model_cfg = CONFIG.get("model", {})
    return render_template(
        "index.html",
        model_display_name=model_cfg.get("display_name", "Churn model"),
        model_detail=model_cfg.get("detail", "5 SHAP drivers"),
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Request body must be a JSON customer object."), 400

    required_fields = {
        "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "gender",
        "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    }
    missing = sorted(required_fields - payload.keys())
    if missing:
        return jsonify(error="Missing required customer fields.", fields=missing), 400

    try:
        customer = pd.DataFrame([payload])
        customer = clean_data(customer)
        if customer.empty:
            raise ValueError("TotalCharges must be a valid number.")
        customer = engineer_features(customer)
        customer = encode_features(customer).reindex(columns=FEATURE_COLS, fill_value=0)
        customer = customer.astype(float)

        churn_probability = float(model.predict_proba(customer)[0][1])
        shap_values = get_shap_values(customer)
    except (KeyError, TypeError, ValueError) as error:
        return jsonify(error=str(error)), 400

    ranked = sorted(zip(FEATURE_COLS, shap_values), key=lambda item: abs(item[1]), reverse=True)
    top_reasons = [
        {"feature": feature, "shap_value": round(float(value), 4)}
        for feature, value in ranked[:5]
    ]

    return jsonify(
        churn_probability=round(churn_probability, 4),
        churn_risk="High" if churn_probability >= 0.5 else "Low",
        top_reasons=top_reasons,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
