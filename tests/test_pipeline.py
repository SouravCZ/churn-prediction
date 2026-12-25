import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from app.app import app
from clean import clean_data, load_data
from features import encode_features, engineer_features

VALID_PAYLOAD = {
    "SeniorCitizen": 0,
    "tenure": 12,
    "MonthlyCharges": 75.0,
    "TotalCharges": 900.0,
    "gender": "Female",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}


def test_clean_data_drops_blank_total_charges_and_matches_row_count():
    raw = load_data(ROOT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    assert len(raw) == 7043
    cleaned = clean_data(raw)
    assert len(cleaned) == 7032
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert "customerID" not in cleaned.columns
    assert set(cleaned["Churn"].unique()) == {0, 1}


def test_features_tenure_zero_and_matches_saved_feature_cols():
    df_zero = pd.DataFrame([VALID_PAYLOAD | {"tenure": 0, "TotalCharges": 0.0}])
    engineered = engineer_features(df_zero)
    assert str(engineered["tenure_group"].iloc[0]) == "0-1yr"

    cleaned = pd.read_csv(ROOT_DIR / "data" / "cleaned_churn.csv")
    full_feat = encode_features(engineer_features(cleaned))
    feature_cols = [c for c in full_feat.columns if c != "Churn"]
    saved_cols = json.loads(
        (ROOT_DIR / "models" / "feature_cols.json").read_text(encoding="utf-8")
    )
    assert feature_cols == saved_cols


def test_model_loads_and_probabilities_in_unit_interval():
    model = joblib.load(ROOT_DIR / "models" / "churn_model.pkl")
    saved_cols = json.loads(
        (ROOT_DIR / "models" / "feature_cols.json").read_text(encoding="utf-8")
    )
    sample = encode_features(engineer_features(pd.DataFrame([VALID_PAYLOAD]))).reindex(
        columns=saved_cols, fill_value=0
    )
    probs = model.predict_proba(sample.astype(float))
    assert probs.shape == (1, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.isclose(probs.sum(), 1.0)


def test_app_health_and_index():
    client = app.test_client()
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json["status"] == "ok"
    assert health_res.json["model_loaded"] is True

    index_res = client.get("/")
    assert index_res.status_code == 200


def test_predict_valid_and_invalid_inputs():
    client = app.test_client()

    # Valid request (including tenure=0)
    res_ok = client.post("/predict", json=VALID_PAYLOAD | {"tenure": 0, "TotalCharges": 0.0})
    assert res_ok.status_code == 200
    body = res_ok.json
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_risk"] in {"Low", "Medium", "High"}
    assert len(body["top_reasons"]) == 5

    # Missing field -> 400
    missing = dict(VALID_PAYLOAD)
    missing.pop("Contract")
    assert client.post("/predict", json=missing).status_code == 400

    # Invalid numeric bounds -> 400
    assert client.post("/predict", json=VALID_PAYLOAD | {"tenure": -1}).status_code == 400
    assert client.post("/predict", json=VALID_PAYLOAD | {"tenure": 73}).status_code == 400
    assert client.post("/predict", json=VALID_PAYLOAD | {"MonthlyCharges": -5}).status_code == 400
    assert client.post("/predict", json=VALID_PAYLOAD | {"SeniorCitizen": 2}).status_code == 400

    # Invalid categorical value -> 400
    assert client.post("/predict", json=VALID_PAYLOAD | {"Contract": "Weekly"}).status_code == 400
