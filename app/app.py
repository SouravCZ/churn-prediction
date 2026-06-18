from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import shap
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from features import engineer_features, encode_features
from clean import clean_data

app = Flask(__name__)
CORS(app)

# Load model
model = joblib.load(os.path.join(os.path.dirname(__file__), '..', 'models', 'rf_model.pkl'))
explainer = shap.TreeExplainer(model)

# Load feature columns
featured_df = pd.read_csv(os.path.join(os.path.dirname(__file__), '..', 'data', 'featured_churn.csv'))
FEATURE_COLS = [col for col in featured_df.columns if col != 'Churn']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Convert to DataFrame
    df = pd.DataFrame([data])

    # Clean + engineer
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_features(df)

    # Align columns with training data
    df = df.reindex(columns=FEATURE_COLS, fill_value=0)

    # Predict
    churn_prob = model.predict_proba(df)[0][1]

    # SHAP
    shap_values = explainer.shap_values(df)
    sv = shap_values[0, :, 1]
    pairs = sorted(zip(FEATURE_COLS, sv), key=lambda x: abs(x[1]), reverse=True)
    top_reasons = [{'feature': f, 'shap_value': round(float(v), 4)} for f, v in pairs[:5]]

    return jsonify({
        'churn_probability': round(float(churn_prob), 4),
        'churn_risk': 'High' if churn_prob >= 0.5 else 'Low',
        'top_reasons': top_reasons
    })

if __name__ == '__main__':
    app.run(debug=True)