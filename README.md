# RetainIQ — Telco Customer Churn Prediction

[![CI](https://github.com/SouravCZ/churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/SouravCZ/churn-prediction/actions/workflows/ci.yml)

**RetainIQ** is an end-to-end telecom customer churn prediction and explainability web application built with scikit-learn, SHAP, and Flask. It outputs **sigmoid-calibrated churn probabilities**, **Low / Medium / High risk bands** driven by a cost-based decision threshold in `config.yaml`, and **per-customer top-5 SHAP feature attributions**.

> **Live Demo:** _[Add live Render deployment URL here]_

![RetainIQ Dashboard](docs/dashboard.png)

---

## Architecture

```
Raw CSV (7,043 rows)
   └─▶ src/clean.py         ─▶ data/cleaned_churn.csv (7,032 rows, numeric TotalCharges)
          └─▶ src/features.py  ─▶ 30 engineered + one-hot encoded features
                 ├─▶ src/evaluate.py  ─▶ 5-fold CV, imbalance, ablation, calibration, threshold, test
                 ├─▶ src/model.py     ─▶ models/churn_model.pkl (6.28 KB compressed CalibratedClassifierCV)
                 └─▶ src/shap_explain.py ─▶ models/shap_summary.png
                        └─▶ app/app.py + app/templates/index.html ─▶ / , /health , /predict
```

Key files:
- `config.yaml` — Model display metadata, illustrative cost/value/`save_rate` **ASSUMPTIONS**, decision threshold (`0.43`), and risk bands (`Low < 0.26`, `0.26 <= Medium < 0.43`, `High >= 0.43`).
- `src/clean.py` & `src/features.py` — Shared preprocessing and feature engineering used identically during training and `/predict` inference.
- `src/evaluate.py` — Leakage-free 5-fold stratified CV harness, imbalance comparison, feature ablation, calibration, threshold optimization, and held-out test evaluation.
- `app/app.py` — Flask server loading the compressed calibrated model once at startup, validating inputs, and serving `/`, `/health`, and `/predict`.
- `docs/MODEL_CARD.md` — Full model documentation, metrics, assumptions, and limitations.

---

## Setup

### 1. Runtime only (to serve the web app)
```bash
git clone https://github.com/SouravCZ/churn-prediction.git
cd churn-prediction
pip install -r requirements.txt
python app/app.py
```
The app will be available at `http://localhost:5000` (health check at `GET /health`).

### 2. Development & reproduction (includes training, SHAP, lint, tests)
```bash
pip install -r requirements-dev.txt
```

---

## Reproduce All Results

Run the full evaluation, training, and test suite from a fresh clone:

```bash
python src/model.py && python -c "from src.evaluate import run_cv_comparison, run_imbalance_comparison, run_feature_ablation, run_calibration, run_threshold_optimization, run_final_test; run_cv_comparison(); run_imbalance_comparison(); run_feature_ablation(); run_calibration(); run_threshold_optimization(); print(run_final_test())" && ruff check . && pytest -v
```

See `notebooks/02_modeling.ipynb` for an executed notebook reproducing the CV comparison and final test outputs.

---

## Visuals & Diagnostics

| Artifact | Description |
| :--- | :--- |
| `models/shap_summary.png` | Global SHAP beeswarm summary for the final model |
| `models/calibration.png` | Reliability curve (uncalibrated vs. sigmoid vs. isotonic; Brier difference is within CV noise) |
| `models/pr_curve.png` | Precision-recall curve with profit-optimal threshold (`0.43` at `save_rate=0.4`) |
| `models/profit_sensitivity.png` | Expected CV profit vs. threshold across `save_rate` (`0.2`, `0.4`, `0.6`) |
| `models/lift.png` | Cumulative gains / lift chart on the held-out test set |
