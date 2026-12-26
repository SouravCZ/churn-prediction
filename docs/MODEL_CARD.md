# Model Card: RetainIQ Telco Churn Classifier

## 1. Model Details & Dataset Provenance
- **Final Model**: `CalibratedClassifierCV(estimator=Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]), method="sigmoid", cv=5)`
- **Serialized artifact**: `models/churn_model.pkl` (`6.28 KB` with `joblib` `compress=3`)
- **Dataset**: **IBM sample data** — public IBM Telco Customer Churn sample dataset (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`)
  - Raw rows: `7,043`
  - Cleaned rows: `7,032` (`11` rows with blank `TotalCharges` dropped)
  - Target distribution: `5,163` non-churn (`73.42%`), `1,869` churn (`26.58%`)
- **Data split**: `80%` stratified training (`5,625` rows) / `20%` held-out stratified test (`1,407` rows: `1,033` non-churn, `374` churn; `random_state=42`). Model family, imbalance strategy, and decision threshold were selected exclusively via 5-fold CV on the `80%` training split; the held-out test set is used for final reporting (it was also evaluated for an earlier Random Forest candidate version before switching to Logistic Regression).

---

## 2. Method & Model Selection

### 5-Fold Stratified CV Comparison (`none` imbalance strategy, threshold = `0.50`)
Source: `models/cv_metrics.json`

| Model | ROC-AUC | PR-AUC | Brier Score | Churn F1 | Top-Decile Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Majority-class baseline | `0.5000 ± 0.0000` | `0.2658 ± 0.0000` | `0.2658 ± 0.0000` | `0.0000 ± 0.0000` | `0.1003 ± 0.0139` |
| **Scaled Logistic Regression (selected)** | **`0.8496 ± 0.0050`** | **`0.6723 ± 0.0159`** | **`0.1335 ± 0.0025`** | **`0.5895 ± 0.0108`** | `0.2896 ± 0.0078` |
| Tuned Random Forest (`max_depth=12, min_samples_leaf=10`) | `0.8481 ± 0.0060` | `0.6695 ± 0.0147` | `0.1341 ± 0.0022` | `0.5753 ± 0.0174` | `0.2957 ± 0.0091` |
| HistGradientBoostingClassifier | `0.8458 ± 0.0049` | `0.6617 ± 0.0091` | `0.1353 ± 0.0017` | `0.5793 ± 0.0139` | `0.2916 ± 0.0058` |

Scaled Logistic Regression was selected as the final model because it achieved the highest CV PR-AUC (`0.6723`) and lowest CV Brier score (`0.1335`), outperforming Tuned Random Forest (`0.6695` PR-AUC, `0.1341` Brier) while remaining a simpler, `6.28 KB` linear model.

### Imbalance Strategy Comparison (5-Fold CV)
Source: `models/imbalance_metrics.json`

| Strategy | LR PR-AUC | LR Brier | RF PR-AUC | RF Brier |
| :--- | :---: | :---: | :---: | :---: |
| `none` (winner) | `0.6723 ± 0.0159` | `0.1335 ± 0.0025` | `0.6694 ± 0.0179` | `0.1341 ± 0.0025` |
| `class_weight="balanced"` | `0.6715 ± 0.0158` | `0.1615 ± 0.0034` | `0.6681 ± 0.0168` | `0.1535 ± 0.0028` |
| `SMOTE` | `0.6715 ± 0.0158` | `0.1602 ± 0.0034` | `0.6590 ± 0.0169` | `0.1404 ± 0.0029` |

No resampling/class weighting (`none`) achieved the highest CV PR-AUC and lowest Brier score, so double correction (`SMOTE` + `class_weight`) was removed.

### Feature Ablation (5-Fold CV, `none` imbalance)
Source: `models/ablation_metrics.json`

Comparing `30` features (with `tenure_group`, `charges_per_tenure`, `num_services`, `is_month_to_month`) vs. `23` features (without):
- **Logistic Regression**: PR-AUC `0.6723 ± 0.0159` vs. `0.6596 ± 0.0117` (`+0.0127`, within 1 CV std), ROC-AUC `0.8496` vs. `0.8460` (`+0.0036`), Brier `0.1335` vs. `0.1353` (`-0.0018`).
- **Random Forest**: PR-AUC `0.6694 ± 0.0179` vs. `0.6677 ± 0.0162` (`+0.0017`), ROC-AUC `0.8481` vs. `0.8469` (`+0.0012`), Brier `0.1341` vs. `0.1347` (`-0.0006`).
- **Conclusion**: **No material gain** — all improvements from the engineered features fall within one CV standard deviation.

---

## 3. Held-Out Test Set Results (Lead: Lift & Ranking)
Source: `models/test_metrics.json` and `models/lift.png` (`n_test = 1,407`, `threshold = 0.43`)

- **Lift & Churn Capture**:
  - Top `10%` of scored customers capture **`28.61%`** (`0.2861`) of all churners (`2.86x` lift over random).
  - Top `20%` of scored customers capture **`49.47%`** (`0.4947`) of all churners (`2.47x` lift over random).
- **Discrimination & Calibration**:
  - **PR-AUC**: `0.6551`
  - **ROC-AUC**: `0.8372`
  - **Brier Score**: `0.1385`
- **Classification at `threshold = 0.43`**:
  - **Accuracy**: `0.7939`
  - **Confusion Matrix**: `[[881, 152], [138, 236]]` (TN=`881`, FP=`152`, FN=`138`, TP=`236`)
  - **Class `0` (No Churn, support `1,033`)**: Precision `0.8646`, Recall `0.8529`, F1 `0.8587`
  - **Class `1` (Churn, support `374`)**: Precision `0.6082`, Recall `0.6310`, F1 `0.6194`

---

## 4. Calibration & Explainability
Source: `models/calibration_metrics.json` and `models/calibration.png`

- **5-Fold CV Brier Score**:
  - Uncalibrated Logistic Regression: `0.1335 ± 0.0025`
  - **Sigmoid (Platt) calibration**: `0.1334 ± 0.0024`
  - Isotonic calibration: `0.1335 ± 0.0027`
- The difference between sigmoid calibration (`0.1334 ± 0.0024`) and uncalibrated Logistic Regression (`0.1335 ± 0.0025`) is within 5-fold CV noise (not a meaningful Brier improvement); the `CalibratedClassifierCV(method="sigmoid", cv=5)` wrapper is retained as a lightweight post-hoc probability layer.
- **SHAP Explainability**: `shap.LinearExplainer` explains the **base Logistic Regression model** in log-odds space (averaged across the calibrated folds' base estimators), prior to the sigmoid calibration wrapper.

---

## 5. Threshold & Save-Rate Sensitivity (ASSUMPTIONS)
Source: `models/threshold_metrics.json`, `models/profit_sensitivity.png`, and `config.yaml`

The decision threshold is selected on 5-fold CV out-of-fold predictions using illustrative **ASSUMPTIONS** (not empirical facts):
- `retention_offer_cost`: `$50.00`
- `retained_customer_value`: `$300.00`
- `save_rate` (default in `config.yaml`): `0.40`
- Formula: `expected_profit = TP * (save_rate * retained_customer_value - offer_cost) - FP * offer_cost`

| `save_rate` (Assumption) | Chosen Threshold | Contact Rate (% Flagged) | Expected CV Profit |
| :---: | :---: | :---: | :---: |
| `0.2` | `0.77` | `4.57%` (`0.0457`) | `$530.00` |
| `0.4` (default) | `0.43` | `25.90%` (`0.2590`) | `$37,070.00` |
| `0.6` | `0.26` | `41.24%` (`0.4124`) | `$101,980.00` |

Risk bands in `config.yaml`: `Low < 0.26`, `0.26 <= Medium < 0.43`, `High >= 0.43`.

---

## 6. Explicit Limitations
1. **Single public IBM sample dataset**: Trained and evaluated solely on the static IBM Telco sample dataset (`7,032` rows); generalization to other operators or time periods is untested.
2. **No temporal split**: The dataset has no timestamps, so evaluation uses a random stratified split rather than an out-of-time split.
3. **No real-world business validation**: `retention_offer_cost` (`$50`), `retained_customer_value` (`$300`), and `save_rate` (`0.2–0.6`) are unvalidated assumptions.
4. **SHAP is not causal**: SHAP attributions reflect linear log-odds associations in the base model, not causal drivers of churn; UI action items are heuristic suggestions.
5. **Correlated features**: `tenure`, `TotalCharges`, and `charges_per_tenure` are strongly collinear, causing linear regression weights and SHAP values to split across them rather than isolating a single feature's full effect.
