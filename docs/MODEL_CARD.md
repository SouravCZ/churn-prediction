# Model Card: RetainIQ Telco Churn Classifier

## 1. Model Details & Dataset Provenance
- **Model**: `CalibratedClassifierCV(estimator=RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=10, random_state=42), method="isotonic", cv=5)`
- **Serialized artifact**: `models/rf_model.pkl` (`3.12 MB` with `joblib` `compress=3`, reduced from `22.2 MB`)
- **Dataset**: Public IBM Telco Customer Churn sample dataset (`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`)
  - Raw rows: `7,043`
  - Cleaned rows: `7,032` (`11` rows with blank `TotalCharges` dropped)
  - Target distribution: `5,163` non-churn (`73.42%`), `1,869` churn (`26.58%`)
- **Data split**: `80%` stratified training (`5,625` rows) / `20%` held-out stratified test (`1,407` rows: `1,033` non-churn, `374` churn; `random_state=42`). The test set remained untouched until final evaluation.

---

## 2. Method & Design Choices

### 5-Fold Stratified CV Comparison (with SMOTE inside `imblearn` Pipeline, threshold = `0.50`)
Source: `models/cv_metrics.json`

| Model | ROC-AUC | PR-AUC | Brier Score | Churn F1 | Top-Decile Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Majority-class baseline | `0.5000 ± 0.0000` | `0.2658 ± 0.0000` | `0.2658 ± 0.0000` | `0.0000 ± 0.0000` | `0.1003 ± 0.0139` |
| Scaled Logistic Regression | `0.8489 ± 0.0059` | `0.6715 ± 0.0158` | `0.1602 ± 0.0034` | `0.6367 ± 0.0089` | `0.2896 ± 0.0058` |
| Tuned Random Forest (`max_depth=10, min_samples_leaf=10`) | `0.8471 ± 0.0076` | `0.6590 ± 0.0169` | `0.1404 ± 0.0029` | `0.6328 ± 0.0145` | `0.2809 ± 0.0092` |
| HistGradientBoostingClassifier | `0.8439 ± 0.0054` | `0.6564 ± 0.0136` | `0.1373 ± 0.0024` | `0.5970 ± 0.0172` | `0.2823 ± 0.0091` |

### Imbalance Strategy Comparison (5-Fold CV)
Source: `models/imbalance_metrics.json`

| Strategy | RF PR-AUC | RF Brier | LR PR-AUC | LR Brier |
| :--- | :---: | :---: | :---: | :---: |
| `none` (winner) | `0.6694 ± 0.0179` | `0.1341 ± 0.0025` | `0.6723 ± 0.0159` | `0.1335 ± 0.0025` |
| `class_weight="balanced"` | `0.6681 ± 0.0168` | `0.1535 ± 0.0028` | `0.6715 ± 0.0158` | `0.1615 ± 0.0034` |
| `SMOTE` | `0.6590 ± 0.0169` | `0.1404 ± 0.0029` | `0.6715 ± 0.0158` | `0.1602 ± 0.0034` |

No resampling/class weighting (`none`) achieved the highest CV PR-AUC and lowest Brier score, so double correction (`SMOTE` + `class_weight`) was removed.

### Feature Ablation (5-Fold CV, `none` imbalance)
Source: `models/ablation_metrics.json`

Comparing `30` features (with `tenure_group`, `charges_per_tenure`, `num_services`, `is_month_to_month`) vs. `23` features (without):
- **Random Forest**: ROC-AUC `0.8481` vs. `0.8469` (`+0.0012`), PR-AUC `0.6694` vs. `0.6677` (`+0.0017`), Brier `0.1341` vs. `0.1347` (`-0.0006`), Top-decile recall `0.2943` vs. `0.2890` (`+0.0053`). **Engineered features provide only marginal gains within 1 fold standard deviation for Random Forest.**
- **Logistic Regression**: PR-AUC improves from `0.6596` to `0.6723` (`+0.0127`), as linear models benefit more from explicit non-linear ratios and bins.

---

## 3. Probability Calibration & Threshold Assumptions

### Calibration (5-Fold CV)
Source: `models/calibration_metrics.json` and `models/calibration.png`
- Uncalibrated RF Brier: `0.1341 ± 0.0025`
- Sigmoid (Platt) Brier: `0.1354 ± 0.0022`
- **Isotonic Brier (chosen)**: `0.1344 ± 0.0029`

Isotonic calibration outperformed sigmoid calibration and was selected, though the uncalibrated regularized Random Forest was already similarly calibrated.

### Threshold Optimization (ASSUMPTIONS)
Source: `models/threshold_metrics.json` and `config.yaml`

The decision threshold (`0.17`) was chosen to maximize expected profit on 5-fold CV out-of-fold predictions under the following **ASSUMPTIONS** (illustrative parameters, not empirical facts):
- `retention_offer_cost`: `$50.00`
- `retained_customer_value`: `$300.00`
- Chosen threshold: `0.17` (CV precision `0.4651`, CV recall `0.8836`, CV F1 `0.6112 ± 0.0129`, expected CV profit `$254,850.00`)
- Risk bands in `config.yaml`: `Low < 0.17`, `0.17 <= Medium < 0.50`, `High >= 0.50`

---

## 4. Held-Out Test Set Results
Source: `models/test_metrics.json` and `models/lift.png` (`n_test = 1,407`, `threshold = 0.17`)

- **ROC-AUC**: `0.8385`
- **PR-AUC**: `0.6455`
- **Brier Score**: `0.1386`
- **Accuracy**: `0.6802`
- **Confusion Matrix**: `[[630, 403], [47, 327]]` (TN=`630`, FP=`403`, FN=`47`, TP=`327`)
- **Per-class metrics**:
  - `0` (No Churn, support `1,033`): Precision `0.9306`, Recall `0.6099`, F1 `0.7368`
  - `1` (Churn, support `374`): Precision `0.4479`, Recall `0.8743`, F1 `0.5924`
- **Ranking / Lift**:
  - Top `10%` of scored customers capture **`27.54%`** (`0.2754`) of all churners
  - Top `20%` of scored customers capture **`49.20%`** (`0.4920`) of all churners

---

## 5. Explicit Limitations
1. **Single public dataset**: Trained and evaluated solely on the static IBM Telco sample dataset (`7,032` rows); generalization to other telecom operators or time periods is untested.
2. **No temporal split**: The dataset has no timestamps, so evaluation uses a random stratified split rather than an out-of-time split.
3. **No real-world business validation**: `retention_offer_cost` (`$50`) and `retained_customer_value` (`$300`) are unvalidated assumptions, and the profit formula assumes 100% offer acceptance among true positives.
4. **SHAP is not causal**: SHAP attributions reflect feature associations with the model's predictions, not causal drivers of churn; UI action items are heuristic suggestions.
5. **Correlated features**: `tenure`, `TotalCharges`, and `charges_per_tenure` are strongly collinear, causing tree SHAP to split attribution across them rather than isolating a single feature's full effect.
