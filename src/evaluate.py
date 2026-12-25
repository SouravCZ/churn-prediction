import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from features import encode_features, engineer_features

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5


def prepare_dataset(use_engineered: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Load cleaned data and optionally apply engineered features before encoding."""
    df = pd.read_csv(ROOT_DIR / "data" / "cleaned_churn.csv")
    if use_engineered:
        df = engineer_features(df)
    df = encode_features(df)
    X = df.drop(columns=["Churn"]).astype(float)
    y = df["Churn"].astype(int)
    return X, y


def get_train_test_split(
    use_engineered: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return the fixed 80/20 stratified train/test split."""
    X, y = prepare_dataset(use_engineered=use_engineered)
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def recall_at_top_decile(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Share of actual positives captured in the top 10% highest-scored samples."""
    total_positives = int(np.sum(y_true))
    if total_positives == 0:
        return 0.0
    n_top = max(1, int(np.ceil(0.10 * len(y_true))))
    top_indices = np.argsort(y_prob)[::-1][:n_top]
    return float(np.sum(y_true[top_indices]) / total_positives)


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Compute all required binary classification and ranking metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "top_decile_recall": recall_at_top_decile(y_true, y_prob),
    }


def evaluate_cv(
    estimator_fn,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    threshold: float = 0.5,
) -> dict:
    """Run 5-fold stratified CV and return mean/std summary plus OOF predictions."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_metrics: list[dict[str, float]] = []
    oof_probs = np.zeros(len(y_train), dtype=float)

    for train_idx, val_idx in cv.split(X_train, y_train):
        X_tr = X_train.iloc[train_idx]
        y_tr = y_train.iloc[train_idx]
        X_va = X_train.iloc[val_idx]
        y_va = y_train.iloc[val_idx].to_numpy()

        model = estimator_fn()
        model.fit(X_tr, y_tr)
        y_prob = model.predict_proba(X_va)[:, 1]
        oof_probs[val_idx] = y_prob
        fold_metrics.append(compute_metrics(y_va, y_prob, threshold=threshold))

    summary = {}
    for key in fold_metrics[0]:
        vals = [m[key] for m in fold_metrics]
        summary[key] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
        }
    return {"summary": summary, "oof_probs": oof_probs}


def tune_random_forest(
    X_train: pd.DataFrame, y_train: pd.Series, imbalance_strategy: str = "none"
) -> tuple[dict, dict]:
    """Tune max_depth and min_samples_leaf for RandomForestClassifier via CV PR-AUC."""
    best_score = -1.0
    best_params = {}
    best_result = {}

    for max_depth in [6, 8, 10, 12]:
        for min_samples_leaf in [2, 5, 10]:
            def make_rf(md=max_depth, msl=min_samples_leaf):
                steps = []
                if imbalance_strategy == "smote":
                    steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
                cw = "balanced" if imbalance_strategy == "class_weight" else None
                steps.append(
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=100,
                            max_depth=md,
                            min_samples_leaf=msl,
                            class_weight=cw,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    )
                )
                return ImbPipeline(steps)

            res = evaluate_cv(make_rf, X_train, y_train)
            pr_auc = res["summary"]["pr_auc"]["mean"]
            if pr_auc > best_score:
                best_score = pr_auc
                best_params = {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf}
                best_result = res

    return best_params, best_result


def run_cv_comparison() -> dict:
    """Compare baseline, Logistic Regression, tuned RF, and HistGB using 'none' imbalance."""
    from sklearn.pipeline import Pipeline

    X_train, _, y_train, _ = get_train_test_split(use_engineered=True)

    results = {
        "n_train": len(X_train),
        "n_splits": N_SPLITS,
        "imbalance_strategy": "none",
        "threshold": 0.5,
        "models": {},
    }

    # 1. Majority-class baseline
    dummy_res = evaluate_cv(
        lambda: DummyClassifier(strategy="most_frequent"), X_train, y_train
    )
    results["models"]["majority_baseline"] = dummy_res["summary"]

    # 2. Scaled Logistic Regression (no resampling)
    lr_res = evaluate_cv(
        lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        X_train,
        y_train,
    )
    results["models"]["logistic_regression"] = lr_res["summary"]

    # 3. Regularized Random Forest (tuned max_depth & min_samples_leaf, no resampling)
    rf_params, rf_res = tune_random_forest(X_train, y_train, imbalance_strategy="none")
    results["models"]["random_forest_tuned"] = {
        **rf_res["summary"],
        "best_params": rf_params,
    }

    # 4. HistGradientBoostingClassifier (no resampling)
    hgb_res = evaluate_cv(
        lambda: HistGradientBoostingClassifier(
            max_depth=5, min_samples_leaf=20, random_state=RANDOM_STATE
        ),
        X_train,
        y_train,
    )
    results["models"]["hist_gradient_boosting"] = hgb_res["summary"]

    out_path = ROOT_DIR / "models" / "cv_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_imbalance_comparison() -> dict:
    """Compare none vs class_weight vs SMOTE using 5-fold CV PR-AUC."""
    X_train, _, y_train, _ = get_train_test_split(use_engineered=True)
    strategies = ["none", "class_weight", "smote"]
    results = {"strategies": {}, "winner_rf": None, "winner_lr": None}

    for strat in strategies:
        def make_rf(s=strat):
            steps = []
            if s == "smote":
                steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
            cw = "balanced" if s == "class_weight" else None
            steps.append(
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=10,
                        min_samples_leaf=10,
                        class_weight=cw,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                )
            )
            return ImbPipeline(steps)

        def make_lr(s=strat):
            steps = [("scaler", StandardScaler())]
            if s == "smote":
                steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
            cw = "balanced" if s == "class_weight" else None
            steps.append(
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000, class_weight=cw, random_state=RANDOM_STATE
                    ),
                )
            )
            return ImbPipeline(steps)

        rf_res = evaluate_cv(make_rf, X_train, y_train)
        lr_res = evaluate_cv(make_lr, X_train, y_train)
        results["strategies"][strat] = {
            "random_forest": rf_res["summary"],
            "logistic_regression": lr_res["summary"],
        }

    results["winner_rf"] = max(
        strategies,
        key=lambda s: results["strategies"][s]["random_forest"]["pr_auc"]["mean"],
    )
    results["winner_lr"] = max(
        strategies,
        key=lambda s: results["strategies"][s]["logistic_regression"]["pr_auc"]["mean"],
    )

    out_path = ROOT_DIR / "models" / "imbalance_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_feature_ablation() -> dict:
    """Compare 5-fold CV performance with and without engineered features."""
    from sklearn.pipeline import Pipeline

    results = {"with_engineered": {}, "without_engineered": {}, "delta_rf": {}}
    for label, use_eng in [("with_engineered", True), ("without_engineered", False)]:
        X_train, _, y_train, _ = get_train_test_split(use_engineered=use_eng)
        rf_res = evaluate_cv(
            lambda: RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_leaf=10,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            X_train,
            y_train,
        )
        lr_res = evaluate_cv(
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
            X_train,
            y_train,
        )
        results[label] = {
            "n_features": int(X_train.shape[1]),
            "random_forest": rf_res["summary"],
            "logistic_regression": lr_res["summary"],
        }

    for metric in ["roc_auc", "pr_auc", "brier", "f1", "top_decile_recall"]:
        with_val = results["with_engineered"]["random_forest"][metric]["mean"]
        without_val = results["without_engineered"]["random_forest"][metric]["mean"]
        results["delta_rf"][metric] = round(with_val - without_val, 4)

    out_path = ROOT_DIR / "models" / "ablation_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_calibration() -> dict:
    """Compare uncalibrated vs sigmoid vs isotonic CalibratedClassifierCV on LR."""
    import matplotlib.pyplot as plt
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    from sklearn.pipeline import Pipeline

    X_train, _, y_train, _ = get_train_test_split(use_engineered=True)

    def make_base():
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        )

    candidates = {
        "uncalibrated": make_base,
        "sigmoid": lambda: CalibratedClassifierCV(
            estimator=make_base(), method="sigmoid", cv=5
        ),
        "isotonic": lambda: CalibratedClassifierCV(
            estimator=make_base(), method="isotonic", cv=5
        ),
    }

    results = {"methods": {}, "chosen_method": None, "use_calibration_wrapper": False}
    oof_map = {}

    for name, fn in candidates.items():
        res = evaluate_cv(fn, X_train, y_train)
        results["methods"][name] = res["summary"]
        oof_map[name] = res["oof_probs"]

    best_cal = min(
        ["sigmoid", "isotonic"],
        key=lambda m: results["methods"][m]["brier"]["mean"],
    )
    uncal_brier = results["methods"]["uncalibrated"]["brier"]["mean"]
    cal_brier = results["methods"][best_cal]["brier"]["mean"]
    results["chosen_method"] = best_cal if cal_brier < uncal_brier else "uncalibrated"
    results["use_calibration_wrapper"] = bool(cal_brier < uncal_brier)

    # Save reliability curve
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    for name, label in [
        ("uncalibrated", "Uncalibrated LR"),
        ("sigmoid", "Sigmoid (Platt)"),
        ("isotonic", "Isotonic"),
    ]:
        prob_true, prob_pred = calibration_curve(
            y_train, oof_map[name], n_bins=10, strategy="uniform"
        )
        brier = results["methods"][name]["brier"]["mean"]
        ax.plot(prob_pred, prob_true, marker="o", label=f"{label} (Brier={brier:.4f})")

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Reliability Curve (5-Fold CV Out-of-Fold)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT_DIR / "models" / "calibration.png", dpi=150)
    plt.close(fig)

    out_path = ROOT_DIR / "models" / "calibration_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_threshold_optimization() -> dict:
    """Choose threshold maximizing expected profit on CV OOF predictions across save rates."""
    import matplotlib.pyplot as plt
    import yaml
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import precision_recall_curve
    from sklearn.pipeline import Pipeline

    with open(ROOT_DIR / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    offer_cost = float(cfg["assumptions"]["retention_offer_cost"])
    retained_value = float(cfg["assumptions"]["retained_customer_value"])
    default_save_rate = float(cfg["assumptions"]["save_rate"])

    X_train, _, y_train, _ = get_train_test_split(use_engineered=True)

    def make_calibrated():
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        )
        return CalibratedClassifierCV(estimator=base, method="sigmoid", cv=5)

    res = evaluate_cv(make_calibrated, X_train, y_train)
    oof_probs = res["oof_probs"]
    y_true = y_train.to_numpy()

    thresholds = np.linspace(0.05, 0.95, 91)
    save_rates = [0.2, 0.4, 0.6]
    sensitivity = {}

    fig_prof, ax_prof = plt.subplots(figsize=(7, 5.5))
    for sr in save_rates:
        profits = []
        for t in thresholds:
            y_pred = (oof_probs >= t).astype(int)
            tp = int(np.sum((y_pred == 1) & (y_true == 1)))
            fp = int(np.sum((y_pred == 1) & (y_true == 0)))
            profit = tp * (sr * retained_value - offer_cost) - fp * offer_cost
            profits.append(float(profit))

        best_idx = int(np.argmax(profits))
        best_t = round(float(thresholds[best_idx]), 4)
        best_p = round(float(profits[best_idx]), 2)
        y_best = (oof_probs >= best_t).astype(int)
        contact_rate = round(float(np.mean(y_best)), 4)

        sensitivity[str(sr)] = {
            "chosen_threshold": best_t,
            "expected_cv_profit": best_p,
            "contact_rate": contact_rate,
        }
        ax_prof.plot(
            thresholds,
            profits,
            label=f"save_rate={sr} (t*={best_t:.2f}, contact={contact_rate:.1%}, max=${best_p:,.0f})",
        )

    ax_prof.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax_prof.set_xlabel("Decision threshold")
    ax_prof.set_ylabel("Expected CV profit (USD)")
    ax_prof.set_title("Expected Profit vs. Threshold Across Save-Rate Assumptions")
    ax_prof.legend(loc="best", fontsize=8.5)
    ax_prof.grid(alpha=0.3)
    fig_prof.tight_layout()
    fig_prof.savefig(ROOT_DIR / "models" / "profit_sensitivity.png", dpi=150)
    plt.close(fig_prof)

    best_threshold = sensitivity[str(default_save_rate)]["chosen_threshold"]
    best_profit = sensitivity[str(default_save_rate)]["expected_cv_profit"]
    best_contact_rate = sensitivity[str(default_save_rate)]["contact_rate"]

    # Precision-recall curve
    precision, recall, pr_thresholds = precision_recall_curve(y_true, oof_probs)
    pr_auc = float(average_precision_score(y_true, oof_probs))

    if len(pr_thresholds) > 0:
        closest_idx = int(np.argmin(np.abs(pr_thresholds - best_threshold)))
        chosen_p = float(precision[closest_idx])
        chosen_r = float(recall[closest_idx])
    else:
        chosen_p, chosen_r = 0.0, 0.0

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(recall, precision, label=f"Sigmoid LR (PR-AUC={pr_auc:.4f})")
    ax.scatter(
        [chosen_r],
        [chosen_p],
        color="crimson",
        zorder=5,
        label=f"Chosen threshold={best_threshold:.2f} (P={chosen_p:.2f}, R={chosen_r:.2f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (5-Fold CV Out-of-Fold)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT_DIR / "models" / "pr_curve.png", dpi=150)
    plt.close(fig)

    cv_at_threshold = evaluate_cv(
        make_calibrated, X_train, y_train, threshold=best_threshold
    )["summary"]

    out = {
        "assumptions": {
            "retention_offer_cost": offer_cost,
            "retained_customer_value": retained_value,
            "default_save_rate": default_save_rate,
        },
        "chosen_threshold": best_threshold,
        "expected_cv_profit": best_profit,
        "contact_rate": best_contact_rate,
        "precision_at_threshold": round(chosen_p, 4),
        "recall_at_threshold": round(chosen_r, 4),
        "cv_metrics_at_threshold": cv_at_threshold,
        "save_rate_sensitivity": sensitivity,
    }
    (ROOT_DIR / "models" / "threshold_metrics.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return out


def recall_at_top_fraction(
    y_true: np.ndarray, y_prob: np.ndarray, fraction: float
) -> float:
    """Share of actual positives captured in the top fraction of scored samples."""
    total_positives = int(np.sum(y_true))
    if total_positives == 0:
        return 0.0
    n_top = max(1, int(np.ceil(fraction * len(y_true))))
    top_indices = np.argsort(y_prob)[::-1][:n_top]
    return float(np.sum(y_true[top_indices]) / total_positives)


def run_final_test() -> dict:
    """Evaluate the saved calibrated model once on the held-out 20% test set."""
    import joblib
    import matplotlib.pyplot as plt
    import yaml
    from sklearn.metrics import classification_report, confusion_matrix

    with open(ROOT_DIR / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    threshold = float(cfg["threshold"]["decision_threshold"])

    _, X_test, _, y_test = get_train_test_split(use_engineered=True)
    y_true = y_test.to_numpy()

    model = joblib.load(ROOT_DIR / "models" / "churn_model.pkl")
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()
    top_10 = recall_at_top_fraction(y_true, y_prob, 0.10)
    top_20 = recall_at_top_fraction(y_true, y_prob, 0.20)

    # Cumulative gains / lift chart
    order = np.argsort(y_prob)[::-1]
    y_sorted = y_true[order]
    cum_positives = np.cumsum(y_sorted) / np.sum(y_true)
    pct_population = np.arange(1, len(y_true) + 1) / len(y_true)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(pct_population * 100, cum_positives * 100, label="Calibrated LR (Test)")
    ax.plot([0, 100], [0, 100], "k--", label="Random baseline")
    ax.axvline(10, color="gray", linestyle=":", alpha=0.7)
    ax.axvline(20, color="gray", linestyle=":", alpha=0.7)
    ax.scatter(
        [10, 20],
        [top_10 * 100, top_20 * 100],
        color="crimson",
        zorder=5,
        label=f"Top 10%: {top_10:.1%} | Top 20%: {top_20:.1%}",
    )
    ax.set_xlabel("% of customers contacted (sorted by predicted risk)")
    ax.set_ylabel("% of churners captured (Cumulative Gain)")
    ax.set_title("Cumulative Gains / Lift Chart (Held-Out Test Set)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT_DIR / "models" / "lift.png", dpi=150)
    plt.close(fig)

    out = {
        "n_test": len(y_test),
        "threshold": threshold,
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": cm,
        "per_class": {
            "0_no_churn": {
                "precision": round(float(report["0"]["precision"]), 4),
                "recall": round(float(report["0"]["recall"]), 4),
                "f1": round(float(report["0"]["f1-score"]), 4),
                "support": int(report["0"]["support"]),
            },
            "1_churn": {
                "precision": round(float(report["1"]["precision"]), 4),
                "recall": round(float(report["1"]["recall"]), 4),
                "f1": round(float(report["1"]["f1-score"]), 4),
                "support": int(report["1"]["support"]),
            },
        },
        "accuracy": round(float(report["accuracy"]), 4),
        "top_10_pct_churn_capture": round(top_10, 4),
        "top_20_pct_churn_capture": round(top_20, 4),
    }
    (ROOT_DIR / "models" / "test_metrics.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return out


if __name__ == "__main__":
    summary = run_cv_comparison()
    print(json.dumps(summary, indent=2))
