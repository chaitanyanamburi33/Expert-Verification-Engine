import numpy as np
import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score as _roc_auc_score,
)
from typing import List, Tuple


def train(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> CalibratedClassifierCV:
    base_model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=20,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )

    calibrated_model = CalibratedClassifierCV(
        estimator=base_model,
        method="isotonic",
        cv=5,
    )
    calibrated_model.fit(X_train, y_train)
    return calibrated_model


def predict_proba(
    model: CalibratedClassifierCV,
    X: np.ndarray,
) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def _get_feature_importances(
    model: CalibratedClassifierCV,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
) -> List[Tuple[str, float]]:
    # Per-feature AUC — shows discriminative power of each signal in isolation
    importances = []
    for feature_idx in range(X_test.shape[1]):
        feature_col = X_test[:, feature_idx]
        try:
            auc = _roc_auc_score(y_test, feature_col)
            if auc < 0.5:
                auc = 1.0 - auc
        except Exception:
            auc = 0.5
        importances.append(auc - 0.5)

    importances_arr = np.array(importances)
    return list(zip(feature_names, importances_arr))


def _fnr_at_precision_target(
    y_true: np.ndarray,
    p_fraud: np.ndarray,
    precision_target: float = 0.85,
) -> Tuple[float, float]:
    precision_arr, recall_arr, thresholds = precision_recall_curve(y_true, p_fraud)

    valid = precision_arr >= precision_target
    if not valid.any():
        return 1.0, 0.0

    best_idx = np.argmax(recall_arr[:-1][valid[:-1]])
    best_recall = recall_arr[:-1][valid[:-1]][best_idx]
    best_precision = precision_arr[:-1][valid[:-1]][best_idx]

    fnr = 1.0 - best_recall
    return fnr, best_precision


def _render_bar(value: float, max_width: int = 20) -> str:
    filled = int(round(value * max_width))
    return "█" * filled


def evaluate(
    model: CalibratedClassifierCV,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
) -> None:
    p_fraud = predict_proba(model, X_test)
    y_pred_binary = (p_fraud >= 0.5).astype(int)

    pr_auc = average_precision_score(y_test, p_fraud)
    roc_auc = roc_auc_score(y_test, p_fraud)
    fnr, achieved_precision = _fnr_at_precision_target(y_test, p_fraud, 0.85)

    cm = confusion_matrix(y_test, y_pred_binary)
    tn, fp, fn, tp = cm.ravel()

    n_genuine = (y_test == 0).sum()
    n_fraud = (y_test == 1).sum()

    false_flag_rate = fp / max(n_genuine, 1)
    false_pass_rate = fn / max(n_fraud, 1)

    feature_importances = _get_feature_importances(model, X_test, y_test, feature_names)
    feature_importances.sort(key=lambda x: x[1], reverse=True)

    max_importance = max(imp for _, imp in feature_importances) if feature_importances else 1.0

    caught_pct = (1 - fnr) * 100

    print(f"── Evaluation  (test set, n={len(y_test)},  {100*n_fraud/len(y_test):.0f}% fraud) ─────────────────")
    print(f"  Classifier:      LightGBM + Isotonic Calibration")
    print()
    print(f"  PR-AUC:                {pr_auc:.3f}")
    print(f"  ROC-AUC:               {roc_auc:.3f}")
    print(f"  FNR @ Precision 0.85:  {fnr:.3f}   ({caught_pct:.0f}% of frauds caught at ~{achieved_precision:.0%} precision)")
    print()
    print(f"  {'':22} {'Predicted PASS':>16} {'Predicted FLAG':>16}")
    print(f"  {'Actual Genuine':22} {tn:>16} {fp:>16}")
    print(f"  {'Actual Fraud':22} {fn:>16} {tp:>16}")
    print()
    print(f"  False Flag Rate:  {false_flag_rate*100:>5.1f}%")
    print(f"  False Pass Rate:  {false_pass_rate*100:>5.1f}%")
    print()
    print("  Feature importance  (per-feature AUC − 0.5):")
    for rank, (name, importance) in enumerate(feature_importances, start=1):
        bar = _render_bar(importance / max_importance if max_importance > 0 else 0)
        print(f"    {rank}. {name:<32} {importance:.3f}  {bar}")
    print()
