"""
main.py — End-to-end pipeline runner for the Knowledge Integrity Engine.
"""

import warnings
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
)

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generator import generate_dataset, describe_populations
from feature_extractor import (
    build_feature_matrix,
    fit_scaler,
    scale_features,
    feature_importance_names,
)
from scorer import train, predict_proba, evaluate
from decision import (
    run_evaluation_episode,
    RewardTracker,
    THETA_LOW,
    THETA_HIGH,
)


def _bar(value: float, max_width: int = 20) -> str:
    filled = int(round(min(value, 1.0) * max_width))
    return "█" * filled


def print_worked_example(
    record: dict,
    label: int,
    candidate_idx: int,
    model,
    scaler,
    feature_names: list,
    rng: np.random.Generator,
) -> None:
    section_label = "Fraud case" if label == 1 else "Genuine case"

    episode = run_evaluation_episode(record, label, model, scaler, feature_names, rng)
    fv = episode["feature_vector_initial"]

    print(f"── {section_label}  (Candidate #{candidate_idx}) {'─' * (38 - len(section_label))}")
    print(
        f"  Response time: {record['response_time_seconds']:>5.0f}s    "
        f"Word count: {record['word_count']}"
    )
    print(
        f"  GitHub age:    {record['github_account_age_days']:>5.0f} days    "
        f"Claimed experience: {record['claimed_experience_years']} years"
    )
    print(
        f"  Skills added (30d): {record['skills_added_last_30_days']} of "
        f"{record['total_skills']}    "
        f"Endorsements (14d): {record['endorsements_last_14_days']} of "
        f"{record['total_endorsements']}"
    )
    print()

    for idx, name in enumerate(feature_names):
        bar = _bar(fv[idx])
        # Only print a bar if the value is nonzero — blank line is more readable than ░░░
        bar_str = f"  {bar}" if bar else ""
        print(f"  {name:<32}  {fv[idx]:.2f}{bar_str}")

    print()
    decision   = episode["decision"]
    correct    = "Correct" if episode["correct"] else "WRONG"
    reward     = episode["reward"]
    probes     = episode["probes_used"]
    p_initial  = episode["p_fraud_initial"]
    p_final    = episode["p_fraud_final"]

    probe_str = f"  Probes: {probes}" if probes == 0 else f"  Probes: {probes}  (p_fraud: {p_initial:.2f} → {p_final:.2f})"
    print(f"  P(fraud): {p_initial:.2f}   Decision: {decision}   {correct}   Reward: {reward:+.0f}{probe_str}")
    print()


def main():
    rng = np.random.default_rng(42)

    print("=" * 60)
    print("Knowledge Integrity Engine")
    print("Expert verification through consistency analysis")
    print("=" * 60)
    print()

    # ── Data ──────────────────────────────────────────────────────────────────
    dataset = generate_dataset()
    raw_train = dataset["raw_records_train"]
    raw_test  = dataset["raw_records_test"]
    y_train   = dataset["y_train"]
    y_test    = dataset["y_test"]

    n_train_fraud = y_train.sum()
    n_test_fraud  = y_test.sum()
    print(f"  Train: {len(y_train)} records  ({n_train_fraud} fraud, {len(y_train)-n_train_fraud} genuine)")
    print(f"  Test:  {len(y_test)} records  ({n_test_fraud} fraud, {len(y_test)-n_test_fraud} genuine)")
    print()

    describe_populations(dataset)

    # ── Features ──────────────────────────────────────────────────────────────
    feature_names = feature_importance_names()

    train_features = build_feature_matrix(raw_train)
    test_features  = build_feature_matrix(raw_test)

    # Fit scaler on training data only — never refit on test
    scaler         = fit_scaler(train_features)
    X_train_scaled = scale_features(train_features, scaler)
    X_test_scaled  = scale_features(test_features, scaler)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = train(X_train_scaled, y_train)

    # ── Evaluation ────────────────────────────────────────────────────────────
    evaluate(model, X_test_scaled, y_test, feature_names)

    # ── Decision loop ─────────────────────────────────────────────────────────
    print(f"── Decision loop  (PASS < {THETA_LOW}  |  uncertain  |  FLAG > {THETA_HIGH}) ─────")
    print()

    tracker = RewardTracker()
    for record, label in zip(raw_test, y_test):
        episode = run_evaluation_episode(
            record, int(label), model, scaler, feature_names, rng
        )
        tracker.record(episode)

    tracker.summary()

    # ── Worked examples ───────────────────────────────────────────────────────
    fraud_candidates   = []
    genuine_candidates = []

    for i, (record, label) in enumerate(zip(raw_test, y_test)):
        fv     = build_feature_matrix([record])[0]
        scaled = scale_features(fv.reshape(1, -1), scaler)
        p      = float(model.predict_proba(scaled)[:, 1][0])
        if label == 1:
            fraud_candidates.append((i, record, label, p))
        else:
            genuine_candidates.append((i, record, label, p))

    fraud_candidates.sort(key=lambda x: x[3], reverse=True)
    genuine_candidates.sort(key=lambda x: x[3])

    best_fraud_idx, best_fraud_rec, best_fraud_lbl, _   = fraud_candidates[0]
    best_genuine_idx, best_genuine_rec, best_genuine_lbl, _ = genuine_candidates[0]

    print("── Worked examples ──────────────────────────────────────────────")
    print()
    print_worked_example(best_fraud_rec,   best_fraud_lbl,   best_fraud_idx,   model, scaler, feature_names, rng)
    print_worked_example(best_genuine_rec, best_genuine_lbl, best_genuine_idx, model, scaler, feature_names, rng)

    print("=" * 60)


if __name__ == "__main__":
    main()
