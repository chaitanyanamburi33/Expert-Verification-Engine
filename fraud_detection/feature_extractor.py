import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import List, Tuple, Optional

NAMED_ML_TOOLS = [
    "pytorch", "tensorflow", "kubeflow", "mlflow", "feast", "kafka", "spark",
    "airflow", "dbt", "great expectations", "tecton", "kubernetes", "docker",
    "lightgbm", "xgboost", "catboost", "ray", "triton", "bentoml", "seldon",
    "weights and biases", "wandb", "neptune", "prefect", "metaflow",
]

HEDGING_PHRASES = [
    "generally speaking", "in most cases", "it depends", "typically",
    "generally", "it's worth noting", "in general", "usually",
    "often times", "most of the time",
]

FAILURE_EXPERIENCE_MARKERS = [
    "we had", "i found", "turned out", "the issue was", "root cause",
    "it was the", "fixed it by", "realized that",
]

FAILURE_QUESTION_KEYWORDS = [
    "debug", "failure", "broke", "wrong", "issue", "problem",
    "incident", "outage", "bug",
]

SPECIFICITY_MARKERS = [
    "we had", "i found", "turned out", "it was", "the issue was", "root cause",
]


def fast_verbose_composite(record: dict) -> float:
    is_physically_impossible = (
        record["response_time_seconds"] < 30
        and record["word_count"] > 300
    )
    return 1.0 if is_physically_impossible else 0.0


def hedging_saturation(record: dict) -> float:
    answer_lower = record["answer_text"].lower()
    hedge_count = sum(answer_lower.count(phrase) for phrase in HEDGING_PHRASES)
    raw_rate = hedge_count / max(record["word_count"] / 100, 1)
    return min(raw_rate / 6.0, 1.0)


def specificity_score(record: dict) -> float:
    answer_lower = record["answer_text"].lower()

    version_numbers = len(re.findall(r'\b\d+\.\d+\b', answer_lower))
    metric_values = len(re.findall(r'\d+ms|\d+%|\d+x', answer_lower))
    named_tool_count = sum(1 for tool in NAMED_ML_TOOLS if tool in answer_lower)
    personal_markers = sum(
        1 for marker in SPECIFICITY_MARKERS if marker in answer_lower
    )

    total_specificity_signals = (
        version_numbers + metric_values + named_tool_count + personal_markers
    )

    normalized = total_specificity_signals / max(record["word_count"] / 100, 1)
    return float(np.clip(normalized, 0.0, 1.0))


def failure_amnesia_flag(record: dict) -> float:
    answer_lower = record["answer_text"].lower()

    failure_question_present = any(
        kw in answer_lower for kw in FAILURE_QUESTION_KEYWORDS
    )

    if not failure_question_present:
        return 0.0

    has_personal_failure_narrative = any(
        marker in answer_lower for marker in FAILURE_EXPERIENCE_MARKERS
    )

    return 1.0 if not has_personal_failure_narrative else 0.0


def github_age_gap(record: dict) -> float:
    gap_years = (
        record["claimed_experience_years"]
        - record["github_account_age_days"] / 365.0
    )
    clipped_gap = float(np.clip(gap_years, 0.0, 10.0))
    return clipped_gap / 10.0


def temporal_impossibility_flag(record: dict) -> float:
    return min(record["temporal_impossible_skills"] / 2.0, 1.0)


def skill_velocity_spike(record: dict) -> float:
    ratio = record["skills_added_last_30_days"] / max(record["total_skills"], 1)
    return float(np.clip(ratio, 0.0, 1.0))


def endorsement_surge_ratio(record: dict) -> float:
    ratio = record["endorsements_last_14_days"] / max(record["total_endorsements"], 1)
    return float(np.clip(ratio, 0.0, 1.0))


def extract_features(record: dict) -> np.ndarray:
    return np.array([
        fast_verbose_composite(record),
        hedging_saturation(record),
        specificity_score(record),
        failure_amnesia_flag(record),
        github_age_gap(record),
        temporal_impossibility_flag(record),
        skill_velocity_spike(record),
        endorsement_surge_ratio(record),
    ], dtype=np.float64)


def feature_importance_names() -> List[str]:
    return [
        "fast_verbose_composite",
        "hedging_saturation",
        "specificity_score",
        "failure_amnesia_flag",
        "github_age_gap",
        "temporal_impossibility_flag",
        "skill_velocity_spike",
        "endorsement_surge_ratio",
    ]


def build_feature_matrix(
    records: List[dict],
) -> np.ndarray:
    return np.vstack([extract_features(r) for r in records])


def fit_scaler(feature_matrix: np.ndarray) -> MinMaxScaler:
    scaler = MinMaxScaler()
    scaler.fit(feature_matrix)
    return scaler


def scale_features(
    feature_matrix: np.ndarray,
    scaler: MinMaxScaler,
) -> np.ndarray:
    return scaler.transform(feature_matrix)
