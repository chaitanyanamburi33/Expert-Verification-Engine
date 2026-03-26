import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import MinMaxScaler

from feature_extractor import (
    extract_features,
    scale_features,
    feature_importance_names,
    FAILURE_EXPERIENCE_MARKERS,
    FAILURE_QUESTION_KEYWORDS,
)

THETA_LOW = 0.35   # below: confident genuine → terminal PASS
THETA_HIGH = 0.82  # above: confident fraud → terminal FLAG

REWARD_TABLE = {
    ("FLAG", 1): +10,
    ("PASS", 0): +5,
    ("PASS", 1): -15,   # false pass — most expensive error
    ("FLAG", 0): -8,
}

PROBE_COST = -0.5
MAX_PROBES = 2

PROBE_QUESTIONS = {
    "nlp_uncertain": (
        "Walk me through the specific error messages or metrics you saw "
        "when you first noticed the production issue you described. "
        "What did your monitoring show?"
    ),
    "profile_uncertain": (
        "Your profile shows several skills added recently. "
        "Can you describe a specific project where you used "
        "one of those tools end-to-end in production?"
    ),
    "web_uncertain": (
        "What is your GitHub username? I'd like to look at "
        "your commit history during this call."
    ),
    "temporal_uncertain": (
        "You mentioned a specific tool — can you describe a specific version "
        "upgrade or breaking change you dealt with in production?"
    ),
    "general_uncertain": (
        "Tell me about a production ML decision you made that "
        "you would make differently today, and exactly why."
    ),
}


def select_probe(
    feature_vector: np.ndarray,
    feature_names: List[str],
) -> str:
    feature_index = {name: idx for idx, name in enumerate(feature_names)}

    specificity = feature_vector[feature_index["specificity_score"]]
    failure_amnesia = feature_vector[feature_index["failure_amnesia_flag"]]
    skill_velocity = feature_vector[feature_index["skill_velocity_spike"]]
    github_gap = feature_vector[feature_index["github_age_gap"]]
    temporal_impossible = feature_vector[feature_index["temporal_impossibility_flag"]]

    if specificity < 0.2 or failure_amnesia == 1.0:
        return "nlp_uncertain"
    elif skill_velocity > 0.7:
        return "profile_uncertain"
    elif github_gap > 0.7:
        return "web_uncertain"
    elif temporal_impossible > 0:
        return "temporal_uncertain"
    else:
        return "general_uncertain"


def simulate_probe_answer(
    candidate_is_fraud: bool,
    probe_key: str,
    current_features: Dict[str, float],
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    if rng is None:
        rng = np.random.default_rng()

    if not candidate_is_fraud:
        return {
            "response_time_delta": rng.uniform(60, 180),
            "word_count_delta": rng.integers(60, 121),
            "specificity_delta": rng.uniform(0.2, 0.4),
            "hedging_delta": -rng.uniform(0.1, 0.3),
        }
    else:
        return {
            "response_time_delta": rng.uniform(8, 25),
            "word_count_delta": rng.integers(80, 160),
            "specificity_delta": rng.uniform(0.0, 0.05),
            "hedging_delta": rng.uniform(0.0, 0.1),
        }


def _apply_probe_update(
    record: Dict[str, Any],
    probe_update: Dict[str, Any],
) -> Dict[str, Any]:
    updated = dict(record)

    updated["response_time_seconds"] = max(
        8.0,
        record["response_time_seconds"] + probe_update["response_time_delta"]
    )
    updated["word_count"] = max(
        50,
        int(record["word_count"] + probe_update["word_count_delta"])
    )

    # Specificity and hedging can't be updated by regenerating text in simulation,
    # so we patch them as override fields the feature extractor will pick up.
    updated["_specificity_override"] = float(np.clip(
        probe_update.get("specificity_delta", 0.0), 0.0, 1.0
    ))
    updated["_hedging_delta"] = probe_update.get("hedging_delta", 0.0)

    return updated


def extract_features_with_overrides(record: Dict[str, Any]) -> np.ndarray:
    from feature_extractor import (
        fast_verbose_composite, hedging_saturation, specificity_score,
        failure_amnesia_flag, github_age_gap, temporal_impossibility_flag,
        skill_velocity_spike, endorsement_surge_ratio,
    )

    base_features = np.array([
        fast_verbose_composite(record),
        hedging_saturation(record),
        specificity_score(record),
        failure_amnesia_flag(record),
        github_age_gap(record),
        temporal_impossibility_flag(record),
        skill_velocity_spike(record),
        endorsement_surge_ratio(record),
    ], dtype=np.float64)

    if "_specificity_override" in record:
        specificity_idx = 2
        base_features[specificity_idx] = float(np.clip(
            base_features[specificity_idx] + record["_specificity_override"], 0.0, 1.0
        ))

    if "_hedging_delta" in record:
        hedging_idx = 1
        base_features[hedging_idx] = float(np.clip(
            base_features[hedging_idx] + record["_hedging_delta"], 0.0, 10.0
        ))

    return base_features


def run_evaluation_episode(
    record: Dict[str, Any],
    label: int,
    model: CalibratedClassifierCV,
    scaler: MinMaxScaler,
    feature_names: List[str],
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    if rng is None:
        rng = np.random.default_rng()

    is_fraud = bool(label == 1)

    feature_vector = extract_features_with_overrides(record)
    scaled_vector = scale_features(feature_vector.reshape(1, -1), scaler)
    p_fraud = float(model.predict_proba(scaled_vector)[:, 1][0])

    p_fraud_initial = p_fraud
    feature_vector_initial = feature_vector.copy()
    probes_used = 0
    current_record = dict(record)
    probe_keys_used = []

    while THETA_LOW <= p_fraud <= THETA_HIGH and probes_used < MAX_PROBES:
        probe_key = select_probe(feature_vector, feature_names)
        probe_keys_used.append(probe_key)

        probe_update = simulate_probe_answer(is_fraud, probe_key, {}, rng)
        current_record = _apply_probe_update(current_record, probe_update)

        feature_vector = extract_features_with_overrides(current_record)
        scaled_vector = scale_features(feature_vector.reshape(1, -1), scaler)
        p_fraud = float(model.predict_proba(scaled_vector)[:, 1][0])

        probes_used += 1

    # If still uncertain after max probes, decide by probability majority
    decision = "FLAG" if p_fraud >= 0.5 else "PASS"

    base_reward = REWARD_TABLE[(decision, label)]
    probe_penalty = probes_used * PROBE_COST
    total_reward = base_reward + probe_penalty

    correct = (
        (decision == "FLAG" and label == 1) or
        (decision == "PASS" and label == 0)
    )

    return {
        "decision": decision,
        "label": label,
        "correct": correct,
        "reward": total_reward,
        "base_reward": base_reward,
        "probe_penalty": probe_penalty,
        "probes_used": probes_used,
        "probe_keys_used": probe_keys_used,
        "p_fraud_initial": p_fraud_initial,
        "p_fraud_final": p_fraud,
        "feature_vector_initial": feature_vector_initial,
        "feature_vector_final": feature_vector,
    }


class RewardTracker:

    def __init__(self):
        self._episodes: List[Dict[str, Any]] = []

    def record(self, episode_result: Dict[str, Any]) -> None:
        self._episodes.append(episode_result)

    def summary(self) -> None:
        if not self._episodes:
            print("No episodes recorded.")
            return

        n_total = len(self._episodes)
        n_pass = sum(1 for e in self._episodes if e["decision"] == "PASS")
        n_flag = sum(1 for e in self._episodes if e["decision"] == "FLAG")

        n_no_probe = sum(1 for e in self._episodes if e["probes_used"] == 0)
        n_one_probe = sum(1 for e in self._episodes if e["probes_used"] == 1)
        n_two_probes = sum(1 for e in self._episodes if e["probes_used"] == 2)

        n_uncertain = n_one_probe + n_two_probes
        avg_probes_uncertain = (
            sum(e["probes_used"] for e in self._episodes if e["probes_used"] > 0)
            / max(n_uncertain, 1)
        )

        rewards = [e["reward"] for e in self._episodes]
        total_reward = sum(rewards)
        avg_reward = total_reward / n_total

        n_correct = sum(1 for e in self._episodes if e["correct"])
        accuracy = n_correct / n_total

        def pct(n):
            return 100 * n / n_total

        n_errors = n_total - n_correct
        n_false_pass = sum(
            1 for e in self._episodes if e["decision"] == "PASS" and e["label"] == 1
        )
        n_false_flag = sum(
            1 for e in self._episodes if e["decision"] == "FLAG" and e["label"] == 0
        )

        print("── Decision summary ─────────────────────────────────────────")
        print(f"  Episodes:    {n_total}   PASS: {n_pass} ({pct(n_pass):.0f}%)   FLAG: {n_flag} ({pct(n_flag):.0f}%)")
        print(f"  Correct:     {n_correct} ({accuracy*100:.1f}%)   Errors: {n_errors}")
        if n_errors > 0:
            print(f"    False pass: {n_false_pass}   False flag: {n_false_flag}")
        print()
        print(f"  Probe usage:")
        print(f"    No probe:  {n_no_probe} ({pct(n_no_probe):.0f}%)")
        print(f"    1 probe:   {n_one_probe} ({pct(n_one_probe):.0f}%)")
        print(f"    2 probes:  {n_two_probes} ({pct(n_two_probes):.0f}%)")
        if n_uncertain > 0:
            print(f"    Avg probes per uncertain candidate: {avg_probes_uncertain:.1f}")
        print()
        print(f"  Reward:   total {total_reward:.1f}   avg {avg_reward:+.2f}/episode")
        print()
