import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Dict, Any, List

RANDOM_SEED = 42


def _clip(value: float, lo: float, hi: float) -> float:
    return float(np.clip(value, lo, hi))


GENUINE_ANSWER_TEMPLATES = [
    (
        "For distributed training I default to data parallelism with PyTorch DDP — "
        "it keeps gradient synchronization cheap and the code changes from single-GPU "
        "are minimal. Model parallelism becomes necessary when the model itself doesn't "
        "fit on a single 80GB GPU, which in practice means transformers above about 30B "
        "parameters. The bigger operational challenge is usually the data pipeline keeping "
        "up with GPU throughput. We've gotten better results by profiling the DataLoader "
        "first rather than assuming the bottleneck is the forward pass. Airflow handles "
        "our training DAGs and we pin the Docker image SHA in the job config so there's "
        "no ambiguity about which environment ran which experiment."
    ),
    (
        "We had a PyTorch 1.12 model doing credit risk scoring — p99 latency was fine "
        "in staging but kept spiking to 800ms in prod. Took three days to figure out. "
        "Turned out the feature store timestamp definition was different between training "
        "and serving — training used UTC but our Feast 0.23 serving config was defaulting "
        "to the cluster's local timezone. Eight-hour offset was making account_age features "
        "look completely wrong for our APAC users. Fixed it by standardizing everything to "
        "UTC in the feature definition and adding a schema validation step to CI that would "
        "have caught this in staging."
    ),
    (
        "The issue was a Kafka consumer group that was silently falling behind during peak "
        "hours. Our fraud model was getting features that were 45 minutes stale by the time "
        "it scored transactions. The model itself was fine — PR-AUC of 0.91 in offline eval "
        "but real-world precision had dropped from 84% to 71% over six weeks and we couldn't "
        "figure out why. Found it by building a feature freshness dashboard in Grafana and "
        "looking at the p95 age of features at scoring time. Fixed it by splitting the "
        "consumer group and adding a freshness check that would short-circuit to a fallback "
        "model if any feature was more than 5 minutes old."
    ),
    (
        "We had a gradient boosting model for churn prediction that was 94% accurate in "
        "offline eval and completely useless in production — recall on the positive class "
        "had collapsed from 0.78 to 0.31 within three months of launch. The root cause was "
        "that we'd trained on historical churned users but churned users in our cohort had "
        "a specific behavioral signature that changed after we redesigned the onboarding flow. "
        "Basically we were predicting who would have churned under the old UX, not the new one. "
        "We caught it when a PM noticed that the users we were flagging as high churn risk were "
        "actually converting at above-average rates. Retrained on post-redesign data only and "
        "the recall recovered to 0.74."
    ),
    (
        "I built a real-time feature pipeline for a recommendation system — the job was to "
        "compute user embedding updates within 200ms of each interaction event. We used Flink "
        "for the stream processing and Tecton for feature serving. The hardest part was the "
        "cold-start problem for new users — the embedding lookup would miss and we'd fall back "
        "to a popularity-based ranker, but the transition was jarring. We fixed it by pre-seeding "
        "new user embeddings from their signup attributes using a separate batch model, then "
        "letting the online model take over as interaction history accumulated past 10 events. "
        "Reduced cold-start recommendation CTR gap from 34% below average to 11% below average."
    ),
]

# Heavy-hedging templates — naive/average fraud tier
LLM_ANSWER_TEMPLATES_HEAVY = [
    (
        "Production ML failures are common in real-world systems. Generally speaking, "
        "the most frequent causes include data drift, feature pipeline issues, and model "
        "degradation over time. In most cases, a robust monitoring system is the first "
        "line of defense. Typically, teams implement statistical tests to detect "
        "distribution shift. When anomalies are detected, it depends on the severity, "
        "but generally the response involves retraining or rollback. Feature stores help "
        "ensure consistency between training and serving environments. It's worth noting "
        "that proper CI/CD pipelines are essential for maintaining model quality. "
        "The solution generally involves implementing comprehensive observability."
    ),
    (
        "Designing a feature engineering pipeline involves several important considerations. "
        "Generally, you would start by identifying the key signals that indicate the target "
        "behavior. In most cases, these include various statistical features derived from "
        "the raw data. Typically, a production pipeline requires careful attention to "
        "latency requirements. It's worth noting that feature stores are essential in this "
        "context, as they generally help maintain consistency. The monitoring of feature "
        "quality is also important, as data drift can significantly impact performance. "
        "In most cases, teams use statistical tests to detect drift. Overall, it depends "
        "on the specific infrastructure and requirements of the organization."
    ),
    (
        "Model deployment in production generally involves multiple stages. In most cases, "
        "you would start with a staging environment that mirrors production. Typically, "
        "gradual rollout strategies like canary deployments are used. It's worth noting "
        "that monitoring is critical at each stage. Generally speaking, you want to track "
        "both technical metrics and business metrics. The rollback strategy depends on "
        "the severity of any issues detected. In general, a well-designed deployment "
        "pipeline should handle these scenarios automatically. It usually comes down to "
        "having the right observability infrastructure in place."
    ),
    (
        "Debugging model performance issues requires a systematic approach. Generally, "
        "the first step is to identify whether the issue is with the data, the features, "
        "or the model itself. In most cases, data quality issues are the root cause. "
        "Typically, you would start by examining the feature distributions in production "
        "and comparing them to the training distribution. It depends on what you find, "
        "but generally the response involves either retraining or fixing the data pipeline. "
        "It's worth noting that having proper logging and monitoring in place makes this "
        "process much easier. Generally speaking, prevention is better than cure."
    ),
]

# Low-hedging templates for the borderline fraud tier — these have vocabulary and a
# version number or two, but no personal incident ownership. Specificity lands ~0.2-0.4,
# which keeps borderline candidates in the uncertain zone and triggers probes.
LLM_ANSWER_TEMPLATES_CLEAN = [
    (
        "Building reliable ML systems in production requires careful attention to "
        "data pipeline consistency. MLflow 2.3 is commonly used for experiment tracking "
        "and model versioning. Feature stores like Feast 0.23 ensure that training and "
        "serving pipelines consume features computed using the same logic. Monitoring "
        "should cover both model output distributions and upstream feature distributions. "
        "When performance drops are detected, the root cause is often found in the data "
        "layer rather than the model itself. Reducing feature staleness by 30% can "
        "meaningfully improve real-world precision. Streaming pipelines and model "
        "registries each introduce potential failure points that observability tooling "
        "must address proactively."
    ),
    (
        "Closing the training-serving gap is one of the most important problems in "
        "production ML. PyTorch 2.0 and similar frameworks make it easier to export "
        "models in a serving-compatible format, but the feature computation logic is "
        "often harder to align. A proper MLOps practice includes shadow deployment, "
        "gradual rollout with automated rollback triggers, and continuous evaluation "
        "against ground truth labels as they accumulate. Feature drift is a separate "
        "concern from label drift — p99 feature staleness above 5 minutes is a common "
        "threshold for triggering fallback models. Teams that skip post-deployment "
        "evaluation discover performance issues only through lagging business metrics."
    ),
]

LLM_ANSWER_TEMPLATES = LLM_ANSWER_TEMPLATES_HEAVY


def _generate_genuine_expert(rng: np.random.Generator) -> Dict[str, Any]:
    base_answer = str(rng.choice(GENUINE_ANSWER_TEMPLATES))

    if rng.random() < 0.25:
        mild = rng.choice(["typically", "usually", "in most cases", "generally"])
        base_answer = base_answer + f" {mild}, the approach holds well in production."

    # ~15% came from companies with internal git and created GitHub accounts late
    github_age = (
        rng.integers(300, 900) if rng.random() < 0.15
        else int(_clip(rng.normal(2000, 400), 900, 3500))
    )

    # ~12% added skills in a burst after a conference or major project
    skills_added = (
        rng.integers(3, 7) if rng.random() < 0.12
        else int(rng.poisson(lam=0.8))
    )

    # ~12% got an endorsement burst after a job change or public talk
    endorsements_14d = (
        rng.integers(8, 22) if rng.random() < 0.12
        else rng.integers(0, 6)
    )

    return {
        "response_time_seconds": _clip(rng.normal(185, 55), 45, 420),
        "word_count": rng.integers(80, 351),
        "skills_added_last_30_days": skills_added,
        "total_skills": rng.integers(8, 21),
        "certifications_last_60_days": rng.integers(0, 2),
        "total_certifications": rng.integers(1, 7),
        "endorsements_last_14_days": int(endorsements_14d),
        "total_endorsements": rng.integers(15, 81),
        "claimed_experience_years": rng.integers(4, 13),
        "github_account_age_days": github_age,
        "github_ml_commits": int(_clip(rng.normal(280, 180), 20, 700)),
        "so_reputation": int(_clip(rng.normal(1800, 1400), 50, 8000)),
        "publications_count": rng.integers(0, 6),
        "temporal_impossible_skills": 0,
        "answer_text": base_answer,
        "label": 0,
    }


def _generate_fraudster(rng: np.random.Generator) -> Dict[str, Any]:
    # Three tiers: naive (all signals fire), average (hid timing/temporal), borderline
    # (hid 4-5 signals; NLP features are the remaining tell). Borderline tier is what
    # lands candidates in the uncertain zone and exercises the probe loop.
    tier = rng.choice(["naive", "average", "borderline"], p=[0.30, 0.50, 0.20])

    if tier == "borderline":
        base_answer = str(rng.choice(LLM_ANSWER_TEMPLATES_CLEAN))
    else:
        base_answer = str(rng.choice(LLM_ANSWER_TEMPLATES_HEAVY))

    if tier == "naive":
        response_time        = _clip(rng.normal(35, 18), 12, 95)
        word_count           = int(_clip(rng.normal(310, 60), 180, 500))
        skills_added         = rng.integers(7, 11)
        endorsements         = int(_clip(rng.normal(22, 8), 8, 42))
        github_age           = int(_clip(rng.normal(200, 80), 90, 400))
        github_commits       = int(_clip(rng.normal(6, 4), 0, 18))
        temporal_impossible  = rng.integers(1, 3)

    elif tier == "average":
        response_time        = _clip(rng.normal(35, 18), 12, 95)
        word_count           = int(_clip(rng.normal(310, 60), 180, 500))
        skills_added         = rng.integers(4, 9)
        endorsements         = int(_clip(rng.normal(22, 8), 8, 42))
        github_age           = int(_clip(rng.normal(320, 120), 90, 650))
        github_commits       = int(_clip(rng.normal(6, 4), 0, 18))
        temporal_impossible  = 0

    else:  # borderline
        response_time        = _clip(rng.normal(55, 15), 35, 90)
        word_count           = int(_clip(rng.normal(260, 40), 200, 350))
        skills_added         = rng.integers(3, 7)
        endorsements         = int(_clip(rng.normal(12, 4), 6, 22))
        github_age           = int(_clip(rng.normal(480, 100), 320, 700))
        github_commits       = int(_clip(rng.normal(10, 6), 2, 25))
        temporal_impossible  = 0

    return {
        "response_time_seconds": response_time,
        "word_count": word_count,
        "skills_added_last_30_days": int(skills_added),
        "total_skills": rng.integers(8, 15),
        "certifications_last_60_days": rng.integers(2, 5),
        "total_certifications": rng.integers(2, 5),
        "endorsements_last_14_days": endorsements,
        "total_endorsements": rng.integers(25, 60),
        "claimed_experience_years": rng.integers(5, 9),
        "github_account_age_days": github_age,
        "github_ml_commits": github_commits,
        "so_reputation": int(_clip(rng.normal(95, 45), 0, 220)),
        "publications_count": 0,
        "temporal_impossible_skills": int(temporal_impossible),
        "answer_text": base_answer,
        "label": 1,
    }


def generate_dataset() -> Dict[str, Any]:
    rng = np.random.default_rng(RANDOM_SEED)

    genuine_records = [_generate_genuine_expert(rng) for _ in range(1275)]
    fraud_records   = [_generate_fraudster(rng)      for _ in range(225)]
    all_records     = genuine_records + fraud_records

    rng.shuffle(all_records)
    labels  = np.array([r["label"] for r in all_records])
    indices = np.arange(len(all_records))

    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=RANDOM_SEED, stratify=labels
    )

    raw_records_train = [all_records[i] for i in train_idx]
    raw_records_test  = [all_records[i] for i in test_idx]

    numeric_fields = [
        "response_time_seconds", "word_count", "skills_added_last_30_days",
        "total_skills", "certifications_last_60_days", "total_certifications",
        "endorsements_last_14_days", "total_endorsements", "claimed_experience_years",
        "github_account_age_days", "github_ml_commits", "so_reputation",
        "publications_count", "temporal_impossible_skills",
    ]

    def to_df(records: List[Dict]) -> pd.DataFrame:
        return pd.DataFrame(
            [{k: r[k] for k in numeric_fields + ["answer_text"]} for r in records]
        )

    return {
        "X_train": to_df(raw_records_train),
        "X_test":  to_df(raw_records_test),
        "y_train": labels[train_idx],
        "y_test":  labels[test_idx],
        "feature_names": numeric_fields + ["answer_text"],
        "raw_records_train": raw_records_train,
        "raw_records_test":  raw_records_test,
    }


def describe_populations(dataset: Dict[str, Any]) -> None:
    X_train = dataset["X_train"].copy()
    y_train = dataset["y_train"]

    fields = [
        "response_time_seconds", "word_count", "skills_added_last_30_days",
        "total_skills", "certifications_last_60_days", "total_certifications",
        "endorsements_last_14_days", "total_endorsements", "claimed_experience_years",
        "github_account_age_days", "github_ml_commits", "so_reputation",
        "publications_count", "temporal_impossible_skills",
    ]

    genuine_df = X_train[y_train == 0]
    fraud_df   = X_train[y_train == 1]
    n_gen = (y_train == 0).sum()
    n_fr  = (y_train == 1).sum()

    print(f"── Population means  (train: {n_gen} genuine, {n_fr} fraud) ──────────────")
    print(f"  {'field':<33}  {'genuine':>10}  {'fraud':>10}")
    print(f"  {'─'*33}  {'─'*10}  {'─'*10}")
    for field in fields:
        g = genuine_df[field].mean()
        f = fraud_df[field].mean()
        print(f"  {field:<33}  {g:>10.1f}  {f:>10.1f}")
    print()
