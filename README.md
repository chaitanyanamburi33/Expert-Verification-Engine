# Knowledge Integrity Engine

A machine learning system for detecting expertise fraud — candidates who use LLMs to generate convincing screening answers and inflate their LinkedIn profiles without the underlying depth of knowledge.

The core insight driving every design decision: this is a **consistency detection problem**, not a classification problem. Fraud emerges from contradictions across independent signal sources. A fast response time alone is not suspicious. A verbose answer alone is not suspicious. A young GitHub account alone is not suspicious. But a candidate who responds in 19 seconds with 312 words, has a 6-year gap between their GitHub account age and their claimed experience, and whose answer to a debugging question contains zero personal failure narrative — that combination is not a coincidence. The features are engineered to exploit structural asymmetries between genuine expertise (built slowly, tied to real events) and LLM-generated fluency (optimized for completeness, not depth).

---

## System Architecture

```mermaid
flowchart TD
    A1([Profile snapshots]) --> B1[Temporal delta features]
    A2([Screening answers]) --> B2[NLP signal features]
    A3([Web signals]) --> B3[Web footprint features]

    B1 --> C
    B2 --> C
    B3 --> C

    C[["30-dim normalized\nfeature vector"]]

    C --> D["LightGBM scorer\nCalibrated P(fraud)"]

    D --> E{Confidence gate}

    E -- "P < 0.35" --> F([PASS])
    E -- "P > 0.82" --> G([FLAG])
    E -- "uncertain" --> H["Probe agent\nselects question"]

    H --> I["Simulate / receive\nprobe answer"]
    I --> J["Recompute features\nRe-score"]
    J -- "max 2 probes" --> E

    F --> K[(Audit log)]
    G --> K

    K -. "post-hire outcomes\n4–12 week lag" .-> D
```

---

## File Overview

**data_generator.py** — Generates the synthetic dataset. Two populations with distinct behavioral profiles, drawn from distributions grounded in what you'd actually observe from a browser session or LinkedIn/GitHub scraper. No pre-computed scores anywhere in the schema — only raw observables that could be logged directly.

**feature_extractor.py** — Transforms raw records into an 8-dimensional feature vector. This is the most important file. Each feature encodes a specific theory about what fraud looks like at the behavioral level. The features are ordered from most to least "physically impossible" — earlier features fire on behaviors no genuine expert would exhibit, while later features capture statistical patterns that require population context.

**scorer.py** — Trains the LightGBM model with isotonic calibration and runs the offline evaluation. Computes PR-AUC (the right metric under class imbalance), FNR at 85% precision, and feature importance with proportional bar charts.

**decision.py** — The decision gate and probe loop. Routes confident cases to terminal PASS or FLAG immediately. For uncertain cases (between two probability thresholds), selects a targeted follow-up question, simulates the candidate's response, and re-scores. Tracks episode rewards across the full test set.

**main.py** — The pipeline entry point. Runs all steps in sequence and prints the full evaluation story to terminal, including two worked examples at the end.

---

## Feature Engineering

Eight features, each targeting a specific behavioral asymmetry:

1. **fast_verbose_composite** — Fires when response time < 30s AND word count > 300. No human types 300 words in 30 seconds. This combination is physically impossible without copy-paste.

2. **hedging_saturation** — Density of hedging phrases ("generally speaking", "in most cases", "it depends"). LLMs are trained to appear balanced. Real experts who've been burned by production failures have opinions.

3. **specificity_score** — Density of concrete technical signals: version numbers, metric values with units, named tools in specific contexts, personal failure markers. Genuine experts know the specifics because they lived them.

4. **failure_amnesia_flag** — Fires when a failure-type question receives an answer with no personal failure narrative. Every real ML engineer has war stories. The absence of any specific failure account is a red flag.

5. **github_age_gap** — Gap between claimed experience years and GitHub account age. A six-year gap is not a coincidence.

6. **temporal_impossibility_flag** — Count of claimed skills in tools that didn't exist when the candidate's career supposedly started. This is a logical impossibility, not a statistical signal.

7. **skill_velocity_spike** — Fraction of total skills added in the last 30 days. Genuine skill acquisition is slow. Adding 70% of your claimed skills in one month means you read a job description.

8. **endorsement_surge_ratio** — Fraction of total endorsements received in the last 14 days. Two-thirds of all endorsements appearing in a two-week window is the temporal signature of a purchased endorsement farm.

---

## Model Choice

I intentionally chose a tree-based model over deep learning due to limited labeled data and the importance of interpretability in hiring decisions — getting this wrong means rejecting real people.

LightGBM is the right model for this problem for three reasons. First, sample efficiency: with 1200 training samples, gradient boosting converges well in a regime where deep learning would overfit badly on a minority class of 180 examples. Second, feature interactions: the most informative fraud signals are conjunctions (fast response AND verbose answer AND low specificity), which tree structures capture natively without manual interaction terms. Third, interpretability: gain-based feature importance from a boosted tree is directly auditable — we can show exactly which signal drove each decision, which matters for a system that can reject real candidates.

The model is wrapped with `CalibratedClassifierCV(method='isotonic', cv=5)`. Raw LightGBM scores are not calibrated probabilities — isotonic regression maps them to values where a score of 0.8 actually means that 80% of similar candidates were confirmed frauds. This matters because the decision gate uses probability thresholds, and those thresholds only make sense if the probabilities are well-calibrated.

---

## Decision Logic

The gate has three branches. Below `THETA_LOW=0.35`: confident genuine, terminal PASS. Above `THETA_HIGH=0.82`: confident fraud, terminal FLAG. Between the two: uncertain, route to the probe loop.

Probes are designed to reduce model uncertainty by eliciting signals that cannot be easily fabricated by LLM-generated answers — they target the specific dimension where the candidate's profile is most ambiguous. The probe loop selects a targeted follow-up question based on which feature is most uncertain for this specific candidate, simulates the response (or in production, waits for the actual response), re-extracts features, and re-scores. Maximum 2 probes per session. Each probe costs -0.5 in the reward function to prevent infinite probing.

There is no REVIEW action with a neutral reward. Any such action creates a degenerate policy that routes everything to REVIEW and collects a small positive reward forever, never risking a wrong call. The probe loop handles uncertainty directly.

The reward table reflects the real cost asymmetry:

| Outcome | Reward |
|---|---|
| Correct FLAG | +10 |
| Correct PASS | +5 |
| False PASS (hired a fraud) | −15 |
| False FLAG (rejected genuine) | −8 |
| Each probe | −0.5 |

On the held-out test set the system achieves PR-AUC 0.974 with a 4.4% false pass rate and 1.2% false flag rate. These results are based on synthetic data; real-world performance would require recalibration due to noisier signals and more overlapping populations. The probe loop engaged on 6 candidates, resolving 4 correctly with at most 2 follow-up questions. Feature importance rankings match the design thesis — specificity score and hedging saturation are the primary NLP discriminators, skill velocity and endorsement surge are the primary profile discriminators. One note on the genuine candidate worked example: a 10-year experience claim with an 845-day GitHub account produces a high github_age_gap score in isolation, but the model correctly passes that candidate because all other signals are clean. The system uses feature combinations, not individual thresholds. On real labeled data these metrics would be lower and the thresholds would need recalibration — the synthetic populations are more separable than production candidates would be.

---

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

## Expected Output

The terminal walks through the full pipeline:

1. Dataset generation with train/test split sizes
2. Side-by-side population comparison showing the separability of genuine vs. fraud profiles
3. Offline evaluation: PR-AUC, ROC-AUC, FNR at 85% precision, confusion matrix, false flag/pass rates, and ranked feature importance with bar charts
4. Decision loop execution across the full test set
5. Reward summary: total/average reward, probe usage breakdown, accuracy
6. Two worked examples — one clear fraud case and one clear genuine case — showing raw signals, feature vector, and decision outcome

---

## Known Limitations

One limitation is reliance on behavioral signals that may vary across candidate populations — early-career candidates with limited web presence can produce signal profiles that resemble fraud without any intent to deceive. The current thresholds were calibrated on a synthetic population with clear separation; a production deployment would need labeled data across seniority levels to tune the decision gate appropriately.

---

## Future Work

**Semantic answer scoring via sentence transformers.** The current `specificity_score` and `hedging_saturation` features are regex-based — they count surface patterns rather than understanding meaning. The natural next step is replacing or augmenting these with a fine-tuned sentence encoder (e.g., `sentence-transformers/all-mpnet-base-v2`) trained on a contrastive objective: genuine expert answers vs. LLM-generated answers on the same question. Embeddings from this encoder would capture semantic depth signals that regex cannot — an answer that uses the right vocabulary but in the wrong relational context, or one that correctly names a tool but describes it doing something it cannot do. The feature vector is designed so encoder embeddings slot in as additional dimensions without restructuring anything downstream.

**Thompson sampling for adaptive probe selection.** The current probe selection in `decision.py` is rule-based — it maps uncertain feature groups to predetermined questions. This works well enough as a starting point but it does not learn. A contextual bandit with Thompson sampling would learn, over many real evaluation episodes, which probe questions actually shift the fraud posterior for a given candidate profile. The reward signal already exists: KL-divergence reduction in P(fraud) after the probe answer is incorporated. The rule-based policy is the right default until enough episode data accumulates to train a meaningful bandit — likely around 500–1000 real evaluations with ground-truth outcomes.

**Distribution drift monitoring and retraining triggers.** Fraud patterns are not static. As candidates learn what gets flagged, they adapt — slower response times, fewer bulk skill additions, better-crafted answers. A KL-divergence monitor on the scorer's output distribution, running on a rolling 30-day window, would detect when the incoming candidate population has shifted meaningfully and trigger a retraining job. Without this, the model degrades silently. The three-tier supervision structure (hard labels, weak post-hire labels, unsupervised answer embeddings) is already designed to support periodic retraining without requiring a large new batch of manually labeled fraud cases each cycle.

**Live interview evaluator with LSTM-PPO.** The PoC evaluates candidates through asynchronous screening answers. A richer signal surface becomes available during live video interviews: audio response onset latency (genuine experts start speaking while still forming their thought; fraudsters wait to read), gaze patterns (reading from a second screen produces characteristic off-camera dwell), and screen activity (tab-switch events detectable via periodic hash diffing). For this setting, the episode is genuinely long — 20 to 40 minutes — and the state is continuous and temporal, which is where replacing the rule-based probe selector with an LSTM-PPO policy becomes justified. The recurrent policy would carry session history across the interview, detecting within-session drift: a fraudster whose pre-prepared answers run out mid-interview and whose response latency increases over time as they shift to real-time LLM generation.