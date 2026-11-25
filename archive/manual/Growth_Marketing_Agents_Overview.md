# Growth Marketing Agents with Causal ML

*LLM agents use causal ML to optimize promotions and drive measurable growth.*

## Background

- Platforms with many users must decide **whom to treat**, **which treatment to give**, and **how to spend a limited budget**. A treatment can be a promotion, a message, or an incentive.
- This system splits that work into two layers:
  - The **ML pipeline** runs one round of causal analysis, from treatment data to a tested and monitored policy.
  - The **LLM layer** reports on each round, remembers lessons across rounds, and answers questions about the system.

## Workflow

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 10, "rankSpacing": 10, "padding": 5, "diagramPadding": 4, "wrappingWidth": 400, "subGraphTitleMargin": {"top": 2, "bottom": 8}}}}%%
flowchart TB
    subgraph LLM["`**LLM layer**`"]
        direction TB
        LD["Explains and suggests; never decides"]
        LD ~~~ R
        LD ~~~ H
        LD ~~~ Q
        R["<b>Reporter</b><br/>Writes the round report"]
        H["<b>Historian</b><br/>Keeps lessons across rounds"]
        Q["<b>Explainer</b><br/>Answers system questions"]
    end
    subgraph ML["`**Machine learning pipeline**
    Runs one round of causal analysis; the arrow back to Data starts the next round`"]
        direction LR
        subgraph DEPLOY["4 · Deploy"]
            direction TB
            O["<b>Tester</b><br/>Tests the policy online"] --> S["<b>Recorder</b><br/>Records the round"] --> M["<b>Monitor</b><br/>Watches live results"]
        end
        subgraph DECIDE["3 · Decide"]
            direction TB
            P["<b>Targeter</b><br/>Chooses who gets which offer"] --> B["<b>Allocator</b><br/>Fits the plan to the budget"]
        end
        subgraph MODEL["2 · Model"]
            direction TB
            E["<b>Estimator</b><br/>Estimates uplift"] --> V["<b>Evaluator</b><br/>Compares estimators"]
        end
        subgraph DATA["1 · Data"]
            direction TB
            T["<b>Experimenter</b><br/>Collects treatment data"] --> D["<b>Auditor</b><br/>Checks the data"]
        end
        DATA --> MODEL --> DECIDE --> DEPLOY
        DEPLOY --> DATA
    end
    classDef plain fill:none,stroke:none
    class LD plain
    ML ---->|Round record| LLM
    LLM ---->|Lessons for the next round| ML
```

**How a round runs**

- **Data:** the Experimenter collects treatment data, and the Auditor checks it before any estimation.
- **Model:** the Estimator estimates uplift, and the Evaluator compares estimators and picks one.
- **Decide:** the Targeter turns uplift estimates into a targeting policy, and the Allocator fits that policy to the budget.
- **Deploy:** the Tester runs the policy online against a holdout group, the Recorder writes a structured record of the round, and the Monitor watches the live policy.
- **Next round:** the arrow from Deploy back to Data starts a new round, for example when the Monitor finds drift or harm.

**Apache Airflow** schedules the retention demo pipeline when the `uplift_retention_weekly` DAG is loaded into an Airflow deployment. The DAG is configured for Mondays at 06:00 UTC and calls the existing Python steps in order, from simulated data generation and validation through analysis, benchmarking, training, quality checks, MLflow registration, scoring, and the agent step. Airflow manages task dependencies and retries. The pipeline still applies the quality checks that determine whether MLflow promotes the model. The default Docker Compose setup runs the Python pipeline as a standalone job. [Airflow workflow concepts](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html)

**What the LLM layer does**

- Reads the round record written by the Recorder.
- The Reporter writes a report for the round.
- The Historian stores what was tried, what worked, and what failed, and passes lessons to the next round.
- The Explainer answers questions about any part of the system.
- LLM roles explain and suggest. The ML pipeline's checks and human approval decide what is released.

## Role Overview

### ML pipeline

**1 · Data**

- **Experimenter** (treatment): collects treatment and outcome data for eligible users, using features known before the treatment decision.
  - *Randomized experiment (supported now):* one treatment against a control, or several treatments against a shared control. Plans for context-dependent effects, repeated treatment, delayed feedback, and interference (one user's treatment affecting other users).
  - *Historical data (planned):* treatment was not random, so the assumptions are stronger.
    - Every confounder must be measured. A confounder is a pre-treatment factor that affects both who got the treatment and the outcome.
    - Every kind of user must have had some chance of getting each treatment (overlap).
    - Uses a propensity model (the chance of treatment given features), matching or weighting, or doubly robust methods.
- **Auditor** (data diagnostics): checks the data before estimation and stops the round when a check fails.
  - Schema and timing, and sample ratio mismatch (the group sizes differ from the plan).
  - Feature balance between treated and control users, and overlap.
  - Leakage (features not known at decision time), distribution shift, out-of-distribution users, and label maturity.

**2 · Model**

- **Estimator** (estimation): estimates uplift, the extra effect of a treatment on a user's outcome.
  - *Prediction baseline and segment uplift:* the expected outcome from pre-treatment features, and the treated-versus-control difference within rule-based or clustered segments.
  - *Machine learning-based uplift:* S-learner, T-learner, X-learner, uplift tree, and causal forest.
  - **H2O AutoML** is a possible addition to the Model stage. It could train and tune supervised models that predict treated and control outcomes for a T-learner. The T-learner would use the difference between those predictions to estimate uplift, and the Evaluator would assess uplift and policy value on held-out data. The current pipeline uses its existing Python learners. [H2O AutoML documentation](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html)
- **Evaluator** (evaluation): compares estimators with one fixed protocol on independent held-out data and picks the estimator to use.
  - Outcome prediction (ROC AUC, log loss) and effect accuracy (PEHE, on synthetic data with known effects).
  - Treatment ranking (Qini curve, AUUC, RATE) and effect calibration.
  - Offline policy value, and online incrementality from the Tester.

**3 · Decide**

- **Targeter** (policy): turns uplift estimates into a rule for who gets which treatment.
  - Policy types: fixed-coverage (top K), threshold, net-value score, and multiple-action.
  - Net value is effect times value per outcome, minus cost. Guardrails include incremental ROI, long-term effects, and cannibalization (the treatment pulls in outcomes that would have happened anyway).
- **Allocator** (budget optimization): fits the policy to the budget.
  - Builds a user-by-treatment value matrix that includes a no-treatment option.
  - Chooses assignments with a multiple-choice knapsack (best allocation) or a greedy value-per-cost rule (fast).

**4 · Deploy**

- **Tester** (online policy test): runs a randomized A/B test of the candidate policy against the current policy or a safe baseline.
  - Measures incremental business impact with confidence intervals, and checks guardrails.
  - Ends with one decision: advance, wait, investigate, or revert.
- **Recorder** (round summary): writes a structured record of the round, which the LLM layer reads.
  - Versions of the data, features, code, model, and policy.
  - Diagnostic, evaluation, and online test evidence behind each promotion decision.
  - The rollback version.
  - **MLflow** supports the model-versioning part of the Recorder today. After training and evaluation, the pipeline logs parameters, metrics, the scorer artifact, and the benchmark report, then registers the scorer as a new model version. In the normal workflow, passing the quality gates moves the `champion` alias to that version. Scoring loads the champion, and `previous_champion` identifies the version available for rollback. [MLflow Tracking](https://www.mlflow.org/docs/latest/tracking/) · [MLflow Model Registry](https://www.mlflow.org/docs/latest/registry/)
- **Monitor** (monitoring): watches the live policy and can pause it and start a new round.
  - Data: feature distribution and label maturity.
  - Treatment: treatment rate, propensity distribution, and overlap.
  - Effect and policy: segment uplift, policy value, cost per incremental outcome, net value, and long-term guardrails.

### LLM layer

- **Reporter** (report): writes a readable report for each round from the Recorder's record. Creates no new effect estimates.
- **Historian** (memory): summarizes and stores past rounds, and passes reusable lessons to the next round so known failures are not repeated.
- **Explainer** (Q&A): answers read-only questions, using round records, reports, and the Historian's memory.

### LLM-assisted development and operations

LLM agents can help the team improve and operate this workflow by:

- Proposing candidate features, estimators, policy rules, and experiment plans.
- Critiquing candidates for uplift-specific risks such as leakage, immature labels, weak overlap, or interference.
- Running and comparing candidates with the same fixed evaluation protocol.
- Helping analysts investigate monitoring alerts and prepare promotion evidence.

Agents can propose and explain. Validated evaluators and human approval decide whether a candidate is promoted or a policy is released.
