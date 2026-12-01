<div align="center">

<img src="docs/assets/readme-banner.svg" alt="Causal Uplift Agent: identify the customers an offer can help, review the policy, and approve outreach." width="100%">

# Causal Uplift Lab

*Causal machine learning system with LLM agents to optimize promotions and drive measurable growth.*

![Status](https://img.shields.io/badge/status-actively%20improving-2563EB?style=flat-square)
[![CI](https://github.com/huilin-zhang/causal_uplift_agent/actions/workflows/ci.yml/badge.svg)](https://github.com/huilin-zhang/causal_uplift_agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
[![License](https://img.shields.io/badge/license-PolyForm%20NC%201.0-orange)](LICENSE)

[Workflow](#workflow) · [Step Overview](#step-overview) · [Layout](#layout) · [License](#license)

</div>

---

> [!NOTE]
> **Actively being improved.** The code, results, and documentation are still being refined, so details may change.

- Platforms with many users must decide **whom to treat**, **which treatment to give**, and **how to spend a limited budget**. A treatment can be a promotion, a message, or an incentive.
- This project splits that work into two layers:
  - The **ML pipeline** runs one round of causal analysis, from treatment data to a tested and monitored policy.
  - The **LLM layer** reports on each round and answers questions about the system, using a memory of past rounds.
- Each stage follows the [Uplift Analysis Pipeline](docs/analysis_framework/uplift_analysis_pipeline.md), which gives the inputs, checks, example reports, and formulas for every stage.
- Current status:
  - The runnable demo uses a built-in simulator and a single promotion treatment.
  - `app/agents` holds the two-layer round system. The earlier eight-role campaign agent graph is archived in `archive/agents_archive/`.

<!-- growth-overview:start -->

## Workflow

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 10, "rankSpacing": 10, "padding": 5, "diagramPadding": 4, "wrappingWidth": 400, "subGraphTitleMargin": {"top": 2, "bottom": 8}}}}%%
flowchart TB
    subgraph LLM["`**LLM layer**`"]
        direction TB
        LD["Explains and suggests; never decides"]
        LD ~~~ Q
        LD ~~~ R
        Q["<b>Explain</b><br/>Answers questions and keeps lessons across rounds"]
        R["<b>Report</b><br/>Writes the round report"]
    end
    subgraph ML["`**Machine learning pipeline**
    Runs one round of causal analysis; the arrow back to Data starts the next round`"]
        direction LR
        subgraph DEPLOY["4 · Deploy"]
            direction TB
            O["<b>Online Test</b><br/>Tests the policy online"] --> S["<b>Record</b><br/>Records the round and refreshes the snapshot"] --> M["<b>Monitor</b><br/>Watches live results"]
        end
        subgraph DECIDE["3 · Decide"]
            direction TB
            P["<b>Policy</b><br/>Chooses who gets which offer"] --> B["<b>Budget Optimize</b><br/>Fits the plan to the budget"]
        end
        subgraph MODEL["2 · Model"]
            direction TB
            E["<b>Estimate</b><br/>Estimates uplift"] --> V["<b>Evaluate</b><br/>Checks accuracy, ranking, calibration and value"]
        end
        subgraph DATA["1 · Data"]
            direction TB
            X["<b>ETL</b><br/>Prepares the data"] --> T["<b>Treatment</b><br/>Runs the experiment and collects results"] --> D["<b>Data Diagnose</b><br/>Checks the data"]
        end
        DATA --> MODEL --> DECIDE --> DEPLOY
        DEPLOY --> DATA
    end
    classDef plain fill:none,stroke:none
    class LD plain
    LLM ---->|Lessons for the next round| ML
    ML ---->|Round record| LLM
```

**How an analysis round works**

- **Data:** ETL prepares the data; for a simulated experiment it generates the simulated users. Treatment runs the experiment and collects the results, and Data Diagnose checks the data before any estimation. Every table the simulator generates in a round (user snapshots, assignments, deliveries, outcomes, the true effects and the monitoring weeks) is saved as one Parquet file per table in the experiment's own folder, `experiments/<experiment_id>/data/<release>/`; for the coupon experiment that is `experiments/coupon_30d_retention/data/<release>/`.
- **Model:** Estimate estimates uplift, and Evaluate checks the estimates for accuracy, ranking, calibration and value.
- **Decide:** Policy turns uplift estimates into a targeting policy, and Budget Optimize fits that policy to the budget.
- **Deploy:** Online Test runs the policy online against a holdout group. Record writes a versioned record of the round and refreshes the user snapshot for the next round. Monitor watches the live policy.

**Apache Airflow** schedules the registered coupon experiment ([coupon_30d_retention](experiments/coupon_30d_retention/plan/plan.yaml)) every Monday at 06:00 UTC when the `uplift_coupon_weekly` DAG in `infra/airflow/dags/uplift_round.py` is loaded into an Airflow deployment. The DAG has three tasks:

1. `prepare_data` launches the ETL step and prepares the data for the experiment. For this simulated experiment, it generates the user snapshots and saves them as Parquet files to the experiment's staging folder, `experiments/<experiment_id>/data/.staging/<release>/`.
2. `build_round` runs the other nine steps on the staged data as a new release named `weekly-<run time>`, with the simulated follow-up ending at the run date, and then verifies the round's evidence files. If that release already exists, it only verifies it.
3. `review_round` adds the round record to the Explain round memory. It fails if the data checks blocked the round or the online checks call for investigation, so a bad round shows up as a failed Airflow run.

Airflow retries a failed task once after 10 minutes, runs one round at a time, and does not backfill missed weeks. With `UPLIFT_REGISTER_MLFLOW=1`, the round's model is registered in MLflow but never promoted automatically; a reviewer switches the live release with `python -m pipelines.run_pipeline promote`. Without Airflow, the `pipeline` service in Docker Compose runs one round as a standalone job, and the round runs the ETL step itself. [Airflow workflow concepts](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html)

**What the LLM layer does**

- Reads the round record written by the Record step.
- Report writes a report for the round.
- Explain answers questions about any part of the system. It keeps a memory of past rounds (what was tried, what worked, and what failed) and passes lessons to the next round.
- The LLM layer explains and suggests. The ML pipeline's checks and human approval decide what is released.

## Step Overview

### ML pipeline

**1 · Data**

- **ETL** (data pipeline): extracts the source data, transforms it into features, and loads a versioned user snapshot for the Treatment step.
  - *Simulated experiment (supported now):* the ETL step generates the simulated users with the experiment's simulator.
  - *Observed experiment (planned):* the ETL step reads the source tables.
  - Every snapshot must pass a point-in-time check: each feature uses only data that existed before the treatment decision.
- **Treatment** (experiment): runs the experiment and collects the results. It assigns eligible users to treatment or control, delivers the treatment, and records each user's outcome, using features known before the treatment decision.
  - *Randomized experiment (supported now):* one treatment against a control, or several treatments against a shared control. Plans for context-dependent effects, repeated treatment, delayed feedback, and interference (one user's treatment affecting other users).
  - *Historical data (planned):* treatment was not random, so the assumptions are stronger.
    - Every confounder must be measured. A confounder is a pre-treatment factor that affects both who got the treatment and the outcome.
    - Every kind of user must have had some chance of getting each treatment (overlap).
    - Uses a propensity model (the chance of treatment given features), matching or weighting, or doubly robust methods.
- **Data Diagnose**: checks the data before estimation and stops the round when a check fails.
  - Schema and timing, and sample ratio mismatch (the group sizes differ from the plan).
  - Feature balance between treated and control users, and overlap.
  - Leakage (features not known at decision time), distribution shift, out-of-distribution users, and label maturity.

**2 · Model**

- **Estimate**: estimates uplift, the extra effect of a treatment on a user's outcome.
  - *Prediction baseline and segment uplift:* the expected outcome from pre-treatment features, and the treated-versus-control difference within rule-based or clustered segments.
  - *Machine learning-based uplift:* S-learner, T-learner, X-learner, uplift tree, and causal forest. The model with the lowest validation loss is used; the test data is kept for Evaluate.
  - **H2O AutoML** is a possible addition to the Model stage. It could train and tune supervised models that predict treated and control outcomes for a T-learner. The T-learner would use the difference between those predictions to estimate uplift, and the Evaluate step would assess uplift and policy value on held-out data. The current pipeline uses its existing Python learners. [H2O AutoML documentation](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html)
- **Evaluate**: checks the uplift estimates for accuracy, ranking, calibration and value, on held-out data.
  1. Outcome prediction ability: ROC AUC and log loss of each model's own outcome prediction (S- and T-learner).
  2. Treatment effect accuracy: √PEHE, on synthetic data with known effects.
  3. Treatment ranking: Qini and uplift curves for each coupon arm.
  4. Calibration: best linear predictor slope and bin-level calibration error for each coupon arm.
  5. Inference: Qini against the incumbent on paired bootstrap samples, and stability across training seeds.
  - The offline policy value against the baseline policy is computed here and shown with the Policy step. The online lift and the promotion gate are shown with the Online Test.

**3 · Decide**

- **Policy**: turns uplift estimates into a rule for who gets which treatment.
  - Policy types: fixed-coverage (top K), threshold, net-value score, and multiple-action.
  - Net value is effect times value per outcome, minus cost. Guardrails include incremental ROI, long-term effects, and cannibalization (the treatment pulls in outcomes that would have happened anyway).
- **Budget Optimize**: fits the policy to the budget.
  - Builds a user-by-treatment value matrix that includes a no-treatment option.
  - Chooses assignments with a multiple-choice knapsack (best allocation) or a greedy value-per-cost rule (fast).

**4 · Deploy**

- **Online Test**: runs a randomized A/B test of the candidate policy against the current policy or a safe baseline.
  - Measures incremental business impact with confidence intervals, and checks guardrails.
  - Ends with one decision: advance, wait, investigate, or revert.
- **Record** (version control): writes a structured record of the round, which the LLM layer reads, and refreshes the user snapshot.
  - Versions of the data, features, code, model, and policy.
  - Diagnostic, evaluation, and online test evidence behind each promotion decision.
  - The rollback version.
  - A refreshed user snapshot from the ETL step, with each user's treatment history, for the next round.
  - **MLflow** supports the model-versioning part of the Record step today. After training and evaluation, the pipeline logs parameters, metrics, the scorer artifact, and the benchmark report, then registers the scorer as a new model version. In the normal workflow, passing the quality gates moves the `champion` alias to that version. Scoring loads the champion, and `previous_champion` identifies the version available for rollback. [MLflow Tracking](https://www.mlflow.org/docs/latest/tracking/) · [MLflow Model Registry](https://www.mlflow.org/docs/latest/registry/)
- **Monitor**: watches the live policy and can pause it and start a new round.
  - Data: feature distribution and label maturity.
  - Treatment: treatment rate, propensity distribution, and overlap.
  - Effect and policy: segment uplift, policy value, cost per incremental outcome, net value, and long-term guardrails.

### LLM layer

- **Report**: writes a readable report for each round from the Record step's record. Creates no new effect estimates.
- **Explain** (Q&A and round memory): answers read-only questions, using round records, reports, and the round memory. It stores a summary of each past round and passes reusable lessons to the next round, so known failures are not repeated.

### LLM-assisted development and operations

LLM agents can help the team improve and operate this workflow by:

- Proposing candidate features, estimators, policy rules, and experiment plans.
- Critiquing candidates for uplift-specific risks such as leakage, immature labels, weak overlap, or interference.
- Running and comparing candidates with the same fixed evaluation protocol.
- Helping analysts investigate monitoring alerts and prepare promotion evidence.

Agents can propose and explain. Validated evaluators and human approval decide whether a candidate is promoted or a policy is released.

<!-- growth-overview:end -->

## Layout

```text
app/
├── causal      experiment checks, learners, metrics, bootstrap, benchmark, selector, policy
├── agents      round system: one file per pipeline step (etl, treatment_*, diagnose, estimate_*, evaluate_*,
│               policy, budget_optimize, online_test, record, monitor, report, explain*) and ml_workflow, which runs them
├── services    API dependencies and scoring, SQL, knowledge, memory, model registry
├── llm         LLM-layer plugins; RAG over docs/tech knowledge and experiments/ is built in (llm.plugins in configs/base.yaml)
├── data        simulation, SQLite store, public dataset loaders
├── api         FastAPI service
└── ui          Streamlit dashboard
experiments/    one folder per experiment, created from _template (see experiments/README.md):
                plan/ (plan.yaml, which the pipeline reads, and plan.md generated from it),
                data/ (simulator, data_generation.md, data/<release>/) and results/<release>/ (step reports)
pipelines/      run_pipeline: create an experiment, render its plan, run, verify, ask the LLM layer,
                promote or roll back; quality gates
configs/        system settings and simulation parameters
docs/           knowledge cards for retrieval, analysis framework
infra/          Dockerfile, Airflow DAG
archive/        archived experiments, the earlier campaign agent graph (agents_archive/), the churn
                benchmark pipeline (run_pipeline_archive.py), the agent files before the split, and old rounds
```

## License

[PolyForm Noncommercial 1.0.0](LICENSE). Free for personal, research, and other noncommercial use; commercial use needs separate permission.
