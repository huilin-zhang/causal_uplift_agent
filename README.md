<div align="center">

<img src=".github/assets/readme-banner.svg" alt="Causal Uplift Agent: identify the customers an offer can help, review the policy, and approve outreach." width="100%">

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
- Each stage follows the Uplift Analysis Pipeline, a method guide that gives the inputs, checks, example reports, and formulas for every stage. It is kept in a local-only design folder and is not published in this repository.
- Current status:
  - The runnable demo uses a built-in simulator and a single promotion treatment.
  - `app/agents` holds the two-layer round system. The earlier eight-role campaign agent graph is archived outside this repository.

<!-- growth-overview:start -->

## Workflow

[![Workflow diagram showing Data, Model, Decide, and Deploy from left to right, with feedback between the pipeline and the LLM layer.](.github/assets/readme-workflow.svg)](.github/assets/readme-workflow.svg)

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
  - Policy value on the held-out users is shown with the Policy and Budget Optimize steps. The online lift and the promotion gate are shown with the Online Test.

**3 · Decide**

- **Policy**: turns uplift estimates into a rule for who gets which treatment.
  - Applies each model to the users of the first experiment minus the long-term holdout. Train users are scored by cross-fitted models, so no user is scored by a model that saw them.
  - Policy types: fixed coverage (top k%, with the best coverage k* where marginal benefit meets marginal cost), threshold (with a calibration check), and net-value score.
  - Net value is predicted extra gross value minus expected coupon cost. For the score policy, doubly robust curves on held-out users show the extra outcome, coupon cost, cost per extra outcome, net incremental ROI and the guardrails at each coverage.
- **Budget Optimize**: fits the policy to the budget.
  - Builds a user-by-treatment value matrix for each model, with a no-treatment option.
  - Allocates coupons with a greedy value-per-reserved-cost rule for two strategies: the full budget, and only the top K users from Policy. An exact multiple-choice knapsack solver shows how much value greedy leaves.
  - Checks each model's solution on held-out users and recommends one strategy and model in an executive summary.

**4 · Deploy**

- **Online Test**: runs a randomized A/B test of the candidate policy against the current policy or a safe baseline.
  - Measures incremental business impact with confidence intervals, and checks guardrails.
  - Shows each outcome at the time it matures and each guardrail week by week, and checks for cannibalization and interference.
  - Ends with one decision from the plan's rule: advance, hold, wait, investigate, or revert. An outcome whose interval lies wholly on its harmful side is flagged for review.
- **Monitor**: watches the live policy and can pause it and start a new round.
  - Data: feature distribution and label maturity.
  - Treatment: treatment rate, propensity distribution, and overlap.
  - Effect and policy: segment uplift, policy value, cost per incremental outcome, net value, and long-term guardrails.
  - Ends with the promotion gate: the seven conditions a release must meet before it serves.
- **Record** (version control): writes a structured record of the round, which the LLM layer reads, and refreshes the user snapshot.
  - Versions of the data, features, code, model, and policy.
  - Diagnostic, evaluation, and online test evidence behind each promotion decision.
  - The rollback version.
  - A refreshed user snapshot from the ETL step, with each user's treatment history, for the next round.
  - **MLflow** supports the model-versioning part of the Record step today. Each round logs one parent run with its parameters, the model file and the stage reports, plus one nested run per candidate learner with its metrics. The selected model is registered as a new version of `<experiment>-uplift`. Which release is live is set by `run_pipeline promote` and `rollback`, which record the change in the release files. [MLflow Tracking](https://www.mlflow.org/docs/latest/tracking/) · [MLflow Model Registry](https://www.mlflow.org/docs/latest/registry/)

### LLM layer

- **Report**: writes a readable report for each round from the Record step's record. Creates no new effect estimates.
- **Explain** (Q&A and round memory): answers read-only questions, using round records, reports, and the round memory. It stores a summary of each past round and passes reusable lessons to the next round, so known failures are not repeated.


<!-- growth-overview:end -->

## Layout

```text
app/
├── causal      experiment checks, learners, metrics, bootstrap, benchmark, selector, policy
├── agents      round system: one file per pipeline step (etl, treatment_*, diagnose, estimate_*, evaluate_*,
│               policy, budget_optimize, online_test, record, monitor, report, explain*) and ml_workflow, which runs them
├── services    SQL, knowledge, memory, MLflow round logging
├── llm         LLM-layer plugins; RAG over docs/tech knowledge (local only) and experiments/ is built in (llm.plugins in configs/base.yaml)
├── data        simulation, SQLite store, public dataset loaders
├── api         FastAPI service: /health and the /rounds routes
└── ui          Streamlit dashboard
experiments/    one folder per experiment, created from _template (see experiments/README.md):
                plan/ (plan.yaml, which the pipeline reads, and plan.md generated from it),
                data/ (simulator, data_generation.md, data/<release>/) and results/<release>/ (step reports)
pipelines/      run_pipeline: create an experiment, render its plan, run, verify, ask the LLM layer,
                promote or roll back
configs/        system settings and simulation parameters
docs/           local only, not in this repository: knowledge cards for retrieval and figure scripts
infra/          Dockerfile, Airflow DAG
```

## License

[PolyForm Noncommercial 1.0.0](LICENSE). Free for personal, research, and other noncommercial use; commercial use needs separate permission.
