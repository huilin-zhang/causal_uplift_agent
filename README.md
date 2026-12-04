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
- **Deploy:** Online Test runs the policy online against a holdout group. Monitor watches the live policy. Record writes a versioned record of the round and refreshes the user snapshot for the next round.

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
  - *Machine learning-based uplift:* S-learner, T-learner, X-learner, uplift tree, and causal forest. The model with the lowest validation loss is selected here; the test data is kept for Evaluate. The selected model is not always the one that ships: Budget Optimize picks the model the policy uses.
  - **H2O AutoML** is a possible addition to the Model stage. It could train and tune supervised models that predict treated and control outcomes for a T-learner. The T-learner would use the difference between those predictions to estimate uplift, and the Evaluate step would assess uplift and policy value on held-out data. The current pipeline uses its existing Python learners. [H2O AutoML documentation](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html)
- **Evaluate**: checks the uplift estimates for accuracy, ranking, calibration and value, on held-out data.
  1. Outcome prediction ability: ROC AUC and log loss of each model's own outcome prediction (S- and T-learner).
  2. Treatment effect accuracy: √PEHE, on synthetic data with known effects.
  3. Treatment ranking: Qini and uplift curves for each coupon arm.
  4. Calibration: best linear predictor slope and bin-level calibration error for each coupon arm.
  5. Inference: Qini against the incumbent on paired bootstrap samples, and stability across training seeds.
  - Policy value on the held-out users is shown with the Policy and Budget Optimize steps. The online lift and the promotion gate are shown with the Online Test.

**3 · Decide**

- **Policy**: turns uplift estimates into a rule for who gets which treatment. The page has one tab per policy type.
  - Applies each model to the users of the first experiment minus the long-term holdout. Train users are scored by cross-fitted models, so no user is scored by a model that saw them.
  - *Fixed coverage:* top k% of users by predicted effect, with the best coverage k* (the share with the highest predicted total profit) for each model and coupon arm.
  - *Threshold:* treats users whose predicted effect passes a cut-off. A cut-off is only trusted when the model is calibrated. The proposed rule: the calibration slope's 95% interval contains 1 and excludes 0, and the calibration error is below the Constant effect benchmark. Until the experiment owner confirms the rule, the page shows each model's values against it and marks the check "Waiting".
  - *Score:* ranks users by net value, the predicted extra gross value minus the expected coupon cost. Doubly robust curves on held-out users show the extra outcome, coupon cost, cost per extra outcome, net incremental ROI and the guardrails at each coverage.
- **Budget Optimize**: fits the policy to the budget and picks the candidate policy for the online test.
  - Builds a user-by-treatment value matrix for each model (the five learners plus a Constant effect benchmark), with a no-treatment option.
  - Allocates coupons with a greedy value-per-reserved-cost rule for two strategies: the full budget, and only the top K users, where K is the model's k* from Policy. An exact multiple-choice knapsack solver shows how much value greedy leaves.
  - Shows each plan in two views. The planning view covers all users and gives the model's own expected values and coupon mix. The test view runs the rule as it would ship on the held-out test users; its doubly robust net value chooses the strategy and the model.
  - Freezes the recommendation as the candidate policy in `candidate_policy.json`: the model, the strategy, the coverage cap as a share of any cohort, and the budget per user. The round stops if the recommended plan gives no one a coupon, or if the frozen policy's value differs from the value Budget Optimize chose it on.

**4 · Deploy**

- **Online Test**: runs a randomized A/B test of the frozen candidate policy from Budget Optimize against the incumbent policy, with a long-term holdout group.
  - Before the test starts, the saved model and policy file must choose the same action for every online user as the live ones (shadow scoring parity), or the round stops.
  - Measures the effect of running the policy for all assigned users (intention to treat), with confidence intervals. The main estimate compares the arms on users whose two policies choose different actions, adjusts for a pre-period covariate (CUPED), and scales the result back to all users.
  - The page has four tabs:
    1. *Test and outcomes:* the treatment, the candidate policy, the outcome windows, each outcome at the time it matures, and each guardrail week by week.
    2. *Cannibalization and interference:* checks whether the gain is smaller than it looks (coupons paid for orders that would happen anyway, orders pulled forward, smaller baskets, users waiting for coupons), and whether coupon orders affect users without a coupon through shared restaurants, couriers, ad slots or budgets.
    3. *Context and treatment history:* the holidays, promotion days, zone events, weather, delivery capacity and restaurant availability during the test, and whether any user takes part in more than one round.
    4. *Against the prediction baseline:* the baseline strategy from Estimate, predicted and observed, against the online lift of each outcome.
  - Ends with one decision from the plan's rule: advance, hold, wait, investigate, or revert. An outcome whose interval lies wholly on its harmful side is flagged for review.
- **Monitor**: watches the live policy in the simulated production weeks after the online test. It serves the candidate policy if the online test advanced, otherwise the incumbent. The page has six tabs:
  - *Data:* feature drift (PSI, KS test, user mix) and label maturity.
  - *Treatment:* the coupon mix against the online test's candidate arm, the holdout and exploration shares, and overlap.
  - *Effect:* coupon effects measured on randomly treated users (exploration and holdout), against the first experiment, per coupon arm and per user group.
  - *Policy:* the target measures against the online test, and the coupon mix per user group.
  - *Out-of-distribution response:* new users outside the training range or in sparse areas of the training data, and extreme predicted effects.
  - *Alert log and promotion gate:* one row per check with its status (ok, watch, or alert) and the action to take. Any alert marks the round for investigation. The promotion gate lists the seven conditions a release must meet before it serves; the ranking and calibration conditions check the model the candidate policy uses.
- **Record** (version control): writes a structured record of the round, which the LLM layer reads, and refreshes the user snapshot.
  - Versions of the data, features, code, model, and policy. The policy version names the release, the model, and short hashes of the model file and the policy file.
  - Diagnostic, evaluation, and online test evidence behind each promotion decision.
  - The rollback version.
  - A refreshed user snapshot from the ETL step, with each user's treatment history, for the next round.
  - The page has two tabs. *Stage summary* gives two to five points per stage, taken from the round record. *Round record* lists the round's identity, dates, versions, key settings and downloads, including five zip bundles (stage reports, first experiment data, model splits, policy test data, monitoring weeks). Every file in a bundle is checked against the release manifest.
  - **MLflow** supports the model-versioning part of the Record step today. Each round logs one parent run with its parameters (including the policy's model, strategy and coverage cap), the model file, the candidate policy file and the stage reports, plus one nested run per candidate learner with its metrics. The selected model is registered as a new version of `<experiment>-uplift`. Which release is live is set by `run_pipeline promote` and `rollback`, which record the change in the release files. [MLflow Tracking](https://www.mlflow.org/docs/latest/tracking/) · [MLflow Model Registry](https://www.mlflow.org/docs/latest/registry/)

### LLM layer

- **Report**: writes a readable report for each round from the Record step's record. Creates no new effect estimates.
- **Explain** (Q&A and round memory): answers read-only questions, using round records, reports, and the round memory. It stores a summary of each past round and passes reusable lessons to the next round, so known failures are not repeated.
  - **Agent:** a LangGraph graph with five steps. The *Router* finds the question's language, intent, experiment, run and plan version. The *Planner* lists a few read-only tool calls and the facts the answer needs. The *Executor* runs one tool call per step. The *Reflector* checks that every needed fact came from the chosen run, and re-plans once at most. The *Critic* selects the evidence and writes the answer, with citations and links to the run and plan pages.
  - **Tools:** read the round record, read a section of a stage report, read a plan, search the knowledge base, and read earlier runs from the round memory. No tool writes, trains, or changes a release.
  - **Answers:** by default the answer is built from cited excerpts. With `explain.generate: true` and a Gemini key, Gemini writes the answer from the same evidence; each sentence must cite that evidence and use only numbers found in it, or it is dropped.
  - The CLI (`ask`), the API (`POST /rounds/explain`) and the web app's Explainer answer the same question about the same run. The web app streams progress and the answer as they are made. Settings are under `explain` in `configs/base.yaml`.
- **RAG** (retrieval): finds passages in the knowledge cards, each experiment's Markdown files, and the verified stage reports of its active and newest runs. Each passage carries its experiment, plan, run and stage, so Explain searches only the chosen scope.
  - TF-IDF (keyword search) always runs; it finds IDs, field names and abbreviations.
  - A LlamaIndex vector index with Gemini embeddings is optional (the `rag` extra). It finds paraphrases and matches across languages. `python -m pipelines.run_pipeline rag-index build` builds a snapshot offline and publishes it only when every chunk has a vector. The snapshot also holds a NumPy copy of the vectors (`vectors.npy`, `rows.json`); the API and the web app load it at startup and compare each question with every chunk (exact cosine search, under 1 ms for about 430 chunks). Hits from files that changed since the build are dropped.
  - When a snapshot exists, the two result lists are merged by reciprocal rank fusion. Without it, or if the vector search fails, TF-IDF answers alone.
  - `evals/explain/run_eval.py` compares the graph against the earlier Explain, TF-IDF against vector and hybrid retrieval (Recall@5, MRR@5), and excerpt answers against Gemini answers.


<!-- growth-overview:end -->

## Layout

```text
app/
├── causal      experiment checks, learners, metrics, bootstrap, benchmark, selector, policy
├── agents      round system: one file per pipeline step (etl, treatment_*, diagnose, estimate_*, evaluate_*,
│               policy, budget_optimize, online_*, monitor*, record, report*, explain*) and ml_workflow, which runs them;
│               report_stages_* write the stage pages; explain_graph, _scope, _tools, _render make up the Explain agent
├── services    SQL, knowledge, memory, MLflow round logging
├── llm         LLM-layer plugins; RAG over docs/tech knowledge (local only) and experiments/ is built in (llm.plugins in configs/base.yaml):
│               rag (TF-IDF, scoped search, fusion) and vector_index (optional: built with LlamaIndex by rag-index build, searched as a NumPy matrix; the rag extra)
├── data        simulation, SQLite store, public dataset loaders
├── api         FastAPI service: /health and the /rounds routes
└── ui          Streamlit dashboard
experiments/    one folder per experiment, created from _template (see experiments/README.md):
                plan/ (plan.yaml, which the pipeline reads, and plan.md generated from it),
                data/ (simulator, data_generation.md, data/<release>/) and results/<release>/ (step reports)
pipelines/      run_pipeline: create an experiment, render its plan, run, verify, ask the LLM layer,
                build the RAG vector index, promote or roll back
evals/          explain/: questions, run_eval and results for Explain orchestration, retrieval and answer mode
configs/        system settings and simulation parameters
docs/           local only, not in this repository: knowledge cards for retrieval and figure scripts
infra/          Dockerfile, Airflow DAG
```

## License

[PolyForm Noncommercial 1.0.0](LICENSE). Free for personal, research, and other noncommercial use; commercial use needs separate permission.
