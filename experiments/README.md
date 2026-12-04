# Experiments

Each subfolder is one experiment; the folder name is the experiment ID. Every experiment has the same layout,
because it is created from [_template/](_template/README.md):

```text
coupon_30d_retention/
├── __init__.py
├── plan/
│   ├── plan.yaml
│   └── plan.md
├── data/
│   ├── __init__.py
│   ├── simulator.py
│   ├── data_generation.md
│   └── <release>/
└── results/
    └── <release>/
```

- `plan/plan.yaml` defines the treatment, control, metrics, targets, features, sizes, and thresholds.
  The pipeline reads this file for its experiment configuration.
- `plan/plan.md` is generated from `plan.yaml` for readers and the LLM layer. Edit the YAML to update it.
- `data/simulator.py` is the data source named by `adapter` in `plan.yaml`.
- `data/data_generation.md` describes how the data is generated, including the online test data.
- `data/<release>/` contains one Parquet file per table for the run, including snapshots, assignments,
  delivery, outcomes, true effects, monitoring weeks, and the train, validation, and test splits.
- `results/<release>/` contains `report.md`, step reports from `01_etl.md` through `10_record.md`,
  `round.json`, `manifest.json` (hashes of results and data files), `model.joblib`, and a copy of `plan.yaml`.

`nsw_job_training/` holds documents only and is not registered until it has `plan/plan.yaml`.
Generated `data/<release>/` and `results/<release>/` folders are not committed to git.

## Where the experiment chooses its outcome

The code in `app/agents/` is the same for every experiment. It reads the primary outcome from the column
`outcome` and the long-window guardrail from `long_outcome`, and it takes everything else from `plan.yaml`.
An experiment chooses its outcomes in its own files:

- `plan.yaml`: `primary_column` and `long_column` name the data source's columns that become `outcome` and
  `long_outcome`; `primary_hours` and `long_hours` are the windows after assignment in which they are complete;
  `campaign_hours` is how long the treatment is valid (it defaults to `primary_hours`); `features`, `cuped` and
  `segments` name the model inputs. `primary` and `long_outcome` describe the two outcomes in words.
- `data/simulator.py` (or the loader of observed data): produces the columns and copies the named ones into
  `outcome` and `long_outcome`. It refuses a column it cannot produce or a window that ends too early.

## Keeping numbers and text consistent

- Type each number once in `plan.yaml`, as a setting.
- Text fields refer to settings by name: `{campaign_hours}`, `{first_holdout_share:%}`, `{online.minimum_lift:pp}`,
  `{budget_per_user:$}` or `{long_hours:days}`. The value is filled in when the plan is loaded; an unknown name
  stops the load.
- Each target names the setting the pipeline checks (`setting:`); an unknown setting stops the load.
- `plan.md` is generated (`render-plan`). A test fails when it is out of date, so CI catches a forgotten update.

## Commands

From `agent/`:

```bash
python -m pipelines.run_pipeline new my_experiment_01 --name "My experiment"   # copy _template
python -m pipelines.run_pipeline render-plan coupon_30d_retention               # write plan/plan.md
python -m pipelines.run_pipeline render-plan --check                            # fail if any plan.md is stale
python -m pipelines.run_pipeline run coupon_30d_retention --release demo-001 --first-at 2026-09-25T12:00:00Z
python -m pipelines.run_pipeline verify coupon_30d_retention demo-001
python -m pipelines.run_pipeline ask "Why was the decision hold?" --experiment coupon_30d_retention
python -m pipelines.run_pipeline ask "What did run009 decide?" --stream          # print progress events as they come
python -m pipelines.run_pipeline rag-index build                                # embed the corpus into a new vector snapshot
python -m pipelines.run_pipeline rag-index status                               # show the live snapshot and stale files
```

`run` reads `plan/plan.yaml`, runs every pipeline step, and writes the data to `data/<release>/` and the reports
to `results/<release>/`. `ask` sends a question to the LLM layer (Explain). It answers from the selected run and
from the RAG index, which covers `docs/tech knowledge/` and the Markdown files here: each `plan.md`,
`data_generation.md`, and the step reports of the newest runs.

With no `--experiment` or `--release`, `ask` finds them in the question; a question about results with
neither uses the newest run of `explain.default_experiment` and says so in its first sentence. When a vector
snapshot exists (`rag-index build`, Gemini embeddings, needs `GEMINI_API_KEY` and the `rag` extra), retrieval
fuses TF-IDF and vector results; otherwise it uses TF-IDF only. The API offers the same answer as a stream of
server-sent events at `POST /rounds/explain/stream`.
