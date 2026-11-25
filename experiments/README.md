# Experiments

Each subfolder is one experiment; the folder name is the experiment ID. Every experiment has the same layout,
because it is created from [_template/](_template/README.md):

```text
coupon_order_rate_01/
├── __init__.py
├── plan/
│   ├── plan.yaml            the plan: treatment, control, metrics, targets, features, sizes, thresholds.
│   │                        The only file the pipeline reads.
│   └── plan.md              generated from plan.yaml for readers and the LLM layer; do not edit
├── data/
│   ├── __init__.py
│   ├── simulator.py         the data source named by `adapter` in plan.yaml
│   ├── data_generation.md   how the data is generated, including the online test data
│   └── <release>/           data of one run: snapshots, assignments, outcomes, train/validation/test
└── results/
    └── <release>/           reports of one run: report.md, 01_etl.md ... 10_monitor.md, round.json,
                             manifest.json (hashes of the results and data files), model.joblib, plan.yaml copy
```

`nsw_job_training/` holds documents only and is not registered until it has `plan/plan.yaml`.
Generated `data/<release>/` and `results/<release>/` folders are not committed to git.

## Keeping numbers and text consistent

- Type each number once in `plan.yaml`, as a setting.
- Text fields refer to settings by name: `{primary_hours}`, `{first_holdout_share:%}`, `{online.minimum_lift:pp}`,
  `{budget_per_user:$}` or `{long_hours:days}`. The value is filled in when the plan is loaded; an unknown name
  stops the load.
- Each target names the setting the pipeline checks (`setting:`); an unknown setting stops the load.
- `plan.md` is generated (`render-plan`). A test fails when it is out of date, so CI catches a forgotten update.

## Commands

From `agent/`:

```bash
python -m pipelines.run_pipeline new my_experiment_01 --name "My experiment"   # copy _template
python -m pipelines.run_pipeline render-plan coupon_order_rate_01               # write plan/plan.md
python -m pipelines.run_pipeline render-plan --check                            # fail if any plan.md is stale
python -m pipelines.run_pipeline run coupon_order_rate_01 --release demo-001 --first-at 2026-09-25T12:00:00Z
python -m pipelines.run_pipeline verify coupon_order_rate_01 demo-001
python -m pipelines.run_pipeline ask "Why was the decision hold?" --experiment coupon_order_rate_01
```

`run` reads `plan/plan.yaml`, runs every pipeline step, and writes the data to `data/<release>/` and the reports
to `results/<release>/`. `ask` sends a question to the LLM layer (Explain). It answers from the selected run and
from the RAG index, which covers `docs/tech knowledge/` and the Markdown files here: each `plan.md`,
`data_generation.md`, and the step reports of the newest runs.
