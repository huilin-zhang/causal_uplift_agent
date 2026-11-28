# Experiment template

`python -m pipelines.run_pipeline new <experiment_id> --name "<name>"` copies this folder to
`experiments/<experiment_id>/` and fills in the ID and name, so every experiment has the same layout as
`coupon_30d_retention`:

```text
<experiment_id>/
├── __init__.py
├── plan/
│   ├── plan.yaml            the plan; the only file the pipeline reads
│   └── plan.md              generated from plan.yaml (render-plan); do not edit
├── data/
│   ├── __init__.py
│   ├── simulator.py         the data source named by `adapter` in plan.yaml
│   ├── data_generation.md   how the data is generated
│   └── <release>/           data of each run as Parquet files, including all simulated data (written by the pipeline)
└── results/
    └── <release>/           reports of each run (written by the pipeline)
```

This README is not copied. The template is skipped by the registry and the RAG index.
