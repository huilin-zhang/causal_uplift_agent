"""Airflow 3 schedule for the registered coupon simulation: ETL, then the round, then the review."""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow.sdk import dag, get_current_context, task

EXPERIMENT = "coupon_order_rate_01"


def _this_run():
    """Spec, release name and first assignment time for the current schedule date."""
    import pandas as pd

    from app.agents.ml_workflow import registry

    spec = registry()[EXPERIMENT]
    run_day = pd.Timestamp(get_current_context()["data_interval_end"])
    release = f"weekly-{run_day.strftime('%Y%m%dT%H%M%SZ')}"
    # End the simulated follow-up at the schedule date.
    horizon = 2 * (spec.long_hours + spec.label_lag_hours) + 24
    first_at = run_day - pd.Timedelta(hours=horizon)
    spec = spec.model_copy(update={"seed": spec.seed + run_day.toordinal()})
    return spec, release, first_at


@dag(
    dag_id="uplift_coupon_weekly",
    schedule="0 6 * * 1",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    max_active_runs=1,
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=10)},
    tags=["uplift", "simulation"],
)
def uplift_coupon_weekly():
    @task
    def prepare_data() -> str:
        """ETL: generate (simulation) or extract the round's user snapshots and stage them for the round."""
        from app.agents import etl
        from app.agents.ml_workflow import adapter_for, experiments_root

        spec, release, first_at = _this_run()
        staging = etl.staging_folder(experiments_root(), spec.experiment_id, release)
        if not (staging / "etl.json").is_file():
            etl.save(etl.prepare(spec, adapter_for(spec), first_at), staging)
        return str(staging)

    @task
    def build_round(staging: str) -> str:
        """Run the other nine pipeline steps on the staged data and write an immutable release folder."""
        import os
        from pathlib import Path

        from app.agents import etl
        from app.agents.ml_workflow import adapter_for, experiments_root, run_round
        from app.agents.record import release_folder, verify

        spec, release, first_at = _this_run()
        root = experiments_root()
        folder = release_folder(root, spec.experiment_id, release)
        if not folder.exists():
            run_round(spec, adapter_for(spec), root, release, first_at, prepared=etl.load(Path(staging)),
                      enable_mlflow=os.environ.get("UPLIFT_REGISTER_MLFLOW") == "1")
        verify(folder)
        return str(folder)

    @task
    def review_round(location: str) -> dict:
        """Add the round to the Explain round memory, remove its ETL staging folder, and fail the DAG run
        when the round needs investigation."""
        import shutil
        from pathlib import Path

        from app.agents import etl
        from app.agents.explain_memory import remember
        from app.agents.ml_workflow import experiments_root
        from app.agents.record import read_json

        folder = Path(location)
        record = read_json(folder / "round.json")
        remember(folder, experiments_root())
        # The verified data folder now holds the snapshots; the staged copy is no longer needed.
        shutil.rmtree(etl.staging_folder(experiments_root(), record["experiment_id"], record["release_id"]),
                      ignore_errors=True)
        if record.get("blocked_reason") or record["decision"] == "investigate":
            raise ValueError(record.get("blocked_reason") or "Online checks require investigation; see the round record.")
        return {"release": record["release_id"], "decision": record["decision"]}

    review_round(build_round(prepare_data()))


uplift_coupon_weekly()
