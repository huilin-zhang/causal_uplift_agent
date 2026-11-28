"""ETL · extracts, transforms and loads the user snapshots a round needs.

For a simulated experiment the ETL step generates the data with the experiment's simulator (the
adapter's snapshot method, for example the coupon simulator). For an observed experiment the same
step would read and transform the source tables. Every snapshot must pass the point-in-time contract
before a later step uses it.

The Airflow DAG runs prepare() as its own task and saves the result to a staging folder inside the
experiment's data folder (data/.staging/<release>); the round task then loads it and the review task
removes it. Run without Airflow, the round calls prepare() itself. Both give the same data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.agents.contracts import KEY, ExperimentAdapter, RoundBlocked, RoundSpec, round_dates
from app.agents.record import DATA, checked, read_frame, read_json, save_frame, table_file, write_json


@dataclass
class Prepared:
    """The snapshots a round reads before any treatment is assigned."""

    first: pd.DataFrame  # eligible users for the first randomized treatment
    online: pd.DataFrame  # an independent cohort for the online policy test
    screening: dict | None  # upstream exclusion counts, when the source reports them
    report: dict


def snapshot_report(frame: pd.DataFrame, spec: RoundSpec, cutoff: pd.Timestamp) -> dict:
    columns = {KEY, "stratum", "feature_time", "available_time", spec.cuped, *spec.features, *spec.segments}
    missing = sorted(columns.difference(frame))
    if missing:
        return {"status": "investigate", "missing_columns": missing}
    late = (frame["feature_time"].isna() | frame["available_time"].isna()
            | frame["feature_time"].gt(cutoff) | frame["available_time"].gt(cutoff)
            | frame["available_time"].lt(frame["feature_time"]))
    bad = ~np.isfinite(frame[list(dict.fromkeys((*spec.features, spec.cuped)))].to_numpy(dtype=float)).all(axis=1)
    duplicate = int(frame[KEY].duplicated().sum())
    null_keys = int(frame[[KEY, "stratum"]].isna().any(axis=1).sum())
    return {"status": "investigate" if late.any() or bad.any() or duplicate or null_keys or frame.empty else "pass",
            "rows": len(frame), "duplicate_users": duplicate, "missing_keys": null_keys,
            "late_or_invalid_feature_rows": int(late.sum()), "invalid_feature_rows": int(bad.sum()),
            "cutoff": cutoff.isoformat(), "feature_version": spec.feature_version,
            "strata": frame["stratum"].value_counts().to_dict()}


def check(frame: pd.DataFrame, spec: RoundSpec, cutoff: pd.Timestamp) -> dict:
    """The point-in-time contract; stops the round when a snapshot breaks it."""
    report = snapshot_report(frame, spec, cutoff)
    if report["status"] != "pass":
        raise RoundBlocked(f"Snapshot contract failed. {json.dumps(report, default=str)}")
    return report


def extract(adapter: ExperimentAdapter, stage: str, n: int, seed: int, cutoff: pd.Timestamp,
            previous: pd.DataFrame | None = None) -> pd.DataFrame:
    """One user snapshot at a cutoff. A simulated experiment generates it; an observed one would read it."""
    return adapter.snapshot(stage, n, seed, cutoff, previous)


def prepare(spec: RoundSpec, adapter: ExperimentAdapter, first_at: pd.Timestamp) -> Prepared:
    """Build the first-experiment snapshot and the policy-test cohort for one round."""
    first_at, _, online_at, _, _ = round_dates(spec, first_at)
    first = extract(adapter, "first", spec.first_users, spec.seed, first_at).sort_values(KEY)
    # The policy-test cohort is an independent draw, so building it before the first read changes no values.
    online = extract(adapter, "online", spec.online.users, spec.seed + 105, online_at).sort_values(KEY)
    screening = adapter.screening(spec.first_users, spec.seed + 1) if hasattr(adapter, "screening") else None
    snapshots = {"first": {"rows": len(first), "cutoff": first_at.isoformat(), "file": "first_snapshot.parquet"},
                 "online": {"rows": len(online), "cutoff": online_at.isoformat(), "file": "online_snapshot.parquet"}}
    if spec.city_time_zone:
        for item in snapshots.values():
            item["cutoff_local"] = pd.Timestamp(item["cutoff"]).tz_convert(spec.city_time_zone).isoformat()
            item["time_zone"] = spec.city_time_zone
    report = {"source": "simulated" if spec.simulation else "observed",
              "generator": f"{type(adapter).__module__}:{type(adapter).__name__}", "snapshots": snapshots}
    return Prepared(first, online, screening, report)


def staging_folder(root: Path, experiment: str, release: str) -> Path:
    """Where the Airflow ETL task leaves a round's prepared data: experiments/<exp>/data/.staging/<release>.
    The dot keeps it out of the release list and the RAG index."""
    return root / checked(experiment) / DATA / ".staging" / checked(release)


def save(prepared: Prepared, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    # Parquet keeps exact dtypes and timestamps, like the release data files.
    save_frame(folder, "first", prepared.first)
    save_frame(folder, "online", prepared.online)
    write_json(folder / "etl.json", {"screening": prepared.screening, "report": prepared.report})
    return folder


def load(folder: Path) -> Prepared:
    meta = read_json(folder / "etl.json")
    report = {**meta["report"], "staged": folder.as_posix()}
    return Prepared(read_frame(folder / table_file("first")), read_frame(folder / table_file("online")),
                    meta["screening"], report)
