"""Run Library records drawn from experiment plans and saved UI drafts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from app.agents.catalog import experiments_root, plan_doc_path, plan_name, plan_path, registry
from app.agents.record import data_folder, list_releases, read_json, verify
from app.data.store import Store

STAGES = (
    "ETL", "Treatment", "Data Diagnose", "Estimate", "Evaluate", "Policy",
    "Budget Optimize", "Online Test", "Monitor", "Record",
)
PHASES = ("Data", "Data", "Data", "Model", "Model", "Decide", "Decide", "Deploy", "Deploy", "Deploy")
RECORD_STAGES = ("ETL", "Treatment", "Data diagnose", "Estimate", "Evaluate", "Policy", "Budget optimize",
                 "Online test", "Monitor", "Record")
STATUS = {
    "pass": ("✓", "Passed"),
    "fail": ("×", "Failed"),
    "wait": ("…", "Waiting"),
    "running": ("•", "Running"),
    "open": ("!", "Plan has open items"),
    "idle": ("", "Not run"),
    "skip": ("/", "Does not apply"),
    "recorded": ("✓", "Recorded"),
    "hold": ("…", "Hold"),
    "investigate": ("!", "Investigate"),
    "advance": ("✓", "Advance"),
    "revert": ("×", "Revert"),
}


@dataclass
class Run:
    id: str
    treatment: str
    description: str
    status: str
    stages: tuple[str, ...]
    date: str = ""
    plan_path: Path | None = None
    draft: dict | None = None
    code: str = ""
    plan_version: str = ""
    arms: str = ""
    metadata: tuple[tuple[str, str], ...] = ()
    report_note: str = ""
    folder: Path | None = None  # results folder of a recorded run
    record: dict | None = None
    data: Path | None = None  # data folder of a recorded run


@lru_cache(maxsize=64)
def _record(folder: Path, mtime: int) -> dict:
    """Verified round.json, cached per folder and modification time."""
    verify(folder, ("round.json",))
    return read_json(folder / "round.json")


def _plan_shown(spec) -> Path:
    """plan.md (generated from plan.yaml) when it exists, otherwise plan.yaml itself."""
    doc = plan_doc_path(spec)
    return doc if doc.is_file() else plan_path(spec)


def release_run_id(spec, release: str) -> str:
    """The run's ID in the app: plan name, then run name, such as coupon_30d_retention_01-run001."""
    return f"{plan_name(spec)}-{release}"


def library_runs(store: Store, experiments: Path) -> list[Run]:
    runs = []
    if "ui_run_plans" in store.tables():
        rows = store.query("SELECT * FROM ui_run_plans ORDER BY updated_at DESC")
        for row in rows.itertuples():
            plan = json.loads(row.plan)
            pending = ("idle",) * 8 if row.frozen else (
                ("idle",) * 7 + ("open",) if plan["mode"] == "Online policy test" else ("open",) * 5 + ("idle",) * 3
            )
            runs.append(Run(
                row.run_id, plan["treatment"] or "Unspecified", plan["name"] or "Untitled run",
                "Plan frozen" if row.frozen else "Planning",
                pending + (("recorded" if row.frozen else "open"), "idle"),
                row.updated_at[:10], draft=plan,
            ))

    root = experiments_root()
    for key, spec in registry().items():
        metadata = (("Outcome", spec.primary), ("Evidence", "Simulated" if spec.simulation else "Observed"))
        paths = list_releases(root, key)
        for folder in paths:
            try:
                record = _record(folder, (folder / "round.json").stat().st_mtime_ns)
            except (ValueError, OSError, KeyError):
                continue
            states = tuple(record["stages"].get(stage, {}).get("status", "idle") for stage in RECORD_STAGES)
            runs.append(Run(
                release_run_id(spec, folder.name),
                spec.name, f"{folder.name} · {spec.primary}", record["decision"].capitalize(), states,
                date=record["read_at"][:10], code=key, plan_version=spec.plan_version,
                arms=" · ".join(record["actions"]), metadata=metadata,
                report_note=f"{'Simulated' if spec.simulation else 'Observed'} round · Decision: {record['decision']}.",
                plan_path=_plan_shown(spec), folder=folder, record=record, data=data_folder(folder),
            ))
        if not paths:
            runs.append(Run(
                key, spec.name, spec.primary, "Registered", ("idle",) * len(STAGES),
                code=key, plan_version=spec.plan_version, arms=" · ".join(a.name for a in spec.actions),
                metadata=metadata, plan_path=_plan_shown(spec), report_note="The registered plan is ready to run.",
            ))
    # Proposed experiment: no plan, data or run yet. Listed so the Library shows it as pending.
    runs.append(Run(
        "auto_loan_rate_discount", "Auto loan rate discount",
        "Interest rate discount on an auto loan vs the standard rate", "Planning", ("idle",) * len(STAGES),
        code="auto_loan_rate_discount", metadata=(("Outcome", "Loan default rate"), ("Data", "Not yet chosen")),
    ))
    nsw = experiments / "nsw_job_training" / "01_experiment_plan.md"  # documents only; no plan.yaml yet
    if nsw.is_file():
        runs.append(Run(
            "nsw_job_training", "Job training (NSW)", "Offer of a subsidized NSW job vs no access to the program",
            "Planning", ("idle",) * len(STAGES), plan_path=nsw, code="nsw_job_training",
            metadata=(("Outcome", "1978 earnings (re78, US$)"), ("Data", "Historical randomized trial")),
        ))
    return runs


def key_outcomes(record: dict | None) -> dict | None:
    """Headline results of a recorded round's online test, or None when the round has no online result.

    The baseline (incumbent) and uplift (candidate) policies are each compared with the same long-term
    no-coupon holdout on the primary outcome, so both lifts come from one comparison.
    """
    online = (record or {}).get("online") or {}
    try:
        baseline = online["versus_holdout"]["Incumbent"]["outcome"]
        uplift = online["versus_holdout"]["Candidate"]["outcome"]
        coverage = online["design"]["coverage_cap"]
    except (KeyError, TypeError):
        return None
    base = baseline["effect"]
    return {
        "baseline": baseline, "uplift": uplift, "coverage": coverage,
        # A relative change is only meaningful against a positive baseline lift.
        "relative": (uplift["effect"] - base) / base if base > 0 else None,
    }


def save_plan(store: Store, run_id: str, plan: dict, freeze: bool) -> None:
    with store.connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ui_run_plans (
                run_id TEXT PRIMARY KEY, plan TEXT NOT NULL, frozen INTEGER NOT NULL, updated_at TEXT NOT NULL
            )
        """)
        result = conn.execute("""
            INSERT INTO ui_run_plans VALUES (?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                plan = excluded.plan, frozen = excluded.frozen, updated_at = excluded.updated_at
            WHERE ui_run_plans.frozen = 0
        """, (run_id, json.dumps(plan), freeze, datetime.now(UTC).isoformat()))
        if result.rowcount != 1:
            raise ValueError("This plan has already been frozen.")


def latest_review(store: Store, run_id: str) -> tuple[str, str, str] | None:
    if "ui_run_reviews" not in store.tables():
        return None
    rows = store.query(
        """SELECT decision, reviewer, note FROM ui_run_reviews
           WHERE run_id = ? ORDER BY id DESC LIMIT 1""", (run_id,),
    )
    return None if rows.empty else tuple(rows.iloc[0])


def save_review(store: Store, run_id: str, decision: str, reviewer: str, note: str) -> None:
    with store.connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ui_run_reviews (
                id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, decision TEXT NOT NULL,
                reviewer TEXT NOT NULL, note TEXT NOT NULL, recorded_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            INSERT INTO ui_run_reviews (run_id, decision, reviewer, note, recorded_at) VALUES (?, ?, ?, ?, ?)
        """, (run_id, decision, reviewer, note, datetime.now(UTC).isoformat()))
