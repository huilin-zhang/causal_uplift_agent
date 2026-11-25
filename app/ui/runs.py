"""Run Library records drawn from experiment plans and saved UI drafts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import ROOT
from app.data.store import Store
from app.rounds.evidence import list_releases, read_json, verify
from app.rounds.runner import registry, release_root

STAGES = (
    "User Snapshot", "Treatment", "Data Diagnostics", "Estimate", "Evaluate", "Policy",
    "Budget Optimise", "Online Policy Test", "Version Control & Evidence", "Update User Snapshot",
    "Production Monitoring",
)
SHORT_STAGES = (
    "User Snapshot", "Treatment", "Diagnostics", "Estimate", "Evaluate", "Policy",
    "Budget Optimise", "Online Test", "Version Control", "Update Snapshot", "Monitoring",
)
PHASES = ("Data", "Data", "Data", "Model", "Model", "Decide", "Decide", "Deploy", "Deploy", "Deploy", "Deploy")
STAGE_HANDOFFS = (
    ("Experimenter", "Eligibility rules and source data", "Versioned user snapshot"),
    ("Experimenter", "User snapshot and intervention plan", "Treatment and control assignments"),
    ("Auditor", "Assignments, covariates and outcomes", "Sample balance and data-quality checks"),
    ("Estimator", "Checked sample and analysis plan", "Effect estimates with uncertainty"),
    ("Evaluator", "Effect estimates and holdout data", "Model and ranking benchmarks"),
    ("Targeter", "Estimated uplift and eligibility rules", "Candidate targeting policy"),
    ("Allocator", "Candidate policy and budget", "Ranked audience within the offer cap"),
    ("Tester", "Candidate policy, baseline and traffic plan", "Randomized policy test readout"),
    ("Recorder", "Plan, reports and review decisions", "Versioned evidence"),
    ("Monitor", "Outcomes, contacts and monitoring rules", "Refreshed user snapshot"),
    ("Monitor", "Refreshed snapshot, online evidence and thresholds", "Feature drift and response log"),
)
RECORD_STAGES = ("User snapshot", "Treatment", "Data diagnostics", "Estimator", "Evaluator", "Policy",
                 "Budget optimizer", "Online policy test", "Version control and evidence",
                 "Update user snapshot", "Production monitoring")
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
    folder: Path | None = None
    record: dict | None = None


def library_runs(store: Store, docs: Path) -> list[Run]:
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
                pending + (("recorded" if row.frozen else "open"), "idle", "idle"),
                row.updated_at[:10], draft=plan,
            ))

    root = release_root()
    for key, spec in registry().items():
        metadata = (("Outcome", spec.primary), ("Evidence", "Simulated" if spec.simulation else "Observed"))
        paths = list_releases(root, key)
        for folder in paths:
            try:
                verify(folder, ("round.json",))
                record = read_json(folder / "round.json")
            except (ValueError, OSError, KeyError):
                continue
            states = tuple(record["stages"].get(stage, {}).get("status", "idle") for stage in RECORD_STAGES)
            runs.append(Run(
                f"{key}--{folder.name}",
                spec.name, f"{folder.name} · {spec.primary}", record["decision"].capitalize(), states,
                date=record["read_at"][:10], code=key, plan_version=spec.plan_version,
                arms=" · ".join(record["actions"]), metadata=metadata,
                report_note=f"{'Simulated' if spec.simulation else 'Observed'} round · Decision: {record['decision']}.",
                plan_path=ROOT / spec.plan, folder=folder, record=record,
            ))
        if not paths:
            runs.append(Run(
                key, spec.name, spec.primary, "Registered", ("idle",) * len(STAGES),
                code=key, plan_version=spec.plan_version, arms=" · ".join(a.name for a in spec.actions),
                metadata=metadata, plan_path=ROOT / spec.plan, report_note="The registered plan is ready to run.",
            ))
    nsw = docs / "02_nsw_job_training" / "01_experiment_plan.md"
    if not nsw.is_file():
        nsw = docs / "04_nsw_job_training" / "01_experiment_plan.md"
    if nsw.is_file():
        runs.append(Run(
            "nsw_job_training", "Job training (NSW)", "Offer of a subsidized NSW job vs no access to the program",
            "Planning", ("idle",) * len(STAGES), plan_path=nsw, code="nsw_job_training",
            metadata=(("Outcome", "1978 earnings (re78, US$)"), ("Data", "Historical randomized trial")),
        ))
    return runs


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
