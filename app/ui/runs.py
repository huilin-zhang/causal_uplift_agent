"""Run Library records drawn from plans, pipeline artifacts, and saved UI drafts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from app.data.store import Store

STAGES = (
    "User Snapshot", "Treatment", "Data Diagnostics", "Estimate", "Evaluate", "Policy",
    "Budget Optimise", "Online Policy Test", "Version Control & Evidence", "Update User Snapshot",
)
SHORT_STAGES = (
    "User Snapshot", "Treatment", "Diagnostics", "Estimate", "Evaluate", "Policy",
    "Budget Optimise", "Online Test", "Version Control", "Update Snapshot",
)
PHASES = ("Data", "Data", "Data", "Model", "Model", "Decide", "Decide", "Deploy", "Deploy", "Deploy")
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
)
STATUS = {
    "pass": ("✓", "Passed"),
    "fail": ("×", "Failed"),
    "wait": ("…", "Waiting"),
    "running": ("•", "Running"),
    "open": ("!", "Plan has open items"),
    "idle": ("", "Not run"),
    "skip": ("/", "Does not apply"),
    "recorded": ("✓", "Recorded"),
}


@dataclass
class Run:
    id: str
    treatment: str
    description: str
    status: str
    stages: tuple[str, ...]
    date: str = ""
    result: str = ""
    plan_path: Path | None = None
    draft: dict | None = None
    code: str = ""
    plan_version: str = ""
    arms: str = ""
    metadata: tuple[tuple[str, str], ...] = ()
    report_note: str = ""


def load_report(reports: Path, name: str) -> dict | None:
    path = reports / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def library_runs(store: Store, docs: Path, reports: Path) -> list[Run]:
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

    runs.extend([
        Run(
            "coupon_order_rate_01", "Coupon", "Coupon at three discount levels (5%, 15%, 25%) vs no coupon",
            "Planning", ("open", "open", "open", "open", "idle", "open", "open", "idle", "open", "open"),
            date="2026-10-27", code="coupon_order_rate_01", plan_version="v1.1",
            arms="T0 no coupon · T1 5% · T2 15% · T3 25% of a personal threshold",
            metadata=(("Outcome", "At least one completed restaurant order within 168 h of assignment"),
                      ("Unit", "User, stratified by threshold band and user type")),
            report_note=("The plan defines four arms, a 168-hour outcome window, and a Bonferroni-adjusted "
                         "decision rule for the three primary comparisons. Resolve the open items in the plan "
                         "before recruiting users."),
            plan_path=docs / "01_coupon_orderRate" / "01_experiment_plan.md",
        ),
        Run(
            "nsw_job_training", "Job training (NSW)", "Offer of a subsidized NSW job vs no access to the program",
            "Planning", ("idle", "idle", "idle", "idle", "idle", "idle", "open", "skip", "idle", "skip"),
            date="2026-11-10", code="nsw_job_training_04", plan_version="v0.1",
            arms="T0 control · T1 offered NSW (intention to treat)",
            metadata=(("Outcome", "1978 earnings (re78, US$)"), ("Data", "Historical randomized trial")),
            report_note=("The plan fixes the questions, methods and decision rules for reanalysis of the "
                         "historical trial. The source data and run results are pending."),
            plan_path=docs / "04_nsw_job_training" / "01_experiment_plan.md",
        ),
    ])
    experiment = load_report(reports, "experiment.json")
    summary = load_report(reports, "benchmark_summary.json")
    gates = load_report(reports, "gates.json")
    if experiment or summary:
        checks = (gates or {}).get("checks", {})
        diagnostic = "idle"
        if experiment:
            diagnostic = "pass" if experiment["srm"]["passed"] and experiment["balance"]["passed"] else "fail"
        evaluate = "idle"
        policy = "idle"
        if summary:
            evaluate = "recorded"
            if "qini_beats_random" in checks and "qini_beats_kmeans" in checks:
                evaluate = "pass" if checks["qini_beats_random"] and checks["qini_beats_kmeans"] else "fail"
            if "policy_value_vs_risk" in checks:
                policy = "pass" if checks["policy_value_vs_risk"] else "fail"
        result = ""
        if experiment:
            estimate = 100 * experiment["ate_lin"]["estimate"]
            result = f"Churn reduction (Lin) {estimate:.2f} pp in simulation."
        runs.append(Run(
            "retention-simulation", "Retention offer", "Simulated subscription retention offer",
            "Results available",
            (("recorded",) * 2 if experiment else ("idle",) * 2)
            + (diagnostic, "recorded" if experiment else "idle", evaluate, policy,
               "idle", "idle", "recorded", "idle"),
            result=result,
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
