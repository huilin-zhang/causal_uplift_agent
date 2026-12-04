"""Airflow view: the weekly DAG, its tasks, and the rounds it and other triggers produced.

Airflow 3 does not run natively on Windows, so this page reads the DAG file with `ast` instead of importing
Airflow, and builds the run history from the release folders that the DAG task writes.
"""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.core.config import ROOT

DAG_FILE = ROOT / "infra" / "airflow" / "dags" / "uplift_round.py"
# The steps of one round in the order run_round runs them, grouped as in the README workflow diagram.
PHASES = (
    ("Data", "data", ("ETL", "Treatment", "Data Diagnose")),
    ("Model", "model", ("Estimate", "Evaluate")),
    ("Decide", "decide", ("Policy", "Budget Optimize")),
    ("Deploy", "deploy", ("Online Test", "Record", "Monitor")),
)
# What each DAG task does, shown under its box.
TASK_NOTES = {
    "prepare_data": "Runs ETL and writes the staged data",
    "build_round": "Runs the other nine steps and writes the release folder",
    "review_round": "Verifies the round; fails if it needs investigation",
}
TRIGGERS = {"weekly": "Scheduled (Airflow)", "ui": "Manual (web app)", "demo": "Manual (CLI / Docker)",
            "ci": "CI test"}


@st.cache_data(show_spinner=False)
def parse_dag(path: str, mtime: float) -> dict:
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    info: dict = {"tasks": [], "edges": []}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for decorator in node.decorator_list:
                call = decorator if isinstance(decorator, ast.Call) else None
                name = getattr(call.func if call else decorator, "id", None)
                if name == "dag" and call:
                    for keyword in call.keywords:
                        try:
                            info[keyword.arg] = ast.literal_eval(keyword.value)
                        except ValueError:
                            info[keyword.arg] = ast.unparse(keyword.value)
                elif name == "task":
                    info["tasks"].append({"task_id": node.name, "doc": ast.get_docstring(node) or "",
                                          "lines": f"{node.lineno}–{node.end_lineno}"})
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args:
            inner = node.args[0]
            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                info["edges"].append((inner.func.id, node.func.id))
    return info


def task_chain(dag: dict) -> list[str]:
    """DAG task IDs in run order, following the parsed dependencies."""
    tasks = [task["task_id"] for task in dag["tasks"]]
    after = dict(dag["edges"])
    targets = {b for _, b in dag["edges"]}
    chain = [task for task in tasks if task not in targets][:1]
    while chain and after.get(chain[-1]) and after[chain[-1]] not in chain:
        chain.append(after[chain[-1]])
    return chain + [task for task in tasks if task not in chain]


def task_graph(dag: dict) -> str:
    """The three Airflow tasks in a row, then the ten steps of a round in four phase groups."""
    tasks = "".join(f'<li><b>{escape(name)}</b><span>{escape(TASK_NOTES.get(name, ""))}</span></li>'
                    for name in task_chain(dag))
    phases = "".join(
        f'<section class="phase-box phase-{key}" aria-label="{i} · {name}"><h4>{i} · {name}</h4><ol>'
        + "".join(f"<li>{escape(step)}</li>" for step in steps) + "</ol></section>"
        for i, (name, key, steps) in enumerate(PHASES, 1)
    )
    return (f'<div class="dag-graph"><ol class="dag-tasks" aria-label="Airflow tasks in run order">{tasks}</ol>'
            '<p class="dag-caption">Steps of one round. prepare_data runs ETL; build_round runs the rest.</p>'
            f'<div class="dag-phases">{phases}</div></div>')


def describe_cron(cron: str) -> str:
    days = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    try:
        minute, hour, _, _, weekday = cron.split()
        return f"Every {days[int(weekday) % 7]} at {int(hour):02d}:{int(minute):02d} UTC"
    except ValueError:
        return cron


def render(runs: list) -> None:
    st.html('<div class="setup-title"><h1>Pipeline schedule · Airflow</h1>'
            '<p>The weekly Airflow DAG that builds, checks and records one coupon round. This page reads the DAG '
            'file and the round folders it writes; it does not need a running Airflow server.</p></div>')
    if not DAG_FILE.is_file():
        st.warning("The DAG file is missing.")
        return
    dag = parse_dag(str(DAG_FILE), DAG_FILE.stat().st_mtime)
    cols = st.columns(4)
    cols[0].metric("DAG", dag.get("dag_id", "—"))
    # The DAG file is ready but not deployed, so nothing fires on the cron yet.
    cols[1].metric("Schedule", "Pending")
    cols[2].metric("Next run (UTC)", "Pending")
    cols[3].metric("Rounds on disk", len([r for r in runs if r.folder]))
    planned = describe_cron(dag.get("schedule", ""))
    st.html('<p class="stage-note">The DAG is not deployed to an Airflow server yet, so no run is scheduled. '
            f'Once it is deployed, it runs {escape(planned[:1].lower() + planned[1:])}.</p>')
    defaults = dag.get("default_args", {})
    st.dataframe(pd.DataFrame([
        {"Setting": "Cron", "Value": dag.get("schedule")}, {"Setting": "Start date", "Value": str(dag.get("start_date"))},
        {"Setting": "Catch up missed runs", "Value": str(dag.get("catchup"))},
        {"Setting": "Max active runs", "Value": str(dag.get("max_active_runs"))},
        {"Setting": "Task retries / delay", "Value": str(defaults.get("retries", defaults)) if isinstance(defaults, dict)
         else str(defaults)},
        {"Setting": "Tags", "Value": ", ".join(dag.get("tags", []))},
        {"Setting": "File", "Value": DAG_FILE.relative_to(ROOT).as_posix()}]), hide_index=True, width="stretch")

    st.html('<h3 class="h3 stage-section">Task graph</h3><p class="stage-note">prepare_data runs the ETL step: it generates the simulated '
            'user snapshots and stages them. build_round runs the other nine steps through run_round on the staged data '
            'and writes an immutable release folder; with UPLIFT_REGISTER_MLFLOW=1 it also registers the model in '
            'MLflow. review_round verifies the hashes, stores the round in the Explain round memory, and fails the DAG '
            'run when the round needs investigation.</p>' + task_graph(dag))

    st.html('<h3 class="h3 stage-section">Run history</h3><p class="stage-note">One row per release folder. '
            'Scheduled runs are named weekly-&lt;logical date&gt;. A run whose round needs investigation shows '
            'review_round as failed, as Airflow would.</p>')
    rows = []
    for run in runs:
        if not run.folder or not run.record:
            continue
        record = run.record
        prefix = run.folder.name.split("-", 1)[0]
        blocked = record.get("blocked_reason") or record["decision"] == "investigate"
        timings = record.get("timings", {})
        rows.append({"Release": run.folder.name, "Trigger": TRIGGERS.get(prefix, "Manual"),
                     "Logical date": record["read_at"][:10],
                     "Created": datetime.fromtimestamp(run.folder.stat().st_mtime, UTC).strftime("%Y-%m-%d %H:%M"),
                     "build_round": "success", "review_round": "failed" if blocked else "success",
                     "Decision": record["decision"], "Duration (s)": round(sum(timings.values()), 1) if timings else None})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        timed = [run for run in runs if run.record and run.record.get("timings")]
        if timed:
            choice = st.selectbox("Stage durations for", [run.folder.name for run in timed], key="airflow_run")
            record = next(run.record for run in timed if run.folder.name == choice)
            start, bars = 0.0, []
            for stage, seconds in record["timings"].items():
                bars.append({"Stage": stage, "start": start, "end": start + seconds, "seconds": seconds})
                start += seconds
            chart = alt.Chart(pd.DataFrame(bars)).mark_bar(color="#2350D8").encode(
                x=alt.X("start:Q", title="Seconds from task start"), x2="end:Q",
                y=alt.Y("Stage:N", sort=None, title=None), tooltip=["Stage", "seconds"])
            st.altair_chart(chart.properties(height=260), width="stretch")
    else:
        st.info("No rounds yet. Use Run simulation on a registered run, or run the DAG.")
    with st.expander("How to run the DAG"):
        st.markdown(
            "Airflow 3 runs on Linux, macOS, WSL or Docker. From the project folder:\n\n"
            "```bash\nexport AIRFLOW__CORE__DAGS_FOLDER=$PWD/infra/airflow/dags PYTHONPATH=$PWD\n"
            "export UPLIFT_REGISTER_MLFLOW=1\n"
            "airflow dags test uplift_coupon_weekly 2026-11-30   # one run without the scheduler\n"
            "airflow standalone                                   # scheduler and UI at http://localhost:8080\n```\n\n"
            "The same task code runs when you press **Run simulation** in this app; that run is labeled "
            "Manual (web app).")
    with st.expander("DAG source"):
        st.code(DAG_FILE.read_text(encoding="utf-8"), language="python")
