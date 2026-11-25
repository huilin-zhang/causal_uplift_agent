"""Airflow view: the weekly DAG, its tasks, and the rounds it and other triggers produced.

Airflow 3 does not run natively on Windows, so this page reads the DAG file with `ast` instead of importing
Airflow, and builds the run history from the release folders that the DAG task writes.
"""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.core.config import ROOT

DAG_FILE = ROOT / "infra" / "airflow" / "dags" / "uplift_round.py"
STAGES = ("Treatment", "Data diagnose", "Estimate", "Evaluate", "Policy", "Budget optimize", "Online test",
          "Record", "Monitor")  # the steps build_round runs; prepare_data runs the ETL step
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


def next_run(cron: str, now: datetime) -> datetime | None:
    """Next fire time for a 'minute hour * * weekday' cron, the only form this DAG uses."""
    try:
        minute, hour, _, _, weekday = cron.split()
        target = (int(weekday) - 1) % 7  # cron Monday = 1; Python Monday = 0
        candidate = now.replace(hour=int(hour), minute=int(minute), second=0, microsecond=0)
        candidate += timedelta(days=(target - candidate.weekday()) % 7)
        return candidate if candidate > now else candidate + timedelta(days=7)
    except ValueError:
        return None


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
    now = datetime.now(UTC)
    upcoming = next_run(dag.get("schedule", ""), now)
    cols = st.columns(4)
    cols[0].metric("DAG", dag.get("dag_id", "—"))
    cols[1].metric("Schedule", describe_cron(dag.get("schedule", "")))
    cols[2].metric("Next run (UTC)", upcoming.strftime("%Y-%m-%d %H:%M") if upcoming else "—")
    cols[3].metric("Rounds on disk", len([r for r in runs if r.folder]))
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
            'and writes an immutable release folder. review_round verifies the hashes, stores the round in the Explain '
            'round memory, and fails the DAG run when the round needs investigation.</p>')
    stage_nodes = " -> ".join(f'"{s}"' for s in STAGES)
    edges = "\n".join(f'"{a}" -> "{b}" [penwidth=2];' for a, b in dag["edges"])
    st.graphviz_chart(f"""
        digraph {{
          rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2fd", color="#2350D8",
                            fontname="Helvetica", fontsize=11];
          subgraph cluster_build {{ label="build_round: app.agents.ml_workflow.run_round"; color="#8A93A3";
            fontname="Helvetica"; fontsize=11; node [fillcolor="#ffffff", color="#8A93A3"]; {stage_nodes}; }}
          "build_round"; "review_round"; "MLflow registry" [shape=cylinder, fillcolor="#f6f7f9"];
          "Release folder" [shape=folder, fillcolor="#f6f7f9"]; "Staged data" [shape=folder, fillcolor="#f6f7f9"];
          "prepare_data" -> "Staged data" [style=dashed]; "Staged data" -> "build_round" [style=dashed];
          {edges}
          "build_round" -> "Treatment" [style=dashed, arrowhead=none];
          "Monitor" -> "Release folder" [style=dashed]; "build_round" -> "MLflow registry" [style=dashed,
            label="UPLIFT_REGISTER_MLFLOW=1", fontsize=9];
        }}""", width="stretch")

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
