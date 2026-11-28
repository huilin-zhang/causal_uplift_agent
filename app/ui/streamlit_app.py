"""Uplift System operator UI. Launch with streamlit run app/ui/streamlit_app.py."""

from __future__ import annotations

import os
import re
import sys
import threading
from html import escape
from pathlib import Path
from urllib.parse import urlencode
from uuid import uuid4

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.agents.catalog import experiments_root, registry  # noqa: E402
from app.agents.record import next_release, read_json, verify  # noqa: E402
from app.agents.report import REPORT_FORMAT  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.data.store import Store  # noqa: E402
from app.ui import report_view  # noqa: E402
from app.ui.runs import (  # noqa: E402
    PHASES,
    SHORT_STAGES,
    STAGE_HANDOFFS,
    STAGES,
    STATUS,
    Run,
    latest_review,
    library_runs,
    release_run_id,
    save_plan,
    save_review,
)

st.set_page_config(page_title="Uplift System", layout="wide")
settings = get_settings()


@st.cache_resource
def run_store(path: Path) -> Store:
    return Store(path)


@st.cache_resource
def warm_up() -> threading.Thread:
    """Import the modelling stack in the background after the first page is drawn.

    The first page needs only pandas and Streamlit. Running a simulation or asking the explainer needs
    scikit-learn, LightGBM, statsmodels and econml, which take several seconds to import on Windows.
    """
    def load() -> None:
        import app.agents.explain  # noqa: F401
        import app.agents.ml_workflow  # noqa: F401

    thread = threading.Thread(target=load, name="uplift-warm-up", daemon=True)
    thread.start()
    return thread


def render_explainer(run: Run | None) -> None:
    scope = run.id if run else "library"
    question = st.text_input("Question", placeholder="What did the online policy test show?", max_chars=2000)
    if st.button("Send", disabled=not question.strip()):
        from app.agents.explain import explain

        result = explain(experiments_root(), question, folder=run.folder if run else None)
        st.session_state.explainer_result = (scope, result)
    saved = st.session_state.get("explainer_result")
    state = saved[1] if saved and saved[0] == scope else None
    if state:
        st.text(state["answer"])
        st.caption(f"Provider · {state['provider']}" + (" (fallback)" if state.get("fallback") else ""))
        if state["citations"]:
            with st.expander("Sources"):
                for index, citation in enumerate(state["citations"], 1):
                    st.text(f"[{index}] {citation}")


def url(**params: str) -> str:
    return "?" + urlencode(params) if params else "?"


def plan_label(run: Run, path: Path | None = None) -> str:
    path = path or run.plan_path
    return path.stem if path and path.stem != "plan" else run.code or run.id


def navigate(**params: str) -> None:
    st.query_params.from_dict(params)
    st.rerun()


def header(page: str) -> None:
    active = 'aria-current="page"' if page == "library" else ""
    new_run = '<a class="btn btn-primary" href="?page=setup">+ New run</a>' if page != "setup" else ""
    airflow = 'aria-current="page"' if page == "airflow" else ""
    st.html(f"""
        <header class="uplift-header">
            <span class="uplift-brand">Uplift System</span>
            <nav aria-label="Main"><a class="{'nav-muted' if page == 'setup' else ''}" href="?" {active}>Library</a>
            <a href="?page=airflow" {airflow}>Airflow schedule</a></nav>
            {new_run}
        </header>
    """)


RUN_LABELS = {"coupon_30d_retention": "r001", "nsw_job_training": "r002"}
HIDDEN_SWITCHER_RUN_ID = "coupon_30d_retention_01-run001"


def run_label(run: Run) -> str:
    return RUN_LABELS.get(run.id, run.id)


def breadcrumb(run: Run | None = None, page: str = "", runs: list[Run] | None = None) -> None:
    parts = ['<a href="?">Library</a>']
    if run:
        parts.append(escape(run.treatment))
        run_link = escape(url(page="run", run=run.id), quote=True)
        label = escape(run_label(run))
        parts.append(f'<a href="{run_link}">{label}</a>' if page else label)
    if page:
        parts.append(escape(page))
    switcher = ""
    switchable_runs = [item for item in (runs or []) if item.id != HIDDEN_SWITCHER_RUN_ID]
    if run and switchable_runs and any(item.id != run.id for item in switchable_runs):
        target = "plan" if page == "Plan" else "run"
        switches = []
        for item in switchable_runs:
            href = escape(url(page=target, run=item.id), quote=True)
            selected = ' seg-on" aria-current="page"' if item.id == run.id else '"'
            switches.append(f'<a class="seg{selected} href="{href}">{escape(run_label(item))} · '
                            f'{escape(item.treatment)}</a>')
        switcher = f'<nav class="uplift-switcher" aria-label="Switch {target}">{"".join(switches)}</nav>'
    st.html(f'<div class="uplift-breadcrumb"><nav class="uplift-crumb" aria-label="Breadcrumb">'
            f'{" / ".join(parts)}</nav>{switcher}</div>')


def mark(status: str, describe: bool = True) -> str:
    glyph, label = STATUS[status]
    attrs = f'role="img" aria-label="{label}" title="{label}"' if describe else 'aria-hidden="true"'
    return f'<span class="uplift-mark {status}" {attrs}>{glyph}</span>'


def pill(run: Run) -> str:
    if run.id == "nsw_job_training":
        return '<span class="pill pill-n">Planning · no data yet</span>'
    cls = "pill-p" if run.status == "Plan frozen" else "pill-w"
    label = f"Simulated · {run.status.lower()}" if run.record and run.record["simulation"] else run.status
    return f'<span class="pill {cls}">{escape(label)}</span>'


def render_library(runs: list[Run]) -> None:
    treatments = list(dict.fromkeys(run.treatment for run in runs))
    selected = st.query_params.get("treatment", "")
    grouped = st.query_params.get("group", "1") != "0"
    chips = []
    for name in ("", *treatments):
        params = {"treatment": name, "group": str(int(grouped))}
        href = escape(url(**params), quote=True)
        count = sum(not name or run.treatment == name for run in runs)
        state = ' chip-on" aria-current="true"' if selected == name else '"'
        chips.append(f'<a class="chip{state} href="{href}">{escape(name or "All")} · {count}</a>')
    grouping = (
        f'<form method="get" class="uplift-group-toggle" aria-label="Run grouping">'
        f'<input type="hidden" name="treatment" value="{escape(selected)}">'
        f'<button type="submit" name="group" value="{int(not grouped)}" aria-pressed="{str(grouped).lower()}">'
        '<span aria-hidden="true"></span>Group by treatment</button></form>'
    )
    visible = [run for run in runs if not selected or run.treatment == selected]
    groups = [(name, [r for r in visible if r.treatment == name]) for name in treatments] if grouped else [("", visible)]
    content = []
    for name, group in groups:
        if not group:
            continue
        code = group[0].code
        rows = [f'<tr class="ghead"><th scope="rowgroup" colspan="5"><span class="treat">{escape(name)}</span>'
                f'<span class="run-code">{escape(code)}</span></th></tr>'] if name else []
        for run in group:
            link = escape(url(page="run", run=run.id), quote=True)
            date = f'<time datetime="{escape(run.date)}">{escape(run.date)}</time>' if run.date else ""
            result = "Round report available" if run.folder else "No results yet."
            stages = "".join(
                f"<li>{mark(status)}<span>{i} · {stage}</span></li>"
                for i, (stage, status) in enumerate(zip(SHORT_STAGES, run.stages, strict=True), 1)
            )
            rows.append(
                f'<tr class="grid"><th scope="row"><a href="{link}">{escape(run_label(run))}</a>{date}</th>'
                f'<td>{escape(run.description)}</td><td><ol class="uplift-stages">{stages}</ol></td>'
                f'<td>{pill(run)}</td><td>{result}</td></tr>'
            )
        content.append(f'<tbody>{"".join(rows)}</tbody>')
    legend = "".join(f"<span>{mark(key, False)}{label}</span>" for key, (_, label) in STATUS.items() if key != "recorded")
    st.html(
        '<section class="uplift-library"><h1>Library</h1>'
        '<div class="uplift-filters"><strong>Treatment</strong><nav aria-label="Filter by treatment">'
        f'{"".join(chips)}</nav>{grouping}</div>'
        '<div class="uplift-table-wrap" role="region" aria-label="Run Library" tabindex="0">'
        '<table class="uplift-table"><thead><tr class="grid grid-head">'
        '<th scope="col">Run</th><th scope="col">Treatment</th><th scope="col">Stages 1–10</th>'
        f'<th scope="col">Status</th><th scope="col">Key result</th></tr></thead>{"".join(content)}</table></div>'
        f'<div class="uplift-legend">{legend}</div></section>'
    )


def render_review(run: Run, store: Store) -> None:
    st.subheader("Run review")
    st.markdown("**Evidence from the stages**")
    st.table(pd.DataFrame({
        "Stage": STAGES, "Status": [STATUS[status][1] for status in run.stages],
    }), alt="Stage evidence for the run review")
    current = latest_review(store, run.id)
    if current:
        decision, reviewer, note = current
        st.write(f"Latest decision · {decision} · {reviewer}")
        if note:
            st.text(note)
    with st.form("run_review"):
        decision = st.radio("Decision", ["Advance", "Run again", "Wait", "Stop"], horizontal=True)
        reviewer = st.text_input("Reviewer")
        note = st.text_area("Rationale")
        if st.form_submit_button("Save decision", type="primary"):
            if reviewer.strip() and note.strip():
                save_review(store, run.id, decision, reviewer.strip(), note.strip())
                st.rerun()
            st.warning("Enter the reviewer and rationale.")
    st.caption("This records the review decision in the run history.")


def render_evidence(run: Run) -> None:
    if run.folder:
        verify(run.folder, ("report.md", "round.json"))
        report = (run.folder / "report.md").read_text(encoding="utf-8")
        with st.expander("Read the round report", expanded=True):
            st.markdown(report)
        for name in ("report.md", "round.json", "manifest.json"):
            st.download_button(f"Download {name}", lambda path=run.folder / name: path.read_bytes(),
                               file_name=name, key=f"round_{name}", on_click="ignore")
        if load_manifest(run.folder).get("report_format", 1) >= REPORT_FORMAT:
            export = run.folder / "exports" / "report.html"
            if st.button("Build report.html (every stage in one file)", key=f"export_{run.id}"):
                from app.agents.report_html import export_html

                export = export_html(run.folder)
            if export.is_file():
                st.download_button("Download report.html", lambda: export.read_bytes(), file_name=f"{run.id}.html",
                                   key=f"export_download_{run.id}", on_click="ignore")
    if run.plan_path:
        files = sorted(run.plan_path.parent.glob("0[2-4]_*.md"))
    else:
        files = []
    for path in files:
        if path.is_file():
            st.download_button(path.name, lambda path=path: path.read_bytes(), file_name=path.name,
                               key=f"evidence_{path.name}", on_click="ignore")
    if run.draft or run.plan_path:
        link = escape(url(page="plan", run=run.id), quote=True)
        st.html(f'<p class="uplift-action"><a href="{link}">{escape(plan_label(run))}</a></p>')


def render_stage(run: Run, stage: int) -> None:
    status = run.stages[stage]
    source, output = STAGE_HANDOFFS[stage]
    stage_label = "Open items" if status == "open" else STATUS[status][1]
    summary = ""
    if run.code == "coupon_30d_retention" and stage == 1:
        summary = '<p>Run the experiment: randomize users into four arms, issue the coupon and collect the results.</p>'
    status_styles = {"pass": "p", "recorded": "p", "fail": "f", "open": "w", "wait": "w",
                     "investigate": "w", "hold": "w", "advance": "p", "revert": "f"}
    # The Treatment stage states its own definition, so it skips the generic input and output box.
    handoff = "" if stage == 1 else (f'<div class="stage-handoff"><div><b>Input</b><br>{source}</div>'
                                     f'<div><b>Output</b><br>{output}</div></div>')
    st.html(
        f'<div class="stage-heading"><span>Stage {stage + 1} of {len(STAGES)} · {PHASES[stage]}</span>'
        f'<div class="heading-line"><h2>{escape(STAGES[stage])}</h2>'
        f'<span class="pill pill-{status_styles.get(status, "n")}">{stage_label}</span></div>{summary}</div>'
        f'{handoff}<h3 class="h3">Report</h3>'
    )
    if run.record and run.folder:
        manifest = load_manifest(run.folder)
        if manifest.get("report_format", 1) >= REPORT_FORMAT:
            report_view.render(run.folder, manifest, stage, run.id)
            if stage == 8:
                render_evidence(run)
            return
        else:
            st.info("This run was recorded before each stage report was saved as its own file, so the stage page "
                    "is not available. The round report below holds its results.")
            render_evidence(run)
            return
    if stage == 8:
        render_evidence(run)
    elif run.code == "coupon_30d_retention" and stage == 1:
        st.html("""
            <div class="proposal-report">
              <div class="definition"><b>Treatment definition</b><p>One single-use discount in US dollars worth 5%,
              15% or 25% of the customer's average historical spend per order ($25 with no order history), valid
              for the 7-day campaign. No coupon is the control, and 5% of users are a long-term no-coupon holdout.
              The unit is the user.</p></div>
              <b>Arms</b>
              <div class="report-table"><table>
                <thead><tr><th>T</th><th>Policy</th><th>Discount</th><th>At $25 average spend</th></tr></thead>
                <tbody>
                  <tr><td>0</td><td>No coupon</td><td>–</td><td>$0</td></tr>
                  <tr><td>1</td><td>Low</td><td>5%</td><td>$1.25 off</td></tr>
                  <tr><td>2</td><td>Medium</td><td>15%</td><td>$3.75 off</td></tr>
                  <tr><td>3</td><td>High</td><td>25%</td><td>$6.25 off</td></tr>
                </tbody>
              </table></div>
              <b>Allocation</b><p>25% per arm within the main experiment.</p>
            </div>
        """)
    elif status == "open":
        st.html('<p class="stage-note">See the plan document for the open items and planned analysis.</p>')
    elif status != "skip":
        st.html('<p class="stage-note">Evidence for this stage is pending. Run the simulation to produce it.</p>')


@st.cache_data(show_spinner=False, max_entries=32)
def _manifest(path: str, mtime: int) -> dict:
    return read_json(Path(path))


def load_manifest(folder: Path) -> dict:
    path = folder / "manifest.json"
    return _manifest(str(path), path.stat().st_mtime_ns)


def run_hero(run: Run, document: bool = False, document_path: Path | None = None) -> None:
    name = plan_label(run, document_path) if document else run_label(run)
    badge = f'<span class="treat">{escape(run.treatment)}</span>{pill(run)}'
    code = f'<span class="run-code">{escape(run.code)} · plan {run.plan_version}</span>' if run.code else ""
    meta = (*run.metadata, ("Plan", f"{run.plan_version}, {run.date}")) if run.plan_version else run.metadata
    details = "".join(f'<span><b>{key}</b> · {escape(value)}</span>' for key, value in meta)
    button = ""
    if document:
        href = escape(url(page="run", run=run.id), quote=True)
        button = f'<a class="btn" href="{href}">Back to run {escape(run_label(run))}</a>'
        title = (f'<div class="plan-caption">PLAN DOCUMENT · READ-ONLY</div><h1>{escape(name)}</h1>'
                 f'<div class="heading-line">{badge}{code}</div>')
    else:
        if run.plan_path or run.draft:
            href = escape(url(page="plan", run=run.id), quote=True)
            button = f'<a class="btn" href="{href}">{escape(plan_label(run))}</a>'
        arms = f'<span>{escape(run.arms)}</span>' if run.arms else ""
        title = (f'<div class="heading-line"><h1>{escape(name)}</h1>{badge}{code}</div>'
                 f'<div class="run-description"><span><b>Treatment</b> · {escape(run.description)}</span>{arms}</div>')
    if meta:
        title += f'<div class="run-metadata">{details}</div>'
    st.html(f'<div class="run-hero"><div>{title}</div>{button}</div>')


def launch_simulation(run: Run) -> None:
    spec = registry().get(run.code) if run.code else None
    if spec is None or not spec.simulation:
        return
    if not st.button("Run simulation", key=f"simulate_{run.id}", icon=":material/play_arrow:"):
        return

    # The plan's campaign calendar sets the dates; a plan without one runs from the current time.
    first_at = spec.campaign_start_time or pd.Timestamp.now(tz="UTC")
    release_id = next_release(experiments_root(), spec.experiment_id)
    try:
        with st.spinner("Running all eleven stages, fitting eight uplift models and logging them to MLflow. "
                        "This takes about four minutes…", show_time=True):
            from app.agents.ml_workflow import adapter_for, run_round

            folder = run_round(spec, adapter_for(spec), experiments_root(), release_id, first_at,
                               enable_mlflow=os.environ.get("UPLIFT_REGISTER_MLFLOW", "1") == "1")
    except (OSError, ValueError) as exc:
        st.error(f"Could not complete the simulation. {exc}")
        return
    navigate(page="run", run=release_run_id(spec, folder.name),
             stage="1")


def render_run(run: Run, store: Store, runs: list[Run]) -> None:
    breadcrumb(run, runs=runs)
    run_hero(run)
    st.html('<section class="llm" aria-label="Run report">'
            '<span class="llm-label">Run report · From the plan and run record</span>'
            f'<p>{escape(run.report_note or "No results recorded for this run.")}</p></section>')
    launch_simulation(run)
    stage_view(run, store)


ICONS = {"pass": ":material/check_circle:", "recorded": ":material/check_circle:", "advance": ":material/check_circle:",
         "fail": ":material/cancel:", "revert": ":material/cancel:", "wait": ":material/hourglass_top:",
         "hold": ":material/pause_circle:", "running": ":material/pending:", "open": ":material/error:",
         "investigate": ":material/error:", "idle": ":material/radio_button_unchecked:", "skip": ":material/block:"}


def select_stage(run_id: str, value: str) -> None:
    st.session_state[f"stage_{run_id}"] = value
    st.query_params["stage"] = value


@st.fragment
def stage_view(run: Run, store: Store) -> None:
    """Stage rail and report. Clicking a stage reruns only this fragment, without reloading the page."""
    default = "2" if run.code == "coupon_30d_retention" else "1"
    valid = {"review", *(str(i) for i in range(1, len(STAGES) + 1))}
    stage_param = st.session_state.get(f"stage_{run.id}") or st.query_params.get("stage", default)
    selected = stage_param if stage_param in valid else default
    with st.container(key="proposal_run_columns"):
        rail, panel = st.columns([1, 3])
        with rail, st.container(key="stage_rail"):
            for i, (stage, phase, status) in enumerate(zip(STAGES, PHASES, run.stages, strict=True)):
                if i == 0 or phase != PHASES[i - 1]:
                    st.html(f'<div class="phase">{("Data", "Model", "Decide", "Deploy").index(phase) + 1} · '
                            f'{phase.upper()}</div>')
                status_label = "Open items" if status == "open" else STATUS[status][1]
                with st.container(key=f"rail_{status}_{i}"):
                    st.button(f"**{i + 1} · {stage}**  \n{status_label}",
                              key=f"rail_{run.id}_{i}", width="stretch", icon=ICONS.get(status),
                              type="primary" if selected == str(i + 1) else "secondary",
                              on_click=select_stage, args=(run.id, str(i + 1)))
            st.html('<div class="phase">AFTER THE STAGES</div>')
            st.button("**Run review**  \nAdvance, run again, wait or stop", key=f"rail_{run.id}_review",
                      width="stretch", icon=":material/rate_review:",
                      type="primary" if selected == "review" else "secondary",
                      on_click=select_stage, args=(run.id, "review"))
        with panel, st.container(key="uplift_panel"):
            if selected == "review":
                render_review(run, store)
            else:
                render_stage(run, int(selected) - 1)


# Each setup mode has its own required planning fields and review step.
SETUP = {
    "Experiment": (
        ("Basics", (("treatment", "Treatment", False), ("name", "Run name", False),
                    ("question", "Research question and decision", True))),
        ("Population and arms", (("population", "Eligible population", True),
                                 ("arms", "Treatment arms and assignment split", True))),
        ("Metrics", (("metrics", "Primary metric, guardrails and outcome window", True),)),
        ("Data", (("data", "Data sources, snapshot and assignment keys", True),)),
        ("Analysis plan", (("analysis", "Estimators and decision rule", True),)),
        ("Review and freeze", ()),
    ),
    "Online policy test": (
        ("Policies", (("treatment", "Treatment", False), ("name", "Run name", False),
                      ("policies", "Candidate, current policy and versions", True))),
        ("Traffic", (("traffic", "Eligible traffic, split and ramp", True),)),
        ("Metrics and acceptance", (("metrics", "Primary metric, guardrails and win threshold", True),)),
        ("Data and logging", (("logging", "Assignment, contact and outcome logging", True),)),
        ("Stop and rollback", (("rollback", "Stop rules and fallback policy", True),)),
        ("Review and freeze", ()),
    ),
}


def open_items(plan: dict) -> list[tuple[int, str]]:
    return [
        (index, label)
        for index, (_, fields) in enumerate(SETUP[plan["mode"]])
        for key, label, _ in fields
        if not plan.get(key, "").strip()
    ]


def update_plan_field(plan: dict, field: str, widget_key: str) -> None:
    plan[field] = st.session_state[widget_key].strip()


def select_setup_step(editor: dict, step: int) -> None:
    editor["step"] = step


def render_setup(store: Store, run: Run | None = None) -> None:
    breadcrumb(run, "Edit draft" if run else "New run setup")
    # An unsaved setup keeps its identity while navigating between steps.
    if "new_run_id" not in st.session_state:
        st.session_state.new_run_id = f"run-{uuid4().hex[:12]}"
    run_id = run.id if run else st.session_state.new_run_id
    editor_key = f"setup_{run_id}"
    if editor_key not in st.session_state:
        st.session_state[editor_key] = {"step": 0, "plans": {}}
        if run and run.draft:
            st.session_state[editor_key]["plans"][run.draft["mode"]] = dict(run.draft)
    editor = st.session_state[editor_key]
    previous_mode = editor.get("mode", run.draft["mode"] if run and run.draft else "Experiment")
    with st.container(key="proposal_setup_title", horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="bottom"):
        st.html('<div class="setup-title"><h1>New run setup</h1>'
                '<p>Complete the required fields, then freeze the plan to create a read-only version.</p></div>')
        selected_mode = st.segmented_control(
            "What are you setting up", list(SETUP), default=previous_mode, key=f"mode_{run_id}",
            label_visibility="collapsed", wrap=True,
            format_func=lambda mode: "Experiment setup (stages 1–3)" if mode == "Experiment"
            else "Policy test setup (stage 8)",
        )
    editor["mode"] = selected_mode or previous_mode
    previous_plan = editor["plans"].get(previous_mode, {})
    plan = editor["plans"].setdefault(editor["mode"], {
        "mode": editor["mode"],
        "treatment": previous_plan.get("treatment", ""),
        "name": previous_plan.get("name", ""),
    })
    if editor["mode"] != previous_mode:
        editor["step"] = 0
    steps = SETUP[plan["mode"]]
    index = editor["step"]
    title, fields = steps[index]
    columns = st.container(key="proposal_setup_columns")
    with columns:
        rail, panel, open_panel = st.columns([1.1, 2.5, 1.35])
    pending = open_items(plan)
    with rail, st.container(key="proposal_setup_rail"):
        for i, (step, step_fields) in enumerate(steps):
            count = sum(step_index == i for step_index, _ in pending)
            detail = f"{count} open" if count else "Complete" if step_fields else "Lock the plan"
            state = "open" if count else "complete"
            with st.container(key=f"proposal_step_{state}_{i}"):
                st.button(
                    f"**{step}**  \n{detail}", key=f"setup_step_{i}", width="stretch",
                    type="primary" if i == index else "secondary",
                    icon=":material/priority_high:" if count else ":material/check:",
                    on_click=select_setup_step, args=(editor, i),
                )
    with panel, st.container(key="proposal_setup_form"):
        st.html(f'<div class="stage-heading"><span>Step {index + 1} of {len(steps)}</span><h2>{title}</h2></div>')
        for key, label, multiline in fields:
            widget = st.text_area if multiline else st.text_input
            widget_key = f"{run_id}_{plan['mode']}_{key}"
            missing = not plan.get(key)
            with st.container(key=f"proposal_field_{key}" if missing else f"proposal_filled_{key}"):
                widget(f"{label} :red[*]", value=plan.get(key, ""), key=widget_key,
                       on_change=update_plan_field, args=(plan, key, widget_key))
                if missing:
                    st.html('<span class="openflag">Open item: fill in before the plan freezes</span>')
        pending = open_items(plan)
        if not fields:
            st.write("Freeze the plan to save a read-only version in the Library.")
            render_plan_fields(plan)
        with st.container(horizontal=True, key="proposal_setup_actions"):
            if index > 0:
                st.button("Back", on_click=select_setup_step, args=(editor, index - 1))
            if index < len(steps) - 1:
                st.button("Next", type="primary", on_click=select_setup_step, args=(editor, index + 1))
                freeze = False
            else:
                freeze = st.button("Freeze plan", type="primary", disabled=bool(pending))
            save = st.button("Save draft")
        if save or freeze:
            try:
                save_plan(store, run_id, plan, freeze)
            except ValueError as exc:
                st.error(str(exc))
            else:
                del st.session_state[editor_key]
                if not run:
                    del st.session_state.new_run_id
                navigate(page="plan", run=run_id)
    with open_panel, st.container(key="proposal_setup_items"):
        st.html(f'<div class="open-heading">{mark("open", False)}<b>Open items · {len(pending)}</b></div>')
        if not pending:
            st.write("All required planning fields are complete.")
        else:
            st.html('<span class="proposal-help">Complete these required fields to freeze the plan.</span>')
        for i, label in pending:
            st.button(
                f"**{label}**  \nStep {i + 1} · {steps[i][0]}", key=f"open_{label}", width="stretch",
                on_click=select_setup_step, args=(editor, i),
            )


def render_plan_fields(plan: dict) -> None:
    for title, fields in SETUP[plan["mode"]]:
        if fields:
            st.markdown(f"### {title}")
        for key, label, _ in fields:
            st.markdown(f"**{label}**")
            st.text(plan.get(key) or "Open")


def plan_document(path: Path) -> str:
    """plan.yaml shown as one section per "# --- Title ---" block."""
    from app.services.knowledge import split_yaml

    sections = [f"## {title}\n\n```yaml\n{body}\n```" for title, body in split_yaml(path)]
    return "\n\n".join([f"# {path.parent.name} plan", *sections])


def render_plan(run: Run, runs: list[Run]) -> None:
    breadcrumb(run, "Plan", [item for item in runs if item.plan_path or item.draft])
    path = run.plan_path
    related = {}
    if path and path.suffix == ".md":
        related = {item.stem: item for item in path.parent.glob(f"{run.code}_*.md") if item.is_file()}
    path = related.get(st.query_params.get("plan"), path)
    run_hero(run, document=True, document_path=path)
    if run.draft is not None:
        body = None
        section_names = [title for title, fields in SETUP[run.draft["mode"]] if fields]
    elif path and path.is_file():
        document = path.read_text(encoding="utf-8")
        shown_text = plan_document(path) if path.suffix == ".yaml" else document
        for plan_id, related_path in related.items():
            shown_text = shown_text.replace(
                f"]({related_path.name})", f"]({url(page='plan', run=run.id, plan=plan_id)})"
            )
        _, _, body = shown_text.partition("\n")
        section_names = re.findall(r"^## (.+)$", body, re.MULTILINE)
        intro, *sections = re.split(r"^## .+$", body, flags=re.MULTILINE)
    else:
        st.info("No plan document is attached to this run.")
        return
    if run.draft is not None and run.status == "Planning":
        link = escape(url(page="setup", run=run.id), quote=True)
        st.html(f'<p class="uplift-action"><a href="{link}">Edit draft</a></p>')
        if pending := open_items(run.draft):
            render_plan_open_items([label for _, label in pending])
    elif body is not None and run.status == "Planning":
        pending_index = next((i for i, name in enumerate(section_names) if "待确定事项" in name), None)
        if pending_index is None:
            render_plan_open_items(["See the plan for outstanding data and analysis requirements."])
        else:
            items = re.findall(r"^\| ([^|]+?) \|", sections[pending_index], re.MULTILINE)[1:]
            render_plan_open_items(items, pending_index)
    with st.container(key="proposal_plan_columns"):
        rail, article = st.columns([1, 3])
    with rail:
        numbered_prefix = re.compile(r"^\d+\. ")
        links = "".join(
            f'<a class="toc-a" href="#plan-section-{index}"><span class="toc-n">{index + 1}</span>'
            f'{escape(numbered_prefix.sub("", name))}</a>' for index, name in enumerate(section_names)
        )
        st.html(f'<nav class="proposal-toc" aria-label="Contents"><div class="h3">Contents</div>{links}</nav>')
    with article, st.container(key="proposal_plan_article"):
        if body is not None:
            st.markdown(intro)
            for index, (name, text) in enumerate(zip(section_names, sections, strict=True)):
                st.header(name, anchor=f"plan-section-{index}")
                st.markdown(text)
            st.download_button(f"Download {plan_label(run, path)}", document, file_name=path.name,
                               mime="application/yaml" if path.suffix == ".yaml" else "text/markdown")
        else:
            for index, (title, fields) in enumerate(step for step in SETUP[run.draft["mode"]] if step[1]):
                st.header(title, anchor=f"plan-section-{index}")
                for key, label, _ in fields:
                    st.markdown(f"**{label}**")
                    st.text(run.draft.get(key) or "Open")


def render_plan_open_items(items: list[str], index: int | None = None) -> None:
    count = f" · {len(items)}" if index is not None else ""
    link = f'<a href="#plan-section-{index}">Go to open items</a>' if index is not None else ""
    entries = "".join(f'<li>{escape(item)}</li>' for item in items)
    st.html(f'<section class="plan-open-items" aria-label="Open items"><div class="open-heading">'
            f'{mark("open", False)}<b>Open items{count}</b>{link}</div><ul>{entries}</ul></section>')


def main() -> None:
    st.html(Path(__file__).with_name("proposal_fonts.css"))
    st.html(Path(__file__).with_name("uplift.css"))
    page = st.query_params.get("page", "library")
    header(page)
    warm_up()
    store = run_store(settings["paths"]["database"])
    runs = library_runs(store, experiments_root())
    run_id = st.query_params.get("run")
    run = next((candidate for candidate in runs if candidate.id == run_id), None)
    if run is None and run_id:
        run = next((candidate for candidate in runs if candidate.code == run_id), None)
    if page == "setup" and (run_id is None or (run and run.draft is not None and run.status == "Planning")):
        render_setup(store, run)
    elif page == "run" and run:
        render_run(run, store, runs)
    elif page == "plan" and run:
        render_plan(run, runs)
    elif page == "library":
        render_library(runs)
    elif page == "airflow":
        from app.ui import airflow

        airflow.render(runs)
    else:
        st.warning("This run or page could not be opened.")
    with st.container(key="uplift_explainer", horizontal=True, vertical_alignment="center"):
        st.html('<span class="chat-hint" aria-hidden="true">Ask a question</span>')
        with st.popover("Ask the Explainer a question"):
            st.html('<div class="chat-head"><b>Explainer</b></div>')
            render_explainer(run)


if __name__ == "__main__":
    main()
