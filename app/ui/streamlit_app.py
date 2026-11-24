"""Uplift System operator UI. Launch with streamlit run app/ui/streamlit_app.py."""

from __future__ import annotations

import re
import sys
from html import escape
from pathlib import Path
from urllib.parse import urlencode
from uuid import uuid4

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.agents.graph import run_agent  # noqa: E402
from app.agents.policy_agent import load_scores  # noqa: E402
from app.agents.state import build_deps  # noqa: E402
from app.causal.policy import policy_summary, rank_by_net_value, rank_by_risk  # noqa: E402
from app.core.config import ROOT, get_settings  # noqa: E402
from app.data.store import Store  # noqa: E402
from app.ui.runs import (  # noqa: E402
    PHASES,
    SHORT_STAGES,
    STAGE_HANDOFFS,
    STAGES,
    STATUS,
    Run,
    latest_review,
    library_runs,
    load_report,
    save_plan,
    save_review,
)

st.set_page_config(page_title="Uplift System", layout="wide")
settings = get_settings()
reports = Path(settings["paths"]["artifacts"]) / "reports"
docs = ROOT / "docs" / "experiment"


@st.cache_resource
def deps():
    return build_deps(settings)


@st.cache_resource
def run_store(path: Path) -> Store:
    return Store(path)


def render_diagnostics(experiment: dict) -> None:
    c = st.columns(3)
    c[0].metric("Subscribers", f"{experiment['n']:,}")
    c[1].metric("SRM p-value", f"{experiment['srm']['p_value']:.3f}", "pass" if experiment["srm"]["passed"] else "FAIL")
    c[2].metric("Max |SMD|", f"{experiment['balance']['max_abs_smd']:.3f}", "pass" if experiment["balance"]["passed"] else "FAIL")
    st.subheader("Covariate balance (SMD)")
    st.bar_chart(pd.Series(experiment["balance"]["smd"], name="SMD"), alt="Standardized differences by covariate")


def render_estimate(experiment: dict) -> None:
    lin, dim = experiment["ate_lin"], experiment["ate_diff_in_means"]
    st.metric("Churn reduction (Lin)", f"{100 * lin['estimate']:.2f} pp",
              f"95% CI {100 * lin['ci_low']:.2f} to {100 * lin['ci_high']:.2f}", delta_color="off")
    st.caption(
        f"Difference in means: {100 * dim['estimate']:.2f} pp (95% CI {100 * dim['ci_low']:.2f} to "
        f"{100 * dim['ci_high']:.2f}). Control churn {100 * dim['churn_control']:.2f}%, treated {100 * dim['churn_treat']:.2f}%."
    )
    obs = experiment["observational_check"]
    st.subheader("Same customers, non-random assignment")
    st.table(pd.DataFrame({
        "estimate (pp)": [100 * obs["true_ate"], 100 * obs["naive_diff"], 100 * obs["ipw"], 100 * obs["aipw"]["estimate"]],
    }, index=["true effect", "naive difference", "IPW", "AIPW"]).round(2), alt="Observational effect estimates")


def render_benchmark(summary: dict, store: Store) -> None:
    b = summary["benchmark"]
    head = b["headline"]
    rel = head["relative_gain_ratio_of_totals"]
    st.markdown(
        f"**{head['description']}** over {b['n_draws']} simulation draws: "
        f"{100 * rel['estimate']:.1f}% more customers retained (95% CI {100 * rel['ci_low']:.1f}% to "
        f"{100 * rel['ci_high']:.1f}%). Uplift ranking won in {100 * head['share_of_draws_uplift_wins']:.0f}% of draws."
    )
    obs_r = b["observed_readout_draw0"]["abs_gain_customers"]
    st.caption(
        f"An A/B readout on one test set could not confirm this: observed difference {obs_r['median']:.0f} customers "
        f"(95% CI {obs_r['ci_low']:.0f} to {obs_r['ci_high']:.0f})."
    )
    st.dataframe(pd.DataFrame(b["table_mean"]).T.round(4), alt="Historical model benchmark")
    curves = store.read_table("qini_curves") if "qini_curves" in store.tables() else None
    if curves is not None:
        metric = st.radio("Curve", ["gain_true", "qini_observed"], horizontal=True)
        wide = curves.pivot_table(index="share", columns="model", values=metric)
        st.line_chart(wide, alt="Model gain or Qini by targeted share")


def render_targeting(store: Store) -> None:
    if "current_subscribers" not in store.tables():
        st.info("Run the pipeline to generate subscriber scores.")
        return
    budget = st.slider("Budget (offers)", 100, 10_000, settings["agent"]["default_budget"], step=100)
    try:
        scored = load_scores(deps())
    except RuntimeError as exc:
        st.warning(str(exc))
        return
    up = rank_by_net_value(scored, budget)
    risk = rank_by_risk(scored, budget)
    c = st.columns(3)
    c[0].metric("Recommended offers (uplift)", f"{len(up):,}")
    c[1].metric("Model-expected net value", f"${policy_summary(up)['expected_net_value']:,.0f}")
    c[2].metric("Same budget by churn risk: net value", f"${risk['net_value'].sum():,.0f}")
    st.caption("Uplift ranking stops when net value turns negative; risk ranking spends the whole budget.")
    st.dataframe(up.head(200), alt="Customers ranked by predicted net value")


def render_explainer() -> None:
    question = st.text_input("Ask the agent", "Plan this month's retention campaign.")
    agent_budget = st.number_input("Maximum campaign audience", 100, 50_000, settings["agent"]["default_budget"], step=100)
    if st.button("Send", disabled=not question.strip()):
        st.session_state.explainer_result = run_agent(question, int(agent_budget), settings, deps())
    state = st.session_state.get("explainer_result")
    if state:
        st.markdown(state["narrative"].replace("\n", "  \n").replace("$", "\\$"))
        st.json(state.get("review") or {})
        if state.get("plan"):
            with st.expander("Campaign plan and alternative", expanded=True):
                st.json(state["plan"])
        if state.get("messages"):
            st.subheader("Draft messages")
            for message in state["messages"]:
                st.text(message["text"])
        if state.get("opportunities"):
            with st.expander("Opportunity discovery"):
                st.json(state["opportunities"])
        with st.expander("Trace"):
            for line in state["trace"]:
                st.text(line)


def url(**params: str) -> str:
    return "?" + urlencode(params) if params else "?"


def navigate(**params: str) -> None:
    st.query_params.from_dict(params)
    st.rerun()


def header(page: str) -> None:
    active = 'aria-current="page"' if page == "library" else ""
    new_run = '<a class="btn btn-primary" href="?page=setup">+ New run</a>' if page != "setup" else ""
    st.html(f"""
        <header class="uplift-header">
            <span class="uplift-brand">Uplift System</span>
            <nav aria-label="Main"><a class="{'nav-muted' if page == 'setup' else ''}" href="?" {active}>Library</a></nav>
            {new_run}
        </header>
    """)


RUN_LABELS = {"coupon_order_rate_01": "r001", "nsw_job_training": "r002"}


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
    if run and runs and len(runs) > 1:
        target = "plan" if page == "Plan" else "run"
        switches = []
        for item in runs:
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
    cls = "pill-p" if run.status in {"Results available", "Plan frozen"} else "pill-w"
    label = "Planning · open items" if run.id == "coupon_order_rate_01" else run.status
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
            stages = "".join(
                f"<li>{mark(status)}<span>{i} · {stage}</span></li>"
                for i, (stage, status) in enumerate(zip(SHORT_STAGES, run.stages, strict=True), 1)
            )
            result = f'<ul class="uplift-results"><li>{escape(run.result)}</li></ul>' if run.result else "No results yet."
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
    if run.id == "retention-simulation":
        files = [reports / name for name in ("experiment.json", "benchmark_summary.json", "gates.json")]
    elif run.plan_path:
        files = sorted(run.plan_path.parent.glob("0[2-4]_*.md"))
    else:
        files = []
    for path in files:
        if path.is_file():
            st.download_button(path.name, path.read_bytes(), file_name=path.name, key=f"evidence_{path.name}")
    if run.draft or run.plan_path:
        link = escape(url(page="plan", run=run.id), quote=True)
        st.html(f'<p class="uplift-action"><a href="{link}">Open plan document</a></p>')


def render_stage(run: Run, stage: int, store: Store) -> None:
    status = run.stages[stage]
    role, source, output = STAGE_HANDOFFS[stage]
    stage_label = "Open items" if status == "open" else STATUS[status][1]
    summary = ""
    if run.id == "coupon_order_rate_01" and stage == 1:
        source = "Snapshot, arm definitions, assignment probabilities"
        output = "Assignment log, coupon issue log, order outcomes"
        summary = '<p>Randomize users into four arms and issue the coupon.</p>'
    status_styles = {"pass": "p", "recorded": "p", "fail": "f", "open": "w", "wait": "w"}
    st.html(
        f'<div class="stage-heading"><span>Stage {stage + 1} of 10 · {PHASES[stage]} · {role}</span>'
        f'<div class="heading-line"><h2>{escape(STAGES[stage])}</h2>'
        f'<span class="pill pill-{status_styles.get(status, "n")}">{stage_label}</span></div>{summary}</div>'
        f'<div class="stage-handoff"><div><b>Input</b><br>{source}</div><div><b>Output</b><br>{output}</div></div>'
        '<h3 class="h3">Report</h3>'
    )
    if stage == 8:
        render_evidence(run)
    elif run.id == "coupon_order_rate_01" and stage == 1:
        st.html("""
            <div class="proposal-report">
              <b>Arms</b>
              <div class="report-table"><table>
                <thead><tr><th>T</th><th>Policy</th><th>Discount at threshold</th><th>At a $25 threshold</th></tr></thead>
                <tbody>
                  <tr><td>0</td><td>No coupon</td><td>–</td><td>$0</td></tr>
                  <tr><td>1</td><td>Low</td><td>5%</td><td>$1.50 off</td></tr>
                  <tr><td>2</td><td>Medium</td><td>15%</td><td>$4.00 off</td></tr>
                  <tr><td>3</td><td>High</td><td>25%</td><td>$6.50 off</td></tr>
                </tbody>
              </table></div>
              <b>Allocation</b><p>25% per arm within the main experiment.</p>
            </div>
        """)
    elif run.id == "retention-simulation":
        experiment = load_report(reports, "experiment.json")
        if stage == 0 and experiment:
            st.metric("Subscribers in the experiment", f"{experiment['n']:,}")
        elif stage == 1 and experiment:
            st.write("Subscription retention offer compared with a randomized control.")
            left, right = st.columns(2)
            left.metric("Treated", f"{experiment['srm']['n_treat']:,}")
            right.metric("Control", f"{experiment['srm']['n_control']:,}")
        elif stage == 2 and experiment:
            render_diagnostics(experiment)
        elif stage == 3 and experiment:
            render_estimate(experiment)
        elif stage == 4:
            summary = load_report(reports, "benchmark_summary.json")
            if summary:
                render_benchmark(summary, store)
            else:
                st.info("Benchmark results are pending.")
        elif stage in (5, 6):
            render_targeting(store)
        else:
            st.info("Evidence for this stage is pending.")
    elif status == "open":
        st.html('<p class="stage-note">See the plan document for the open items and planned analysis.</p>')
    elif status != "skip":
        st.html('<p class="stage-note">Evidence for this stage is pending.</p>')
    if run.id == "retention-simulation" and stage in (2, 4, 5):
        checks = {
            2: ("srm_passed", "balance_passed"),
            4: ("qini_beats_random", "qini_beats_kmeans"),
            5: ("policy_value_vs_risk",),
        }
        gates = (load_report(reports, "gates.json") or {}).get("checks", {})
        rows = [{"Check": key.replace("_", " "), "Result": "Passed" if gates[key] else "Failed"}
                for key in checks[stage] if key in gates]
        if rows:
            st.html('<h3 class="h3">Review</h3>')
            st.table(pd.DataFrame(rows), alt="Recorded stage checks")


def run_hero(run: Run, document: bool = False) -> None:
    plan_names = {"coupon_order_rate_01": "Coupon order rate", "nsw_job_training": "NSW job training"}
    name = plan_names.get(run.id, run.description) if document else run_label(run)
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
            button = f'<a class="btn" href="{href}">Open plan document</a>'
        arms = f'<span>{escape(run.arms)}</span>' if run.arms else ""
        title = (f'<div class="heading-line"><h1>{escape(name)}</h1>{badge}{code}</div>'
                 f'<div class="run-description"><span><b>Treatment</b> · {escape(run.description)}</span>{arms}</div>')
    if meta:
        title += f'<div class="run-metadata">{details}</div>'
    st.html(f'<div class="run-hero"><div>{title}</div>{button}</div>')


def render_run(run: Run, store: Store, runs: list[Run]) -> None:
    breadcrumb(run, runs=runs)
    run_hero(run)
    st.html('<section class="llm" aria-label="Run report">'
            '<span class="llm-label">Run report · From the plan and run record</span>'
            f'<p>{escape(run.result or run.report_note or "No results recorded for this run.")}</p></section>')
    default = {"retention-simulation": "3", "coupon_order_rate_01": "2"}.get(run.id, "1")
    stage_param = st.query_params.get("stage", default)
    selected = stage_param if stage_param in {"review", *(str(i) for i in range(1, 11))} else default
    links = []
    for i, (stage, phase, status) in enumerate(zip(STAGES, PHASES, run.stages, strict=True)):
        if i == 0 or phase != PHASES[i - 1]:
            links.append(f'<div class="phase">{("Data", "Model", "Decide", "Deploy").index(phase) + 1} · {phase.upper()}</div>')
        href = escape(url(page="run", run=run.id, stage=str(i + 1)), quote=True)
        current = ' rail-on" aria-current="step"' if selected == str(i + 1) else '"'
        status_label = "Open items" if status == "open" else STATUS[status][1]
        links.append(
            f'<a class="rail-btn{current} href="{href}">{mark(status, False)}'
            f'<span><strong>{i + 1} · {escape(stage)}</strong>'
            f'<small>{STAGE_HANDOFFS[i][0]} · {status_label}</small></span></a>'
        )
    href = escape(url(page="run", run=run.id, stage="review"), quote=True)
    current = ' rail-on" aria-current="step"' if selected == "review" else '"'
    links.append(f'<div class="phase">AFTER THE STAGES</div><a class="rail-btn{current} href="{href}">'
                 '<span class="uplift-mark wait" aria-hidden="true">?</span><span><strong>Run review</strong>'
                 '<small>Advance, run again, wait or stop</small></span></a>')
    with st.container(key="proposal_run_columns"):
        rail, panel = st.columns([1, 3])
        with rail:
            st.html(f'<nav class="proposal-rail" aria-label="Stages">{"".join(links)}</nav>')
        with panel, st.container(key="uplift_panel"):
            if selected == "review":
                render_review(run, store)
            else:
                render_stage(run, int(selected) - 1, store)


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


def render_plan(run: Run, runs: list[Run]) -> None:
    breadcrumb(run, "Plan", [item for item in runs if item.plan_path or item.draft])
    run_hero(run, document=True)
    if run.draft is not None:
        body = None
        section_names = [title for title, fields in SETUP[run.draft["mode"]] if fields]
    elif run.plan_path and run.plan_path.is_file():
        document = run.plan_path.read_text(encoding="utf-8")
        _, _, body = document.partition("\n")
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
            st.download_button("Download plan", document, file_name=run.plan_path.name, mime="text/markdown")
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
    store = run_store(settings["paths"]["database"])
    runs = library_runs(store, docs, reports)
    run_id = st.query_params.get("run")
    run = next((candidate for candidate in runs if candidate.id == run_id), None)
    if page == "setup" and (run_id is None or (run and run.draft is not None and run.status == "Planning")):
        render_setup(store, run)
    elif page == "run" and run:
        render_run(run, store, runs)
    elif page == "plan" and run:
        render_plan(run, runs)
    elif page == "library":
        render_library(runs)
    else:
        st.warning("This run or page could not be opened.")
    with st.container(key="uplift_explainer", horizontal=True, vertical_alignment="center"):
        st.html('<span class="chat-hint" aria-hidden="true">Ask a question</span>')
        with st.popover("Ask the Explainer a question"):
            st.html('<div class="chat-head"><b>Explainer</b></div>')
            render_explainer()


if __name__ == "__main__":
    main()
