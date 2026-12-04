"""Report · renders a round from structured evidence, including its uncertainty and decisions."""

from __future__ import annotations


def _value(value, scale=1, digits=3) -> str:
    return "Pending" if value is None else f"{value * scale:+.{digits}f}"


def _effect(stat: dict | None, scale=1, digits=3) -> str:
    if stat is None:
        return "Pending"
    point = stat.get("effect", stat.get("estimate"))
    return f"{_value(point, scale, digits)} [{_value(stat['lower'], scale, digits)}, {_value(stat['upper'], scale, digits)}]"


def markdown(record: dict) -> str:
    status = record["stages"]
    out = [f"# {record['name']}", "",
           f"{record['release_id']} · {'Simulated users' if record['simulation'] else 'Observed users'} · "
           f"read {record['read_at'][:10]}", "",
           f"**Online decision · {record['decision']}**", "",
           "| Stage | Status |", "|---|---|"]
    out.extend(f"| {name} | {result['status']} |" for name, result in status.items())
    out += ["", f"Primary outcome · {record['primary']}", f"Long-window guardrail · {record['long_outcome']}", ""]
    if "treatment" in record:
        treatment = record["treatment"]
        counts = status["Data diagnose"]["allocation"]
        out += ["## First randomized treatment", "",
                f"Allocation test p = {counts['srm_p']:.4f}. "
                f"Primary confidence level {100 * (1 - treatment['family_alpha'] / len(treatment['comparisons'])):.2f}% "
                "after Bonferroni correction. Effects use stratified CUPED.", "",
                "| Assigned action | Users | Primary rate | Adjusted lift (pp) | Net contribution delta per user |",
                "|---|---:|---:|---:|---:|"]
        for arm, result in treatment["arms"].items():
            comp = treatment["comparisons"].get(arm, {})
            name = record["actions"][int(arm)] if int(arm) >= 0 else "Long-term holdout"
            rate = result["outcome"]
            out.append(f"| {name} | {result['n']:,} | {rate:.2%} | "
                       f"{_effect(comp['primary_cuped'], 100) if comp else 'Reference'} | "
                       f"{_effect(comp['profit']) if comp else '—'} |")
        out.append("")
    review = status.get("Data diagnose", {}).get("review")
    if review:
        out += ["## Data diagnostics review", "", f"**{review['verdict']}** · {review['summary']}", "",
                "| Step | Result | Evidence |", "|---|---|---|"]
        out.extend(f"| {row['step']} | {'pass' if row['passed'] else 'fail'} | {row['result']} |"
                   for row in review["checks"])
        out.append("")
    if "model_selection" in record:
        selection = record["model_selection"]
        out += ["## Model selection", "",
                f"Selected **{selection['selected']}** by {selection['selection_rule'].lower()}. "
                f"Within one standard error of the best: {', '.join(selection.get('within_one_se', [])) or 'none'}.",
                ""]
    if "evaluation" in record:
        evaluation = record["evaluation"]
        out += ["## Held-out evaluation", "", f"Selected on validation · **{record['model_selection']['selected']}**.",
                "", "| Model | Factual ROC AUC | Log loss | PEHE | Qini | AUUC |",
                "|---|---:|---:|---:|---:|---:|"]
        for name, m in evaluation["models"].items():
            out.append(f"| {name} | {m['factual_auc']:.3f} | {m['factual_log_loss']:.3f} | "
                       f"{_value(m['pehe']) if m['pehe'] is not None else '—'} | {m['qini']:.5f} | {m['auuc']:.5f} |")
        compare = evaluation["equal_coverage_comparison"]
        out += ["", f"At {compare['actual_coverage']:.1%} equal coverage, the estimated uplift-ranking advantage "
                f"was {_effect(compare['outcome_difference'], 100)} percentage points (95% paired bootstrap)."]
        truth = compare.get("synthetic_expected_increment")
        if truth and truth["relative_gain"] is not None:
            out.append(f"The simulator's expected relative ranking gain was {truth['relative_gain']:+.1%}.")
        out.append("")
    if "offline_policy" in record:
        policy = record["offline_policy"]
        budget = status["Budget optimize"]["candidate"]
        out += ["## Budgeted policy", "",
                f"Reserved {budget['reserved_cost']:,.2f} of {budget['budget']:,.2f} on the held-out cohort. "
                f"Candidate coverage was {budget['coverage']:.1%}. Offline incremental candidate profit per user "
                f"vs no treatment was {_effect(policy['candidate_profit'])} (95% paired bootstrap).",
                f"Net return per incremental cost was {_effect(policy['net_roi']) if policy['net_roi'] else 'undefined at this precision'}.", ""]
    if "online" in record:
        online = record["online"]
        out += ["## Independent policy test", "",
                f"Early read · {online['early']['decision']}. Final decision · {online['decision']}.", ""]
        if online.get("method"):
            power = online.get("planned_power", {})
            out += [f"Primary estimate: {online['method']}. Triggered share {online['trigger']['share']:.1%}. "
                    + (f"Planned power {power['approximate_power']:.0%} to detect "
                       f"+{power['minimum_effect'] * 100:.2f} pp." if power.get("approximate_power") is not None else ""), ""]
        if "effects" in online:
            out.extend(["| Metric | Incumbent | Candidate | Candidate minus incumbent (95% CI) |", "|---|---:|---:|---:|"])
            for metric, stat in online["effects"].items():
                scale = 100 if metric == "outcome" else 1
                out.append(f"| {metric}{' (pp)' if scale == 100 else ''} | "
                           f"{_value(online['arms']['Incumbent'][metric], scale)} | "
                           f"{_value(online['arms']['Candidate'][metric], scale)} | {_effect(stat, scale)} |")
        out.extend(f"- {alert}" for alert in online.get("alerts", []))
        out.append("")
    if "monitoring" in record:
        monitoring = record["monitoring"]
        out += ["## Monitoring and refresh", "",
                f"{monitoring['outside_share']:.2%} of refreshed users were outside training support. "
                f"Monitoring status · {monitoring['status']}."]
        out.extend(f"- {alert['metric']} · {alert['action']}" for alert in monitoring["alerts"])
        weekly = monitoring.get("weekly")
        if weekly:
            out += ["", f"{len(weekly['weeks'])} simulated production weeks ({weekly['serving_policy']} serving). "
                    f"Weekly alerts: {len(weekly['alerts'])}.", "",
                    "| Week | Outside support | Max PSI | Lift vs holdout (pp) | Cost per user |", "|---:|---:|---:|---:|---:|"]
            for week in weekly["weeks"]:
                lift = week["effect"]["lift_vs_holdout"]
                cost = week["policy"]["cost_per_user"]
                out.append(f"| {week['week']} | {week['data']['outside_share']:.2%} | {week['data']['max_psi']:.4f} | "
                           f"{_effect(lift, 100, 2)} | {'—' if cost is None else f'{cost:.3f}'} |")
        out.append("")
    if record.get("promotion_gates"):
        out += ["## Promotion gate", "", "| Condition | Result | Evidence |", "|---|---|---|"]
        out.extend(f"| {row['gate']} | {'pass' if row['passed'] else 'fail'} | {row['evidence']} |"
                   for row in record["promotion_gates"])
        out.append("")
    if record.get("blocked_reason"):
        out += ["## Run stopped", "", record["blocked_reason"], ""]
    if record.get("prior_lessons"):
        out += ["## Lessons from earlier rounds", "",
                "From the round memory. For reading only; no gate or decision in this round uses them.", ""]
        out.extend(f"- {item['text']} ({item['citation']})" for item in record["prior_lessons"])
        out.append("")
    return "\n".join(out)


# Stage reports -----------------------------------------------------------------------------------
# One Markdown file per pipeline step in the release's results folder, with its figures and long tables
# beside it (<stem>.<name>.svg / .vl.json / .csv). Each file holds the same sections as the stage page of the
# web app, which draws these files and nothing else; the Explain step's RAG index cites them one section at a time.
# Format: app/agents/report_format.py. Builders: app/agents/report_stages.py, report_stages_policy.py (6, 7),
# report_stages_online.py (8), report_stages_monitor.py (9) and report_stages_decide.py (10).

# manifest "report_format": 2 = one file per stage page; 3 = Monitor is stage 9 and Record stage 10 (09_monitor.md,
# 10_record.md). Releases without it were written before the stage files held the pages.
REPORT_FORMAT = 3
PAGE_FORMAT = 2  # the oldest format whose stage files the web app can draw

STAGE_FILES = (  # (stage name in round.json, Markdown file, round.json sections that belong to the step)
    ("ETL", "01_etl.md", ()),
    ("Treatment", "02_treatment.md", ("treatment",)),
    ("Data diagnose", "03_data_diagnose.md", ()),
    ("Estimate", "04_estimate.md", ("model_selection",)),
    ("Evaluate", "05_evaluate.md", ("evaluation",)),
    ("Policy", "06_policy.md", ("offline_policy", "segment_guardrail")),
    ("Budget optimize", "07_budget_optimize.md", ()),
    ("Online test", "08_online_test.md", ("online",)),
    ("Monitor", "09_monitor.md", ("monitoring", "promotion_gates")),
    ("Record", "10_record.md", ("release_gates", "prior_lessons")),
)
STAGE_REPORTS = STAGE_FILES
RECORD_STEM = "10_record"
LEGACY_FILES = {"Record": "09_record.md", "Monitor": "10_monitor.md"}  # report_format 2


def stage_file(manifest: dict, stage: str) -> str:
    """The Markdown file of a stage in a release, by stage name; format-2 releases used the old numbers."""
    if manifest.get("report_format", 1) < 3 and stage in LEGACY_FILES:
        return LEGACY_FILES[stage]
    return next(name for name_, name, _ in STAGE_FILES if name_ == stage)


def _builders():
    from app.agents import report_stages as early
    from app.agents import report_stages_decide as late
    from app.agents import report_stages_monitor as monitor
    from app.agents import report_stages_online as online
    from app.agents import report_stages_policy as decide

    # (builder, the round.json key whose presence means the step has evidence)
    return (
        (early.etl, ("stages", "ETL")), (early.treatment, ("stages", "Treatment")),
        (early.diagnostics, ("stages", "Data diagnose")), (early.estimate, ("stages", "Estimate")),
        (early.evaluate, ("record", "evaluation")), (decide.policy, ("stages", "Policy")),
        (decide.budget, ("stages", "Budget optimize")), (online.online_test, ("record", "online")),
        (monitor.monitoring, ("record", "monitoring")), (late.record_stage, None),
    )


def _header(doc, number: int, stage: str, sections: tuple[str, ...], record: dict) -> None:
    data = record["stages"].get(stage)
    status = data.get("status", "recorded") if data else "not run"
    evidence = "Simulated users" if record["simulation"] else "Observed users"
    doc.title(f"Step {number} · {stage} · {record['experiment_id']} · {record['release_id']}")
    doc.text(f"Experiment: {record['name']} ({record['experiment_id']}). Release: {record['release_id']}. "
             f"Evidence: {evidence}. Step status: {status}. Round decision: {record['decision']}. "
             f"Read at {record['read_at'][:10]}. Source: round.json, stages/{stage}"
             + "".join(f" and {section}" for section in sections if section in record) + ".")


def _stage(number: int, ctx) -> dict[str, bytes]:
    from app.agents.report_format import Doc

    stage, name, sections = STAGE_FILES[number - 1]
    builder, needs = _builders()[number - 1]
    record = ctx.record
    doc = Doc(name.removesuffix(".md"))
    _header(doc, number, stage, sections, record)
    present = needs is None or (needs[1] in record["stages"] if needs[0] == "stages" else needs[1] in record)
    if present:
        builder(doc, ctx)
    else:
        doc.note("The round stopped before this step: " + record["blocked_reason"] if record.get("blocked_reason")
                 else "This round has no evidence for this step.")
    return doc.files()


def build_stages(record: dict, spec: dict, fields: dict, data_files=()) -> dict[str, bytes]:
    """Every stage report except Record (step 10), which lists the hashes of the others: file name -> bytes."""
    from app.agents.report_stages import Context

    ctx = Context(record, spec, fields, set(data_files))
    files: dict[str, bytes] = {}
    for number in range(1, len(STAGE_FILES) + 1):
        if STAGE_FILES[number - 1][1] != f"{RECORD_STEM}.md":
            files.update(_stage(number, ctx))
    return files


def build_record_stage(record: dict, spec: dict, fields: dict, stored: list[dict], data_files=()) -> dict[str, bytes]:
    """The Record report (step 10). `stored` lists (file, kind, size, sha) of every other file of the release."""
    from app.agents.report_stages import Context

    number = next(i for i, (_, name, _) in enumerate(STAGE_FILES, 1) if name == f"{RECORD_STEM}.md")
    return _stage(number, Context(record, spec, fields, set(data_files), stored))
