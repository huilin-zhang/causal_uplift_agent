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


# Per-step reports --------------------------------------------------------------------------------
# One Markdown file per pipeline step, written into the release's results folder next to report.md.
# They restate round.json in readable form so the Explain step's RAG index can cite one step at a time.

STAGE_REPORTS = (  # (stage name in round.json, file name, other round.json sections that belong to the step)
    ("ETL", "01_etl.md", ()),
    ("Treatment", "02_treatment.md", ("treatment",)),
    ("Data diagnose", "03_data_diagnose.md", ()),
    ("Estimate", "04_estimate.md", ("model_selection",)),
    ("Evaluate", "05_evaluate.md", ("evaluation",)),
    ("Policy", "06_policy.md", ("offline_policy", "segment_guardrail")),
    ("Budget optimize", "07_budget_optimize.md", ()),
    ("Online test", "08_online_test.md", ("online",)),
    ("Record", "09_record.md", ("release_gates", "promotion_gates", "prior_lessons")),
    ("Monitor", "10_monitor.md", ("monitoring",)),
)
_MAX_ROWS = 25
_MAX_LIST = 12


def _scalar(value) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    text = str(value)
    return text if len(text) <= 200 else text[:197] + "..."


def _is_scalar(value) -> bool:
    return value is None or isinstance(value, str | int | float | bool)


def _short_list(values: list) -> str:
    if len(values) <= _MAX_LIST:
        return ", ".join(_scalar(v) for v in values)
    numbers = [v for v in values if isinstance(v, int | float) and not isinstance(v, bool)]
    if len(numbers) == len(values):
        return f"{len(values)} values from {_scalar(min(numbers))} to {_scalar(max(numbers))}"
    return ", ".join(_scalar(v) for v in values[:_MAX_LIST]) + f", ... ({len(values)} items)"


def _cell(value) -> str:
    if _is_scalar(value):
        text = _scalar(value)
    elif isinstance(value, list) and all(map(_is_scalar, value)):
        text = _short_list(value)
    else:
        text = "(nested)"
    return text.replace("|", "/").replace("\n", " ")


def _table(rows: list[dict]) -> list[str]:
    columns = list(dict.fromkeys(key for row in rows[:_MAX_ROWS] for key in row))
    out = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    out += ["| " + " | ".join(_cell(row.get(c)) for c in columns) + " |" for row in rows[:_MAX_ROWS]]
    if len(rows) > _MAX_ROWS:
        out.append(f"\n{len(rows) - _MAX_ROWS} more rows in round.json.")
    return out


def _render(value, title: str, level: int, depth: int = 0) -> list[str]:
    """A section for a nested value. Level 2 headings become separate RAG chunks, so the first nested
    level of a step keeps level 2 and deeper levels step down."""
    heading = "#" * min(level, 6) + " " + title
    if isinstance(value, dict):
        out, nested = [heading, ""], []
        for key, item in value.items():
            if _is_scalar(item):
                out.append(f"- {key}: {_scalar(item)}")
            elif isinstance(item, list) and all(map(_is_scalar, item)):
                out.append(f"- {key}: {_short_list(item)}")
            else:
                nested.append((key, item))
        out.append("")
        for key, item in nested:
            out += _render(item, f"{title} · {key}", 2 if depth == 0 else level + 1, depth + 1)
        return out
    if isinstance(value, list):
        if value and all(isinstance(row, dict) for row in value):
            return [heading, "", *_table(value), ""]
        return [heading, "", "- " + _short_list(value) if all(map(_is_scalar, value)) else f"{len(value)} items", ""]
    return [heading, "", _scalar(value), ""]


def stage_reports(record: dict) -> dict[str, str]:
    """File name -> Markdown for every pipeline step, including steps the round did not reach."""
    evidence = "Simulated users" if record["simulation"] else "Observed users"
    reports = {}
    for number, (stage, name, sections) in enumerate(STAGE_REPORTS, 1):
        data = record["stages"].get(stage)
        status = data.get("status", "recorded") if data else "not run"
        out = [f"# Step {number} · {stage} · {record['experiment_id']} · {record['release_id']}", "",
               f"Experiment: {record['name']} ({record['experiment_id']}). Release: {record['release_id']}. "
               f"Evidence: {evidence}. Step status: {status}. Round decision: {record['decision']}. "
               f"Read at {record['read_at'][:10]}. Source: round.json, stages/{stage}"
               + "".join(f" and {section}" for section in sections if section in record) + ".", ""]
        if record.get("blocked_reason") and not data:
            out += ["The round stopped before this step:", "", record["blocked_reason"], ""]
        if data:
            out += _render({k: v for k, v in data.items() if k != "status"}, f"{stage} record", 2)
        for section in sections:
            if record.get(section) not in (None, [], {}):
                out += _render(record[section], section.replace("_", " ").capitalize(), 2)
        reports[name] = "\n".join(out).rstrip() + "\n"
    return reports
