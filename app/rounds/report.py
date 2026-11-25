"""Render a round from structured evidence, including its uncertainty and decisions."""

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
        counts = status["Data diagnostics"]["allocation"]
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
        budget = status["Budget optimizer"]["candidate"]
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
        out.append("")
    if record.get("blocked_reason"):
        out += ["## Run stopped", "", record["blocked_reason"], ""]
    return "\n".join(out)
