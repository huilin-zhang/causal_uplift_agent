"""Plan document · writes plan/plan.md from plan/plan.yaml.

plan.yaml is the only place a number is typed. This module renders it as Markdown for readers and for the
RAG index, so the document cannot disagree with what the pipeline runs. Do not edit plan.md by hand:
    python -m pipelines.run_pipeline render-plan <experiment>          write plan.md
    python -m pipelines.run_pipeline render-plan <experiment> --check  fail if plan.md is out of date
A test runs the check for every registered experiment.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.agents.contracts import RoundSpec, campaign_end_date, round_dates


def _pct(value: float) -> str:
    return f"{value * 100:g}%"


def _table(header: tuple[str, ...], rows: list[tuple]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |" for row in rows]
    return out + [""]


def _value(spec: RoundSpec, path: str | None) -> str:
    if path is None:
        return "—"
    value = spec
    for part in path.split("."):
        value = value[part] if isinstance(value, dict) else getattr(value, part)
    return f"`{path}` = {value}"


def _retention_section(spec: RoundSpec, number: str) -> list[str]:
    """The planted post-campaign ordering and coupon retention effect, when the plan sets one."""
    r = spec.simulated_retention_effect
    if r is None:
        return []

    def arm(scale: float) -> tuple[str, str]:
        cells = []
        for change, text in ((r.carryover_lift + r.new_customer_habit_lift,
                              f"{r.carryover_lift:g} + {r.new_customer_habit_lift:g}"),
                             (r.carryover_lift - r.established_pull_forward,
                              f"{r.carryover_lift:g} − {r.established_pull_forward:g}")):
            formula = f"1 + {text}" if scale == 1 else f"1 + {scale:g} × ({text})"
            cells.append(f"{max(1 + scale * change, 0):.3g} = {formula}")
        return tuple(cells)

    out = [
        f"### {number} Simulated Retention Effect", "",
        *_table(("Quantity", "Value"), [
            ("Simulated outcome", "Completed orders after the campaign; the 30-day reorder rate and post-campaign "
                                  "order rates are read from them"),
            ("Post-campaign order rate without a coupon",
             f"exp({r.intercept:g}".replace("-", "−") + f" + {r.orders_90d_weight:g} × log(1 + `orders_90d`) + {r.orders_28d_weight:g} × "
             f"log(1 + `orders_28d`) + {r.member_weight:g} × `member`) × Z orders in the 30 days after the campaign"),
            ("Customer heterogeneity Z", f"Gamma with mean 1 and shape {r.heterogeneity_shape:g}"),
            ("Days 31–90 after the campaign", f"{r.later_rate_ratio:g} × the 30-day rate, keeping "
                                             f"{_pct(r.persistence)} of the coupon's change"),
            ("Retention effect", "The rate times the arm's factor below, for customers whose coupon was delivered "
                                 "(redeemed or not)"),
            ("True retention effect", "Delivery probability × (factor − 1) × the no-coupon rate"),
        ]),
        *_table(("Coupon arm", "New or dormant customer", "Active customer"), [
            ("No coupon", "1", "1"),
            ("5% coupon", *arm(r.coupon_5_multiplier)),
            ("15% coupon", *arm(1)),
            ("25% coupon", *arm(r.coupon_25_multiplier)),
        ]),
        *_table(("YAML parameter", "Value", "Meaning"), [
            ("`carryover_lift`", f"{r.carryover_lift:g}", "Reminder effect of a delivered coupon after it expires"),
            ("`new_customer_habit_lift`", f"{r.new_customer_habit_lift:g}",
             "Extra lift for new and dormant customers, who form a habit from a discounted order"),
            ("`established_pull_forward`", f"{r.established_pull_forward:g}",
             "Loss for active customers, who move orders into the campaign and wait for the next deal"),
            ("`persistence`", _pct(r.persistence), "Share of the change that remains on days 31–90"),
        ]),
    ]
    if r.no_coupon_reorder_rate_30d:
        out += _table(("Customer lifecycle", "Planned no-coupon 30-day reorder rate"),
                      [(name, _pct(rate)) for name, rate in r.no_coupon_reorder_rate_30d.items()])
    if r.sources:
        out += ["**Basis for the levels**", "", *[f"- {source}" for source in r.sources], ""]
    return out


def _calendar(spec: RoundSpec) -> list[tuple[str, str]]:
    """The campaign dates in the plan and the round dates that follow from them."""
    zone = spec.city_time_zone

    def local(moment: pd.Timestamp, clock: bool = True) -> str:
        shown = moment.tz_convert(zone)
        return f"{shown:%Y-%m-%d %H:%M}" if clock else f"{shown:%Y-%m-%d}"

    first_at, first_read, online_at, final_read, next_at = round_dates(spec, spec.campaign_start_time)
    online_end = campaign_end_date(online_at.tz_convert(zone).date(), spec.treatment_hours)
    return [
        ("Campaign dates (`campaign_start_date`)",
         f"{spec.campaign_start_date} to {spec.campaign_end_date} ({spec.treatment_hours / 24:g} days)"),
        ("City time zone (`city_time_zone`)", zone),
        ("First assignment and feature snapshot cutoff",
         f"{local(first_at)} city time ({first_at:%Y-%m-%d %H:%M} UTC). Features use only data from before "
         f"{spec.campaign_start_date}."),
        ("First read (primary and long-window labels mature)", local(first_read, clock=False)),
        ("Online policy test assignment and snapshot cutoff",
         f"{local(online_at)} city time; its campaign runs {local(online_at, clock=False)} to {online_end}"),
        ("Online policy test final read", local(final_read, clock=False)),
        ("Refreshed snapshot cutoff", f"{local(next_at)} city time"),
        ("First monitoring cohort cutoff",
         f"{local(next_at + pd.Timedelta(days=7))} city time, then every 7 days for {spec.monitoring_weeks} weeks"),
    ]


def plan_markdown(spec: RoundSpec) -> str:
    online = spec.online
    policy_share = (1 - online.holdout_share - online.exploration_share) / 2
    main = 1 - spec.first_holdout_share
    background = ["## Background", "", spec.summary.background, ""] if spec.summary.background else []
    questions = spec.summary.question.splitlines()
    question_section = (
        ["## 1. Questions and hypothesis", "", *[f"- {question}" for question in questions]]
        if len(questions) > 1
        else [
            "## 1. Question and decision" if spec.summary.decision else "## 1. Question",
            "",
            f"- **Question:** {spec.summary.question}",
        ]
    )
    if spec.summary.question_details:
        question_section.extend(["", spec.summary.question_details, ""])
    hypothesis = [f"- **Hypothesis:** {spec.summary.hypothesis}"] if spec.summary.hypothesis else []
    decision = [f"- **Decision rule:** {spec.summary.decision}"] if spec.summary.decision else []
    if spec.metric_matrix:
        outcomes = [
            "## 3. Index", "",
            spec.metric_matrix, "",
            f"**Reporting lag:** Allow {spec.label_lag_hours} hours after each outcome window closes for order records to arrive.", "",
        ]
    else:
        outcomes = [
            "## 3. Outcomes and windows", "",
            f"- **Primary outcome:** {spec.primary} (window {spec.primary_hours} hours)",
            f"- **Long-window outcome:** {spec.long_outcome} (window {spec.long_hours} hours)",
            f"- **Data lag before a read:** {spec.label_lag_hours} hours", "",
            "## 4. Metrics", "",
            *_table(("Metric", "Definition"), list(spec.metrics.items())),
        ]
    business_targets = [
        "## 5. Business targets", "",
        f"- **North Star:** {spec.targets.north_star.name}. {spec.targets.north_star.rule} "
        f"({_value(spec, spec.targets.north_star.setting)})", "",
        "### Business goals", "",
        *_table(("Goal", "Rule", "Checked with"),
                [(t.name, t.rule, _value(spec, t.setting)) for t in spec.targets.business_goals]),
        "### Guardrails", "",
        *_table(("Guardrail", "Rule", "Checked with"),
                [(t.name, t.rule, _value(spec, t.setting)) for t in spec.targets.guardrails]),
    ]
    user_section = 6
    if spec.index_inputs:
        business_targets = []
        user_section = 4
        user_features = _table(("Metric input", "Required fields"), list(spec.index_inputs.items()))
    else:
        user_features = [
            f"Feature version `{spec.feature_version}`, frozen at the assignment cutoff: "
            + ", ".join(f"`{f}`" for f in spec.features) + ".", "",
            f"- **CUPED covariate:** `{spec.cuped}`",
            "- **Segments:** " + ", ".join(f"`{s}`" for s in spec.segments), "",
        ]
    parameters = []
    effect = spec.simulated_true_effect
    if effect is not None:
        parameters = [
            f"## {user_section + 1}. Parameters", "",
            f"### {user_section + 1}.1 Simulated True Effect", "",
            *_table(("Coupon arm", "Value before clipping and delivery failure"), [
                ("No coupon", "0"),
                ("5% coupon", f"{effect.coupon_5_multiplier:g} × response"),
                ("15% coupon", "response"),
                ("25% coupon", f"{effect.coupon_25_multiplier:g} × response − "
                 f"{effect.coupon_25_high_threshold_penalty:g} × high-spend-level indicator"),
            ]),
            *_table(("Quantity", "Value"), [
                ("Simulated outcome", "7-day completed-order probability"),
                ("Response", "Base lift plus responsive lift, minus the applicable engagement and spend-level penalties"),
                ("True treatment effect", "Delivery probability × (clipped arm probability − clipped control probability)"),
                ("True average treatment effect", "Mean of the customer-level true effects in the analysis cohort"),
            ]),
            *_table(("YAML parameter", "Value", "Applies when"), [
                ("`base_lift`", f"{effect.base_lift:g}", "Every customer"),
                ("`responsive_lift`", f"{effect.responsive_lift:g}", "2–4 active days and prior coupon order share above 20%"),
                ("`low_engagement_penalty`", f"{effect.low_engagement_penalty:g}", "At most one active day"),
                ("`high_threshold_penalty`", f"{effect.high_threshold_penalty:g}",
                 "Spend level (`threshold_usd`, average spend per order rounded up to $5) of at least $35"),
                ("`delivery_probability`", _pct(effect.delivery_probability), "An assigned coupon is delivered"),
            ]),
            *_retention_section(spec, f"{user_section + 1}.2"),
        ]
    calendar = _calendar(spec) if spec.campaign_start_date is not None else []
    settings_headings = [
        f"### {user_section + 1}.{number + 1} {title}" if effect is not None else f"## {user_section + number}. {title}"
        for number, title in enumerate(
            ("Campaign calendar",) * bool(calendar)
            + ("Sizes and design", "Policy and budget", "Data checks", "Online policy test", "Monitoring"),
            start=2 if spec.simulated_retention_effect is not None else 1,
        )
    ]
    if calendar:
        calendar_section = [settings_headings.pop(0), "", *_table(("Setting", "Value"), calendar)]
    else:
        calendar_section = []
    out = [
        f"# {spec.name}: experiment plan", "",
        f"> Generated from `plan.yaml` by `python -m pipelines.run_pipeline render-plan {spec.experiment_id}`. "
        "Edit `plan.yaml`, not this file.", "",
        f"Experiment `{spec.experiment_id}` · plan version `{spec.plan_version}` · "
        f"{'simulated data' if spec.simulation else 'observed data'} (`{spec.adapter}`, seed {spec.seed})", "",
        *background,
        *question_section,
        *hypothesis,
        *decision, "",
        "## 2. Treatment and control", "",
        spec.treatment.definition, "",
        f"- **Unit:** {spec.treatment.unit}",
        f"- **Control:** {spec.treatment.control}",
        *([f"- **Held out:** {spec.treatment.held_out}"] if spec.treatment.held_out else []), "",
        *_table(("Arm", "Share of the main experiment", "Share of eligible users"),
                [(a.name, _pct(a.probability), _pct(a.probability * main)) for a in spec.actions]),
        *([f"Long-term holdout: {_pct(spec.first_holdout_share)} of eligible users, set aside before the arms.", ""]
          if not spec.treatment.held_out else []),
        *outcomes,
        *business_targets,
        f"## {user_section}. {'User Feature' if spec.index_inputs else 'User features'}", "",
        *user_features,
        *parameters,
        *calendar_section,
        settings_headings[0], "",
        *_table(("Setting", "Value"), [
            ("Users in the first experiment", f"{spec.first_users:,}"),
            ("Initial experiment holdout share" if effect is not None else "Long-term holdout share",
             _pct(spec.first_holdout_share)),
            ("Planning base rate", _pct(spec.planning_baseline)),
            ("Planning lift (for power)", f"{spec.planning_treatment_lift * 100:g} pp"),
            ("Bootstrap replicates", spec.bootstrap_reps)]),
        settings_headings[1], "",
        *_table(("Setting", "Value"), [
            ("Coverage cap", _pct(spec.coverage)),
            ("Budget per user", f"${spec.budget_per_user:,.2f}"),
            ("Effect threshold for the threshold policy", f"{spec.effect_threshold * 100:g} pp"),
            ("Incumbent policy action", spec.actions[online.incumbent_action].name)]),
        settings_headings[2], "",
        *_table(("Check", "Limit"), [
            ("Sample ratio mismatch: stop if p is below", spec.srm_alpha),
            ("Largest standardized mean difference", spec.max_smd),
            ("Share of users outside training support", _pct(spec.max_ood)),
            ("Feature drift (PSI) per feature", spec.max_psi),
            ("Minimum users per arm and cell", spec.min_arm_n)]),
        settings_headings[3], "",
        *_table(("Setting", "Value"), [
            ("Users in the online policy test" if effect is not None else "Users", f"{online.users:,}"),
            ("Candidate / incumbent / holdout / exploration",
             f"{_pct(policy_share)} / {_pct(policy_share)} / {_pct(online.holdout_share)} / "
             f"{_pct(online.exploration_share)}"),
            ("Minimum detectable primary lift (sets the sample size)", f"{online.minimum_lift * 100:g} pp"),
            ("Planned power at a two-sided 5% level", _pct(online.power)),
            ("Rule to advance", "Primary lower bound > 0, guardrails within their margins"),
            ("Primary-outcome harm margin", f"{online.harm_margin * 100:g} pp"),
            ("Long-window outcome margin", f"{online.long_margin:g} per user"),
            ("Net contribution margin", f"${online.profit_margin:,.2f} per user"),
            ("Maximum delivery failure", _pct(online.max_delivery_failure)),
            *((f"Maximum {name.replace('_', ' ')}", _pct(limit)) for name, limit in online.operating_limits.items())]),
        settings_headings[4], "",
        f"{spec.monitoring_weeks} production weeks of {spec.weekly_users:,} new users each after the online test.",
    ]
    if spec.follow_up_plan:
        plan = spec.follow_up_plan
        out.extend([
            "", f"## {user_section + 2}. Follow-up experiment", "",
            "The second-round experiment tests whether the uplift policy recommended by stage 7 (Budget optimize) "
            "improves 30-day retention against the existing policy, with the same coupon budget per customer.", "",
            f"[`{plan}`]({plan}.md)",
        ])
    return "\n".join(out).rstrip() + "\n"


def write_plan_doc(spec: RoundSpec, root: Path | None = None, *, check: bool = False) -> bool:
    """Write plan.md next to plan.yaml. Returns True when the file changed (or, with check, would change)."""
    from app.agents.catalog import plan_doc_path

    path = plan_doc_path(spec, root)
    text = plan_markdown(spec)
    current = path.read_text(encoding="utf-8") if path.is_file() else None
    if current == text:
        return False
    if not check:
        path.write_text(text, encoding="utf-8", newline="\n")
    return True
