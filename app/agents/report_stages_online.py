"""Report · stage 8, Online test: the frozen candidate policy against the incumbent in an independent test.

Layout (work/web_report_markdown_20261128/run003/08_online_test.md): a review box, then two tabs.
Tab 1 holds the treatment, the candidate policy, the outcome windows and the outcomes over time; Tab 2 the
cannibalization and interference checks. Every number and every sentence of the review box and of the
"Reading" bullets comes from round.json: the decision is read_policy's pre-registered rule, and the flags come
from app/agents/online_outcomes.py.
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.agents.report_charts import GUARDRAIL_COLORS, maturity_timeline, weekly_guardrail_chart
from app.agents.report_fmt import label, money, pct, when
from app.agents.report_format import Doc, esc_money, plan_link
from app.agents.report_stages import Context
from app.agents.report_stages_policy import recommendation_reason

DECISION_TEXT = {
    "advance": "The primary lift is above zero and every guardrail holds, so the plan's rule says advance one "
               "rollout stage after review.",
    "hold": "No guardrail is broken, but the primary interval still includes zero, so the plan's rule says keep "
            "the incumbent.",
    "wait": "Outcomes are not mature yet.",
    "revert": "A harm rule was crossed, so the plan's rule says roll back to the incumbent.",
    "investigate": "A data or execution check failed.",
}
ARMS = (("Candidate", "Z = 1", "1"), ("Incumbent", "Z = 0", "0"), ("Long-term holdout", "−1", "-1"),
        ("Exploration", "−2", "-2"))
STRATEGY_NAMES = (("top_k", "top-k"), ("full", "the full budget"))
WEEKLY_UNITS = {"cancellation_rate_7d": ("pp of orders", 100, 2), "refund_rate_7d": ("pp of completed orders", 100, 2),
                "average_profit_per_user": ("$ per user", 1, 3), "manual_support_ticket_volume": ("per 1,000 users", 1, 2)}


# Number formats (this page writes "−" for minus, as the design does) -----------------------------

def signed(value: float, digits: int = 2) -> str:
    text = f"{abs(value):.{digits}f}"
    return ("−" if value < 0 and float(text) != 0 else "+") + text


def interval(stat: dict | None, scale: float = 100, digits: int = 2, unit: str = "") -> str:
    """"+0.21 pp [−0.16, +0.58]" or "+0.21 [−0.16, +0.58]"."""
    if not stat or stat.get("lower") is None:
        return "—"
    point = stat.get("effect", stat.get("estimate"))
    unit = f" {unit}" if unit else ""
    return (f"{signed(point * scale, digits)}{unit} [{signed(stat['lower'] * scale, digits)}, "
            f"{signed(stat['upper'] * scale, digits)}]")


def dollars(stat: dict | None, digits: int = 2) -> str:
    """"−$0.11 [−0.64, +0.41]"."""
    if not stat or stat.get("lower") is None:
        return "—"
    point = signed(stat.get("effect", stat.get("estimate")), digits)
    return f"{point[0]}${point[1:]} [{signed(stat['lower'], digits)}, {signed(stat['upper'], digits)}]"


def percent(value: float) -> str:
    return ("−" if value < 0 else "") + f"{abs(value):.0%}"


def clear(stat: dict | None) -> int:
    """+1 when the interval lies wholly above zero, −1 wholly below, 0 otherwise."""
    if not stat or stat.get("lower") is None:
        return 0
    return 1 if stat["lower"] > 0 else -1 if stat["upper"] < 0 else 0


def day(hours: float) -> str:
    return f"{hours / 24:g}"


def window_name(outcome: dict, campaign: int) -> str:
    """The axis label of an outcome window, from its hours: "7 days (day 7)", "Days 31–60 (day 67)"."""
    start, end = outcome.get("start_hours", 0), outcome["end_hours"]
    if start == 0:
        if end < campaign:
            return f"{end} hours (day {day(end)})"
        return f"{day(end - (0 if end == campaign else campaign))} days (day {day(end)})"
    return f"Days {(start - campaign) / 24 + 1:g}–{day(end - campaign)} (day {day(end)})"


def _local(text: str, zone: str | None) -> str:
    if not zone:
        return ""
    local = pd.Timestamp(text).tz_convert(ZoneInfo(zone))
    return f" ({local:%H:%M} {zone.split('/')[-1].replace('_', ' ')})"


# Page ------------------------------------------------------------------------------------------

def online_test(doc: Doc, ctx: Context) -> None:
    online = ctx.record.get("online")
    if not online:
        doc.note("The policy test did not run in this round.")
        return
    review(doc, ctx)
    doc.tab("1 Test and outcomes")
    treatment(doc, ctx)
    candidate_policy(doc, ctx)
    if ctx.spec.get("online", {}).get("outcomes"):
        outcome_windows(doc, ctx)
    if "over_time" in online:
        over_time(doc, ctx)
    if "cannibalization" in online:
        doc.tab("2 Cannibalization and interference")
        cannibalization(doc, ctx)
        interference(doc, ctx)
    from app.agents.report_stages_online_extra import baseline_tab, context_tab

    if "context" in online:
        doc.tab("3 Context and treatment history")
        context_tab(doc, ctx)
    if "against_baseline" in online:
        doc.tab("4 Against the prediction baseline")
        baseline_tab(doc, ctx)


def _outcomes(ctx: Context) -> dict[str, dict]:
    return {o["name"]: o for o in ctx.spec.get("online", {}).get("outcomes", [])}


def _period_label(row: dict, ctx: Context) -> str:
    campaign = ctx.spec.get("campaign_hours") or ctx.spec["primary_hours"]
    start, end = row.get("start_hours", 0), row["end_hours"]
    if start == 0 and end <= campaign:
        return "First week" if end == campaign else f"First {end} hours"
    if start == 0:
        return f"Day {day(end)}"
    return f"Days {start / 24 + 1:g}–{day(end)}"


def review(doc: Doc, ctx: Context) -> None:
    """The final-read box: the rule's decision; FLAG when an outcome's interval lies wholly on its harmful side."""
    online = ctx.record["online"]
    decision = online["decision"]
    outcomes = _outcomes(ctx)
    flags = online.get("flags", [])
    rows = {r["name"]: {**outcomes.get(r["name"], {}), **r} for r in online.get("over_time", {}).get("at_maturity", [])}
    primary = online.get("effects", {}).get("outcome")
    bullets = [f"{DECISION_TEXT.get(decision, '')} Primary estimate (triggered users, CUPED): {interval(primary, unit='pp')}."]
    for row in sorted(rows.values(), key=lambda r: r["end_hours"]):
        if not row.get("available") or row.get("descriptive") or row.get("table_only") or row.get("effect") is None:
            continue
        direction = clear(row)
        if row["category"] != "Primary" and not direction:
            continue
        what = (f"{row['label'].replace(' (primary)', '').lower()}" if row["category"] != "Primary"
                else "primary outcome")
        verdict = ("higher for the candidate" if direction > 0 else "lower for the candidate" if direction < 0
                   else "no clear difference")
        late = (f" Matures {when(row['mature_at'])[:10]}, after the final read; not part of the decision."
                if row.get("after_final_read") else "")
        bullets.append(f"{_period_label(row, ctx)}, {what}: {interval(row, unit='pp')}, {verdict}.{late}")
    alerts = online.get("alerts", [])
    guard_flags = [f for f in flags if outcomes.get(f["name"], {}).get("category") == "Guardrail"]
    if alerts:
        bullets += alerts
    elif guard_flags:
        bullets.append("Guardrail flags: " + "; ".join(f"{f['name']} ({f['where']})" for f in guard_flags) + ".")
    else:
        bullets.append("No guardrail is broken.")
    if flags:
        bullets.append("Flag: " + "; ".join(f"{f['name']} ({f['where']})" for f in flags) + " lies wholly on the "
                       "harmful side of zero. Review it before any ramp; the flag does not change the rule's decision.")
    kind = ("FAIL" if decision in ("revert", "investigate") else "FLAG" if flags
            else "PASS" if decision == "advance" else "WAIT")
    doc.review(kind, f"Final read · {decision.capitalize()}", bullets)


def treatment(doc: Doc, ctx: Context) -> None:
    spec, online = ctx.spec, ctx.record["online"]
    plan = spec.get("follow_up_plan") or ""
    link = f"[{plan}]({plan_link(plan)})" if plan else "the plan"
    stage = ctx.record["stages"]["Online test"]
    design = online.get("design", {})
    doc.section("1 · Treatment", f"From {link}, section 2. The treatment is which policy decides, not whether one "
                "user gets a coupon.")
    definition = spec.get("online", {}).get("treatment_definition", "").strip()
    if definition:
        doc.math(definition.removeprefix("$$").removesuffix("$$"))
    doc.text("Fixed before randomization. Each policy gets its own budget and coverage cap, so the two policies "
             "never compete for the same money.")
    shares, caps = online.get("planned_shares", {}), online.get("resource_caps", {})
    counts = online["audit"]["allocation"]["counts"]
    role = {"Candidate": "Stage 7's recommended policy: the model and strategy chosen in Budget optimize, frozen before "
                         "randomization (section 2)",
            "Incumbent": f"Current policy: risk ranking, fixed {design.get('incumbent_action', '15% coupon')} "
                         f"for the top {spec.get('coverage', 0.2):.0%}",
            "Long-term holdout": "No coupon; a clean 'did nothing' benchmark for both policies",
            "Exploration": "Random coupon with known probabilities; unbiased data for retraining"}

    def resources(name: str) -> str:
        cap = caps.get(name, {})
        if not cap.get("budget"):
            return "—"
        return (f"{money(cap['budget'], 0)} budget, {cap['cap']:,} coupons at most "
                f"({cap['reserved_cost'] / cap['budget']:.0%} of budget reserved)")

    doc.table([{"Group": name, "treatment_uplift": code, "Role": role[name], "Planned share": pct(shares.get(name)),
                "Assigned users": f"{counts.get(key, 0):,}", "Resources": resources(name)}
               for name, code, key in ARMS if name in shares])
    doc.table([{"Item": k, "Value": v} for k, v in (
        ("Unit of randomization", "User, by a stable hash of the user ID with a fixed salt; each user stays in "
                                  "one arm for the whole test"),
        ("Budget per assigned user", money(spec.get("budget_per_user"))),
        ("Coverage cap per policy arm", _caps(ctx)),
        ("Assigned (UTC)", when(stage.get("assigned_time"))),
        ("Early read: primary outcome mature (UTC)", when(design.get("early_read"))),
        ("Final read: long-window guardrail mature (UTC)", when(stage.get("final_read"))),
        ("Pre-period covariate for CUPED", design.get("covariate") or spec.get("cuped") or "—"))])
    doc.text("**To consider in later rounds.** This test keeps the treatment simple: one 7-day policy test period, and "
             "one coupon round per user. Tab 3 covers the two extensions for later rounds: a context-aware treatment "
             "(the effect changes with season, holidays, promotions, weather or delivery capacity), and controlling "
             "for each user's coupon history.")


def _caps(ctx: Context) -> str:
    design, spec = ctx.record["online"].get("design", {}), ctx.spec
    candidate = ctx.record.get("candidate_policy")
    incumbent = design.get("incumbent_coverage_cap", spec.get("coverage"))
    if not candidate:
        return pct(design.get("coverage_cap", spec.get("coverage")), 0)
    own = ("100%: stage 7 recommends the full-budget strategy" if candidate["strategy"] == "full" else
           f"{candidate['cap_share']:.1%}")
    return f"Candidate: stage 7's cap for its recommended strategy ({own}). Incumbent: {pct(incumbent, 0)}"


def candidate_policy(doc: Doc, ctx: Context) -> None:
    record = ctx.record
    online = record["online"]
    candidate = record.get("candidate_policy")
    stage7 = record["stages"].get("Budget optimize", {})
    doc.section("2 · Candidate policy under test")
    if candidate and stage7.get("models"):
        _candidate_table(doc, ctx, candidate, stage7)
    else:
        doc.note("This round has no frozen candidate policy from stage 7.")
    doc.text("**Which users are chosen, and what each gets.** Logged for every user in the two policy arms at "
             "decision time (plan section 4).")
    saved = online.get("logged_columns", {})
    actions = record.get("actions", [])
    codes = ", ".join(f"{i} {name.lower()}" for i, name in enumerate(actions))
    chosen = ", ".join(map(str, range(1, len(actions) - 1))) + f" or {len(actions) - 1}"
    variables = (
        ("user_id", "The user", "online_assignments"),
        ("treatment_uplift", "The user's arm (1 = candidate policy decides, 0 = incumbent, −1 holdout, −2 exploration)",
         "online_assignments"),
        ("model_version`, `uplift_score_by_coupon`, `uplift_rank", "The frozen model, its predicted lift for each "
         "coupon, and the user's rank in the candidate's greedy order", "online_assignments"),
        ("candidate_action", f"The action the candidate policy chooses: {codes}. A user is chosen when it is {chosen}",
         "online_assignments"),
        ("incumbent_action", "The action the incumbent policy would choose (logged for the same user; shadow scoring)",
         "online_assignments"),
        ("action", "The action the user's own arm selected: `candidate_action` in arm 1, `incumbent_action` in arm 0",
         "online_assignments"),
        ("actual_action", "The coupon actually delivered", "online_delivery"),
        ("allocation_reason", "Why the optimizer gave or skipped a coupon: allocated, no positive net value, coverage "
         "cap reached, budget exceeded, or outside training support", "online_assignments"))
    rows = []
    for names, meaning, table in variables:
        columns = names.split("`, `")
        ok = all(c in saved.get(table, []) for c in columns)
        rows.append({"Variable": f"`{names}`", "Meaning": meaning,
                     "Saved in this round": f"✓ `{table}`" if ok else "× Planned, not saved yet"})
    doc.table(rows)


def _usd(value: float, digits: int = 3) -> str:
    text = signed(value, digits)
    return f"{text[0]}${text[1:]}"


def _candidate_table(doc: Doc, ctx: Context, candidate: dict, stage7: dict) -> None:
    """Section 2: the frozen candidate is stage 7's recommended strategy and model; values are stage 7's."""
    record, spec = ctx.record, ctx.spec
    actions = record["actions"]
    strategy, model = candidate["strategy"], candidate["model"]
    item = stage7["models"][model][strategy]
    seen = item["observed"]
    n = stage7["users"]
    options = [(m, s) for m, per in stage7["models"].items() for s in ("full", "top_k") if per[s].get("test_plan", per[s])["users_with_coupon"]]
    doc.text("The candidate is the policy that stage 7 (Budget optimize) recommends. It is frozen before "
             "randomization: the online test, the monitoring weeks (stage 9) and the scoring API all serve this same "
             "policy. Values below are stage 7's, for its recommended strategy and model: the rule as it ships, on "
             + (f"the {item['test_plan']['eligible']:,} held-out test users, unless marked." if "test_plan" in item
                else f"its {n:,} users."))
    if strategy == "top_k":
        how = ("Top-k: the greedy budget optimizer gives coupons to at most k users, k = the model's own best coverage "
               "from stage 6. (The other strategy, full budget, has no coverage cap.)")
    else:
        how = ("Full budget: the greedy budget optimizer gives coupons until the budget is used, with no coverage cap. "
               "(The other strategy, top-k, caps the users at the model's best coverage from stage 6.)")
    why = " Stage 7 recommends it because " + recommendation_reason(stage7)
    cap_arm = stage7["models"][model].get("cap_arm")
    if strategy == "top_k":
        cap = (f"{candidate['cap_share']:.1%} of users ({item['cap']:,} of the {n:,} first-experiment users), frozen as a "
               "share and applied to each cohort."
               + (f" Stage 6 set it from the {label(model)}'s best coverage for the {actions[int(cap_arm)]}"
                  if cap_arm is not None else ""))
    else:
        cap = "None (100% of users): the budget is the only limit"
    tested = item.get("test_plan")
    if tested:
        n_test = tested["eligible"]
        with_coupon, cap_test = tested["users_with_coupon"], tested["cap"]
        share = tested["budget_utilization"]
        binds = ("the cap binds first" if strategy == "top_k" and with_coupon >= cap_test else
                 "the budget binds first" if share > 0.99 else "neither binds")
        mix = (f"Held-out test users ({n_test:,}), the rule as it ships: "
               + ", ".join(f"{tested['actions'].get(name, 0) / n_test:.1%} {name.lower() if i == 0 else name}"
                           for i, name in enumerate(actions))
               + f". Planning view over all {n:,} users (training users scored by cross-fitted fold models): "
               + ", ".join(f"{item['actions'].get(name, 0) / n:.1%} {name.lower() if i == 0 else name}"
                           for i, name in enumerate(actions)))
    else:
        with_coupon, share = item["users_with_coupon"], item["budget_share"]
        binds = ("the cap binds first" if strategy == "top_k" and with_coupon >= item["cap"] else
                 "the budget binds first" if share > 0.99 else "neither binds")
        mix = ", ".join(f"{item['actions'].get(name, 0) / n:.1%} {name.lower() if i == 0 else name}"
                        for i, name in enumerate(actions))
    rule = (f"A coupon counts only if the {label(model)} predicts it raises the primary outcome. Among those, the "
            "greedy optimizer ranks user-coupon pairs by predicted net value (extra gross value − coupon cost, from "
            "the shared value and cost models) per dollar of coupon, and gives each user at most one coupon until the "
            "cap or the budget is reached. Users outside the training range get no coupon. So the "
            f"{label(model)} decides which coupons are eligible; the value and cost models decide the order")
    doc.table([{"Item": k, f"Value (stage 7, {ctx.release})": v} for k, v in (
        ("Strategy", how + why),
        ("Model the policy is based on", f"{label(model)}: the model with the highest net value among the "
                                         f"{len(stage7['models'])} models under {dict(STRATEGY_NAMES)[strategy]}, on "
                                         "the held-out test users"),
        ("Rule per user", rule),
        ("Coverage cap", cap),
        ("Budget", f"{money(candidate['budget_per_user'])} per assigned user; {share:.1%} reserved in "
                   f"stage 7 ({binds})"),
        ("Coupon mix in stage 7", mix),
        ("Net value", f"{_usd(seen['net_value']['estimate'])} per user [{signed(seen['net_value']['lower'], 3)}, "
                      f"{signed(seen['net_value']['upper'], 3)}] against no coupon"),
        ("Net incremental ROI", f"{interval(seen['net_iroi'], 1)}: net value per $1 of coupon cost"
         if seen.get("net_iroi") else "—"),
        ("Version ID", "`<release>/<model>@<model hash>+<policy hash>`: the first 12 characters of the SHA-256 of "
                       "`model.joblib` and of `candidate_policy.json` (the frozen strategy, model and cap). "
                       "`model.joblib` holds every model, so the policy file's hash is needed to name the policy. "
                       "Logged for every policy-arm user in `online_assignments.model_version`, and with the MLflow "
                       "registered model version" + (f". This round: `{record['online']['model_version']}`"
                                                    if record["online"].get("model_version") else "")))])
    def gives(plan: dict) -> bool:
        return bool(plan.get("test_plan", plan)["users_with_coupon"])

    half = [(per[s]["observed"]["net_value"]["upper"] - per[s]["observed"]["net_value"]["lower"]) / 2
            for per in stage7["models"].values() for s in ("full", "top_k") if gives(per[s])]
    values = sorted((per[s]["observed"]["net_value"]["estimate"] for per in stage7["models"].values()
                     for s in ("full", "top_k") if gives(per[s])), reverse=True)
    text = (f"These values come from the same test users on which stage 7 picked this policy out of {len(options)} "
            f"({len(stage7['models'])} models × 2 strategies, among those that give any coupon), so they are likely "
            "too high.")
    if half and len(values) > 1 and float(np.mean(half)) > values[0] - values[1]:
        text += (f" The options cannot be told apart on these users: their intervals are about ±${np.mean(half):.2f} "
                 "per user, wider than the gaps between them.")
    doc.text(text + " The online test gives the unbiased read.")
    incumbent = record["online"].get("design", {}).get("incumbent_coverage_cap", spec.get("coverage", 0.2))
    own = candidate["cap_share"]
    if abs(own - incumbent) > 1e-9:
        doc.text(f"**What the comparison with the incumbent measures.** The candidate covers at most {own:.0%} of users "
                 f"and the incumbent {incumbent:.0%}. The online test compares the two policies as wholes: who gets a "
                 "coupon, which coupon, and how many users get one. It does not separate better targeting from "
                 + ("lower" if own < incumbent else "higher") + " coverage.")
    doc.text("**How the model and the order relate.** The model only decides which coupons are eligible (predicted "
             "effect above 0). The shared value and cost models decide the order in which the optimizer gives them. "
             + ("The cap k comes from ranking users on the model's own effect for one coupon"
                + (f" (the {actions[int(cap_arm)]})" if cap_arm is not None else "")
                + ", but the greedy order is different. " if strategy == "top_k" else "")
             + "Stage 5 (Evaluate) checks the model's own effect ranking, which is not the order this policy uses.")


def outcome_windows(doc: Doc, ctx: Context) -> None:
    spec, online = ctx.spec, ctx.record["online"]
    stage = ctx.record["stages"]["Online test"]
    plan = spec.get("follow_up_plan") or ""
    link = f"[{plan}]({plan_link(plan)})" if plan else "the plan"
    doc.section("3 · Outcome windows", "Each outcome is read only after its label is mature. An outcome that is not "
                f"mature is never counted as zero. Outcomes and windows from {link}, sections 3 and 6.3.")
    assigned = pd.Timestamp(stage["assigned_time"])
    campaign = spec.get("campaign_hours") or spec["primary_hours"]
    lag = spec.get("label_lag_hours", 24)
    zone = spec.get("city_time_zone")
    period_end = assigned + pd.Timedelta(hours=campaign)
    last_day = (period_end - pd.Timedelta(seconds=1)).tz_convert(ZoneInfo(zone)) if zone else period_end
    first_day = assigned.tz_convert(ZoneInfo(zone)) if zone else assigned
    design = online.get("design", {})
    final = pd.Timestamp(stage["final_read"])
    doc.table([{"Item": k, "Time (UTC)": v} for k, v in (
        ("Snapshot cutoff (features frozen; every feature dated before it)",
         when(stage["assigned_time"]) + _local(stage["assigned_time"], zone)),
        (f"Treatment start (assignment; the {day(campaign)}-day policy test period starts)", when(stage["assigned_time"])),
        (f"Policy test period end (coupons from the uplift and incumbent policies valid {first_day:%Y-%m-%d} to "
         f"{last_day:%Y-%m-%d}, city time)", when(period_end.isoformat())),
        ("Window end: the last moment an event counts toward the outcome",
         f"Label mature − {lag} hours (differs by outcome; see the table below)"),
        (f"Reporting lag: label mature = window end + {lag} hours, when the order records are complete", f"{lag} hours"),
        ("Early read / final read", f"{when(design.get('early_read'))} / {when(stage['final_read'])}"))])
    rows = []
    for o in spec["online"]["outcomes"]:
        if o.get("weekly"):
            mature, at_final = "—", "Monitored throughout"
        else:
            at = assigned + pd.Timedelta(hours=o["end_hours"] + lag)
            mature = when(at.isoformat())
            at_final = ("✓ Yes" if at <= final else
                        "× No: matures after the final read; not used in this test")
        rows.append({"Category": o["category"], "Variable": f"`{o['name']}`",
                     "Outcome window (days after treatment start)": o["window"], "Label mature": mature,
                     "Mature at the final read": at_final})
    doc.table(rows)


# Section 4 · Outcome over time -------------------------------------------------------------------

def over_time(doc: Doc, ctx: Context) -> None:
    online, spec = ctx.record["online"], ctx.spec
    data = online["over_time"]
    campaign = spec.get("campaign_hours") or spec["primary_hours"]
    outcomes = _outcomes(ctx)
    primary = online.get("effects", {}).get("outcome")
    doc.section("4 · Outcome over time", "Every value is candidate − incumbent per assigned user, plain difference in "
                "means, with a 95% interval."
                + (f" For the primary outcome, the primary estimator (triggered users, CUPED) gives "
                   f"{interval(primary, unit='pp')}." if primary else ""))
    rows = [{**outcomes.get(r["name"], {}), **r} for r in data["at_maturity"]]
    chart = [{"window": window_name(r, campaign), "label": r["label"] or r["name"], "effect": r["effect"],
              "lower": r["lower"], "upper": r["upper"]}
             for r in sorted((r for r in rows if r.get("available") and not r.get("table_only")),
                             key=lambda r: r["end_hours"])]
    doc.text("**Outcomes at the time they mature.** The axis shows when each outcome window matures. Above each point "
             "are the outcomes that mature there (section 3). For each outcome: a short name, the candidate − incumbent "
             "estimate in percentage points, and its 95% interval in brackets. The table below gives the variable name "
             "for each. Blue estimates have an interval that excludes zero.")
    if chart:
        doc.figure("outcome_timeline", maturity_timeline(chart), "Candidate minus incumbent at each outcome window",
                   "Candidate − incumbent per assigned user at the window where each outcome matures, in percentage "
                   "points with the 95% interval.")
    table = []
    for r in sorted(rows, key=lambda r: (r["end_hours"], r["category"] != "Primary")):
        window = window_name(r, campaign) + (f" (matures {when(r['mature_at'])[:10]}, after the final read)"
                                             if r.get("after_final_read") else "")
        category = r["category"] + (" (fixed window)" if r["category"] == "Guardrail" else "")
        name = f"`{r['name']}`"
        if r["name"] == "30_day_churn_rate":
            name += " (table only: 100% − reorder rate)"
        if r["name"] == "cost_per_incremental_outcome":
            name += " (table only)"
            value = (f"{money(r['effect'])} per extra primary outcome [{money(r['lower'])}, {money(r['upper'])}] "
                     f"({r.get('method') or 'delta method'} interval, CUPED-adjusted triggered users)"
                     if r.get("available") and r.get("lower") is not None else
                     "Not reported: the primary interval includes zero, so the ratio is unstable")
            table.append({"Window": window, "Category": category, "Variable": name, "Incumbent": "—",
                          "Candidate": "—", "Candidate − incumbent [95% CI]": value})
            continue
        table.append({"Window": window, "Category": category, "Variable": name,
                      "Incumbent": pct(r.get("incumbent"), 2), "Candidate": pct(r.get("candidate"), 2),
                      "Candidate − incumbent [95% CI]": interval(r, unit="pp") if r.get("available") else "—"})
    doc.table(table)
    weekly_section(doc, ctx)
    reading(doc, ctx)


def _week_days(week: dict, last: bool, campaign_days: float) -> str:
    text = f"{week['start_day']:g}–{week['end_day']:g}"
    if week["start_day"] == 0 and week["end_day"] == campaign_days:
        return text + " (policy test period)"
    if last and week["days"] < 7:
        return text + f" ({week['days']:g} days)"
    return text


def weekly_section(doc: Doc, ctx: Context) -> None:
    data, spec = ctx.record["online"]["over_time"], ctx.spec
    weeks = data.get("weekly", [])
    if not weeks:
        return
    campaign_days = (spec.get("campaign_hours") or spec["primary_hours"]) / 24
    end_day = weeks[-1]["end_day"]
    doc.text(f"**Guardrails over the whole test.** Each guardrail is tracked every 7-day week from treatment start to "
             f"day {end_day:g}. Each line is one guardrail with its own color; the light band of the same color is its "
             "95% interval. The gray area is the policy test period, when coupons were valid.")
    names = list(weeks[0]["metrics"])
    drawn = [n for n in names if n in GUARDRAIL_COLORS and all(w["metrics"].get(n) for w in weeks)]

    def rows_of(group: list[str]) -> list[dict]:
        out = []
        for w in weeks:
            for n in group:
                stat, scale = w["metrics"][n], WEEKLY_UNITS[n][1]
                out.append({"name": n, "day": w["end_day"], "week": w["week"], "estimate": stat["effect"] * scale,
                            "lower": stat["lower"] * scale, "upper": stat["upper"] * scale})
        return out

    panels = []
    rates = [n for n in drawn if WEEKLY_UNITS[n][1] == 100]
    if rates:
        panels.append({"title": "Cancellation and refund rate, each 7-day week", "y_title": "Candidate − incumbent "
                       "(pp of orders)", "format": "+.1f", "rows": rows_of(rates)})
    if "average_profit_per_user" in drawn:
        panels.append({"title": "Contribution per assigned user, each 7-day week", "y_title": "Candidate − incumbent "
                       "($ per user)", "format": "+.2f", "rows": rows_of(["average_profit_per_user"])})
    if panels:
        doc.figure("weekly_guardrails", weekly_guardrail_chart(panels, end_day, campaign_days),
                   "Guardrails by week, candidate minus incumbent",
                   "Candidate − incumbent for each guardrail in each 7-day week, with 95% intervals. A single week is "
                   f"flagged only when its Bonferroni-adjusted interval across the {len(weeks)} weeks "
                   f"(z = {data.get('weekly_z', 1.96):.2f}) lies wholly on the harmful side.")
    table = []
    for i, w in enumerate(weeks):
        row = {"Week": w["week"], "Days": _week_days(w, i == len(weeks) - 1, campaign_days)}
        for n in names:
            unit, scale, digits = WEEKLY_UNITS.get(n, ("", 1, 2))
            stat = w["metrics"].get(n)
            row[f"`{n}` ({unit})"] = interval(stat, scale, digits) if stat else "— (not recorded)"
        table.append(row)
    doc.table(table)
    notes = []
    for n in names:
        if n not in drawn:
            have = [w["week"] for w in weeks if w["metrics"].get(n)]
            notes.append(f"`{n}` has no line: " + (f"the data record it in week {', '.join(map(str, have))} only."
                                                   if have else "the data do not record it."))
    if weeks[-1]["days"] < 7:
        notes.append(f"Days {weeks[-1]['start_day']:g}–{end_day:g} are the last {weeks[-1]['days']:g} days of data.")
    late = [w["week"] for w in weeks if w["after_final_read"]]
    if late:
        notes.append(f"Weeks {late[0]}–{late[-1]} mature after the final read; they are not part of the decision.")
    if notes:
        doc.text(" ".join(notes).replace("$", "\\$"))


def reading(doc: Doc, ctx: Context) -> None:
    """Bullets filled from the run's values: the direction words follow the intervals."""
    online = ctx.record["online"]
    data = online["over_time"]
    rows = {r["name"]: r for r in data["at_maturity"] if r.get("available")}
    bullets = []

    def word(stat, up="higher", down="lower") -> str:
        return {1: up, -1: down, 0: "no clear difference"}[clear(stat)]

    first, redeem = rows.get("order_rate_7d"), rows.get("coupon_redemption_rate_7d")
    if first:
        text = (f"First week: `order_rate_7d` {interval(first, unit='pp')}, {word(first)} for the candidate.")
        if redeem:
            text += f" Users given its coupons use them {word(redeem, 'more', 'less')} often " \
                    f"(`coupon_redemption_rate_7d` {interval(redeem, unit='pp')})."
        bullets.append(text)
    primary = rows.get("order_and_reorder_rate_30d")
    later = [rows[n] for n in ("post_campaign_order_rate_31_60d", "post_campaign_order_rate_31_90d") if n in rows]
    if primary:
        text = (f"Primary outcome at day {primary['end_hours'] / 24:g}: {interval(primary, unit='pp')} (plain difference), "
                f"{word(primary)}.")
        for r in later:
            text += (f" `{r['name']}` (to day {r['end_hours'] / 24:g}): {interval(r, unit='pp')}, {word(r)}"
                     + (", after the final read" if r.get("after_final_read") else "") + ".")
        bullets.append(text)
    weeks = data.get("weekly", [])
    profit = [(w["week"], w["metrics"].get("average_profit_per_user")) for w in weeks]
    profit = [(k, s) for k, s in profit if s]
    if profit:
        negative = [k for k, s in profit if s["effect"] < 0]
        below = [k for k, s in profit if s["upper"] < 0]
        total = data.get("weekly_total", {}).get("metrics", {}).get("average_profit_per_user")
        text = (f"Contribution per user: the estimate is below zero in weeks {', '.join(map(str, negative))}"
                if negative else "Contribution per user: the estimate is not below zero in any week")
        text += (f"; the 95% interval is wholly below zero in weeks {', '.join(map(str, below))}." if below
                 else "; no single week's interval is wholly below zero.")
        if total:
            text += f" Over days 0–{data['weekly_total']['end_day']:g} the total is {dollars(total)} per user."
        bullets.append(text)
    for name in ("cancellation_rate_7d", "refund_rate_7d"):
        series = [(w["week"], w["metrics"].get(name)) for w in weeks if w["metrics"].get(name)]
        harmful = [k for k, s in series if s["lower"] > 0]
        if series:
            bullets.append(f"`{name}`: " + (f"the interval lies wholly above zero (worse) in weeks "
                                            f"{', '.join(map(str, harmful))} at plain 95%." if harmful
                                            else "no week's interval lies wholly above zero."))
    decision = online["decision"]
    flags = online.get("flags", [])
    primary_est = online.get("effects", {}).get("outcome")
    bullets.append(f"**Rule decision: {decision}.** The primary estimator (triggered users, CUPED) gives "
                   f"{interval(primary_est, unit='pp')}. " + DECISION_TEXT.get(decision, "")
                   + (" Flagged for review: " + "; ".join(f"`{f['name']}` ({f['where']})" for f in flags) + "."
                      if flags else ""))
    doc.text("**Reading.**\n" + "\n".join(f"- {b}" for b in bullets).replace("$", "\\$"))


# Tab 2 · Cannibalization and interference -----------------------------------------------------------

def _per100(stat: dict | None) -> str:
    return interval(stat, 100, 2)


def cannibalization(doc: Doc, ctx: Context) -> None:
    data = ctx.record["online"]["cannibalization"]
    doc.section("1 · Cannibalization check", "Cannibalization: the policy raises one part of platform value and "
                "lowers another, so the total gain is smaller than it looks, or zero.")
    doc.text("**Where it can happen in this test:**\n\n"
             "- **Paying for orders that would happen anyway.** A user who would have ordered without a coupon gets "
             "one. The platform pays the discount and gets no extra order.\n"
             "- **Pulling orders forward.** The coupon moves an order the user would have placed later into the coupon "
             "week. Week 1 rises; later weeks fall.\n"
             "- **Smaller or cheaper baskets.** Users order more often but spend less per order or pick cheaper items, "
             "so spending does not grow with the order count.\n"
             "- **Waiting for coupons.** Users learn to wait for the next coupon and order less at full price.")
    doc.text("Plain differences in means per assigned user, 95% intervals, no CUPED. Ratios (subtotal per order, price "
             "per item) are ratios of sums with the interval computed per user.")
    windows, total = data["windows"], data["total"]
    w1, w2 = windows[0], windows[1] if len(windows) > 1 else None
    rows = []

    dead = data.get("deadweight", {})
    if dead:
        parts, verdicts, cpe = [], [], []
        for name in ("Candidate", "Incumbent"):
            d = dead.get(name)
            if not d or not d.get("extra_orders"):
                continue
            extra = d["extra_orders"]
            share = d.get("anyway_share")
            parts.append(f"{name}: {d['coupon_orders'] * 100:.2f} coupon orders per 100 users, {extra['effect'] * 100:.2f} "
                         f"extra orders [{extra['lower'] * 100:.2f}, {extra['upper'] * 100:.2f}]"
                         + (f"; about {percent(share['effect'])} of coupon orders would have happened anyway (interval "
                            f"{percent(share['lower'])} to {percent(share['upper'])})" if share else ""))
            if d.get("cost_per_extra_order") is not None:
                cpe.append((name.lower(), d["cost_per_extra_order"], d.get("contribution_per_order")))
            verdicts.append(share)
        present = any(s and s["effect"] > 0 for s in verdicts)
        precise = all(s and s["lower"] > 0 for s in verdicts if s)
        verdict = ("⚠ Present" + ("" if precise else ", not measured precisely") if present else "✓ Not found")
        if cpe:
            per_order = next((c for *_, c in cpe if c), None)
            pays = all(c < (per_order or 0) for _, c, _ in cpe)
            verdict += (". Coupon cost per extra order: " + ", ".join(f"{n} {money(c)}" for n, c, _ in cpe)
                        + (f", against about {money(per_order)} contribution per order, so the extra orders "
                           f"{'still pay' if pays else 'do not pay'} for the coupons" if per_order else ""))
        rows.append({"Potential cannibalization": "Paying for orders that would happen anyway",
                     "Check": f"Coupon orders against extra orders over the no-coupon holdout, days "
                              f"{w1['start_day']}–{w1['end_day']}", "Result": ". ".join(parts), "Verdict": verdict})

    if w2:
        d1, d2, dt = w1["done"], w2["done"], total["done"]
        result = (f"Week 1: {signed(d1['effect'] * 100)} orders per 100 users. Days {w2['start_day']}–{w2['end_day']}: "
                  f"{_per100(d2)}. Days {total['start_day']}–{total['end_day']}: {_per100(dt)}")
        if d1["effect"] > 0 and d2["effect"] < 0:
            ratio = -d2["effect"] / d1["effect"]
            loss = ("as large as" if 0.8 <= ratio <= 1.25 else "larger than" if ratio > 1.25 else f"about {ratio:.0%} of")
            significant = any(clear(s) for s in (d1, d2, dt))
            verdict = (f"⚠ Warning: the later loss is {loss} the week-1 gain"
                       + ("" if significant else "; every interval includes zero"))
        else:
            verdict = "✓ No later loss"
        rows.append({"Potential cannibalization": "Pulling orders forward",
                     "Check": "Orders and contribution per user by window, candidate − incumbent (table below)",
                     "Result": result, "Verdict": verdict})

    pull = data.get("pull_forward_by_lifecycle", {})
    if pull and w2:
        k1, k2 = f"{w1['start_day']}_{w1['end_day']}", f"{w2['start_day']}_{w2['end_day']}"
        parts, notes = [], []
        for kind, entry in pull.items():
            a, b = entry.get(k1), entry.get(k2)
            if not a or not b:
                continue
            parts.append(f"{kind.capitalize()} users: week 1 {_per100(a)}, days {w2['start_day']}–{w2['end_day']} {_per100(b)}")
            if a["effect"] > 0 and b["effect"] < 0:
                notes.append(f"{kind.capitalize()} users show the pattern: about {-b['effect'] / a['effect']:.0%} of their "
                             f"week-1 gain is lost later" + (" (not significant)" if not clear(b) else ""))
            elif b["effect"] > 0:
                notes.append(f"{kind.capitalize()} users order {'more' if clear(b) > 0 else 'slightly more (not significant)'} later")
        rows.append({"Potential cannibalization": "Pulling orders forward, by user type",
                     "Check": "Exploration group (coupons given at random): coupon − no coupon, orders per 100 users",
                     "Result": ". ".join(parts), "Verdict": ("⚠ " if any("pattern" in n for n in notes) else "✓ ")
                     + ". ".join(notes) if notes else "✓ No pattern"})

    basket = data.get("basket", {})
    if basket.get("subtotal_per_order"):
        sub, item = basket["subtotal_per_order"], basket.get("price_per_item")
        result = (f"Subtotal: candidate {money(sub['candidate'])}, incumbent {money(sub['incumbent'])}, difference "
                  f"{dollars(sub)}" + (f". Item price: {dollars(item)}" if item else ""))
        changed = any(clear(s) for s in (sub, item) if s)
        rows.append({"Potential cannibalization": "Smaller or cheaper baskets",
                     "Check": f"Average subtotal per completed order and average item price, days {w1['start_day']}–{w1['end_day']}",
                     "Result": result, "Verdict": "⚠ Change" if changed else "✓ No change"})
    rows.append({"Potential cannibalization": "Waiting for coupons",
                 "Check": "Full-price orders in later coupon-free periods, by number of past coupons",
                 "Result": "One coupon round cannot show it. The refreshed snapshot stores each user's coupon history for "
                           "the next round", "Verdict": "Not checked"})
    doc.table(rows)

    doc.text("**Total platform value by window** (candidate − incumbent, per assigned user):")
    table = []
    for w in windows:
        name = f"{w['start_day']}–{w['end_day']}"
        if w["start_day"] == 0:
            name += " (policy test period)"
        if w.get("after_final_read"):
            name += f" (matures {when(w['mature_at'])[:10]}, after the final read)"
        table.append({"Window (days after treatment start)": name, "Orders per 100 users": _per100(w["done"]),
                      "GMV $": interval(w["gmv"], 1, 2), "Contribution $ (after coupon cost)": interval(w["contribution"], 1, 2)})
    table.append({"Window (days after treatment start)": f"**Total, days {total['start_day']}–{total['end_day']}**",
                  "Orders per 100 users": f"**{_per100(total['done'])}**", "GMV $": f"**{interval(total['gmv'], 1, 2)}**",
                  "Contribution $ (after coupon cost)": f"**{interval(total['contribution'], 1, 2)}**"})
    doc.table(table)
    c1, ct = w1["contribution"], total["contribution"]
    line = (f"**Bottom line.** In week 1 the candidate earns {money(abs(c1['effect']))} per user "
            f"{'more' if c1['effect'] >= 0 else 'less'} than the incumbent. Over {total['end_day']} days the estimate is "
            f"{dollars(ct)}.")
    if not clear(ct) and c1["effect"] > 0:
        half = (ct["upper"] - ct["lower"]) / 2
        line += (f" The test cannot tell whether the week-1 gain survives: the {total['end_day']}-day interval reaches "
                 f"±${half:.2f}, about {half / c1['effect']:.0f} times the week-1 gain.")
    line += (" Contribution = platform revenue − variable order cost − coupon cost (all orders); GMV = food subtotal "
             "of completed orders.")
    doc.text(line.replace("$", "\\$"))


def interference(doc: Doc, ctx: Context) -> None:
    data = ctx.record["online"]["interference"]
    doc.section("2 · Interference check", "The comparison is valid only if a user's outcome depends on their own arm "
                "alone. Interference breaks this: coupons in one arm change what users in another arm see or get. Users "
                "of all arms share the same zones, restaurants, couriers and app pages, so interference usually moves "
                "both arms the same way and shrinks the measured difference; it can also bias it in either direction.")
    market = data.get("two_sided_market", {})
    if market:
        labels = {"prep_minutes": ("Prep time", 1, "min"), "courier_wait_minutes": ("courier wait", 1, "min"),
                  "cancellation_rate": ("cancellation rate", 100, "pp")}
        parts, flagged = [], []
        cells = None
        for key, stat in market.items():
            if not stat:
                continue
            name, scale, unit = labels[key]
            cells = stat["cells"]
            parts.append(f"{name} {signed(stat['slope'] * scale)} {unit} [{signed(stat['lower'] * scale)}, "
                         f"{signed(stat['upper'] * scale)}]")
            if stat["lower"] > 0:
                flagged.append(name.lower())
        market_result = ((("⚠ Flag: " + ", ".join(flagged) + " rise with coupon orders. ") if flagged else "✓ Pass: ")
                         + "per 100 coupon orders in a zone-day: " + "; ".join(parts)
                         + f" ({cells} zone-days, HC3 standard errors; low power)") if parts else "—"
    else:
        market_result = "—"
    budget = data.get("budget", {})
    if budget:
        within = all(b.get("within_budget") for b in budget.values())
        budget_result = (("✓ Pass: " if within else "⚠ Flag: ") + " and ".join(
            f"{name.lower()} reserved {b['reserved_share']:.0%}" for name, b in budget.items() if b.get("reserved_share") is not None)
            + " of their own budgets; actual coupon cost " + " and ".join(money(b["actual_cost"], 0) for b in budget.values())
            + ("; neither ran out" if within else ""))
    else:
        budget_result = "—"
    rows = [
        {"Channel": "Ranking spillover", "How it can break the comparison": "Coupon orders push some restaurants up the "
         "\"popular\" and sales rankings. Users in every arm see the same rankings, so no-coupon users also move their "
         "orders to those restaurants",
         "Check": "Per restaurant: change in its order share among no-coupon users (holdout, and policy-arm users with "
                  "action 0) against the restaurant's share of candidate-arm coupon orders",
         "Data": "`online_orders`: `restaurant_id`, `coupon_id`, `user_id` with `treatment_uplift`, `action`; ranking "
                 "and impression log", "Flag when": "Correlation 95% CI above 0", "Result": "— (ranking log not saved)"},
        {"Channel": "Two-sided market", "How it can break the comparison": "Couriers and restaurant kitchens serve all "
         "users in a zone. Extra coupon orders use their capacity, so orders of no-coupon users get slower or are canceled",
         "Check": "Per zone and day: regress no-coupon users' prep time, courier wait and cancellation rate on that "
                  "zone-day's number of coupon orders, with `delivery_capacity`, log total orders and zone and day "
                  "effects as controls",
         "Data": "`online_orders`: `delivery_zone`, `local_date`, `prep_started_time`, `food_ready_time`, "
                 "`courier_pickup_time`, `is_canceled`, `coupon_id`, `delivery_capacity`",
         "Flag when": "Slope 95% CI above 0 (slower or more cancellations with more coupon orders)", "Result": market_result},
        {"Channel": "Ad auction", "How it can break the comparison": "Restaurants bid for promoted slots. Coupon traffic "
         "changes their click and order rates, so ad prices and slot winners change for every user",
         "Check": "Ad prices, slot winners and no-coupon users' clicks on promoted restaurants, by zone-day, against "
                  "coupon order volume", "Data": "Ad auction and impression logs",
         "Flag when": "Prices or slot shares move with coupon volume", "Result": "Not checked: no ad data in this round"},
        {"Channel": "Inventory competition: items and restaurants", "How it can break the comparison": "Coupon users "
         "take popular items, kitchen slots or delivery time slots, so no-coupon users find them sold out or paused",
         "Check": "Per zone-day: stock-outs and restaurant pauses against coupon order volume; "
                  "`restaurant_availability` against coupon order volume",
         "Data": "`online_orders`: `restaurant_availability`, `delivery_zone`, `local_date`; stock-out and pause log",
         "Flag when": "Availability falls or stock-outs rise with coupon volume", "Result": "— (stock-out log not saved)"},
        {"Channel": "Inventory competition: coupon budget and stock", "How it can break the comparison": "The two policy "
         "arms draw from one coupon budget or coupon stock, so one arm's coupons leave fewer for the other",
         "Check": "Each arm has its own budget and coverage cap; check that neither spent more than its own budget",
         "Data": "Tab 1, section 1 group table; `online_delivery`", "Flag when": "An arm spends more than its own budget",
         "Result": budget_result}]
    doc.table(rows)
    if ctx.record.get("simulation"):
        doc.text("**In this simulation** the first four checks cannot find interference: the simulator draws "
                 "restaurants, couriers, `restaurant_availability` and `delivery_capacity` independently of coupons, and "
                 "this context changes no outcome. The checks matter for real data.")
    doc.text("**If a check flags:** randomize by delivery zone and time block instead of by user, as the plan says "
             "(section 7, Interference). Interference then stays inside a block, and the effect is read at the block "
             "level.")


__all__ = ["online_test", "esc_money"]
