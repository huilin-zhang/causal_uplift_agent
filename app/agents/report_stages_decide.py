"""Report · stage reports 6 to 10: Policy, Budget optimize, Online test, Record and Monitor.

Same rule as report_stages.py: every section of the web app's stage page, in the same order.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

from app.agents.report_charts import BLUE, band_chart, error_bars, finish, trend
from app.agents.report_fmt import check, ci, label, money, pct, pp, when
from app.agents.report_format import Doc, plan_link
from app.agents.report_stages import Context, gates

# Stage 6 · Policy ------------------------------------------------------------------------------

def policy(doc: Doc, ctx: Context) -> None:
    record, actions = ctx.record, ctx.actions
    stage = record["stages"]["Policy"]
    doc.text("Net value of giving action w to user x: NetValue(x, w) = predicted extra gross value − expected coupon "
             "cost, in US$ per user. Only actions with positive predicted uplift are allowed; everyone else keeps no coupon.")
    doc.table([{"Setting": "Objective", "Value": stage["objective"]},
               {"Setting": "Coverage cap", "Value": pct(stage["coverage_cap"], 0)},
               {"Setting": "Budget", "Value": "US$1.00 reserved discount per eligible user"},
               {"Setting": "Fallback", "Value": f"{stage['fallback']} (no coupon) for unsupported users"},
               {"Setting": "Incumbent", "Value": stage["incumbent"]}])
    rules = stage.get("rules")
    if rules:
        doc.section("Decision rules on the same held-out users", rules["note"])
        doc.table([{"Rule": r["rule"], "Coverage": pct(r["coverage"]),
                    "Action mix": " · ".join(f"{k} {v:,}" for k, v in r["actions"].items() if v and k != actions[0]),
                    "Extra ordering users [95% CI]": ci(r["incremental_orderers"]),
                    "Net contribution $/user [95% CI]": ci(r["incremental_profit"], 1, 3, ""),
                    "Coupon cost $/user": f"{r['incremental_cost']['estimate']:.3f}",
                    "Net iROI [95% CI]": ci(r["net_iroi"], 1, 2, "") if r["net_iroi"] else "—",
                    "Model-expected net $/user": f"{r['expected_net']:.3f}"} for r in rules["rules"]])
        doc.figure("rules", error_bars([{"Rule": r["rule"], **r["incremental_profit"]} for r in rules["rules"]], "Rule",
                                       "Net contribution per eligible user vs no coupon (US$)"),
                   "Net contribution of each decision rule with 95% intervals",
                   "Net contribution per eligible user against no coupon for each decision rule, with 95% intervals.")
    _policy_value(doc, record)
    comparisons = record.get("treatment", {}).get("comparisons", {})
    arms = record.get("treatment", {}).get("arms", {})
    if comparisons:
        doc.section("Treatment response curve", "Measured effect of each coupon level in the randomized experiment "
                    "(all users), with the cost it adds. Gains that shrink as the discount grows mean the extra spend "
                    "buys less.")
        rows = [{"level": 0, "Arm": actions[0], "estimate": 0.0, "lower": 0.0, "upper": 0.0}]
        rows += [{"level": int(a), "Arm": actions[int(a)], "estimate": c["primary_cuped"]["effect"],
                  "lower": c["primary_cuped"]["lower"], "upper": c["primary_cuped"]["upper"]} for a, c in comparisons.items()]
        base = alt.Chart(pd.DataFrame(rows)).encode(x=alt.X("Arm:N", sort=None, title=None))
        chart = (base.mark_line(point=True, color=BLUE).encode(y=alt.Y("estimate:Q", title="Uplift in primary outcome",
                                                                       axis=alt.Axis(format="%")))
                 + base.mark_rule(color=BLUE).encode(y="lower:Q", y2="upper:Q"))
        doc.figure("response_curve", finish(chart, 240), "Uplift in the primary outcome by coupon level",
                   "Measured uplift of each coupon level against no coupon, with its adjusted interval.")
        previous, table_rows = 0.0, []
        for a, c in comparisons.items():
            effect = c["primary_cuped"]["effect"]
            table_rows.append({"Arm": actions[int(a)], "Uplift": pp(effect), "Marginal vs previous level": pp(effect - previous),
                               "Coupon cost / user": money(arms[a]["cost"], 3),
                               "Net contribution / user vs control": ci(c["profit"], 1, 3, "$"),
                               "Cost per extra ordering user": money(c["incremental_user_cost"])})
            previous = effect
        doc.table(table_rows)
    predicted = stage.get("predicted_by_action")
    if predicted:
        doc.caption("Selected model's mean predicted uplift: " + " · ".join(f"{k} {pp(v)}" for k, v in predicted.items()
                                                                           if k != actions[0]))


VALUE_METRICS = (("profit", "Net contribution $/user"), ("outcome", "Extra ordering users"))
OFFLINE_ROWS = (("Extra ordering users: candidate vs no coupon", "candidate_increment", 100, 2, "pp"),
                ("Extra ordering users: incumbent vs no coupon", "incumbent_increment", 100, 2, "pp"),
                ("Candidate minus incumbent", "outcome_difference", 100, 2, "pp"),
                ("Net contribution: candidate vs no coupon", "candidate_profit", 1, 3, "$"),
                ("Net contribution: candidate minus incumbent", "profit_difference", 1, 3, "$"),
                ("Coupon cost: candidate vs no coupon", "candidate_cost", 1, 3, "$"))


def _policy_value(doc: Doc, record: dict) -> None:
    """Policy value by coverage and the budgeted candidate against the incumbent (moved here from stage 5)."""
    value = record.get("evaluation", {}).get("value_by_coverage")
    offline = record.get("offline_policy")
    if not value:
        return
    doc.section("Policy value")
    for metric in doc.options(VALUE_METRICS, "profit"):
        rows = [{**point, "Series": name} for name, curves in value["curves"].items() for point in curves[metric]]
        doc.figure(f"value_{metric}",
                   band_chart(rows, "coverage", "Per eligible user vs no coupon", rule=0.0,
                              y_format="$.2f" if metric == "profit" else "%"),
                   f"Policy value by coverage, {dict(VALUE_METRICS)[metric]}",
                   f"{value['note']} Operating coverage {pct(value['operating_coverage'], 0)}.")
        if offline:
            doc.text("**Budgeted candidate against the incumbent (same users)**")
            doc.text(f"{offline['method']}. Values are per eligible user.")
            doc.table([{"Quantity": text, "Estimate [95% CI]": ci(offline[key], scale, digits, unit)}
                       for text, key, scale, digits, unit in OFFLINE_ROWS])


# Stage 7 · Budget optimize ---------------------------------------------------------------------

def budget(doc: Doc, ctx: Context) -> None:
    record = ctx.record
    stage = record["stages"]["Budget optimize"]
    plan, comparison = stage["candidate"], stage.get("comparison")
    doc.metrics([("Eligible users", f"{plan['eligible']:,}"), ("Budget (reserved $)", money(plan["budget"], 0)),
                 ("Utilization", pct(plan["budget_utilization"])),
                 ("Coverage (cap)", f"{pct(plan['coverage'])} ({pct(plan['cap'] / plan['eligible'], 0)})"),
                 ("Expected net value", money(plan["expected_net"], 0))])
    doc.text("Each user gets at most one action, total reserved discount stays within the budget, and at most the "
             "coverage cap is treated. " + (comparison["constraint"] if comparison else ""))
    doc.section("Action mix", "Candidate (net value) against incumbent (risk ranking with a fixed coupon).")
    doc.table([{"Policy": name, **{record["actions"][int(a)]: n for a, n in item["actions"].items()},
                "Reserved $": f"{item['reserved_cost']:.0f}", "Expected coupon cost $": f"{item['expected_cost']:.0f}",
                "Expected extra ordering users": f"{item['expected_incremental_outcomes']:.1f}"}
               for name, item in (("Candidate", plan), ("Incumbent", stage["incumbent"]))])
    if not comparison:
        return
    doc.section("Greedy against exact allocation (multiple-choice knapsack)", comparison["value_unit"] + ".")
    doc.table([{"Method": "Greedy (net value per reserved $)" if name == "greedy" else "Exact MILP (HiGHS)",
                "Status": m["status"], "Objective $": f"{m.get('objective', 0):.1f}",
                "Reserved $": f"{m.get('reserved', 0):.1f}", "Treated": m.get("treated"),
                "Expected extra ordering users": f"{m.get('expected_incremental_orderers', 0):.1f}",
                "Seconds": m.get("seconds"), "Mix": " · ".join(f"{k} {v:,}" for k, v in m.get("actions", {}).items())}
               for name, m in comparison["methods"].items()])
    if comparison.get("gap") is not None:
        doc.caption(f"The exact solution is {comparison['gap']:.1%} higher than greedy on the same matrix. Greedy "
                    "ranks by value per reserved dollar, but here the 20% coverage cap binds, so treatment slots are "
                    "the scarce resource and taking a user's cheap coupon first can block a better one. The frozen "
                    "policy of this round keeps greedy; the next round should register the exact solver (greedy as "
                    "fallback) before it sees outcomes.")
    doc.section("Value matrix sample", "Rows for users whose greedy and exact choices differ, plus treated and untreated examples.")
    doc.table([{"User": r["user_id"], "Action": r["action"], "Predicted uplift": pp(r["effect"]),
                "Reserved $": r["reserved_cost"], "Expected cost $": f"{r['expected_cost']:.3f}",
                "Extra gross $": f"{r['gross']:.3f}", "Net $": f"{r['net']:.3f}",
                "Greedy": "✓" if r["greedy"] else "", "Exact": "✓" if r["exact"] else ""} for r in comparison["sample"]],
              "value_matrix")
    doc.section("Budget sweep (greedy, model-expected values)")
    sweep = pd.DataFrame(comparison["sweep"])
    chart = alt.Chart(sweep).mark_line(point=True, color=BLUE).encode(
        x=alt.X("budget_per_user:Q", title="Budget per eligible user (US$)"),
        y=alt.Y("objective_per_user:Q", title="Expected net value per user (US$)"))
    doc.figure("budget_sweep", finish(chart, 220), "Expected net value per user by budget",
               "Model-expected net value per eligible user of the greedy allocation at each budget per user.")


# Stage 8 · Online test -------------------------------------------------------------------------

DECISION_TEXT = {
    "advance": "The primary lift is above zero and every guardrail holds. Advance one rollout stage after review.",
    "hold": "No guardrail is broken, but the primary interval still includes zero. Keep the incumbent; the "
            "candidate has not shown a real gain.",
    "wait": "Outcomes are not mature yet.",
    "revert": "A harm rule was crossed. Roll back to the incumbent.",
    "investigate": "A data or execution check failed.",
}

ESTIMAND = r"""**Estimand.** The effect of running the candidate policy instead of the incumbent, over all assigned users (intention to treat). $Y$ is the primary outcome: a campaign order and a second order within 30 days of it.

$$
\Delta_{\text{policy}} = \mathbb{E}\big[Y^{\pi_1} - Y^{\pi_0}\big], \qquad \widehat\Delta_{\text{ITT}} = \bar Y_{Z=1} - \bar Y_{Z=0}
$$

**Triggered users.** Both policies score every user before outcomes exist (shadow scoring). A user is *triggered* when the two policies choose different actions. Users with the same action get the same treatment in both arms, so they add noise but no difference. With $p$ the triggered share:

$$
D_i = \mathbb{1}\big[\pi_1(X_i) \neq \pi_0(X_i)\big], \qquad \Delta_{\text{policy}} = p \cdot \Delta_{D=1}, \qquad p = \Pr(D = 1)
$$

**CUPED.** Subtract the part of $Y$ that the pre-period covariate $X$ already predicts. This keeps the estimate unbiased and narrows the interval.

$$
Y_i^{\text{adj}} = Y_i - \theta\,(X_i - \bar X), \qquad \theta = \frac{\operatorname{Cov}(Y, X)}{\operatorname{Var}(X)}\ \text{(pooled within arm)}
$$

**Primary estimate and 95% interval** (Welch standard error on the triggered users):

$$
\widehat\Delta = p\,\big(\bar Y^{\text{adj}}_{Z=1,D=1} - \bar Y^{\text{adj}}_{Z=0,D=1}\big), \qquad \text{SE} = p\sqrt{\tfrac{s_1^2}{n_1} + \tfrac{s_0^2}{n_0}}, \qquad \widehat\Delta \pm 1.96\,\text{SE}
$$

Coupon cost, net contribution and the long-window outcome use the same estimator. **Cost per extra primary outcome** uses the delta method:

$$
R = \frac{\Delta C}{\Delta Y}, \qquad \operatorname{Var}(\hat R) \approx \frac{\operatorname{Var}(\Delta C) - 2R\,\operatorname{Cov}(\Delta C, \Delta Y) + R^2\operatorname{Var}(\Delta Y)}{(\Delta Y)^2}
$$"""

POWER_FORMULA = (r"n_{\text{arm}} = \frac{2\,p\,(1 - R^2)\,\sigma^2\,(z_{1-\alpha/2} + z_{1-\beta})^2}"
                 r"{\text{MDE}^2}, \qquad \sigma^2 = \operatorname{Var}(Y \mid D = 1)")


def online_test(doc: Doc, ctx: Context) -> None:
    record = ctx.record
    online = record.get("online")
    if not online:
        doc.note("The policy test did not run in this round.")
        return
    stage = record["stages"]["Online test"]
    decision = online["decision"]
    spec = ctx.spec
    margins = spec["online"]
    design = online.get("design", {})
    plan = spec.get("follow_up_plan") or ""
    doc.verdict(decision == "advance" or None if decision in ("advance", "hold", "wait") else False,
                f"Final read · {decision.capitalize()}", DECISION_TEXT.get(decision, ""))
    doc.text("The online test checks whether the uplift policy chosen in stages 6 and 7 works in practice. A new, "
             f"independent population of {stage['population']:,} users is randomized between the frozen candidate "
             "policy and the incumbent coupon policy. The treatment here is **which policy decides**, not whether "
             "one user gets a coupon, so the test checks the whole decision system: model, policy rule and budget "
             "optimizer." + (f" Design: [{plan}]({plan_link(plan)})." if plan else ""))

    doc.section("1 · Setup", "Fixed before randomization. Each policy gets its own budget and coverage cap, so the two "
                "policies never compete for the same money.")
    shares, caps, arms = online.get("planned_shares", {}), online.get("resource_caps", {}), online.get("arms", {})
    role = {"Candidate": "Uplift model + net-value policy + budget optimizer (stages 4–7)",
            "Incumbent": f"Current policy: risk ranking, fixed {design.get('incumbent_action', '15% coupon')} "
                         f"for the top {spec.get('coverage', 0.2):.0%}",
            "Long-term holdout": "No coupon; a clean 'did nothing' benchmark for both policies",
            "Exploration": "Random coupon with known probabilities; unbiased data for retraining"}
    group = {"Candidate": "Z = 1", "Incumbent": "Z = 0", "Long-term holdout": "−1", "Exploration": "−2"}
    counts = online["audit"]["allocation"]["counts"]
    keys = {"Candidate": "1", "Incumbent": "0", "Long-term holdout": "-1", "Exploration": "-2"}

    def spend(name: str) -> str:
        cap = caps.get(name, {})
        if not cap.get("budget"):
            return "—"
        return (f"{money(cap['budget'], 0)} budget, {cap['cap']:,} coupons at most "
                f"({cap['reserved_cost'] / cap['budget']:.0%} of budget reserved)")

    doc.table([{"Group": name, "treatment_uplift": group[name], "Role": role[name],
                "Planned share": pct(shares.get(name)), "Assigned users": f"{counts.get(keys[name], 0):,}",
                "Resources": spend(name)}
               for name in ("Candidate", "Incumbent", "Long-term holdout", "Exploration") if name in shares])
    doc.table([{"Item": k, "Value": v} for k, v in (
        ("Unit of randomization", "User, by a stable hash of the user ID with a fixed salt; each user stays in "
                                  "one arm for the whole test"),
        ("Budget per assigned user", money(spec.get("budget_per_user"))),
        ("Coverage cap per policy arm", pct(spec.get("coverage"), 0)),
        ("Assigned (UTC)", when(stage.get("assigned_time") or stage.get("assigned_at"))),
        ("Early read: primary outcome mature (UTC)", when(design.get("early_read"))),
        ("Final read: long-window guardrail mature (UTC)", when(stage.get("final_read"))),
        ("Pre-period covariate for CUPED", design.get("covariate") or spec.get("cuped") or "—"))])

    doc.section("2 · What is estimated, and how", "Course lesson 6 slide 26, lesson 7 slide 32, and the rollout lab "
                "section 3(c)–(d).")
    doc.box("", ESTIMAND)

    power = online.get("planned_power", {})
    if power.get("available"):
        doc.section("3 · Sample size and power", "A design check computed before any outcome: outcome variance and "
                    "CUPED R² from first-experiment users who would be triggered, triggered share from shadow scoring. "
                    "It covers the primary metric only; the guardrails must also pass to advance.")
        rows = [("Smallest lift worth detecting (MDE)", f"+{power['minimum_effect'] * 100:.2f} pp per assigned user"),
                ("Baseline primary rate", pct(power["baseline"], 1))]
        if "trigger_share" in power:
            rows += [("Triggered share p", pct(power["trigger_share"], 1)),
                     ("CUPED R²", f"{power['cuped_r2']:.3f}"),
                     *((("Outcome variance σ² on triggered users", f"{power['triggered_variance']:.4f}"),)
                       if "triggered_variance" in power else ()),
                     ("Users per policy arm", f"{power['per_arm']:,}"),
                     ("Power of the primary analysis", f"{power['approximate_power']:.0%} "
                      f"(target {power['target_power']:.0%}, two-sided α {power['alpha_two_sided']})"),
                     ("Users needed per arm for the target", f"{power['required_per_arm']:,} "
                      f"({power['required_users']:,} in the whole test)"),
                     ("Plain all-user comparison, for reference",
                      f"{power['plain_power']:.0%} power; {power['plain_required_per_arm']:,} per arm needed")]
        else:
            rows += [("Users per policy arm", f"{power['per_arm']:,}"),
                     ("Power (plain comparison)", f"{power['approximate_power']:.0%}"),
                     ("Users needed per arm at 80%", f"{power['required_per_arm_at_80pct']:,}")]
        doc.table([{"Item": k, "Value": v} for k, v in rows])
        if "trigger_share" in power:
            doc.math(POWER_FORMULA)

    triggered = "trigger" in online
    doc.section("4 · Decision rules", "Fixed in the plan. The early read can only stop for harm; advancing waits for "
                "the final read, so looking twice does not raise the chance of a false advance. Harm is checked at both "
                "reads, which raises the chance of a false revert from about 2.5% to about 4%.")
    doc.table([{"Decision": "Investigate", "Rule": "A data or execution check fails: sample ratio, balance, delivery, "
                                                     "logging, cost above the reserved budget, or drift"},
               {"Decision": "Revert", "Rule": f"Primary upper bound < −{margins['harm_margin'] * 100:.1f} pp, or "
                                               f"long-window upper bound < −{margins['long_margin']:.2f}, or net "
                                               f"contribution upper bound < −${margins['profit_margin']:.2f}"},
               {"Decision": "Wait", "Rule": "An outcome window is still open"},
               {"Decision": "Advance", "Rule": ("Primary lower bound > 0" if triggered else
                                                f"Primary lower bound ≥ +{margins['minimum_lift'] * 100:.1f} pp")
                                               + f", long-window lower bound ≥ −{margins['long_margin']:.2f}, net "
                                                 f"contribution lower bound ≥ −${margins['profit_margin']:.2f}"},
               {"Decision": "Hold", "Rule": "None of the above: no harm, but no proven gain"}])

    if "effects" in online and arms:
        _readout(doc, ctx, online, margins, triggered)
    audit = online["audit"]
    doc.section("Execution checks")
    names = {"-2": "Exploration", "-1": "Long-term holdout", "0": "Incumbent", "1": "Candidate"}
    doc.table([{"Group": names.get(k, k), "Assigned": v["assigned"], "Coupons intended": v["intended"],
                "Delivered": v["delivered"], "Delivery failure": pct(v["failure_rate"], 2),
                "Checkout error": pct(v.get("checkout_error")), "Cancel or refund": pct(v.get("cancel_or_refund"))}
               for k, v in audit.get("delivery", {}).items()])
    doc.caption(f"Policy split test p = {audit['allocation']['srm_p']:.3f}. "
                f"Alerts: {', '.join(online.get('alerts', [])) or 'none'}.")
    doc.section("Rollout stages", "Each stage is a small test; a failed check sends traffic back to the incumbent.")
    doc.table([{"Stage": "Shadow", "Check": "Frozen model reloaded and scores matched; both policies scored every user",
                "Status": check(stage.get("shadow_scoring_parity", False))},
               {"Stage": "Canary", "Check": "Delivery, logging and cost within limits", "Status": check(not online.get("alerts"))},
               {"Stage": "Policy test", "Check": "Primary and guardrails against the decision rules",
                "Status": decision.capitalize()},
               {"Stage": "Ramp", "Check": "Reviewer approval with verified rollback", "Status": "Blocked: simulated evidence"}])
    doc.section("Promotion gate")
    gates(doc, ctx.record)


def _readout(doc: Doc, ctx: Context, online: dict, margins: dict, triggered: bool) -> None:
    record, arms = ctx.record, online["arms"]
    doc.section("5 · Readout · final", "Primary estimate: " + (online.get("method", "") if triggered else
                "difference in means over all assigned users") + ".")
    effects = online["effects"]
    primary = effects.get("outcome")
    threshold = 0.0 if triggered else margins["minimum_lift"]
    primary_ok = bool(primary) and (primary["lower"] > threshold if triggered else primary["lower"] >= threshold)
    rows = [{"Metric": "Assigned users", "Incumbent": f"{arms['Incumbent']['n']:,}",
             "Candidate": f"{arms['Candidate']['n']:,}", "Candidate − incumbent [95% CI]": "Planned 50 / 50",
             "Acceptance rule": "Allocation and delivery checks pass",
             "Result": check(online["audit"]["status"] != "investigate")}]
    rows.append({"Metric": f"Primary outcome: {record.get('primary', '')}",
                 "Incumbent": pct(arms["Incumbent"]["outcome"], 2), "Candidate": pct(arms["Candidate"]["outcome"], 2),
                 "Candidate − incumbent [95% CI]": ci(primary),
                 "Acceptance rule": "Lower bound > 0" if triggered else f"Lower bound ≥ +{threshold * 100:.1f} pp",
                 "Result": check(primary_ok)})
    rows.append({"Metric": "Coupon cost per user", "Incumbent": money(arms["Incumbent"]["cost"], 3),
                 "Candidate": money(arms["Candidate"]["cost"], 3),
                 "Candidate − incumbent [95% CI]": ci(effects["cost"], 1, 3, "$"),
                 "Acceptance rule": "Within each arm's reserved budget",
                 "Result": check(not any("cost" in a for a in online.get("alerts", [])))})
    rows.append({"Metric": "Net contribution per user", "Incumbent": money(arms["Incumbent"]["profit"], 3),
                 "Candidate": money(arms["Candidate"]["profit"], 3),
                 "Candidate − incumbent [95% CI]": ci(effects["profit"], 1, 3, "$"),
                 "Acceptance rule": f"Lower bound ≥ −${margins['profit_margin']:.2f}",
                 "Result": check(bool(effects["profit"]) and effects["profit"]["lower"] >= -margins["profit_margin"])})
    rows.append({"Metric": f"Long-window outcome: {record.get('long_outcome', '')}",
                 "Incumbent": f"{arms['Incumbent']['long_outcome']:.3f}",
                 "Candidate": f"{arms['Candidate']['long_outcome']:.3f}",
                 "Candidate − incumbent [95% CI]": ci(effects["long_outcome"], 1, 3, ""),
                 "Acceptance rule": f"Lower bound ≥ −{margins['long_margin']:.2f}",
                 "Result": check(bool(effects["long_outcome"]) and effects["long_outcome"]["lower"] >= -margins["long_margin"])})
    doc.table(rows)
    labels = {"long_outcome": f"Long-window outcome ({record.get('long_outcome', '')})", "profit": "Net contribution"}
    for metric in online.get("guardrail_warnings", []):
        stat = effects[metric]
        doc.note(f"{labels.get(metric, metric)}: the whole 95% interval is below zero ({ci(stat, 1, 3, '')}), although "
                 "it stays inside the margin. The candidate makes this metric worse. Weigh this before any ramp, and set "
                 "this margin from business value before the next test; do not change it after seeing this result.",
                 "WARNING")
    ratio = online.get("cost_per_incremental_outcome")
    if isinstance(ratio, dict):
        bounds = (f"[{money(ratio['lower'])}, {money(ratio['upper'])}]" if ratio.get("lower") is not None
                  else "(interval unbounded)")
        doc.caption(f"Cost per extra primary outcome: {money(ratio['estimate'])} {bounds} "
                    f"({ratio.get('method', 'delta method')} interval, CUPED-adjusted triggered users).")
    elif ratio is not None:
        doc.caption(f"Cost per extra primary outcome: {money(ratio)}.")
    else:
        doc.caption("Cost per extra primary outcome: not reported, because the primary lift is not clearly "
                    "above zero and the ratio would be unstable. The cost and outcome rows stay visible above.")
    doc.caption(f"Early read when the primary outcome matured: {online.get('early', {}).get('decision')} "
                "(long-window guardrail still pending).")
    if triggered:
        trig = online["trigger"]
        split = f" Triggered split matches the arm split: p = {trig['srm_p']:.3f}." if "srm_p" in trig else ""
        doc.section("Checks on the primary estimate", f"{trig['users']:,} triggered users "
                    f"({trig['share']:.1%} of the two policy arms). The first two rows estimate the same Δ; the "
                    "primary one has the narrower interval." + split)
        itt, only = online.get("effects_itt", {}), trig.get("effects", {})

        def se(stat: dict | None) -> str:
            return f"{stat['se'] * 100:.3f}" if stat else "—"

        doc.table([{"Estimate": "Primary: triggered users + CUPED, × p", "Primary outcome [95% CI]": ci(primary),
                    "SE (pp)": se(primary)},
                   {"Estimate": "All assigned users, stratified difference in means",
                    "Primary outcome [95% CI]": ci(itt.get("outcome")), "SE (pp)": se(itt.get("outcome"))},
                   {"Estimate": "Triggered users only (effect where the policies differ)",
                    "Primary outcome [95% CI]": ci(only.get("outcome")), "SE (pp)": se(only.get("outcome"))}])
        names = {str(i): name for i, name in enumerate(record.get("actions", []))}
        moves = sorted(trig.get("actions", {}).items(), key=lambda kv: -kv[1])
        doc.table([{"Incumbent action → candidate action": " → ".join(names.get(a, a) for a in key.split("→")),
                    "Triggered users": n} for key, n in moves], "trigger_moves")
    holdout = online.get("versus_holdout")
    if holdout:
        doc.section("Each policy against the long-term holdout (no coupon)",
                    "The holdout is small, so these intervals are wide. It anchors long-term effects; it does not "
                    "decide this test.")
        doc.table([{"Policy": name, "Primary outcome [95% CI]": ci(v["outcome"]),
                    "Net contribution $": ci(v["profit"], 1, 3, ""),
                    "Long-window outcome": ci(v["long_outcome"], 1, 3, "")} for name, v in holdout.items()])


# Stage 9 · Record ------------------------------------------------------------------------------

SELF_HASH_NOTE = ("This list leaves out the files of this Record report (09_record.*) and manifest.json: a file cannot "
                  "hold its own hash. manifest.json hashes all of them.")


def record_stage(doc: Doc, ctx: Context) -> None:
    fields = ctx.fields
    doc.text("Every file of the round is hashed into manifest.json, so the evidence can be checked and the release "
             "can be rolled back to its parent.")
    mlflow = fields.get("mlflow")
    doc.table([{"Reference": "Round", "Value": fields["round_id"]}, {"Reference": "Release", "Value": fields["release_id"]},
               {"Reference": "Parent / rollback",
                "Value": f"{fields['parent_release'] or 'none'} / {fields['rollback_release'] or 'none'}"},
               {"Reference": "Plan", "Value": f"{fields['plan_reference']} ({fields['plan_version']})"},
               {"Reference": "Feature contract", "Value": fields["feature_version"]},
               {"Reference": "Estimator", "Value": label(fields["estimator"]) if fields["estimator"] else "—"},
               {"Reference": "MLflow model", "Value": f"{mlflow['model_name']} v{mlflow['version']}"
                if mlflow and "version" in mlflow else "Not registered"},
               {"Reference": "Optimizer", "Value": fields["optimizer"]},
               {"Reference": "Decision / gates passed", "Value": f"{fields['decision']} / {fields['gates_passed']}"},
               {"Reference": "Results folder", "Value": ctx.shown("results")},
               {"Reference": "Data folder", "Value": ctx.shown("data")}])
    doc.section("Stored files", "Data and evidence for this round. " + SELF_HASH_NOTE)
    doc.table([{"File": row["file"], "Kind": row["kind"], "Size (KB)": f"{row['size'] / 1024:.1f}",
                "SHA-256": row["sha"][:16] + "…"} for row in ctx.stored], "stored_files")
    if "refreshed_snapshot" in ctx.record["stages"].get("Record", {}):
        doc.section("Refreshed user snapshot", "The ETL step rebuilds the snapshot after the policy test, "
                    "with each user's coupon exposure history, for the next round.")
        refresh(doc, ctx)


def refresh(doc: Doc, ctx: Context) -> None:
    data = ctx.record["stages"]["Record"]["refreshed_snapshot"]
    doc.metrics([("Users in new snapshot", f"{data['rows']:,}"), ("Kept from policy test", f"{data.get('retained', 0):,}"),
                 ("Entering", f"{data.get('entering', 0):,}"), ("Leaving", f"{data.get('leaving', 0):,}")])
    history, shift = data.get("treatment_history"), data.get("shift_vs_training")
    doc.table([{"Check": "Cohort transition", "Result": f"{data.get('retained', 0):,} stay, {data.get('leaving', 0):,} "
                f"leave, {data.get('entering', 0):,} enter", "Follow-up": "Compare newcomers with the training population."},
               {"Check": "Treatment history", "Result": f"{pct(history['any_prior_delivery'])} had a delivered coupon; "
                f"{pct(history['delivered_last_7_days'])} in the last 7 days" if history else "—",
                "Follow-up": "Exposure count and days since delivery enter the snapshot for the next round."},
               {"Check": "Outcome maturity",
                "Result": f"Policy test read at {data.get('previous_read', '')[:16]} with both windows mature",
                "Follow-up": "Link the mature readout; newer cohorts stay pending."},
               {"Check": "Shift against training", "Result": f"{pct(shift['outside_share'], 2)} outside support, max PSI "
                f"{shift['max_psi']:.3f}" if shift else "—", "Follow-up": "Fallback to control for unsupported users."},
               {"Check": "Versions", "Result": f"New snapshot at {data['cutoff'][:16]} with {data['feature_version']}",
                "Follow-up": "New data reference, same feature definitions."}])
    if history:
        doc.section("Prior coupon deliveries")
        counts = pd.DataFrame({"Deliveries": list(history["prior_delivery_counts"]),
                               "Users": list(history["prior_delivery_counts"].values())})
        doc.figure("prior_deliveries", finish(alt.Chart(counts).mark_bar(color=BLUE).encode(
            x=alt.X("Deliveries:N"), y="Users:Q"), 180), "Users by number of prior coupon deliveries",
                   f"Users in the new snapshot by number of prior coupon deliveries; "
                   f"{pct(history['any_prior_delivery'])} had at least one.")
    if data.get("summary"):
        doc.section("Summary statistics of the new snapshot")
        doc.table([{k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()} for row in data["summary"]],
                  "refreshed_summary")


# Stage 10 · Monitor ----------------------------------------------------------------------------

def monitoring(doc: Doc, ctx: Context) -> None:
    data = ctx.record["monitoring"]
    weekly = data.get("weekly")
    doc.verdict(data["status"] == "pass" and not (weekly or {}).get("alerts"),
                f"Monitoring · {data['status']}", f"Owner: {data['owner']}. Refreshed snapshot: "
                f"{pct(data['outside_share'], 2)} outside training support. " +
                ("Weekly alerts: none." if weekly and not weekly["alerts"] else ""))
    if not weekly:
        psi = pd.DataFrame({"Feature": list(data["feature_psi"]), "PSI": list(data["feature_psi"].values())})
        chart = alt.Chart(psi).mark_bar(color=BLUE).encode(x=alt.X("Feature:N", sort="-y"), y="PSI:Q")
        doc.figure("feature_psi", finish(chart, 240), "Feature PSI of the refreshed snapshot",
                   "Population stability index of each feature in the refreshed snapshot against training.")
        return
    thresholds, weeks = weekly["thresholds"], weekly["weeks"]
    doc.text(f"{len(weeks)} simulated production weeks with the {weekly['serving_policy'].lower()} policy serving, "
             f"a {pct(thresholds['holdout_share'], 0)} holdout and exploration traffic. {weekly['note']} Read at "
             f"{weekly['read_at'][:10]}.")

    doc.tab("Data")
    doc.caption("Have inputs shifted? Are outcomes mature enough to read?")
    rows = [{"week": w["week"], "Series": "Outside support", "value": w["data"]["outside_share"]} for w in weeks]
    rows += [{"week": w["week"], "Series": "Max PSI", "value": w["data"]["max_psi"]} for w in weeks]
    doc.figure("data_trend", trend(rows, "Share / PSI", [thresholds["max_ood"], thresholds["max_psi"]]),
               "Weekly outside-support share and max PSI",
               f"Weekly share of users outside training support and the largest feature PSI; dashed lines are the "
               f"thresholds {thresholds['max_ood']} and {thresholds['max_psi']}.")
    doc.table([{"Week": w["week"], "Cohort cutoff": w["cutoff"][:10], "Primary read": (w.get("primary_read_at") or "")[:10],
                "Long-window read": (w.get("long_read_at") or "pending")[:10], "Users": w["users"],
                "Outside support": pct(w["data"]["outside_share"], 2),
                "Max PSI": f"{w['data']['max_psi']:.4f} ({w['data']['top_psi_feature']})",
                "Primary labels mature": pct(w["data"]["primary_mature"], 0),
                "Long-window labels mature": pct(w["data"]["long_mature"], 0)} for w in weeks], "weeks_data")

    doc.tab("Treatment")
    doc.caption("Does the treatment rate match expectations? Do holdout and exploration keep their shares and support?")
    rows = [{"week": w["week"], "Series": s, "value": v} for w in weeks for s, v in (
        ("Treated share (serving)", w["treatment"]["treated_share_serving"]),
        ("Holdout share", w["treatment"]["holdout_share"]), ("Exploration share", w["treatment"]["exploration_share"]))]
    doc.figure("treatment_trend", trend(rows, "Share of users", [thresholds["holdout_share"]]),
               "Weekly treated, holdout and exploration shares",
               f"Weekly treated, holdout and exploration shares; the dashed line is the planned holdout share "
               f"{pct(thresholds['holdout_share'], 0)}.")
    doc.table([{"Week": w["week"], **{k: pct(v) for k, v in w["treatment"]["serving_action_mix"].items()},
                "Smallest exploration arm": pct(w["treatment"]["exploration_min_action_share"]),
                "Delivery failure": pct(w["treatment"]["delivery_failure"], 2),
                "Budget used": pct(w["treatment"]["budget_utilization"])} for w in weeks], "weeks_treatment")

    doc.tab("Effect")
    doc.caption("Has measured uplift or predicted effect changed? Measured lift compares serving users with the holdout.")
    rows = [{"week": w["week"], **w["effect"]["lift_vs_holdout"], "estimate": w["effect"]["lift_vs_holdout"]["effect"],
             "Series": "Weekly lift vs holdout (95%)"} for w in weeks if w["effect"]["lift_vs_holdout"]]
    rows += [{"week": w["week"], **w["effect"]["cumulative_lift"], "estimate": w["effect"]["cumulative_lift"]["effect"],
              "Series": f"Cumulative lift ({weekly.get('cumulative_confidence', 0.95):.1%})"}
             for w in weeks if w["effect"].get("cumulative_lift")]
    rows += [{"week": w["week"], "estimate": w["effect"]["predicted_effect_treated"] * w["treatment"]["treated_share_serving"],
              "lower": None, "upper": None, "Series": "Predicted lift (model)"} for w in weeks
             if w["effect"]["predicted_effect_treated"] is not None]
    doc.figure("effect_trend", band_chart(rows, "week", "Primary-outcome lift", rule=-thresholds["harm_margin"],
                                          x_format="d", y_format="%"),
               "Weekly and cumulative lift against the holdout",
               f"Dashed line: harm margin −{thresholds['harm_margin'] * 100:.1f} pp. The rollback rule reads the "
               "cumulative interval, adjusted for the planned number of weekly looks. Predicted lift = mean "
               "predicted effect of treated users × treated share.")
    segments = sorted({k for w in weeks for k in w["effect"]["segments"]})
    doc.table([{"Segment": s, **{f"Week {w['week']}": f"{pp(w['effect']['segments'][s]['observed_lift']['effect'], 1)} "
                                                      f"(pred {pp(w['effect']['segments'][s]['predicted_effect_treated'], 1)})"
                                   for w in weeks if s in w["effect"]["segments"] and w["effect"]["segments"][s]["observed_lift"]}}
               for s in segments], "weeks_segments")
    doc.caption("Cells: measured lift vs holdout (predicted effect among treated users). Segment holdouts are small.")

    doc.tab("Policy")
    doc.caption("Has cost per extra outcome risen? Has a long-term guardrail been reached?")
    rows = [{"week": w["week"], "Series": "Net contribution vs holdout ($/user)",
             "estimate": w["effect"]["profit_vs_holdout"]["effect"], "lower": w["effect"]["profit_vs_holdout"]["lower"],
             "upper": w["effect"]["profit_vs_holdout"]["upper"]} for w in weeks if w["effect"]["profit_vs_holdout"]]
    rows += [{"week": w["week"], "Series": "Long-window outcome vs holdout", "estimate": w["policy"]["long_vs_holdout"]["effect"],
              "lower": w["policy"]["long_vs_holdout"]["lower"], "upper": w["policy"]["long_vs_holdout"]["upper"]}
             for w in weeks if w["policy"]["long_vs_holdout"]]
    doc.figure("policy_trend", band_chart(rows, "week", "Difference vs holdout", rule=0.0, x_format="d"),
               "Weekly net contribution and long-window outcome against the holdout",
               "Weekly net contribution per user and long-window outcome of serving users against the holdout, "
               "with 95% intervals.")
    doc.table([{"Week": w["week"], "Coupon cost per user": money(w["policy"]["cost_per_user"], 3),
                "Cost per extra primary outcome": money(w["policy"]["cost_per_incremental_orderer"]),
                "Long-window outcome vs holdout": ci(w["policy"]["long_vs_holdout"], 1, 3, "")
                if w["policy"]["long_vs_holdout"] else "Pending",
                "Cumulative long-window outcome (adjusted)": ci(w["policy"].get("cumulative_long"), 1, 3, "")
                if w["policy"].get("cumulative_long") else "Pending"} for w in weeks], "weeks_policy")

    doc.tab("Alert log")
    alerts = weekly["alerts"] + data.get("alerts", [])
    if alerts:
        doc.table(alerts, "alerts")
    else:
        doc.note("No monitor crossed its threshold.", "SUCCESS")
    doc.table([{"Monitor": "Outside support", "Threshold": pct(thresholds["max_ood"], 0), "Action": "Fall back to control"},
               {"Monitor": "Feature PSI", "Threshold": thresholds["max_psi"], "Action": "Investigate drift"},
               {"Monitor": "Holdout share", "Threshold": f"{pct(thresholds['holdout_share'], 0)} ± 1 pp",
                "Action": "Check assignment"},
               {"Monitor": "Cumulative lift vs holdout",
                "Threshold": f"adjusted upper bound < −{thresholds['harm_margin'] * 100:.1f} pp", "Action": "Pause ramp, roll back"},
               {"Monitor": "Cumulative long-window outcome", "Threshold": f"adjusted upper bound < −{thresholds['long_margin']}",
                "Action": "Review guardrail"}])
