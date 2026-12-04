"""Report · stage reports 6 and 7: Policy and Budget optimize.

Same rule as report_stages.py: every section of the web app's stage page, in the same order. Every count comes from
round.json and the plan; none is typed in.
"""

from __future__ import annotations

from app.agents.report_charts import guardrail_panels, margin_chart, policy_value_panels
from app.agents.report_fmt import ci, label, money, pct
from app.agents.report_format import Doc, esc, stage_link
from app.agents.report_stages import Context

GUARDRAIL_FORMATS = {"delivery_failure": ("Share of issued coupons", ".1%"), "checkout_error": ("Share of users", ".2%"),
                     "cancel_or_refund": ("Share of users", ".2%"), "manual_tickets": ("Tickets per user", ".3f"),
                     "profit": ("US$ per user", "$.2f")}


def _models(stage: dict) -> list[str]:
    return stage["models"]


def _default_model(stage: dict) -> str:
    return stage["selected"] if stage["selected"] in stage["models"] else "causal_forest"


def _ppv(value: float) -> str:
    return f"{value * 100:+.2f}"


def _coverage_cell(item: dict) -> str:
    return f"{item['best_coverage']:.0%} ({item['users']:,})"


# Stage 6 · Policy ------------------------------------------------------------------------------

def policy(doc: Doc, ctx: Context) -> None:
    stage = ctx.record["stages"]["Policy"]
    if "fixed_coverage" not in stage:
        doc.note("This release was built before the Policy page was redesigned; rerun the round for this page.")
        return
    spec, actions = ctx.spec, ctx.actions
    people = stage["population"]
    n = people["users"]
    arms = list(range(1, len(actions)))
    doc.text("A policy decides which users get a coupon. This stage compares three kinds of policy:\n\n"
             "1. **Fixed coverage:** give the coupon to the top k% of users, ranked by predicted effect.\n"
             "2. **Threshold:** give the coupon to every user whose predicted effect is above a cut-off.\n"
             "3. **Score:** give each user the action with the highest net value score.")
    doc.text(f"The policy is applied to N users: the experiment sample (`first_users` in the plan) minus the long-term "
             f"holdout (`first_holdout_share` of the sample, drawn at random before assignment), who never get a "
             f"coupon. Each coupon arm ({', '.join(a.removesuffix(' coupon') for a in actions[1:])}) is compared "
             f"with no coupon on its own.")
    doc.text(f"In this round: N = {people['first_users']:,} − {people['holdout']:,} = {n:,}. The models were fit on "
             f"{people['cross_fitted']:,} train users; each of them is scored by a cross-fitted model "
             f"({people['folds']} folds) that did not see them. The other users are scored by the round's models.")
    _fixed_coverage(doc, stage, spec, actions, arms, n)
    _threshold(doc, stage, actions, arms)
    _score(doc, ctx, stage, actions)


def _fixed_coverage(doc: Doc, stage: dict, spec: dict, actions: list[str], arms: list[int], n: int) -> None:
    fixed = stage["fixed_coverage"]
    doc.tab("1 Fixed coverage")
    doc.text(f"Give coupon a to the top k% of the N users, ranked by one model's predicted effect. At k = "
             f"{spec['coverage']:.0%} of N, {round(spec['coverage'] * n):,} users get the coupon in this round. The "
             f"{len(stage['models'])} machine learning models of stage 4 are compared: "
             + ", ".join(label(m) for m in stage["models"]) + ".")
    doc.section("Best coverage by model and coupon arm")
    doc.table([{"Model": label(m), **{actions[a]: _coverage_cell(fixed[m][str(a)]) for a in arms}}
               for m in stage["models"]])
    doc.text("Cell: best coverage k\\* as a share of the N users (number of users in brackets). Giving the coupon to "
             "the top k\\* users earns the most profit for that model and coupon. 0% means no coverage pays: even "
             "the users the model ranks first are expected to cost more in coupons than they bring in.", raw=True)
    step = round(n / 100)
    doc.text("How k\\* is found, for one model and one coupon arm a:\n\n"
             "1. **Predict.** The model predicts each user's effect of coupon a against no coupon, τ̂ₐ(x).\n"
             "2. **Rank.** Sort the N users by τ̂ₐ(x), from highest to lowest.\n"
             "3. **Value each user** in US\\$, as in stage 7:\n"
             "   - Benefit = predicted extra gross value from giving coupon a.\n"
             "   - Cost = expected coupon cost = discount × order value × predicted chance the user orders with "
             "the coupon.\n"
             f"4. **Marginal benefit and marginal cost at k:** average benefit and average cost of the users ranked "
             f"just before k, in steps of 1% of N ({step:,} users in this round).\n"
             "5. **Stop where marginal benefit = marginal cost.** Up to that point each added user brings in more "
             "than their coupon costs; after it, each added user loses money. k\\* is the coverage with the highest "
             "total profit, Σ (benefit − cost) over the top k. When the two lines cross once, this is the crossing "
             "point.", raw=True)

    doc.section("Benefit, cost and profit at the best coverage")
    doc.table([{"Coupon arm": actions[a], "Model": label(m), "Best coverage k*": pct(fixed[m][str(a)]["best_coverage"], 0),
                "Users with the coupon": f"{fixed[m][str(a)]['users']:,}",
                "Total benefit $": money(fixed[m][str(a)]["benefit"], 0),
                "Total cost $": money(fixed[m][str(a)]["cost"], 0),
                "Total profit $": money(fixed[m][str(a)]["profit"], 0)} for a in arms for m in stage["models"]])
    doc.text("- **Total benefit:** sum of predicted extra gross value over the users with the coupon, US\\$.\n"
             "- **Total cost:** sum of expected coupon cost over the same users, US\\$.\n"
             "- **Total profit:** total benefit − total cost. This is the highest profit the model can reach with "
             "this coupon at any fixed coverage.\n"
             "- These are the model's own predicted values. Whether the ranking holds on users no model saw is "
             "checked in stage 5 and in Tab 3.\n"
             "- Benefit and cost come from per-arm gross-value and coupon-cost regressions that every model shares. "
             "The uplift model only sets the order of the users, so k\\* shows how far that order agrees with the "
             "predicted profit. Do not rank models by k\\* or by total profit.", raw=True)

    doc.section("Marginal benefit and marginal cost", "One chart per coupon arm and model; pick both above the chart.")
    default_arm = actions[int(spec["online"]["incumbent_action"])]
    default = f"{default_arm} · {label(_default_model(stage))}"
    choices = [(f"{actions[a]} · {label(m)}", (a, m)) for a in arms for m in stage["models"]]
    lookup = dict(choices)
    for text in doc.options([(text, text) for text, _ in choices], default):
        a, m = lookup[text]
        item = fixed[m][str(a)]
        doc.figure(f"margin_arm{a}_{m}", margin_chart(item["curve"], item["best_coverage"],
                                                      f"Marginal Benefit and Cost: {label(m)}, {actions[a]} vs no coupon"),
                   f"Marginal benefit and marginal cost, {label(m)}, {actions[a]}",
                   (f"Per user, in steps of 1% of N. The dashed line marks k* = {item['best_coverage']:.0%}; the shaded "
                    f"area is the total profit, {money(item['profit'], 0)}." if item["best_coverage"] > 0 else
                    "Per user, in steps of 1% of N. No coverage pays (k* = 0%): from the first step, the marginal "
                    "cost is above the marginal benefit or the total stays below 0."))
    doc.text("- x: coverage k, 1% to 100%.\n- y: US\\$ per user.\n"
             "- Two lines: marginal benefit and marginal cost (step 4 above).\n"
             "- A vertical line marks k\\*, and the area between the lines up to k\\* is shaded: that area is the "
             "total profit in the table above.", raw=True)

    doc.section("Ranking quality")
    doc.text("How well each model puts the users who respond most at the top is checked on the held-out test users "
             f"in [Stage 5, Tab 3 Treatment ranking]({stage_link(5, 'tab-3-treatment-ranking')}) (Qini and uplift "
             "curves).")


def _threshold(doc: Doc, stage: dict, actions: list[str], arms: list[int]) -> None:
    spread, check = stage["effect_spread"], stage["calibration_check"]
    doc.tab("2 Threshold")
    doc.text("Give the coupon to every user whose predicted effect for arm a is above a cut-off t. Coverage is not "
             "fixed: it is whatever share of users pass the cut-off.")
    doc.section("Predicted effect by model and coupon arm",
                "Spread of each model's predicted effect τ̂ₐ(x) over the N users, coupon a against no coupon, in "
                "percentage points (pp) of extra ordering users. Use it to see which cut-offs are possible: a cut-off "
                "above a model's third quartile gives the coupon to fewer than 25% of users.")
    doc.table([{"Coupon arm": actions[a], "Model": label(m), "Mean": _ppv(spread[m][str(a)]["mean"]),
                "First quartile (Q1)": _ppv(spread[m][str(a)]["q1"]), "Median (Q2)": _ppv(spread[m][str(a)]["median"]),
                "Third quartile (Q3)": _ppv(spread[m][str(a)]["q3"])} for a in arms for m in stage["models"]])
    doc.text("- **Mean:** average predicted effect over the N users.\n"
             "- **Q1, Q2, Q3:** 25% of users have a predicted effect below Q1, 50% below Q2, 75% below Q3.\n"
             "- Same predictions as Tab 1 (cross-fitted for the train users).")

    doc.section("Calibration check")
    threshold = check["threshold"]
    doc.text("A threshold policy reads the predicted effect as a size: \"give the coupon if the effect is above t\", "
             f"where t is `effect_threshold` in the plan ({threshold * 100:.0f} pp in this round). That works only if "
             "the predictions are the right size, which is what calibration measures. Fixed coverage (Tab 1) needs "
             "only the right order of users, so it is less exposed to this problem. Calibration results are in "
             f"[Stage 5, Tab 4 Calibration]({stage_link(5, 'tab-4-calibration')}).")
    total = len(check["rows"])
    title = ("Calibration is not reliable enough to set a threshold" if not check["passed"] else
             f"Calibration supports a threshold for {check['passed']} of {total} model and coupon arm pairs")
    rule = ("A model's cut-off can be trusted for coupon arm a only if both hold: its BLP slope interval contains 1 "
            "and does not contain 0 (the predictions carry signal and are the right size), and its calibration error "
            "is below the Constant effect row.")
    if check["confirmed"]:
        doc.verdict(bool(check["passed"]), title, f"{rule} {check['passed']} of {total} pairs pass.")
    else:
        doc.verdict(None, f"{title} · rule not yet confirmed",
                    f"{rule} Under this proposed rule, {check['passed']} of {total} model and coupon arm pairs pass. "
                    "When none passes, a cut-off on these predictions does not mean what it says: users above "
                    f"\"{threshold * 100:.0f} pp\" are not expected to gain {threshold * 100:.0f} pp. The rule is a "
                    "proposal; confirm it before the check gates anything.")

    def slope(blp):
        return "—" if not blp else f"{blp['slope']:.2f} [{blp['lower']:.2f}, {blp['upper']:.2f}]"

    def error(stat):
        return "—" if not stat else f"{stat['estimate'] * 100:.2f}"

    doc.table([{"Model": label(row["model"]), "Coupon arm": actions[row["arm"]], "BLP slope [95% CI]": slope(row["blp"]),
                "Slope rule": "✓" if row["slope_ok"] else "×", "Calibration error (pp)": error(row["error"]),
                "Noise floor (pp)": error({"estimate": row["error"]["noise_floor"]}) if row["error"] else "—",
                "Constant effect error (pp)": error(row["benchmark_error"]),
                "Error rule": "✓" if row["error_ok"] else "×", "Passes": "Yes" if row["passed"] else "No"}
               for row in check["rows"]])
    doc.caption("Slope rule: the BLP slope interval contains 1 and not 0. Error rule: the calibration error is below "
                "the Constant effect row for the same coupon arm. Values from stage 5, Tab 4, on the test users. The "
                "noise floor is the error expected from noise alone; the Constant effect is one bin, so its error and "
                "floor are smaller by construction.")


def _score(doc: Doc, ctx: Context, stage: dict, actions: list[str]) -> None:
    score = stage["score"]
    spec = ctx.spec
    harm = score["harm_margin"]
    grid = score["coverage"]
    doc.tab("3 Score")
    doc.text(f"Give each user the action ({', '.join(a if i else a.lower() for i, a in enumerate(actions))}) with the "
             "highest net value score: predicted extra gross value − expected coupon cost, in US$. A coupon whose "
             "predicted effect is not above 0 is never given, as in stage 7.")
    doc.section("How the policy at top k works")
    doc.text("1. **Score.** For each user, the model's best action and its net value score.\n"
             "2. **Rank.** Sort users by that score, from highest to lowest.\n"
             f"3. **Treat the top k.** The top k% get their best action; everyone else gets no coupon. k runs over "
             f"{', '.join(f'{g:.0%}' for g in grid[1:5])}, … {grid[-1]:.0%}.")
    doc.text(f"All curves in this tab are read on the {score['users']:,} held-out test users (stage 5): they are the "
             "only users whose observed outcome was not used to fit the model, so the observed values are fair. "
             "Values are per eligible user, against giving no one a coupon. Here k is a share of the test users, "
             "ranked among themselves; stage 7 ranks all N users.")
    doc.text(f"Pick the model above each chart (default {label(_default_model(stage))}). Each model gives its own "
             "scores, so its own curves.")

    doc.section("How the observed values are computed (doubly robust)")
    doc.text("Doubly robust (AIPW, augmented inverse propensity weighting) = **the model's predicted effect, corrected "
             "by the prediction error in the treatment group and in the control group, each weighted by 1/p.** It "
             "measures the average extra outcome a group of users gets from the policy, compared with no coupon.")
    doc.text("For user i, with π(xᵢ) the action the policy gives them:")
    doc.math(r"""\Gamma_i = \hat\mu_{\pi(x_i)}(x_i) - \hat\mu_0(x_i)
  + \frac{\mathbb{1}[A_i = \pi(x_i)]\,\bigl(Y_i - \hat\mu_{\pi(x_i)}(x_i)\bigr)}{p_{\pi(x_i)}}
  - \frac{\mathbb{1}[A_i = 0]\,\bigl(Y_i - \hat\mu_0(x_i)\bigr)}{p_0}""")
    shares = sorted({a["probability"] for a in spec["actions"]})
    share = f"{shares[0]:g}" if len(shares) == 1 else "by arm"
    doc.text(r"- $\hat\mu_a(x)$: predicted outcome under action a (T-Learner, as in stages 4 and 5). $A_i$: the arm "
             r"the user was actually in. $Y_i$: the actual outcome. $p_a$: the share of users assigned to arm a "
             f"({share}).\n"
             r"- **Model's guess:** $\hat\mu_{\pi} - \hat\mu_0$." "\n"
             "- **Correction:** the actual outcome minus the predicted outcome, in the arm the user was really in, "
             "divided by that arm's share. A user whose arm is neither π(xᵢ) nor no coupon adds no correction.\n"
             "- **Users outside the top k:** π(xᵢ) is no coupon, so Γᵢ = 0.\n"
             "- **Policy value at k** = average of Γᵢ over all test users. One user's Γᵢ is very noisy; the average "
             "over many users is an unbiased estimate, because the arm shares are known from the random assignment.\n"
             "- The same formula gives the cost, `gross_value` and guardrail curves: replace Y with that column. The "
             "guardrail curves use each arm's train mean as the predicted value.", raw=True)
    doc.text(f"More detail: [Stage 4, Machine learning uplift model]({stage_link(4, 'tab-machine-learning-uplift-model')}).")

    doc.section("Policy value curve", "One chart with four panels that share the x-axis (top k%).")
    doc.table([{"Panel": "A. Incremental outcome", "y-axis": "pp of users",
                "How it is computed at each k": "Two lines. Predicted: average of the model's predicted effect of the "
                "chosen action, over the top k (0 for the rest). Observed: doubly robust (AIPW) estimate of the "
                "policy's extra primary outcome, with its 95% band."},
               {"Panel": "B. Treatment cost", "y-axis": "US$ per user",
                "How it is computed at each k": "Observed coupon cost (redeemed coupons) of the policy, doubly robust."},
               {"Panel": "C. Cost per incremental outcome", "y-axis": "US$ per extra outcome",
                "How it is computed at each k": "Panel B ÷ observed line of panel A."},
               {"Panel": "D. Net incremental ROI", "y-axis": "ratio",
                "How it is computed at each k": "(Incremental gross_value − incremental cost) ÷ incremental cost. Both "
                "increments are doubly robust, against no coupon; the cost is panel B."}])
    for model in doc.options([(m, label(m)) for m in stage["models"]], _default_model(stage)):
        points = score["models"][model]["points"]
        doc.figure(f"value_{model}", policy_value_panels(points, harm, f"Policy Value Curve: {label(model)}"),
                   f"Policy value curve, {label(model)}",
                   f"{label(model)}: doubly robust values on {score['users']:,} test users against no coupon, with "
                   f"95% bands. Red dashed line in panel A: harm margin −{harm * 100:.1f} pp. Panel C is drawn where "
                   "the observed incremental outcome is above 0; grey points have a 95% band that contains 0.")
    primary = spec.get("primary_column") or "outcome"
    doc.text(f"- **Outcome.** The primary outcome of the plan (`primary_column`, `{primary}`): y = 1 if the user "
             "completes a campaign order and a second order within 30 days of it, else 0.\n"
             "- **Predicted against observed (panel A).** The gap between the two lines is a calibration check along "
             "the whole list. Predicted above observed means the model promises more than the users deliver.\n"
             f"- **Panel A also shows the primary-outcome harm line** at −`online.harm_margin` "
             f"(−{harm * 100:.1f} pp).\n"
             "- **Panel C** is drawn only where the observed incremental outcome is above 0; near 0 the ratio jumps to "
             "very large or negative values. Points where the observed 95% band contains 0 are drawn in grey.\n"
             "- **Panel D, net incremental ROI (net iROI):** profit the policy adds for each US\\$1 of coupon cost. "
             "Net iROI = (incremental `gross_value` − incremental cost) ÷ incremental cost.\n"
             "  - `gross_value` is platform revenue before discounts − variable order cost, per user (the plan's data "
             "columns). The coupon cost is not in it.\n"
             "  - Incremental cost is the coupon cost of the policy; with no coupon it is 0.\n"
             "  - **A ratio of two averages, not an average of per-user ratios.** First average the extra profit over "
             "all eligible test users, then average the coupon cost over the same users, then divide. Users outside "
             "the top k add 0 to both. The 95% interval comes from the same bootstrap as the other panels, "
             "recomputing the ratio in each resample.\n"
             "  - **Reading:** above 0, the coupons earn back more than they cost; 0 is break-even; below 0, the "
             "policy loses money. For example, net iROI = 0.5 means each US\\$1 of coupons returns US\\$1.50 of extra "
             "gross value, so US\\$0.50 of profit.\n"
             "  - Why not GMV ÷ cost: GMV is order value, most of which the platform does not keep, so a GMV-based ROI "
             "can be high while the coupons lose money.\n"
             "- **95% bands:** paired, stratified user bootstrap, as in stage 5. They hold the fitted models fixed, so "
             "they cover the noise of the test sample, not the noise of the model fit.", raw=True)

    doc.section("Guardrails against top k",
                "One chart, one small panel per guardrail, shared x-axis (top k%). y: the guardrail's level among all "
                "eligible users when the top k get their best action, doubly robust, with its 95% band. k = 0 is the "
                "no-coupon level. A dashed line marks the plan's limit where there is one. A guardrail that rises "
                "with k means larger coverage brings more of that problem.")
    from app.agents.policy import GUARDRAILS

    limits = score["guardrail_limits"]
    for model in doc.options([(m, label(m)) for m in stage["models"]], _default_model(stage)):
        points = score["models"][model]["points"]
        panels = []
        for key, name, _, _ in GUARDRAILS:
            y_title, fmt = GUARDRAIL_FORMATS[key]
            rows = [{"coverage": p["coverage"], **p["guardrails"][key]} for p in points if p["guardrails"].get(key)]
            panels.append({"title": name, "rows": rows, "y_title": y_title, "format": fmt, "limit": limits.get(key)})
        doc.figure(f"guardrails_{model}", guardrail_panels(panels, f"Guardrails against Top k: {label(model)}"),
                   f"Guardrails against top k, {label(model)}",
                   "Doubly robust level per eligible test user with 95% bands; delivery failure is read among the "
                   "users the policy gives a coupon. Red dashed lines: the plan's limits.")
    doc.text("Guardrails come from the plan (`targets.guardrails` and the Guardrail rows of `metric_matrix`). Only "
             "those whose data arrive within the campaign window get a curve; the long-window ones arrive weeks after "
             "the decision and are checked in monitoring.")
    online = spec["online"]
    operating = online.get("operating_limits", {})
    campaign = round((spec.get("campaign_hours") or spec["primary_hours"]) / 24)
    lag = spec["label_lag_hours"]
    primary_days, long_days = round(spec["primary_hours"] / 24), round(spec["long_hours"] / 24)

    def limit(value):
        return f"at most {value:.0%}" if value is not None else "—"

    doc.table([
        {"Guardrail": "Primary-outcome harm", "Plan setting (value)": f"online.harm_margin ({harm * 100:.1f} pp)",
         "Data column": "outcome", "Available after assignment": f"{primary_days} days + {lag} h",
         "Curve against k": "Yes, in panel A above"},
        {"Guardrail": "Delivery failure",
         "Plan setting (value)": f"online.max_delivery_failure ({limit(online['max_delivery_failure'])})",
         "Data column": "delivered (delivery table)", "Available after assignment": "at send", "Curve against k": "Yes"},
        {"Guardrail": "Checkout errors",
         "Plan setting (value)": f"online.operating_limits.checkout_error ({limit(operating.get('checkout_error'))})",
         "Data column": "checkout_error", "Available after assignment": f"{campaign} days + {lag} h",
         "Curve against k": "Yes"},
        {"Guardrail": "Cancel or refund",
         "Plan setting (value)": f"online.operating_limits.cancel_or_refund ({limit(operating.get('cancel_or_refund'))})",
         "Data column": "cancel_or_refund", "Available after assignment": f"{campaign} days + {lag} h",
         "Curve against k": "Yes"},
        {"Guardrail": "Manual support tickets", "Plan setting (value)": "metric_matrix (no limit set)",
         "Data column": "manual_tickets", "Available after assignment": f"{campaign} days + {lag} h",
         "Curve against k": "Yes, no limit line"},
        {"Guardrail": "Average profit per user", "Plan setting (value)": "metric_matrix (no limit set)",
         "Data column": "gross_value − cost", "Available after assignment": f"{campaign} days + {lag} h",
         "Curve against k": "Yes, no limit line"},
        {"Guardrail": "Post-campaign order rate, days 31–60",
         "Plan setting (value)": f"online.long_margin (lower bound ≥ −{online['long_margin'] * 100:.0f} pp)",
         "Data column": f"long_outcome ({spec.get('long_column') or 'ordered_31_60d'})",
         "Available after assignment": f"{long_days} days + {lag} h", "Curve against k": "No: long-term monitoring"},
        {"Guardrail": "Post-campaign order rate, days 31–90", "Plan setting (value)": "metric_matrix (no limit set)",
         "Data column": "ordered_31_90d", "Available after assignment": f"{campaign + 90} days + {lag} h",
         "Curve against k": "No: long-term monitoring"}])
    doc.text(f"Long-term guardrails are tracked after launch in [Stage 9 Monitor, Tab Effect]"
             f"({stage_link(9, 'tab-effect')}).")


# Stage 7 · Budget optimize ---------------------------------------------------------------------

SCENARIOS = (("full", "A. Use the full budget"), ("top_k", "B. Top k% of users only"))


def _share(cap: int, n: int) -> str:
    """Coverage cap k as a share of the N users, as stage 6 shows it (k* is a whole percent of N)."""
    return f"{cap / n:.0%}" if n else "0%"


def budget(doc: Doc, ctx: Context) -> None:
    stage = ctx.record["stages"]["Budget optimize"]
    if "models" not in stage:
        doc.note("This release was built before the Budget optimize page was redesigned; rerun the round for this page.")
        return
    actions = ctx.actions
    _summary(doc, stage)
    doc.tab("1 Results")
    _matrix(doc, stage, actions)
    _greedy(doc, stage, actions)
    _comparison(doc, stage, actions)
    _problem(doc, ctx, stage)


def _scenario_name(stage: dict, scenario: str) -> str:
    name = dict(SCENARIOS)[scenario]
    if scenario == "top_k":
        return f"{name} (k = {_share(stage['models'][stage['chosen']['top_k']]['top_k']['cap'], stage['users'])})"
    return name


def _mix(item: dict, actions: list[str]) -> str:
    return " · ".join(f"{item['actions'].get(a, 0):,}" for a in actions[1:])


def _tested(item: dict) -> dict:
    """The plan's rule as it ships, run on the held-out test users alone (older releases: the all-N plan)."""
    return item.get("test_plan", item)


def _tested_count(plan: dict) -> int:
    return plan["users_with_coupon"] if "users_with_coupon" in plan else int(round(plan["coverage"] * plan["eligible"]))


def _test_users(stage: dict) -> int | None:
    plan = next(iter(stage["models"].values()))["full"].get("test_plan")
    return plan["eligible"] if plan else None


def recommendation_reason(stage: dict) -> str:
    """Why stage 7 recommends its strategy, as its rule decides it (budget_optimize.budget_stage).

    Rule: top-k when the two strategies' net-value intervals overlap or top-k's value is at least the full budget's;
    otherwise full budget. Top-k is meant to use fewer coupons, but when its cap does not bind it may not.
    """
    if not stage["intervals_overlap"]:
        return "it has the higher observed net profit"
    a, b = (_tested_count(_tested(stage["models"][stage["chosen"][s]][s])) for s in ("full", "top_k"))
    text = "the two 95% intervals of net profit overlap, and on overlap the rule keeps top-k"
    if b < a:
        return text + f", which gives fewer test users a coupon ({b:,} against {a:,})"
    text += (f". Here top-k does not use fewer coupons: it gives {b:,} test users a coupon against {a:,} under the "
             "full budget")
    model = stage["chosen"]["top_k"]
    plan = _tested(stage["models"][model]["top_k"])
    if "cap" in plan and b < plan["cap"]:
        ranked = sorted((m for m, item in stage["models"].items() if _tested_count(_tested(item["full"]))),
                        key=lambda m: -stage["models"][m]["full"]["observed"]["net_value"]["estimate"])
        place = ranked.index(model) + 1 if model in ranked else None
        order = {1: "first", 2: "second", 3: "third"}.get(place, f"number {place}")
        text += (f". Its cap does not bind on the test users, so the recommended plan is the same plan as the "
                 f"{label(model)}'s full-budget plan" + (f", which ranked {order} under strategy A" if place else "")
                 + ". So here the top-k rule did not act as a careful tie-break")
    return text


def _all_contain_zero(stage: dict) -> bool:
    return all(item[s]["observed"]["net_value"]["lower"] <= 0 <= item[s]["observed"]["net_value"]["upper"]
               for item in stage["models"].values() for s, _ in SCENARIOS if _tested_count(_tested(item[s])))


def _summary(doc: Doc, stage: dict) -> None:
    n_test = _test_users(stage)
    rows = ["| Optimization strategy | Model chosen | Test users with a coupon | Budget used | Incremental retention, pp "
            "[95% CI] | Net profit, $/user [95% CI] | Total net profit, $ [95% CI] | Net iROI [95% CI] |",
            "|---|---|---|---|---|---|---|---|"]
    for scenario, _ in SCENARIOS:
        model = stage["chosen"][scenario]
        item = stage["models"][model][scenario]
        seen, plan = item["observed"], _tested(item)
        total = seen["total_net_value"]
        used = (f"{money(plan['reserved_cost'], 0)} of {money(plan['budget'], 0)}" if "reserved_cost" in plan
                else f"{money(item['reserved'], 0)} of {money(stage['budget'], 0)}")
        rows.append(f"| {_scenario_name(stage, scenario)} | {label(model)} | {_tested_count(plan):,} | "
                    f"{used} | {ci(seen['incremental_retention'], 100, 2, '')} | "
                    f"{ci(seen['net_value'], 1, 3, '')} | "
                    f"{total['estimate']:+,.0f} [{total['lower']:+,.0f}, {total['upper']:+,.0f}] | "
                    f"{ci(seen['net_iroi'], 1, 2, '') if seen['net_iroi'] else '—'} |")
    recommended = stage["recommended"]
    why = recommendation_reason(stage)
    body = "\n".join([*rows, "",
                      f"**Recommendation:** strategy **{dict(SCENARIOS)[recommended]}** with model "
                      f"**{label(stage['chosen'][recommended])}**, allocated by the greedy budget optimizer ({why}).", "",
                      "- **Model chosen:** for each strategy, the model with the highest observed net profit in Model "
                      "comparison (Tab 1), among models that give at least one coupon. It is chosen on the same test "
                      "users whose values are shown, so its value is the best of several noisy estimates and reads "
                      "high." + (" Every interval of net profit in the comparison contains 0: no plan is shown to beat "
                                 "giving no coupon." if _all_contain_zero(stage) else ""),
                      "- **Incremental retention:** extra share of users with an order in the campaign and a second "
                      "order within 30 days.",
                      "- **Net profit:** incremental gross value − coupon cost. Total = per user × N "
                      f"(N = {stage['users']:,}).",
                      "- **Net iROI:** net profit per US$1 of coupons redeemed.",
                      "- **k:** the share of the N users who may get a coupon: the best coverage k* of stage 6 "
                      f"(k = {_share(stage['models'][stage['chosen']['top_k']]['top_k']['cap'], stage['users'])} "
                      f"of {stage['users']:,} = {stage['models'][stage['chosen']['top_k']]['top_k']['cap']:,} users).",
                      "- All values are observed on the held-out test users, against giving no one a coupon."
                      + (f" Each plan is the rule as it ships, run on the {n_test:,} test users alone: the full model, "
                         f"at most k × {n_test:,} coupons, and a budget of {money(stage['budget_per_user'], 2)} × "
                         f"{n_test:,}. The recommended plan is the candidate policy that stage 8 tests online, and its "
                         "value here is the offline value of that policy." if n_test else "")])
    doc.box("Executive summary", esc(body))


def _matrix(doc: Doc, stage: dict, actions: list[str]) -> None:
    example, model = stage["example"], stage["shown_model"]
    doc.section("Net incremental value matrix")
    doc.text("The input of the optimizer is a matrix with one row per user and one column per action. Each cell holds "
             "Value_ia, the net incremental value of giving action a to user i (defined in Tab 2). The solution picks "
             f"one action in each row. The table shows {len(example['rows'])} users of the N = {stage['users']:,}, "
             f"for **{label(model)}**, the model chosen for strategy B in the executive summary.")
    doc.text("- Each cell: Value_ia (net value, US\\$) and, in brackets, R_ia (reserved cost, US\\$).\n"
             "- Bold: the action the greedy optimizer chose for the full budget (below).\n"
             "- 0.000: the model predicts no rise in the primary outcome for that coupon (τ ≤ 0), so its value is set "
             "to 0 and the coupon is never given.\n"
             "- Rows are sorted from the highest to the lowest net value per reserved \\$ of the chosen action.",
             raw=True)
    rows = []
    for k, row in enumerate(example["rows"], 1):
        cells = {}
        for a, name in enumerate(actions):
            text = "0 (0)" if a == 0 else f"{row['values'][a]:.3f} ({row['reserved'][a]:.2f})"
            cells[name] = f"**{text}**" if a == row["chosen"] else text
        chosen = row["chosen"]
        value = row["values"][chosen]
        rows.append({"User": f"User {k}", **cells, "Chosen action": actions[chosen],
                     "Net value $": f"{value:.3f}" if chosen else "0",
                     "Expected coupon cost $": f"{row['expected_cost']:.3f}" if chosen else "0",
                     "Net value per reserved $": f"{value / row['reserved'][chosen]:.3f}" if chosen else "—"})
    doc.table(rows)
    notes = []
    first = example["rows"][0]
    if first["chosen"]:
        c = first["chosen"]
        notes.append(f"- **Net value per reserved $** = Value_ia / R_ia. This is the number the greedy optimizer ranks "
                     f"by. Example: User 1, {actions[c]}: {first['values'][c]:.3f} / {first['reserved'][c]:.2f} = "
                     f"{first['values'][c] / first['reserved'][c]:.3f}.")
    for k, row in enumerate(example["rows"], 1):
        if row["chosen"]:
            continue
        if any(v > 0 for v in row["values"][1:]):
            notes.append(f"- User {k} has a coupon with positive value, but it did not fit the remaining budget in "
                         "the full solution.")
        else:
            notes.append(f"- User {k} has no coupon with positive value, so they keep no coupon.")
    doc.text(esc("\n".join(notes)), raw=True)
    doc.caption("User IDs: " + ", ".join(f"User {k} = {row['user_id']}" for k, row in enumerate(example["rows"], 1)) + ".")


def _decision(step: dict, budget: float) -> str:
    if step["decision"] == "give":
        return "Give"
    if step["decision"] == "has":
        return "Skip: user already has a coupon"
    if step["decision"] == "cap":
        return "Skip: the top k already have a coupon"
    return (f"Skip: {step['reserved_so_far']:.2f} + {step['reserved']:.2f} = "
            f"{step['reserved_so_far'] + step['reserved']:.2f} > {budget:.2f} budget")


def _greedy(doc: Doc, stage: dict, actions: list[str]) -> None:
    model = stage["shown_model"]
    item = stage["models"][model]
    doc.section("Greedy budget optimizer")
    n = stage["users"]
    doc.text(f"**Result: planning view** ({label(model)}, all N = {n:,} users, the model's own expected values)")
    doc.table([{"Scenario": "A. Full budget, no coverage cap (k = 100%)" if s == "full" else
                f"B. Top k% of users only (k = {_share(item['top_k']['cap'], n)} = {item['top_k']['cap']:,} users, "
                "from stage 6)",
                "Users with a coupon": f"{item[s]['users_with_coupon']:,}",
                f"Action mix ({' · '.join(a.removesuffix(' coupon') for a in actions[1:])})": _mix(item[s], actions),
                "Reserved $ (share of budget B)": f"{money(item[s]['reserved'], 0)} ({pct(item[s]['budget_share'])})",
                "Expected coupon cost $": money(item[s]["expected_cost"], 0),
                "Incremental gross value $": money(item[s]["incremental_gross"], 0),
                "Net value $": money(item[s]["net_value"], 0),
                "Incremental retention (pp)": f"{item[s]['incremental_retention'] * 100:+.2f}",
                "Net iROI": f"{item[s]['net_iroi']:.2f}" if item[s]["net_iroi"] is not None else "—"}
               for s, _ in SCENARIOS])
    doc.text("- **Net value** = incremental gross value − expected coupon cost, summed over all users with a coupon: "
             "the expected profit of the plan, against giving no one a coupon.\n"
             "- **Incremental retention** = Σ x_ia τ_a(X_i) / N: the predicted rise in the share of the N users with "
             "Y = 1, in percentage points.\n"
             "- **Net iROI** = net value / expected coupon cost: profit per US\\$1 of coupons actually redeemed, as "
             "in stage 6.\n"
             "- **Planning view.** These are the model's own expected values over all N users (training users "
             "scored by cross-fitted fold models). They are not the value of the rule as it ships: that value is "
             "observed on the held-out test users, in the executive summary and the model comparison below.", raw=True)
    full, top = item["full"], item["top_k"]
    budget = stage["budget"]
    # B runs out of budget when it gives fewer than K coupons and has spent (almost) all of B.
    runs_out = top["users_with_coupon"] < top["cap"] and top["reserved"] >= 0.99 * budget
    doc.text("**Conclusion (planning view: expected values over all N users)**")
    doc.text(esc(
        f"- **A. Full budget.** Spending the budget of {money(budget, 0)} gives coupons to "
        f"{full['users_with_coupon']:,} users ({full['users_with_coupon'] / n:.1%} of N), reserving "
        f"{money(full['reserved'], 0)}. Expected profit: {money(full['net_value'], 0)} net value, "
        f"{full['incremental_retention'] * 100:+.2f} pp more users retained, net iROI "
        f"{full['net_iroi']:.2f}.\n" if full["net_iroi"] is not None else
        f"- **A. Full budget.** No coupon has a positive net value for {label(model)}, so no one gets a coupon.\n")
        + esc(
        f"- **B. Top k%.** Covering only the top k = {_share(top['cap'], n)} of N ({top['cap']:,} users) uses "
        f"{money(top['reserved'], 0)} of the "
        f"{money(budget, 0)} budget (the budget {'runs out' if runs_out else 'does not run out'}). Expected profit: "
        f"{money(top['net_value'], 0)} net value, {top['incremental_retention'] * 100:+.2f} pp more users retained, "
        f"net iROI {top['net_iroi']:.2f}." if top["net_iroi"] is not None else
        f"- **B. Top k%.** k = {_share(top['cap'], n)}: no coupon is given."), raw=True)

    doc.text("**How the greedy optimizer works.** It goes through every user × coupon pair in order of value for money "
             "and gives coupons until the budget or the cap runs out:\n\n"
             "1. List every user × coupon pair with a positive net value.\n"
             "2. Rank the pairs from the highest to the lowest net value per reserved \\$.\n"
             "3. Walk down the list. Give a pair's coupon to its user if the user has no coupon yet, the coupon still "
             "fits the remaining budget, and fewer than k × N users have a coupon. Otherwise skip the pair.\n"
             "4. Stop when the list ends, the budget is used up, or k × N users have a coupon.", raw=True)
    example = stage["example"]
    size = len(example["rows"])
    doc.text(esc(f"**Example solution** for the {size} users above, budget B = "
                 f"{money(stage['budget_per_user'])} × {size} = {money(example['budget'])}."), raw=True)
    steps = example["steps"]
    doc.table([{"Step": i, "User": f"User {s['user'] + 1}", "Coupon": actions[s["action"]].removesuffix(" coupon"),
                "Net value $": f"{s['value']:.3f}", "Reserved $": f"{s['reserved']:.2f}",
                "Net value per reserved $": f"{s['ratio']:.3f}", "Reserved so far $": f"{s['reserved_so_far']:.2f}",
                "Decision": _decision(s, example["budget"])} for i, s in enumerate(steps, 1)])
    scenarios = example["scenarios"]

    def users(ids):
        if not ids:
            return "0"
        return f"{len(ids)} (User{'s' if len(ids) > 1 else ''} {', '.join(str(u + 1) for u in ids)})"

    doc.table([{"Example scenario": "A. Full budget (no cap)" if s == "full" else
                f"B. Top k = {_share(item['top_k']['cap'], n)} ({example['cap']} of {size} users)",
                "Users with a coupon": users(scenarios[s]["users"]),
                f"Reserved $ (share of {money(example['budget'])})":
                    f"{scenarios[s]['reserved']:.2f} ({scenarios[s]['budget_share']:.1%})",
                "Expected coupon cost $": f"{scenarios[s]['expected_cost']:.3f}",
                "Net value $": f"{scenarios[s]['net_value']:.3f}",
                "Net iROI": f"{scenarios[s]['net_iroi']:.2f}" if scenarios[s]["net_iroi"] is not None else "—"}
               for s, _ in SCENARIOS])
    notes = []
    blocked = [i for i, s in enumerate(steps, 1) if s["decision"] == "budget"]
    if blocked:
        where = f"step {blocked[0]}" if len(blocked) == 1 else f"steps {', '.join(map(str, blocked))}"
        notes.append(f"- **A.** The budget binds at {where}: those coupons no longer fit the remaining budget; a "
                     "cheaper coupon further down the list can still fit.")
    else:
        notes.append("- **A.** The budget does not bind: every positive pair that reaches its turn fits.")
    gives = [i for i, s in enumerate(example["steps_cap"], 1) if s["decision"] == "give"]
    if len(gives) == example["cap"] and any(s["decision"] == "cap" for s in example["steps_cap"]):
        left = example["budget"] - scenarios["top_k"]["reserved"]
        notes.append(f"- **B.** The cap binds first: after step {gives[-1]}, {example['cap']} "
                     f"{'users have' if example['cap'] > 1 else 'user has'} a coupon, and {money(left)} of the budget "
                     "is left unspent.")
    else:
        notes.append("- **B.** The cap does not bind for these users.")
    given = {s["user"]: s["value"] for s in steps if s["decision"] == "give"}
    blocked_better = [i for i, s in enumerate(steps, 1) if s["decision"] == "has" and s["value"] > given.get(s["user"], 0)]
    exact = stage.get("exact_top_k", {})
    gap = (f" In this round, an exact solver (HiGHS) found {exact['gap']:.1%} more net value than greedy for "
           f"{label(stage['shown_model'])} in strategy B." if exact.get("gap") is not None else "")
    if blocked_better:
        span = (f"step {blocked_better[0]}" if len(blocked_better) == 1 else
                f"steps {', '.join(str(i) for i in blocked_better)}")
        notes.append(f"- **Weak point of greedy** ({span}): once a user gets a cheap coupon, that user's larger coupon "
                     "is skipped, even when its net value is higher. When the cap binds, this loses value." + gap)
    else:
        missing = ("" if gap else " The exact solver (HiGHS) did not finish within its time limit this round, so its "
                   "gain over greedy is not known.")
        notes.append("- **Weak point of greedy:** once a user gets a cheap coupon, that user's larger coupon is skipped, "
                     "even when its net value is higher. When the cap binds, this loses value." + (gap or missing))
    doc.text(esc("\n".join(notes)), raw=True)


def _comparison(doc: Doc, stage: dict, actions: list[str]) -> None:
    doc.section("Model comparison")
    doc.text("The same problem is solved once per model. Each model gives its own value matrix, so its own solution. "
             "Two kinds of numbers per model:")
    doc.text("- **Expected:** the model's own predicted values for its solution. Every model grades its own plan here, "
             "so these numbers favor overconfident models and cannot rank them.\n"
             "- **Observed:** the doubly robust (AIPW) estimate on the held-out test users, as in "
             f"[stage 6 Tab 3]({stage_link(6, 'tab-3-score')}). The rule runs as it would ship, on the test users "
             "alone: the full model's predictions, the same k as a share of the test users, and the same budget per "
             "user. Each test user gets that rule's action; the estimate uses their real outcome and real coupon "
             "cost. **Rank models by the observed net value.**")
    doc.text("The all-N columns are the planning view: the same problem solved over all N users, with train users "
             "scored by cross-fitted fold models. That mixed plan never ships, so it is not used to choose.")
    mix = f"Action mix ({' · '.join(a.removesuffix(' coupon') for a in actions[1:])})"
    n = stage["users"]
    for scenario, title in (("full", "A. Full budget, no coverage cap"), ("top_k", "B. Top k% of users only")):
        doc.text(f"**{title}**")
        rows = []
        for model, item in stage["models"].items():
            s = item[scenario]
            seen = s["observed"]
            name = label(model) + (" (benchmark)" if model == "constant" else "")
            if scenario == "top_k" and s["cap"] == 0:
                name += ": no coupon (k* = 0%)"
            elif scenario == "top_k" and s["users_with_coupon"] < s["cap"]:
                name += ": cap not binding"
            rows.append({"Model": name,
                         **({"k (users)": f"{_share(s['cap'], n)} ({s['cap']:,})"} if scenario == "top_k" else {}),
                         "All N: users with a coupon": f"{s['users_with_coupon']:,}", f"All N: {mix}": _mix(s, actions),
                         "All N: share of budget used": pct(s["budget_share"]),
                         "All N: expected net value $": money(s["net_value"], 0),
                         **({"Test: users with a coupon": f"{_tested_count(s['test_plan']):,}",
                             f"Test: {mix}": _mix(s["test_plan"], actions)} if "test_plan" in s else {}),
                         "Observed net value $/user [95% CI]": ci(seen["net_value"], 1, 3, ""),
                         "Observed incremental retention pp [95% CI]": ci(seen["incremental_retention"], 100, 2, ""),
                         "Observed net iROI [95% CI]": ci(seen["net_iroi"], 1, 2, "") if seen["net_iroi"] else "—"})
        doc.table(rows)
    doc.text("- **Constant effect:** the same τ for every user (each arm's average effect). A model is worth using only "
             "if its observed net value is above this row.\n"
             "- **k** is each model's own best coverage k* from stage 6 (the coupon arm with the highest total "
             "profit), as a share of the N users, with the number of users in brackets. It can differ by model. "
             "k = 0% when no coverage pays for that model: that row gives no one a coupon and is not chosen. "
             "\"Cap not binding\": the budget or the coupons with positive value run out before the top k get one, "
             "so B equals A.\n"
             "- Every model values coupons with the same gross-value and coupon-cost regressions. A model changes "
             "the solution only through its τ > 0 filter, so two rows can be close even when the models rank users very differently.\n"
             "- **Observed values are per test user**, against giving no one a coupon. The 95% intervals come from "
             "the paired, stratified user bootstrap of stage 5.\n"
             "- The model with the highest observed net value in scenario B is the one shown in the matrix and greedy "
             "sections above.")


def _problem(doc: Doc, ctx: Context, stage: dict) -> None:
    actions = ctx.actions
    arms = len(actions) - 1
    doc.tab("2 Optimization problem")
    doc.text("The optimizer decides which coupon each user gets.")
    doc.math(rf"\max_{{x}} \; \sum_{{i=1}}^{{N}} \sum_{{a=1}}^{{{arms}}} x_{{ia}} \, \text{{Value}}_{{ia}}")
    doc.text("subject to")
    doc.math(rf"""\begin{{aligned}}
&\text{{(1) Budget:}} && \sum_{{i=1}}^{{N}} \sum_{{a=1}}^{{{arms}}} x_{{ia}} \, R_{{ia}} \;\le\; B = b \cdot N \\
&\text{{(2) One action per user:}} && \sum_{{a=0}}^{{{arms}}} x_{{ia}} = 1 \quad \text{{for every user }} i \\
&\text{{(3) Coverage cap:}} && \sum_{{i=1}}^{{N}} \sum_{{a=1}}^{{{arms}}} x_{{ia}} \;\le\; k \cdot N
\end{{aligned}}""")
    names = ", ".join(f"a = {a} {name.lower() if a == 0 else name}" for a, name in enumerate(actions))
    n = stage["users"]
    shown = stage["models"][stage["shown_model"]]["top_k"]["cap"]
    people = ctx.record["stages"].get("Policy", {}).get("population", {})
    count = (f"N = {people['first_users']:,} − {people['holdout']:,} = {n:,}"
             if {"first_users", "holdout"} <= people.keys() else f"N = {n:,}")
    doc.text(esc(
        "- **x_ia** ∈ {0, 1}: 1 if user i gets action a, else 0.\n"
        f"  - Actions: {names}.\n"
        f"  - Example: x_i2 = 1 means user i gets the {actions[2] if len(actions) > 2 else actions[-1]}. x_i0 = 1 means "
        "user i gets no coupon.\n"
        "- **Value_ia**: the expected net incremental value, in US$, of giving coupon a to user i instead of no coupon. "
        "Value_i0 = 0.\n"
        "  - **Value_ia = ΔG_ia − c_ia**: the extra profit the coupon brings in, minus what the coupon is expected to "
        "cost.\n"
        "  - **ΔG_ia**: predicted extra gross value of user i with coupon a, compared with no coupon. Gross value = "
        "platform revenue − variable order cost over the user's campaign orders (30% of the food subtotal + $11.00 fees "
        "− $6.00 cost per order, before the discount). Each arm has its own LightGBM regression model, trained on the "
        "users randomly assigned to that arm.\n"
        "  - **c_ia**: expected coupon cost: the predicted discount user i actually redeems. Most coupons are never "
        "used, so c_ia is much smaller than the face value R_ia.\n"
        "  - **Filter on τ_a(X_i)**: the uplift model's predicted rise in user i's chance of the primary outcome with "
        "coupon a (Y = 1: an order in the 7-day campaign and a second order within 30 days of it). If τ_a(X_i) ≤ 0, "
        "Value_ia is set to 0, so that coupon is never given.\n"
        "  - Users whose features fall outside the range seen in training get Value 0 for every coupon and keep no "
        "coupon.\n"
        "- **R_ia**: reserved cost, the full face value of coupon a for user i: the user's average spend per order over "
        "the last 90 days ($25 with no order history) × the coupon's percentage. The budget counts every coupon as if "
        "it will be used, so the campaign cannot overspend however many users redeem.\n"
        f"- **N**: users in the experiment sample minus the long-term holdout, the same N as stage 6 ({count}).\n"
        f"- **b**: budget per user, `budget_per_user` in plan.yaml ({money(stage['budget_per_user'])}). **B = b × N** "
        f"is the total budget ({money(stage['budget'], 0)}).\n"
        f"- **k**: the largest share of the N users who may get a coupon, as in stage 6. It is the best coverage k* "
        f"found there (k = {_share(shown, n)} for {label(stage['shown_model'])}, so k × N = {shown:,} users). "
        "With no cap, k = 100%."), raw=True)
