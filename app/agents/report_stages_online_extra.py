"""Report · stage 8, Online test: Tab 3 (Context and treatment history) and Tab 4 (Against the prediction baseline).

Layout: work/web_report_markdown_20261128/run003/08_online_test.md. Tab 3's values come from round.json
online.context and online.history (app/agents/online_context.py); Tab 4's from stages.Estimate.baseline_outcomes and
online.against_baseline (app/agents/baseline_outcomes.py). Every sentence that depends on a result is chosen from
those values.
"""

from __future__ import annotations

import pandas as pd

from app.agents import report_charts_monitor as charts
from app.agents.report_fmt import label
from app.agents.report_format import Doc, stage_link
from app.agents.report_stages import Context
from app.agents.report_stages_online import clear, interval, signed

# Tab 3 · Context and treatment history -----------------------------------------------------------


def _dates(days: list[str]) -> str:
    return ", ".join(days)


def _context_rows(c: dict) -> list[dict]:
    week = f"In this test ({c['start']} to {c['end']})"
    days = c["days"]

    def count(items: list[str], what: str) -> str:
        if not items:
            return f"None of the {days} days" if what == "day" else "None"
        return f"{len(items)} day{'s' if len(items) > 1 else ''} ({_dates(items)})"

    events = ("None" if not c["event_zones"] else
              f"{len(c['event_zones'])} zone{'s' if len(c['event_zones']) > 1 else ''} ({', '.join(c['event_zones'])}) "
              f"on {len(c['event_days'])} day{'s' if len(c['event_days']) > 1 else ''} ({_dates(c['event_days'])})")
    capacity = f"{c['capacity'][0]:.2f} to {c['capacity'][1]:.2f} per order" + (
        f"; zone averages {c['capacity_zone_means'][0]:.2f} to {c['capacity_zone_means'][1]:.2f}"
        if c.get("capacity_zone_means") else "")
    start = pd.Timestamp(c["start"])
    rows = [("`is_holiday`", "US federal holiday", "City, day", "Yes (calendar)", count(c["holiday_days"], "day")),
            ("`concurrent_promotion`", "Another platform promotion runs", "City, day", "Yes (promotion calendar)",
             count(c["promotion_days"], "promo")),
            ("`major_local_event`", "A large event in the zone", "Zone, day", "Usually (scheduled)", events),
            ("`severe_weather`", "Severe weather alert", "Zone, day", "As a forecast",
             count(c["severe_weather_days"], "weather")),
            ("`delivery_capacity`", "Couriers available against normal (1.0)", "Zone, day", "As a forecast", capacity),
            ("`restaurant_availability`", "Share of restaurants open", "Zone, day", "As a forecast",
             f"{c['availability'][0]:.2f} to {c['availability'][1]:.2f} per order"),
            ("Season, day of week", "Time of year; weekday or weekend", "Day", "Yes",
             f"One week in {start:%B}" + ("; every weekday once" if days == 7 else f"; {days} days"))]
    return [{"Variable": a, "Meaning": b, "Level": lv, "Known before the decision?": k, week: v}
            for a, b, lv, k, v in rows]


def context_tab(doc: Doc, ctx: Context) -> None:
    online, spec = ctx.record["online"], ctx.spec
    c, h = online.get("context"), online.get("history")
    min_n = spec.get("min_arm_n", 100)
    start = pd.Timestamp(c["start"]) if c else None
    doc.text("This test gives one coupon decision per user, in one week"
             + (f" in {start:%B}" if start is not None else "") + ". Its result holds for an ordinary week and for "
             "users with no coupon history from this program. This tab sets out what a later round needs to go further.")
    doc.section("1 · Context-aware treatment")
    doc.text("**What it means.** The same coupon can work differently depending on when and where it arrives. During a "
             "holiday or a large promotion, users may order anyway, so the coupon adds little. In bad weather or with "
             "few couriers, extra orders can be slow or canceled. A context-aware policy chooses the coupon from the "
             "user's features x and the context c at decision time. The treatment is still the coupon action a, and "
             "its effect is read per context:")
    doc.math(r"\tau_a(x, c) = E\big[\,Y(a) - Y(0) \mid X = x,\ C = c\,\big]")
    doc.text("Y(a) is the primary outcome if the user gets action a, and Y(0) the outcome with no coupon. This test "
             "estimates the effect averaged over its one week's context only.")
    if c:
        doc.text("**Context variables.** These are recorded on each order in `online_orders`. Per order, they show the "
                 "zone and day the order was placed in.")
        doc.table(_context_rows(c))
    doc.text("Context is logged only when a user places an order. A context-aware policy needs the context for every "
             "user at the time of the decision, including users who do not order. So the next round must log one "
             "context row per zone and day (or hour), joined to each user by `delivery_zone` and `assigned_time`.")
    doc.text("**Rules for a context-aware round.**\n\n"
             "1. **Use context known before the decision.** Use the calendar, the promotion schedule, or the forecast "
             "at assignment time, never what happened later. A context that the coupons themselves change (for "
             "example, couriers kept busy by coupon orders) is an outcome, not a context (Tab 2, interference check).\n"
             "2. **Randomize in every context.** Each context needs users given each coupon at random and users given "
             "no coupon at random. One week cannot provide that. Run the test over several periods (for example 4 "
             "weeks, with a holiday and a promotion in them), or keep the exploration bucket running across seasons.\n"
             "3. **Add context to the model as an effect modifier.** Effect modifiers are features that change the "
             "size of the effect. Then read the effect per context from the exploration group, as Stage 9 does for "
             "strata.\n"
             "4. **Score with the current context.** At each decision, the policy uses that day's context, and the "
             "budget optimizer runs per period.")
    doc.text("**Checks before relying on context.**")
    doc.table([
        {"Check": "Coverage", "How": "Users with each coupon at random, and with no coupon at random, per context level",
         "Pass when": f"At least {min_n} per coupon and context level (the plan's minimum per arm)"},
        {"Check": "Timing", "How": "Time stamp of each context value against `assigned_time`",
         "Pass when": "Every context value is dated before the decision"},
        {"Check": "Does context change the effect?", "How": "Exploration group: coupon effect in each context level, "
         "and the difference between levels", "Pass when": "Use context only if the difference interval (adjusted for "
         "the number of contexts) excludes 0. Otherwise keep the simpler policy"},
        {"Check": "Stability", "How": "The same context level in two different periods",
         "Pass when": "The effects agree within their intervals"}])
    if c:
        quiet = []
        quiet.append("no holiday" if not c["holiday_days"] else f"{len(c['holiday_days'])} holiday day(s)")
        quiet.append("no severe weather" if not c["severe_weather_days"] else
                     f"{len(c['severe_weather_days'])} day(s) of severe weather")
        quiet.append(f"{len(c['promotion_days'])} promotion day{'s' if len(c['promotion_days']) != 1 else ''}")
        zone_days = c.get("event_zone_days", 0)
        quiet.append(f"{zone_days} zone-day{'s' if zone_days != 1 else ''} with an event")
        text = (f"**What this test can say.** It ran in one week: {', '.join(quiet[:-1])} and {quiet[-1]}. That is too "
                "little variation to estimate any context effect. The result should not be carried over to holidays, "
                "large promotions or bad-weather weeks without a test that covers them.")
        if ctx.record["simulation"]:
            text += (" In this simulation, context does not change the coupon effect (Tab 2, interference check), so a "
                     "context check on simulated data can only confirm the method.")
        doc.text(text)
    history_section(doc, ctx, h, min_n)


HISTORY_ROWS = (
    ("coupon_order_share_28d", "Share of the user's orders in the last 28 days that used a coupon", "Snapshot"),
    ("coupons_received_90d", "Coupons delivered to the user in the last 90 days", "Delivery tables of earlier rounds"),
    ("days_since_last_coupon", "Days since the last coupon was delivered", "Delivery tables"),
    ("last_coupon_action", "Depth of the last coupon: {codes}", "Delivery tables"),
    ("last_coupon_redeemed", "Whether the last coupon was used", "Delivery tables"),
    ("discount_received_90d", "Coupon discount received in the last 90 days, $", "Order tables"),
    ("prior_round_arm", "The user's arm in each earlier round (`treatment_coupon`, `treatment_uplift`)",
     "Assignment tables"),
)


def history_section(doc: Doc, ctx: Context, h: dict | None, min_n: int) -> None:
    actions = ctx.record["actions"]
    codes = ", ".join(f"{i} {'none' if i == 0 else a.split(' ')[0]}" for i, a in enumerate(actions))
    doc.section("2 · Controlling for treatment history")
    doc.text("**What it means.** A user's past coupons can change how they respond to the next one:\n\n"
             "- A recent coupon may already have brought the user back, so a new one adds less.\n"
             "- Users may learn to wait for coupons and order less at full price (Tab 2, \"Waiting for coupons\").\n"
             "- A deep coupon can set a price the user expects next time.\n\n"
             "If coupon history differs between arms, or the policy picks users by their history, a comparison that "
             "ignores history mixes the coupon's effect with the history's.")
    doc.text("**Two ways to use history.**\n\n"
             "- **As a control.** History measured before assignment is a pre-treatment feature like any other. Add it "
             "to the model, the balance check (Stage 3) and the overlap check (Stage 9). Never control for coupons "
             "given after assignment: they are results of the treatment.\n"
             "- **As an effect modifier.** Estimate the effect by history, τ_a(x, h) with h the history, to see "
             "whether repeated coupons lose their effect (coupon fatigue).")
    doc.text("**History variables to record**, per user, as of the snapshot time:")
    features = set(ctx.spec.get("features", []))
    saved = set((h or {}).get("saved_fields", []))
    doc.table([{"Variable": f"`{name}`", "Meaning": meaning.format(codes=codes), "Source": source,
                "Saved now": "✓ (a model feature)" if name in features else "✓" if name in saved else "×"}
               for name, meaning, source in HISTORY_ROWS])
    doc.text("**Design over repeated rounds.**\n\n"
             "- **Randomize again in every round**, independently of history: a stable hash of the user ID with a new "
             "salt per round. History is then balanced across arms by design, and the effect of a coupon after k "
             "earlier coupons can be read directly.\n"
             "- **Keep one holdout across rounds** that never gets a coupon (arm −1 here). Comparing it with everyone "
             "else measures the total effect of the coupon program, including any fatigue.\n"
             "- **Coupon sequences.** A question such as \"coupon in round 1 and again in round 2, against round 1 "
             "only\" compares sequences. Read it from users randomized in both rounds. If a policy chooses in round 2 "
             "based on what happened in round 1, weight each user by 1 ÷ (product of the logged probabilities of the "
             "actions they got in each round). That is why every round must log each action's probability.")
    doc.text("**Checks before relying on history.**")
    doc.table([
        {"Check": "Balance", "How": "Standardized mean difference of each history variable between arms",
         "Pass when": f"Below {ctx.spec.get('max_smd', 0.1):g} (the Stage 3 limit)"},
        {"Check": "Overlap", "How": "Random users per coupon in each history level (for example 0, 1, 2 or more "
         "coupons in 90 days)", "Pass when": f"At least {min_n} per coupon and level"},
        {"Check": "Does history change the effect?", "How": "Exploration group: coupon effect per history level",
         "Pass when": "Act on it only if the difference interval (adjusted) excludes 0"}])
    if not h:
        return
    repeat = h["first_and_test"] + h["test_and_monitoring"] + h["first_and_monitoring"]
    text = f"**In this round ({ctx.release}).** "
    if not repeat:
        text += ("Each user takes part in one round only. No user of this test was in the first coupon experiment, "
                 "and none appears in the Stage 9 monitoring weeks. So no user has a coupon history from this program, "
                 "and none of these checks can run yet.")
    else:
        text += (f"{h['first_and_test']:,} users of this test were also in the first coupon experiment and "
                 f"{h['test_and_monitoring']:,} appear in the Stage 9 monitoring weeks; their history can be read "
                 "once the history variables above are saved.")
    cutoff = (h.get("refreshed_cutoff") or "")[:10]
    if h["refreshed_from_test"]:
        unchanged = h["coupon_share_unchanged"] == h["refreshed_from_test"]
        text += (f" The refreshed snapshot ({cutoff}, {h['refreshed_from_test']:,} users of this test) "
                 + ("does not add history either: its `coupon_order_share_28d` equals the value before the test for "
                    "every user." if unchanged else
                    f"updates `coupon_order_share_28d` for {h['refreshed_from_test'] - h['coupon_share_unchanged']:,} "
                    "of them."))
    text += (" The coupons given in this test are in `online_delivery` and `online_orders`. They must be joined to "
             "the users by `user_id` before the next round.")
    doc.text(text)


# Tab 4 · Against the prediction baseline ---------------------------------------------------------

# name -> (unit, scale, digits) for lifts; rates use the same scale.
UNITS = {"average_profit_per_user": ("$", 1, 3), "manual_support_ticket_volume": ("", 1, 2)}
HARM = {"post_campaign_order_rate_31_60d": "higher", "cancellation_rate_7d": "lower", "refund_rate_7d": "lower",
        "average_profit_per_user": "higher", "manual_support_ticket_volume": "lower",
        "post_campaign_order_rate_31_90d": "higher"}
CHART_ROWS = (("order_and_reorder_rate_30d", "Order + reorder in 30 days (primary)"),
              ("order_rate_24h", "Order in 24 hours"), ("order_rate_7d", "Order in 7 days"),
              ("30_day_reorder_rate", "Reorder among orderers"),
              ("post_campaign_order_rate_31_60d", "Order on days 31–60 after (guardrail)"),
              ("cancellation_rate_7d", "Cancellation rate (guardrail)"), ("refund_rate_7d", "Refund rate (guardrail)"),
              ("post_campaign_order_rate_31_90d", "Order on days 31–90 after (long-term)"))


def _lift(stat: dict | None, name: str) -> str:
    if not stat or stat.get("lower") is None:
        return "—"
    unit, scale, digits = UNITS.get(name, ("pp", 100, 2))
    if unit == "$":
        point = signed(stat["effect"], digits)
        return f"{point[0]}${point[1:]} [{signed(stat['lower'], digits)}, {signed(stat['upper'], digits)}]"
    return interval(stat, scale, digits, unit)


def _ci(point: float | None, bounds: list[float] | None) -> dict | None:
    if point is None or not bounds:
        return None
    return {"effect": point, "lower": bounds[0], "upper": bounds[1]}


def _rate(value: float | None, name: str) -> str:
    if value is None:
        return "—"
    unit, _, digits = UNITS.get(name, ("pp", 100, 2))
    return f"${value:.2f}" if unit == "$" else f"{value:.2f}" if not unit else f"{value:.2%}"


def _shown(name: str, days: int) -> str:
    suffix = {"cancellation_rate_7d": f" (days 0–{days}, pp of orders)",
              "refund_rate_7d": f" (days 0–{days}, pp of completed orders)",
              "average_profit_per_user": f" (days 0–{days}, $ per user)",
              "manual_support_ticket_volume": " (days 0–7, per 1,000 users)"}
    return f"`{name}`" + suffix.get(name, "")


def _compare(diff: dict | None) -> str:
    """A descriptive reading of online − baseline: which lift is higher, or no detected difference."""
    direction = clear(diff)
    return ("higher than the baseline's" if direction > 0 else "lower than the baseline's" if direction < 0
            else "not detectably different from the baseline's")


def baseline_tab(doc: Doc, ctx: Context) -> None:
    record = ctx.record
    base = record["stages"].get("Estimate", {}).get("baseline_outcomes")
    against = record["online"].get("against_baseline")
    if not base or not against:
        doc.note("This round has no baseline-strategy outcomes to compare with.")
        return
    rows = {r["name"]: r for r in base["outcomes"]}
    online = {r["name"]: r for r in against["outcomes"]}
    days = base["end_day"]
    doc.note("This tab is descriptive. The baseline strategy was not an arm of the online test: its lifts come from "
             "the first-experiment users months earlier. A difference between the two lifts can come from the policy, "
             "the users or the season, so it is not an effect of choosing one policy over the other.")
    summary(doc, ctx, base, against, rows, online)
    what_is_compared(doc, ctx, base, against)
    doc.section("2 · Outcome by outcome")
    doc.text("**Lift against no coupon.** The main comparison. Each lift is measured against no coupon in its own "
             "users and time.")
    points = []
    for name, shown in CHART_ROWS:
        b, o = rows.get(name), (online.get(name) or {}).get("online")
        if not b or not o or not b["observed_lift_ci"]:
            continue
        points.append({"label": shown, "src": "Baseline strategy, observed", "e": 100 * b["observed_lift"],
                       "lo": 100 * b["observed_lift_ci"][0], "hi": 100 * b["observed_lift_ci"][1]})
        lift = o["lift"]
        points.append({"label": shown, "src": "Online policy, measured", "e": 100 * lift["effect"],
                       "lo": 100 * lift["lower"], "hi": 100 * lift["upper"]})
    if points:
        doc.figure("baseline_lifts", charts.baseline_lifts(points), "Lift against no coupon: baseline and online",
                   "Lift against no coupon per rate outcome: the baseline strategy as observed in the first experiment "
                   "(orange) and the online policy as measured, candidate − holdout (blue). 95% intervals.")
    table = []
    for name, b in rows.items():
        o = (online.get(name) or {}).get("online")
        if b["kind"] == "redeem":
            table.append({"Category": b["category"], "Variable": _shown(name, days),
                          "Baseline, observed in the first experiment": "—",
                          "Online policy (candidate − holdout)": "—", "Online − observed baseline": "—",
                          "Baseline, predicted (model uncertainty only)": "— (no coupon, no redemption)"})
            continue
        table.append({"Category": b["category"], "Variable": _shown(name, days),
                      "Baseline, observed in the first experiment": _lift(_ci(b["observed_lift"], b["observed_lift_ci"]), name),
                      "Online policy (candidate − holdout)": _lift(o["lift"] if o else None, name),
                      "Online − observed baseline": _lift(online[name].get("online_minus_observed"), name),
                      "Baseline, predicted (model uncertainty only)":
                          _lift(_ci(b["predicted_lift"], b["predicted_lift_ci"]), name)})
    doc.table(table)
    doc.text("- **Online − observed baseline** is descriptive: the two lifts come from different users and months.\n"
             "- **Baseline, predicted** is shown for reference. Its interval comes from refitting the model on bootstrap "
             "samples without cross-fitting, so it shows model uncertainty only and is too narrow; it is not used for "
             "the comparison.\n"
             "- **Cost per incremental outcome** is not shown: it divides coupon cost by a lift, and a lift near zero "
             "makes the ratio jump.")
    doc.text("**Rates under each policy.** For reference. The two baseline columns and the two online columns come from "
             "different users and months, so a gap between a baseline rate and an online rate is not an effect of the "
             "policy.")
    cost, rates = against["cost"], []
    for name, b in rows.items():
        o = (online.get(name) or {}).get("online") or {}
        redeem = b["kind"] == "redeem"
        rates.append({"Category": b["category"],
                      "Variable": _shown(name, days) + (" (users given a coupon)" if redeem else ""),
                      "Baseline strategy, predicted": _rate(b["predicted"], name),
                      "No coupon, predicted (first experiment)": "—" if redeem else _rate(b["predicted_no_coupon"], name),
                      "Online policy, measured": _rate(o.get("candidate"), name),
                      "No coupon, measured (online holdout)": "—" if redeem else _rate(o.get("holdout"), name)})
    rates.append({"Category": "—", "Variable": "Coupon cost per user (not an outcome index)",
                  "Baseline strategy, predicted": f"${cost['baseline_per_user']:.3f}",
                  "No coupon, predicted (first experiment)": "$0.000",
                  "Online policy, measured": f"${cost['candidate_per_user']:.3f}",
                  "No coupon, measured (online holdout)": "$0.000"})
    doc.table(rates)


def summary(doc: Doc, ctx: Context, base: dict, against: dict, rows: dict, online: dict) -> None:
    def pp(stat: dict | None) -> str:
        return interval(stat, 100, 2, "pp")

    def lift_of(name: str) -> dict | None:
        return ((online.get(name) or {}).get("online") or {}).get("lift")

    def seen(name: str) -> dict | None:
        b = rows.get(name)
        return _ci(b["observed_lift"], b["observed_lift_ci"]) if b else None

    def predicted(name: str) -> dict | None:
        b = rows.get(name)
        return _ci(b["predicted_lift"], b["predicted_lift_ci"]) if b else None

    primary = "order_and_reorder_rate_30d"
    diff = online[primary].get("online_minus_observed")
    bullets = [f"**Primary outcome.** The online policy raised `{primary}` by {pp(lift_of(primary))} over no coupon. "
               f"In the first experiment the baseline strategy's lift was {pp(seen(primary))} (predicted "
               f"{pp(predicted(primary))}). The online lift is {_compare(diff)} (difference {pp(diff)})."]
    first = [n for n in ("order_rate_24h", "order_rate_7d") if lift_of(n) and seen(n)]
    if first:
        moved = [n for n in first if clear(online[n].get("online_minus_observed"))]
        bullets.append("**First week.** Orders in 24 hours and in 7 days: online "
                       + " and ".join(f"{signed(100 * lift_of(n)['effect'])} pp" for n in first) + "; baseline in "
                       "the first experiment " + " and ".join(f"{signed(100 * seen(n)['effect'])} pp" for n in first)
                       + ". " + ("The online lift is " + ("higher" if clear(online[moved[0]]["online_minus_observed"]) > 0
                                                         else "lower")
                                 + " and the interval of the difference excludes zero for "
                                 + " and ".join(f"`{n}`" for n in moved) + "." if moved else
                                 "The intervals of the differences include zero."))
    redeem = rows.get("coupon_redemption_rate_7d")
    used = ((online.get("coupon_redemption_rate_7d") or {}).get("online") or {}).get("candidate")
    if redeem and used is not None:
        bullets.append(f"**Coupon use.** {used:.2%} of the online policy's coupons were used, against "
                       f"{redeem['observed']:.2%} of the baseline strategy's coupons in the first experiment.")
    worse = [n for n, better in HARM.items() if n in online and rows[n]["category"] == "Guardrail"
             and clear(online[n].get("online_minus_observed")) == (-1 if better == "higher" else 1)]
    bullets.append("**Guardrails.** " + ("No guardrail lift is detectably on the harmful side of the baseline's."
                                         if not worse else
                                         "Lift on the harmful side of the baseline's (difference interval wholly on the "
                                         "harmful side): " + ", ".join(f"`{n}`" for n in worse) + "."))
    late = "post_campaign_order_rate_31_90d"
    if lift_of(late) and seen(late):
        campaign = ctx.spec.get("campaign_hours", 168) // 24
        bullets.append(f"**Long-term.** Orders on days {campaign + 31}–{campaign + 90}: online "
                       f"{signed(100 * lift_of(late)['effect'])} pp, baseline in the first experiment "
                       f"{signed(100 * seen(late)['effect'])} pp. The online lift is "
                       f"{_compare(online[late].get('online_minus_observed'))}.")
    cost = against["cost"]
    bullets.append(f"**Cost.** ${cost['candidate_per_user']:.3f} of coupons per user online against "
                   f"${cost['baseline_per_user']:.3f} for the baseline strategy."
                   + (" Cost per extra primary outcome is not reported: the online primary lift interval includes "
                      "zero, so the ratio is unstable." if cost.get("online_lift_includes_zero") else ""))
    treatment = ctx.record["stages"].get("Treatment", {})
    first_at = pd.Timestamp(treatment["assigned_time"]) if treatment.get("assigned_time") else None
    online_at = pd.Timestamp(ctx.record["online"]["design"]["assigned_time"])
    gap = ""
    if first_at is not None:
        months = round((online_at - first_at).days / 30.4)
        gap = (f" ({first_at:%B})" + f". The online numbers are measured on other users {months} month"
               + ("s" if months != 1 else "") + f" later ({online_at:%B})")
    bullets.append("**Read with care.** The baseline numbers come from the first-experiment users" + gap
                   + ". So compare the lifts over no coupon, not the rates: each lift is measured against no coupon in "
                   "its own users and time.")
    doc.text("**Summary**")
    doc.text("\n".join(f"- {b}" for b in bullets))


def what_is_compared(doc: Doc, ctx: Context, base: dict, against: dict) -> None:
    record = ctx.record
    actions = record["actions"]
    candidate = record.get("candidate_policy", {})
    thirds = ", ".join(f"{part} third {a.split(' ')[0]}" for part, a in zip(("highest", "middle", "lowest"),
                                                                            actions[1:], strict=False))
    treatment = record["stages"].get("Treatment", {})
    strategy = ("full budget" if candidate.get("strategy") == "full" else
                f"top-k with a {candidate.get('cap_share', 0):.1%} coverage cap")
    doc.section("1 · What is compared")
    doc.table([{"Item": k, "Baseline strategy": b, "Online policy": o} for k, b, o in (
        ("Source", f"[Estimate › Prediction baseline › Baseline strategy]({stage_link(4, 'baseline-strategy')})",
         "Tab 1 of this page: the candidate arm (`treatment_uplift` = 1)"),
        ("Who gets a coupon", f"Top {base['share']:.0%} of users by predicted retention without a coupon. "
                              f"{thirds[0].upper() + thirds[1:]}",
         f"Stage 7's recommended policy: {label(candidate.get('model', ''))}, {strategy}, greedy budget optimizer "
         "(Tab 1, section 2)"),
        ("Users and time", f"{base['users']:,} first-experiment users, coupons from "
                           f"{(treatment.get('assigned_time') or '')[:10]}",
         f"{against['candidate_users']:,} candidate-arm users, coupons from "
         f"{record['online']['design']['assigned_time'][:10]}"),
        ("How the value is obtained", "**Observed**: chosen users who were randomly given the strategy's coupon in "
                                      "the first experiment (the model's prediction is shown for reference)",
         "**Measured**: the observed outcome of the candidate arm"),
        ("No-coupon reference", "Chosen users who were randomly given no coupon in the first experiment",
         "The long-term no-coupon holdout (`treatment_uplift` = −1)"),
        ("Lift against no coupon", f"{base['share']:.0%} × (chosen users: rate with their coupon − rate with no "
                                   "coupon)", "Candidate − holdout, per assigned user"))])
    doc.text("The baseline strategy was not an arm of the online test. The incumbent arm (Z = 0) runs a different rule "
             "(risk ranking, fixed coupon), so this tab uses the no-coupon holdout as the common reference.")
    doc.text("**How each value is computed**\n\n"
             "- **Baseline, observed.** The baseline value this tab compares with: the observed rates of chosen users "
             "who were randomly given the strategy's coupon, or no coupon, in the first experiment. Stratified "
             f"bootstrap interval ({base['bootstrap']['observed']} draws).\n"
             "- **Baseline, predicted.** For reference only. The method of the Prediction baseline tab, applied to each "
             f"outcome: one LightGBM model with the coupon as an input, {base['folds']}-fold cross-fitted on the "
             "randomized arms of the first experiment. A rate outcome (cancellation, refund, reorder) is the ratio of "
             f"the predicted sums. The 95% interval comes from {base['bootstrap']['predicted']} bootstrap refits "
             "without cross-fitting, so it shows model uncertainty only and is too narrow.\n"
             f"- **Online policy.** The same definitions as Tab 1, section 4. Weekly guardrails are read as one total "
             f"over days 0–{base['end_day']}; support tickets over days 0–7, the only days they are recorded.\n"
             "- **Online − observed baseline.** The online lift minus the observed baseline lift. Its interval "
             "combines both standard errors as independent, since the two come from different users. It describes a "
             "gap; it does not measure an effect of one policy over the other.")
