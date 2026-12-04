"""Report · stage 9, Monitor: the candidate policy in the simulated production weeks after the online test.

Layout (work/web_report_markdown_20261128/run003/09_monitor.md): a review box summarizing every check, the data
source, "What is monitored, and what it is compared with", then six tabs: Data, Treatment, Effect, Policy,
Out-of-distribution response, Alert log and promotion gate. Every number and every verdict word comes from
round.json (record["monitoring"]["checks"], app/agents/monitor_checks.py).
"""

from __future__ import annotations

import pandas as pd

from app.agents import report_charts_monitor as charts
from app.agents.monitor_checks import harmful, stratum_name
from app.agents.report_fmt import label, pct
from app.agents.report_format import Doc, plan_link, stage_link
from app.agents.report_stages import Context, gates
from app.agents.report_stages_online import dollars, signed
from app.agents.report_stages_online import interval as ci

PASS, WATCH, FLAG = "✓ Pass", "⚠ Watch", "✗ Flag"


def money_ci(stat: dict | None, digits: int = 3) -> str:
    return dollars(stat, digits)


def excludes_zero(stat: dict | None) -> bool:
    return bool(stat) and (stat["lower"] > 0 or stat["upper"] < 0)


def day(text: str) -> str:
    return text[:10]


def _strategy(candidate: dict) -> str:
    if candidate.get("strategy") == "full":
        return "full budget (no coverage cap)"
    return f"top-k, coverage cap {candidate['cap_share']:.1%} of users"


# Page -------------------------------------------------------------------------------------------

def monitoring(doc: Doc, ctx: Context) -> None:
    data = ctx.record["monitoring"]
    checks, weekly = data.get("checks"), data.get("weekly")
    if not checks or not weekly:
        doc.note("This round has no monitoring weeks.")
        doc.tab("Alert log and promotion gate")
        gates(doc, ctx.record)
        return
    review(doc, ctx)
    source(doc, ctx)
    what_is_monitored(doc, ctx)
    doc.tab("Data")
    data_tab(doc, ctx)
    doc.tab("Treatment")
    treatment_tab(doc, ctx)
    doc.tab("Effect")
    effect_tab(doc, ctx)
    doc.tab("Policy")
    policy_tab(doc, ctx)
    doc.tab("Out-of-distribution response")
    ood_tab(doc, ctx)
    doc.tab("Alert log and promotion gate")
    alert_tab(doc, ctx)


def _checks(ctx: Context) -> dict:
    return ctx.record["monitoring"]["checks"]


def _thresholds(ctx: Context) -> dict:
    return ctx.spec.get("monitor", {})


def _actions(ctx: Context) -> list[str]:
    return ctx.record["actions"]


def _flagged_cells(checks: dict) -> list[tuple[dict, dict]]:
    return [(s, c) for s in checks["effect"]["segments"] for c in s["cells"] if excludes_zero(c["change"])]


def _thin(ctx: Context) -> list[dict]:
    return [s for s in _checks(ctx)["overlap"]["strata"] if min(s["explored"]) < ctx.spec["min_arm_n"]]


def _sparse(ctx: Context) -> list[dict]:
    limit = _thresholds(ctx).get("max_sparse_share", 0.05)
    return [s for s in _checks(ctx)["new_user_overlap"]["strata"]
            if max(s["sparse"], s["served_coupon_sparse"] or 0) > limit]


def _names(rows: list[dict]) -> str:
    """"$15 dormant", or "$15, $20 and $35 dormant" when the strata share a lifecycle; "; " between mixed ones."""
    parts = [r["stratum"].split(":") for r in rows]
    if len({life for _, life in parts}) == 1:
        money = [f"${t}" for t, _ in parts]
        joined = money[0] if len(money) == 1 else ", ".join(money[:-1]) + " and " + money[-1]
        return f"{joined} {parts[0][1]}"
    names = [stratum_name(r["stratum"]) for r in rows]
    return "; ".join(names[:-1]) + " and " + names[-1]


def _items(n: int) -> str:
    return f"{n} item{'s' if n != 1 else ''} to watch"


def _target(checks: dict, name: str) -> dict | None:
    return next((t for t in checks["policy"]["targets"] if t["name"] == name), None)


def _post90(ctx: Context) -> str | None:
    pending = [row for row in _checks(ctx)["labels"] if row["post90_share"] < 1]
    return day(pending[0]["post90_mature_at"]) if pending else None


def review(doc: Doc, ctx: Context) -> None:
    checks, spec = _checks(ctx), ctx.spec
    alerts = checks["alerts"]
    fired = [a for a in alerts if a["status"] == "alert"]
    watch = [a for a in alerts if a["status"] == "watch"]
    feats = checks["data"]["features"]
    max_psi = max(f["max_week_psi"] for f in feats)
    new = checks["new_user_overlap"]
    drifted = [f["feature"] for f in feats if f["max_week_psi"] > spec["max_psi"]]
    bullets = []
    if drifted:
        bullets.append(f"**Users have changed.** Feature drift above PSI {spec['max_psi']:g} in "
                       + ", ".join(f"`{f}`" for f in drifted) + ".")
    else:
        bullets.append(f"**Users have not changed.** Every feature and the user mix match the training users (largest "
                       f"PSI {max_psi:.4f}, limit {spec['max_psi']:g}). {new['outside_users']:,} of "
                       f"{new['users']:,} users fall outside the training range.")
    treat = checks["treatment"]
    mix = max(w["psi"] for w in treat["weeks"])
    shares_ok = not any(a["status"] == "alert" and a["tab"] == "Treatment" for a in alerts)
    bullets.append(("**The policy behaves as tested.** " if mix <= _thresholds(ctx).get("max_mix_psi", 0.1) and shares_ok
                    else "**The policy does not behave as tested.** ")
                   + f"Each week's coupon mix against the online test: PSI {mix:.4f} or less. "
                   + ("Holdout and exploration keep their planned shares." if shares_ok else
                      "A holdout or exploration share is off plan (Treatment tab)."))
    effect = checks["effect"]
    arm_moves = [a for a in effect["arms"] if excludes_zero(a["change"])]
    cells = _flagged_cells(checks)
    text = ("**Coupon effects have not shifted overall.** No coupon arm's effect changed against the first coupon "
            "experiment." if not arm_moves else
            f"**Coupon effects have shifted.** {len(arm_moves)} coupon arm effect(s) changed against the first coupon "
            "experiment.")
    if cells:
        s, c = cells[0]
        text += (f" {len(cells)} of {effect['cells']} segment cells moved"
                 + (f": the {_actions(ctx)[c['arm']]} for {stratum_name(s['stratum'])} users "
                    f"({signed(100 * c['change']['effect'], 1)} pp, from only {c['monitor']['n_a']:,} explored users)"
                    if len(cells) == 1 else "") + ".")
    else:
        text += f" None of the {effect['cells']} segment cells moved."
    bullets.append(text)
    targets = [t for t in checks["policy"]["targets"] if t["change"]]
    harmed = [t["name"] for t in targets if harmful(t["change"], t["better"])]
    primary = _target(checks, "order_and_reorder_rate_30d")
    text = ("**Profit and guardrails hold.** Lift, contribution, ROI and every guardrail are in line with the online "
            "test." if not harmed else "**A target variable got worse than in the online test:** "
            + ", ".join(f"`{n}`" for n in harmed) + ".")
    if primary and primary["monitor"] and primary["monitor"]["lower"] <= 0:
        text += " Cost per extra primary outcome cannot be read yet: the lift interval still includes zero."
    bullets.append(text)
    items = []
    thin = _thin(ctx)
    if thin:
        items.append(f"{len(thin)} small strata ({_names(thin)}) have fewer than {spec['min_arm_n']} explored users "
                     "per coupon")
    for s in _sparse(ctx):
        items.append(f"in {stratum_name(s['stratum'])}, {pct(s['served_coupon_sparse'])} of coupon users sit in "
                     "sparse areas of the training data")
    later = _post90(ctx)
    if later:
        items.append(f"the days 31–90 outcome matures from {later}")
    if items:
        bullets.append("**To watch:** " + "; ".join(items) + ".")
    kind = "FAIL" if fired else "FLAG" if watch else "PASS"
    title = ("Monitoring · " + (f"{len(fired)} alert(s) fired" if fired else "no alert fired")
             + (f"; {_items(len(watch))}" if watch else ""))
    doc._callout(kind, title, [f"- {line}" for line in (b.replace("$", "\\$") for b in bullets)])


def source(doc: Doc, ctx: Context) -> None:
    checks, weekly = _checks(ctx), ctx.record["monitoring"]["weekly"]
    cut = checks["cutoffs"]
    first, last = day(cut[str(checks["weeks"][0])]), day(cut[str(checks["weeks"][-1])])
    serving = "candidate policy" if weekly["serving_policy"] == "Candidate" else "incumbent policy"
    doc.text(f"{len(checks['weeks'])} simulated production weeks (cohorts {first} to {last}), "
             f"{ctx.spec.get('weekly_users', 0):,} users a week: {checks['served_share']:.0%} served by the {serving}, "
             f"a {checks['holdout_share']:.0%} no-coupon holdout and {checks['exploration_share']:.0%} random "
             f"exploration. Read at {day(checks['read_at'])}, when the last cohort's primary label matures.")


def what_is_monitored(doc: Doc, ctx: Context) -> None:
    record, checks = ctx.record, _checks(ctx)
    weekly = record["monitoring"]["weekly"]
    candidate = record.get("candidate_policy") or weekly.get("candidate_policy", {})
    online = record.get("online", {})
    mlflow = record.get("mlflow") or {}
    doc.section("What is monitored, and what it is compared with")
    if weekly["serving_policy"] == "Candidate":
        doc.text("**The policy being monitored** is the candidate policy of the online test: the policy that stage 7 "
                 "(Budget optimize) recommends, frozen before the online test randomized users. It serves the "
                 f"monitoring weeks unchanged, because the online test decided **{record['decision']}**. No policy is "
                 "chosen after the online test.")
    else:
        doc.text(f"**The policy being monitored** is the incumbent policy: the online test decided "
                 f"**{record['decision']}**, so the candidate does not serve. The candidate's model still gives the "
                 "predicted effects on this page.")
    same = weekly.get("model_version") == online.get("model_version")
    registered = (f"; MLflow registered model `{mlflow['model_name']}` version {mlflow['version']}"
                  if mlflow.get("version") else "")
    doc.table([{"Item": k, "Value": v} for k, v in (
        ("Policy", f"Stage 7's recommended strategy and model: {_strategy(candidate)}, with "
                   f"{label(candidate.get('model', ''))}"),
        ("Policy rules", "A coupon counts only if the model predicts it raises the primary outcome. The greedy budget "
                         "optimizer gives coupons in order of predicted net value per dollar, at most the stage 7 "
                         f"coverage cap (a share of each weekly cohort), within ${candidate.get('budget_per_user', 0):.2f} "
                         "per user. Users outside the training range get no coupon"),
        ("Version ID", f"`{weekly.get('model_version') or '—'}`"
                       + (" (the same ID the online test logged in `online_assignments.model_version`)" if same else
                          f" (the online test logged `{online.get('model_version', '—')}`)") + registered),
        ("Where it is defined", f"[Stage 8 Online test]({stage_link(8)}), Tab 1, section 2 \"Candidate policy under "
                                f"test\", and [stage 7 Budget optimize]({stage_link(7)})"))])
    treatment = record["stages"].get("Treatment", {})
    first_start = treatment.get("assigned_time", "")
    first_end = (pd.Timestamp(first_start) + pd.Timedelta(hours=treatment.get("campaign_window_h", 168))
                 - pd.Timedelta(seconds=1)).isoformat() if first_start else ""
    plan = ctx.spec.get("online", {})
    online_users = checks["treatment"]["baseline_users"]
    online_day = day(checks["online_assigned"])
    doc.text("**What each check compares with.**")
    doc.table([
        {"Tab and check": "Data · feature distribution, user mix", "Monitoring users": f"All {checks['monitoring_users']:,} "
         "monitoring users", "Compared with (baseline)": f"Training users: the {checks['reference_users']:,} users of the "
         f"first coupon experiment's training split (campaign {day(first_start)} to {day(first_end)})",
         "Why this baseline": "The model learned from these users"},
        {"Tab and check": "Data · label maturity", "Monitoring users": "Each weekly cohort",
         "Compared with (baseline)": f"The read date, {day(checks['read_at'])}", "Why this baseline": "Only mature labels are read"},
        {"Tab and check": "Treatment · coupon mix", "Monitoring users": f"Users served by the policy ({checks['served_share']:.0%})",
         "Compared with (baseline)": f"The online test's candidate arm (`treatment_uplift` = 1, assigned {online_day}; "
         f"{online_users:,} users), served by the same version ID",
         "Why this baseline": "Same policy: a change means its inputs or its code changed"},
        {"Tab and check": "Treatment · holdout and exploration shares", "Monitoring users": "All monitoring users",
         "Compared with (baseline)": f"The plan: {plan.get('holdout_share', 0):.0%} holdout, "
         f"{plan.get('exploration_share', 0):.0%} exploration, design probabilities per action in exploration",
         "Why this baseline": "The design fixed these shares"},
        {"Tab and check": "Treatment · overlap", "Monitoring users": "Users served a coupon",
         "Compared with (baseline)": "Random no-coupon users in the same weeks (holdout + exploration users drawn for no "
         "coupon)", "Why this baseline": "A fair control must exist for each kind of treated user"},
        {"Tab and check": "Effect · per arm and per stratum", "Monitoring users": "Random users only: exploration + holdout",
         "Compared with (baseline)": f"The first coupon experiment (random, {checks['first_users']:,} users)",
         "Why this baseline": "The effects the model learned from"},
        {"Tab and check": "Policy · target variables", "Monitoring users": "Serving users − holdout, monitoring weeks",
         "Compared with (baseline)": "Candidate arm − holdout in the online test",
         "Why this baseline": "The value this policy showed when it was tested"},
        {"Tab and check": "Policy · coupon mix per stratum", "Monitoring users": "Serving users in each stratum",
         "Compared with (baseline)": "The online test's candidate arm in the same stratum",
         "Why this baseline": "Same policy, per stratum"},
        {"Tab and check": "Policy · overlap for new users", "Monitoring users": "All monitoring users",
         "Compared with (baseline)": "Training users (as in Data)",
         "Why this baseline": "Predictions are reliable only near training data"}])


# Tab Data ---------------------------------------------------------------------------------------

def data_tab(doc: Doc, ctx: Context) -> None:
    checks, spec, cfg = _checks(ctx), ctx.spec, _thresholds(ctx)
    data = checks["data"]
    watch, max_ks = cfg.get("psi_watch", 0.1), cfg.get("max_ks", 0.1)
    feats = data["features"]
    max_psi, top_ks = max(f["max_week_psi"] for f in feats), max(f["ks"] for f in feats)
    life = data["structure"]["lifecycle"]
    ok = max_psi <= watch and top_ks <= max_ks and life["max_week_psi"] <= watch
    labels = checks["labels"]
    primary_all = all(r["primary_share"] == 1 for r in labels)
    post60 = [r["week"] for r in labels if r["post60_share"] == 1]
    post90 = [r["week"] for r in labels if r["post90_share"] == 1]

    def weeks(items: list[int]) -> str:
        return "none yet" if not items else f"week {items[0]} only" if len(items) == 1 else \
            f"weeks {items[0]}–{items[-1]}"

    mix = " / ".join(pct(life["monitor"][k]) for k in ("new", "active", "dormant"))
    base = " / ".join(pct(life["train"][k]) for k in ("new", "active", "dormant"))
    doc.review("PASS" if ok and primary_all else "FLAG",
               "Data · " + ("users match training; only mature labels are read" if ok else "users have drifted"),
               [f"{'No feature drifted' if ok else 'A feature drifted'}: the largest weekly PSI is {max_psi:.4f} "
                f"(limit {spec['max_psi']:g}) and the largest KS distance is {top_ks:.3f} (limit {max_ks:g}).",
                f"User mix new / active / dormant: {mix} (training: {base}).",
                f"Primary labels are mature for {'all' if primary_all else 'some'} {len(labels)} cohorts. The days "
                f"31–60 label is mature for {weeks(post60)}; the days 31–90 label for {weeks(post90)}."])
    doc.section("1 · Feature distribution check", "Has the user population changed since training, for example "
                "through new kinds of users or a seasonal change? Each model feature of the monitoring users is "
                "compared with the training users.")
    doc.text("**How PSI is calculated.** Split the feature into 10 bins at the training users' deciles (a feature with "
             "few distinct values gets one bin per value). In each bin, q is the share of training users and p is the "
             "share of monitoring users.")
    doc.math(r"\text{PSI} = \sum_{\text{bins}} (p - q)\,\ln\frac{p}{q}")
    doc.text(f"PSI measures how far the monitoring users' distribution has moved away from the training users'. 0 means "
             f"identical. Below {watch:g}: no real change. {watch:g} to {spec['max_psi']:g}: moderate change, watch. "
             f"Above {spec['max_psi']:g}: drift, investigate.")
    doc.text("**KS distance** (Kolmogorov–Smirnov) is the largest gap between the two groups' cumulative shares, the "
             f"share of users at or below each value. It runs from 0 (identical) to 1 (no overlap). The check flags it "
             f"above {max_ks:g}.")
    doc.figure("feature_psi", charts.feature_psi(feats, data["weekly_psi"], data["structure"], watch, spec["max_psi"]),
               "Feature drift: PSI per feature",
               "PSI of each model feature and of the user mix against the training users, pooled and per week.")
    n = len(checks["weeks"])
    rows = [{"Feature": f"`{f['feature']}`", "Training mean": f"{f['train_mean']:.3f}",
             "Monitoring mean": f"{f['monitor_mean']:.3f}", f"PSI ({n} weeks pooled)": f"{f['psi']:.4f}",
             "Largest weekly PSI": f"{f['max_week_psi']:.4f} (week {f['max_week']})", "KS distance": f"{f['ks']:.3f}",
             "Check": PASS if f["max_week_psi"] <= watch and f["ks"] <= max_ks else WATCH} for f in feats]
    strata = data["structure"]["stratum"]
    rows.append({"Feature": "User mix: lifecycle (new / active / dormant)", "Training mean": base,
                 "Monitoring mean": mix, f"PSI ({n} weeks pooled)": f"{life['psi']:.4f}",
                 "Largest weekly PSI": f"{life['max_week_psi']:.4f}", "KS distance": "—",
                 "Check": PASS if life["max_week_psi"] <= watch else WATCH})
    rows.append({"Feature": f"User mix: {len(checks['strata'])} strata (coupon threshold × lifecycle)",
                 "Training mean": "—", "Monitoring mean": "—", f"PSI ({n} weeks pooled)": f"{strata['psi']:.4f}",
                 "Largest weekly PSI": f"{strata['max_week_psi']:.4f}", "KS distance": "—",
                 "Check": PASS if strata["max_week_psi"] <= watch else WATCH})
    rows.append({"Feature": "Representation drift (optional)", "Training mean": "—", "Monitoring mean": "—",
                 f"PSI ({n} weeks pooled)": "—", "Largest weekly PSI": "—", "KS distance": "—", "Check": "Not run"})
    doc.table(rows)
    doc.text(f"Check: ✓ Pass when the largest weekly PSI is at most {watch:g} and the KS distance at most {max_ks:g}.")
    model = label(ctx.record.get("candidate_policy", {}).get("model", ""))
    doc.text("**Representation drift (optional).** For a deep model, this check compares the outputs of its last hidden "
             "layer for training and monitoring users. Those outputs are the model's internal description of each "
             "user. Reduce them to their top principal components, then compute PSI per component (or the maximum mean "
             "discrepancy, a distance between the two groups of points), with the same limits as above. It can catch a "
             f"change that no single feature shows. It was not run: this round has no neural model, and the policy "
             f"model is {model}.")
    doc.section("2 · Label maturity check", f"An outcome is read only after its label is mature (window end + "
                f"{spec.get('label_lag_hours', 24)}-hour reporting lag). An outcome that is not mature is never counted "
                "as zero; it shows as pending.")
    doc.table([{"Week": r["week"], "Cohort start": day(r["cutoff"]), "Primary label mature": day(r["primary_mature_at"]),
                "Primary: mature now": pct(r["primary_share"], 0), "Days 31–60 label mature": day(r["post60_mature_at"]),
                "Days 31–60: mature now": pct(r["post60_share"], 0), "Days 31–90 label mature": day(r["post90_mature_at"]),
                "Days 31–90: mature now": pct(r["post90_share"], 0), "Check": PASS} for r in labels])
    doc.text(f"\"Mature now\" is the share of the cohort's users whose label is mature on {day(checks['read_at'])}. "
             "Check: ✓ Pass when the page reads only mature labels.")


# Tab Treatment ----------------------------------------------------------------------------------

def treatment_tab(doc: Doc, ctx: Context) -> None:
    checks, spec, cfg = _checks(ctx), ctx.spec, _thresholds(ctx)
    treat, overlap = checks["treatment"], checks["overlap"]
    actions = _actions(ctx)
    limit, tolerance = cfg.get("max_mix_psi", 0.1), cfg.get("holdout_tolerance", 0.01)
    holdout = spec["online"]["holdout_share"]
    planned = min(a["probability"] for a in spec["actions"])
    holds = [w["holdout_share"] for w in treat["weeks"]]
    explore = min(w["exploration_min"] for w in treat["weeks"])
    top = max(w["psi"] for w in treat["weeks"])
    pooled = treat["pooled_mix"]
    thin = _thin(ctx)
    extreme = overlap.get("extreme", 0.95)
    ok = top <= limit and all(abs(h - holdout) <= tolerance for h in holds) and explore >= planned / 2
    bullets = [f"The policy gives {'the same' if top <= limit else 'a different'} coupon mix every week as in the "
               "online test: about " + ", ".join(f"{pct(v, 0)} {name.lower()}" for name, v in zip(actions, pooled, strict=True))
               + f" (PSI {top:.4f} or less).",
               f"The holdout keeps {'its' if all(abs(h - holdout) <= tolerance for h in holds) else 'not its'} "
               f"{holdout:.0%} share ({min(holds):.1%} to {max(holds):.1%}), and every exploration arm keeps at least "
               f"{explore:.1%} of the exploration group (plan {planned:.0%})."]
    if "treated_above" in overlap:
        bullets.append(f"Coupon users have {'similar' if overlap['treated_above'] <= cfg.get('max_extreme_share', 0.05) else 'few similar'} "
                       f"control users: {pct(overlap['treated_above'], 2)} of them have an estimated chance of being "
                       f"served a coupon above {extreme:g}.")
    if thin:
        bullets.append(f"{len(thin)} small strata ({_names(thin)}) have fewer than {spec['min_arm_n']} explored users "
                       f"for at least one coupon after {len(checks['weeks'])} weeks, too few to read their effects.")
    doc.review("PASS" if ok and not thin else "FLAG",
               "Treatment · " + ("coupons go out as planned" if ok else "coupons do not go out as planned")
               + (f"; {len(thin)} strata have thin random samples" if thin else ""), bullets)
    doc.section("1 · Propensity distribution check", "Does the policy still give each coupon to the same share of users "
                "as it did in the online test? A change means the inputs or the policy have changed.")
    doc.math(r"\text{PSI}_{\text{week}} = \sum_{a} (p_a - q_a)\,\ln\frac{p_a}{q_a}")
    base = treat["baseline_mix"]
    doc.text("- p_a: share of serving users given action a in that week.\n"
             f"- q_a (the baseline): the same share in the online test's candidate arm. That arm is the online test's "
             f"users with `treatment_uplift` = 1 (assigned {day(checks['online_assigned'])}; {treat['baseline_users']:,} "
             "users), whose coupon was chosen by the same policy that now serves. Shares: "
             + ", ".join(f"{pct(v)} {name.lower()}" for name, v in zip(actions, base, strict=True)) + ".\n"
             f"- Limits: below {limit:g} no real change; above it, check the policy.")
    doc.figure("coupon_mix", charts.coupon_mix(base, treat["weeks"], actions), "Weekly coupon shares of the serving policy",
               "Share of serving users given each coupon, per week, against the online test's candidate arm.")
    rows = [{"Week": "Online test (baseline)", **{name: pct(v) for name, v in zip(actions, base, strict=True)},
             "Coupon-mix PSI vs online test": "—", "Holdout share": f"{holdout:.1%} (plan)",
             "Smallest exploration arm": f"{planned:.1%} (plan)", "Check": "—"}]
    for w in treat["weeks"]:
        good = w["psi"] <= limit and abs(w["holdout_share"] - holdout) <= tolerance and w["exploration_min"] >= planned / 2
        rows.append({"Week": w["week"], **{name: pct(v) for name, v in zip(actions, w["mix"], strict=True)},
                     "Coupon-mix PSI vs online test": f"{w['psi']:.4f}", "Holdout share": pct(w["holdout_share"], 2),
                     "Smallest exploration arm": pct(w["exploration_min"]), "Check": PASS if good else FLAG})
    doc.table(rows)
    doc.text(f"Check: ✓ Pass when the PSI is at most {limit:g}, the holdout share is within {holdout:.0%} ± "
             f"{tolerance * 100:g} pp, and every exploration arm keeps at least half its planned {planned:.0%}.")
    doc.section("2 · Overlap check", "Do users of the same type appear in both groups, treated (served a coupon by the "
                "policy) and control (no coupon at random: the holdout plus exploration users drawn for no coupon)? "
                "Without similar control users, the effect for those treated users cannot be measured.")
    doc.text(f"**By stratum.** Users over the {len(checks['weeks'])} weeks. The explored columns count users given each "
             "coupon at random. The effect of each coupon in a stratum is read from these random users (Effect tab).")
    rows = []
    for s in overlap["strata"]:
        low = min(s["explored"]) < spec["min_arm_n"]
        rows.append({"Stratum (coupon threshold, lifecycle)": stratum_name(s["stratum"]), "Users": f"{s['users']:,}",
                     "Served a coupon": f"{s['served_coupon']:,}",
                     "Random no coupon (holdout + exploration)": f"{s['random_control']:,}",
                     **{f"Explored: {actions[a]}": f"{n:,}" for a, n in enumerate(s["explored"], start=1)},
                     "Check": f"{WATCH}: fewer than {spec['min_arm_n']} explored users" if low else PASS})
    doc.table(rows)
    doc.text(f"Check: ✓ Pass when every explored cell has at least {spec['min_arm_n']} users (the plan's minimum per arm).")
    if "auc" in overlap:
        doc.text(f"**Propensity overlap.** A gradient-boosting model estimates each user's chance of being served a coupon "
                 f"from the {len(spec['features'])} model features. The two groups are weighted equally, so 0.5 means the "
                 "features say nothing, and each user is scored by a model that did not see that user (5-fold). The "
                 f"groups are told apart {'well' if overlap['auc'] >= 0.7 else 'poorly'} (AUC {overlap['auc']:.2f}), "
                 "as expected: the policy chooses users by their features. What matters is the right end of the chart. "
                 f"A coupon user scored above {extreme:g} has almost no similar control users.")
        doc.figure("propensity_overlap", charts.propensity_overlap(overlap["hist"], extreme), "Propensity overlap",
                   "Distribution of the out-of-fold score for users served a coupon and random no-coupon users.")
        cap = cfg.get("max_extreme_share", 0.05)
        doc.table([{"Measure": "Coupon users (served by the policy) / random no-coupon users",
                    "Value": f"{overlap['treated']:,} / {overlap['control']:,}", "Check": "—"},
                   {"Measure": f"Coupon users scored above {extreme:g}",
                    "Value": f"{pct(overlap['treated_above'], 2)} ({overlap['treated_above_users']:,} users)",
                    "Check": f"{PASS if overlap['treated_above'] <= cap else WATCH} (limit {cap:.0%})"},
                   {"Measure": f"Random no-coupon users scored below {1 - extreme:.2f}", "Value": pct(overlap["control_below"]),
                    "Check": "— (users the policy never treats; no effect on the check)"}])


# Tab Effect -------------------------------------------------------------------------------------

def effect_tab(doc: Doc, ctx: Context) -> None:
    checks, actions = _checks(ctx), _actions(ctx)
    effect = checks["effect"]
    level = effect["level"]
    arms = effect["arms"]
    moved = [a for a in arms if excludes_zero(a["change"])]
    cells = _flagged_cells(checks)
    level_moved = excludes_zero(level["diff"])
    bullets = [f"The no-coupon reorder rate is {'not ' if level_moved else ''}the same as in the first coupon experiment "
               f"({pct(level['monitor'], 2)} against {pct(level['first'], 2)}, change {ci(level['diff'], unit='pp')})."]
    bullets.append("No coupon arm's effect changed: every change interval includes zero." if not moved else
                   "Changed: " + ", ".join(f"{actions[a['arm']]} ({ci(a['change'], unit='pp')})" for a in moved) + ".")
    for s, c in cells:
        bullets.append(f"Segment cell changed after adjustment for many comparisons: the {actions[c['arm']]} for "
                       f"{stratum_name(s['stratum'])} users went from {signed(100 * c['first']['effect'], 1)} pp to "
                       f"{signed(100 * c['monitor']['effect'], 1)} pp (change {ci(c['change'], digits=1, unit='pp')}), "
                       f"read from {c['monitor']['n_a']:,} explored users. Review it; act if it repeats in the next weeks.")
    doc.review("PASS" if not moved and not cells and not level_moved else "FLAG",
               "Effect · " + ("coupon effects unchanged overall" if not moved else "coupon effects changed")
               + (f"; {len(cells)} segment cell(s) moved" if cells else ""), [b.replace("$", "\\$") for b in bullets])
    treatment = ctx.record["stages"].get("Treatment", {})
    start = treatment.get("assigned_time", "")
    end = (pd.Timestamp(start) + pd.Timedelta(hours=treatment.get("campaign_window_h", 168)) - pd.Timedelta(seconds=1))
    primary = next((o["name"] for o in ctx.spec.get("online", {}).get("outcomes", []) if o.get("category") == "Primary"),
                   ctx.spec.get("primary_column", "primary outcome"))
    doc.text(f"Has the effect of a coupon on the primary outcome (`{primary}`) changed since the model was "
             "trained? Both reads use random assignment:\n\n"
             f"- **First coupon experiment** ({day(start)} to {end:%Y-%m-%d}, {checks['first_users']:,} users): each "
             "coupon at random. This is the data the model learned from.\n"
             "- **Monitoring weeks:** exploration users (each coupon at random with known probabilities) and the "
             "holdout (no coupon at random). Users served by the policy are not used, because the policy chooses them "
             "by their features.")
    doc.section("1 · Overall check, per coupon arm")
    doc.figure("arm_effects", charts.arm_effects(arms, actions), "Coupon effect per arm",
               "Coupon − no coupon on the primary outcome, first experiment and monitoring weeks, 95% intervals.")
    rows = [{"Read": "No-coupon rate (level)", "First coupon experiment": pct(level["first"], 2),
             "Monitoring weeks": pct(level["monitor"], 2), "Change [adjusted 95% CI]": ci(level["diff"], unit="pp"),
             "Model's predicted effect (first → monitoring users)": "—", "Check": FLAG if level_moved else PASS}]
    for a in arms:
        rows.append({"Read": f"{actions[a['arm']]} − no coupon", "First coupon experiment": ci(a["first"], unit="pp"),
                     "Monitoring weeks": ci(a["monitor"], unit="pp"), "Change [adjusted 95% CI]": ci(a["change"], unit="pp"),
                     "Model's predicted effect (first → monitoring users)":
                         f"{signed(100 * a['pred_first'])} → {signed(100 * a['pred_monitor'])} pp",
                     "Check": FLAG if excludes_zero(a["change"]) else PASS})
    doc.table(rows)
    first, mon = effect["first_users"], effect["monitor_users"]
    level_pct = 1 - 0.05 / len(arms)
    doc.text(f"- Users: first experiment {first['coupon']:,} with a coupon and {first['control']:,} without; monitoring "
             f"{mon['coupon']:,} with a coupon and {mon['control']:,} without.\n"
             f"- Change = monitoring effect − first-experiment effect. Its interval is adjusted for the {len(arms)} arms "
             f"(Bonferroni, {level_pct:.1%}). Check: ✓ Pass when the change interval includes zero.")
    doc.section("2 · Segment check, within each arm",
                "Has the effect changed within a stratum (the conditional average treatment effect, CATE)? Strata are "
                f"the {len(checks['strata'])} groups defined in the first experiment: coupon threshold × lifecycle. Each "
                "cell: first-experiment effect → monitoring effect (change), in pp. Bold: the change interval excludes "
                f"zero after adjustment for {effect['cells']} comparisons (Bonferroni, z = {effect['z_seg']:.2f}).")
    doc.figure("segment_changes", charts.segment_changes(effect["segments"], actions, effect["cells"]),
               "Change in coupon effect per stratum",
               "Monitoring − first-experiment effect per stratum and coupon, with Bonferroni-adjusted intervals.")
    rows = []
    for s in effect["segments"]:
        row, hit = {"Stratum (coupon threshold, lifecycle)": stratum_name(s["stratum"])}, False
        for c in s["cells"]:
            if not c["change"]:
                row[actions[c["arm"]]] = "—"
                continue
            text = (f"{signed(100 * c['first']['effect'], 1)} → {signed(100 * c['monitor']['effect'], 1)} "
                    f"({signed(100 * c['change']['effect'], 1)})")
            flagged = excludes_zero(c["change"])
            hit |= flagged
            row[actions[c["arm"]]] = f"**{text}**" if flagged else text
        row["Check"] = FLAG if hit else PASS
        rows.append(row)
    doc.table(rows)
    for s, c in cells:
        doc.text(f"**The flagged cell.** {stratum_name(s['stratum'])} users, {actions[c['arm']]}: change "
                 f"{ci(c['change'], digits=1, unit='pp')}. The read rests on {c['monitor']['n_a']:,} explored users "
                 f"against {c['monitor']['n_b']:,} controls. The model predicts {signed(100 * (c['pred_monitor'] or 0), 1)} "
                 "pp for these users. Send this cell to human review (Out-of-distribution response, step 4).")


# Tab Policy -------------------------------------------------------------------------------------

UNITS = {"average_profit_per_user": ("$", 1, 3), "manual_support_ticket_volume": ("per 1,000", 1, 2)}


def _target_cell(stat: dict | None, name: str) -> str:
    unit, scale, digits = UNITS.get(name, ("pp", 100, 2))
    if unit == "$":
        return money_ci(stat, digits)
    return ci(stat, scale, digits, "pp" if unit == "pp" else "")


def policy_tab(doc: Doc, ctx: Context) -> None:
    checks, spec, cfg = _checks(ctx), ctx.spec, _thresholds(ctx)
    policy, new = checks["policy"], checks["new_user_overlap"]
    targets = policy["targets"]
    extra = policy["extra"]
    harmed = [t["name"] for t in targets if t["change"] and harmful(t["change"], t["better"])]
    primary = _target(checks, "order_and_reorder_rate_30d")
    sparse = _sparse(ctx)
    mixes = checks["segment_mix"]
    top_mix = max((m["psi"] for m in mixes), default=0.0)
    top_change = max((m["max_abs_change"] for m in mixes), default=0.0)
    # Cost per extra outcome divides by a lift: unstable when either lift interval (online test, monitoring) reaches 0.
    unstable = not primary or any(not lift or lift["lower"] <= 0 for lift in (primary["monitor"], primary["online"]))
    bullets = [("Every target variable of the online test is in line with it." if not harmed else
                "Worse than in the online test: " + ", ".join(f"`{n}`" for n in harmed) + ".")
               + (f" Primary lift {signed(100 * primary['monitor']['effect'])} pp against the holdout (online test "
                  f"{signed(100 * primary['online']['effect'])} pp)." if primary and primary["monitor"] else "")]
    cost = extra["monitor"]["coupon_cost"], extra["online"]["coupon_cost"]
    if all(cost):
        bullets.append(f"Coupon cost per user: ${cost[0]['a']:.3f} against ${cost[1]['a']:.3f} in the online test.")
    cpio = extra["monitor"]["cpio"], extra["online"]["cpio"]
    if unstable and all(cpio):
        bullets.append(f"Cost per extra primary outcome cannot be read yet: ${cpio[0]['effect']:.2f} against "
                       f"${cpio[1]['effect']:.2f} in the online test, but a primary lift interval includes zero, so both ratios are "
                       "unstable.")
    bullets.append(f"Each stratum gets {'the same' if top_mix <= cfg.get('max_mix_psi', 0.1) else 'a different'} coupon "
                   f"mix as in the online test (largest change {100 * top_change:.1f} pp, PSI {top_mix:.4f} or less).")
    auc = max(new["domain_auc_logistic"], new["domain_auc_boosting"])
    bullets.append(f"Monitoring users {'overlap' if auc <= cfg.get('max_domain_auc', 0.6) else 'do not overlap'} training "
                   f"users (domain classifier AUC {auc:.2f})."
                   + "".join(f" In {stratum_name(s['stratum'])}, {pct(s['served_coupon_sparse'])} of coupon users sit in "
                             f"sparse areas of the training data (limit {cfg.get('max_sparse_share', 0.05):.0%})."
                             for s in sparse))
    doc.review("PASS" if not harmed and not unstable and not sparse else "FLAG",
               "Policy · " + ("value and guardrails match the online test" if not harmed else "a target variable got worse")
               + (f"; {_items(int(unstable) + len(sparse))}" if unstable or sparse else ""),
               [b.replace("$", "\\$") for b in bullets])
    plan = ctx.spec.get("follow_up_plan") or ""
    link = f"[{plan}]({plan_link(plan)})" if plan else "the plan"
    weeks60 = policy["weeks_post60"]
    doc.section("1 · Target variables")
    doc.text(f"These are the outcomes and guardrails defined for the online test in {link} (stage 8, section 3). The "
             "policy should still beat no coupon by about as much as it did in the test. Both columns compare policy "
             "users with the no-coupon holdout in the same period:\n\n"
             f"- **Online test:** candidate arm against the holdout (users assigned {day(checks['online_assigned'])}).\n"
             f"- **Monitoring:** serving users against the holdout ({len(checks['weeks'])} weekly cohorts).")
    primary_day = next((o["end_hours"] for o in spec["online"]["outcomes"] if o["name"] == "order_and_reorder_rate_30d"),
                       spec["primary_hours"]) / 24
    doc.text(f"Windows: primary outcome to day {primary_day:g}. Cancellation, refund and support tickets on days 0–7. "
             f"Contribution per user on days 0–{primary_day:g}: platform revenue − variable order cost − coupon cost. "
             "Days 31–60 order rate: "
             + (f"week {weeks60[0]} cohort only, the only cohort mature on {day(checks['read_at'])}." if len(weeks60) == 1
                else f"cohorts mature on {day(checks['read_at'])} ({len(weeks60)})." if weeks60 else "no cohort is mature yet."))
    doc.figure("target_variables", charts.target_variables(targets), "Policy target variables",
               "Policy − no-coupon holdout in the online test and in the monitoring weeks, 95% intervals.")
    rows = []
    for t in targets:
        name = t["name"]
        shown = f"`{name}`" + {"average_profit_per_user": f" (days 0–{primary_day:g})",
                               "manual_support_ticket_volume": " (per 1,000 users)"}.get(name, "")
        if not t["monitor"]:
            later = _post90(ctx) if name.endswith("31_90d") else None
            rows.append({"Variable": shown, "Category": t["category"],
                         "Online test: candidate − holdout": _target_cell(t["online"], name),
                         "Monitoring: serving − holdout": f"Pending: first cohort matures {later}" if later else "Pending",
                         "Change [95% CI]": "—", "Check": "Pending"})
            continue
        monitor = _target_cell(t["monitor"], name) + (f" (week {weeks60[0]} cohort)" if name.endswith("31_60d")
                                                     and len(weeks60) == 1 else "")
        rows.append({"Variable": shown, "Category": t["category"],
                     "Online test: candidate − holdout": _target_cell(t["online"], name),
                     "Monitoring: serving − holdout": monitor, "Change [95% CI]": _target_cell(t["change"], name),
                     "Check": FLAG if harmful(t["change"], t["better"]) else PASS})
    change = extra["change"]
    rows.append({"Variable": "Coupon cost per user", "Category": "Cost",
                 "Online test: candidate − holdout": money_ci(extra["online"]["coupon_cost"]),
                 "Monitoring: serving − holdout": money_ci(extra["monitor"]["coupon_cost"]),
                 "Change [95% CI]": money_ci(change["coupon_cost"]),
                 "Check": FLAG if harmful(change["coupon_cost"], "lower") else PASS})
    rows.append({"Variable": "Net incremental ROI", "Category": "Value",
                 "Online test: candidate − holdout": ci(extra["online"]["iroi"], 1),
                 "Monitoring: serving − holdout": ci(extra["monitor"]["iroi"], 1),
                 "Change [95% CI]": ci(change["iroi"], 1),
                 "Check": FLAG if harmful(change["iroi"], "higher") else PASS})
    rows.append({"Variable": "Cost per incremental primary outcome", "Category": "Cost",
                 "Online test: candidate − holdout": money_ci(extra["online"]["cpio"], 2),
                 "Monitoring: serving − holdout": money_ci(extra["monitor"]["cpio"], 2),
                 "Change [95% CI]": money_ci(change["cpio"], 2),
                 "Check": f"{WATCH}: not stable, a primary lift interval includes zero" if unstable else
                 FLAG if harmful(change["cpio"], "lower") else PASS})
    doc.table(rows)
    doc.text("- **Net incremental ROI** = extra contribution per user ÷ extra coupon cost per user, both policy − "
             "holdout. Contribution already subtracts the coupon cost, so +2 means \\$2 of net value for each \\$1 of "
             "coupons.\n"
             "- **Cost per incremental primary outcome** = extra coupon cost per user ÷ extra primary outcome per user: "
             "what one additional ordering-and-reordering user costs in coupons.\n"
             "- Check: ✓ Pass unless the change interval lies wholly on the harmful side (lower for outcomes, profit and "
             "ROI; higher for cancellations, refunds, tickets and cost).", raw=True)
    doc.section("2 · Segment check: coupon mix per stratum",
                "In each stratum, does the policy give each coupon to about the same share of users as in the online "
                "test? The baseline is the candidate arm of the online test, the last experiment in which this policy "
                "chose the coupons. The first coupon experiment is not a useful baseline here: it gave each coupon at "
                "random in every stratum, so any policy differs from it by design. Shares are in % of the stratum's "
                "serving users. PSI uses the formula in the Treatment tab, per stratum.")
    actions = _actions(ctx)
    short = " / ".join(["no", *(a.split(" ")[0] for a in actions[1:])])
    limit = cfg.get("max_mix_psi", 0.1)
    doc.table([{"Stratum (coupon threshold, lifecycle)": stratum_name(m["stratum"]),
                f"Online test: {short}": " / ".join(f"{100 * v:.1f}" for v in m["online"]),
                f"Monitoring: {short}": " / ".join(f"{100 * v:.1f}" for v in m["monitor"]),
                "Largest change": f"{100 * m['max_abs_change']:.1f} pp", "PSI": f"{m['psi']:.4f}",
                "Check": PASS if m["psi"] <= limit else WATCH} for m in mixes])
    if mixes:
        big = max(mixes, key=lambda m: m["max_abs_change"])
        doc.text(f"Check: ✓ Pass when the stratum's PSI is at most {limit:g}. The largest change is in "
                 f"{stratum_name(big['stratum'])}, on {big['n_online']:,} online-test and {big['n_monitor']:,} monitoring "
                 "users.")
    doc.section("3 · Overlap check for new users", "Do the monitoring users fall into areas where the training data has "
                "few or no users? There, the model's predictions are guesses. Three diagnostics:")
    sparse_cap, auc_cap = cfg.get("max_sparse_share", 0.05), cfg.get("max_domain_auc", 0.6)
    weekly = list(new["weekly_sparse"].values())
    doc.table([
        {"Diagnostic": "Outside the training range", "How it works": "Any feature below the lowest or above the highest "
         "training value", "Result": f"{pct(new['outside_share'], 3)} ({new['outside_users']:,} of {new['users']:,} users)",
         "Check": f"{PASS if new['outside_share'] <= spec['max_ood'] else FLAG} (limit {spec['max_ood']:.0%})"},
        {"Diagnostic": "In a sparse area", "How it works": "Each feature is turned into its training percentile (0 to 1). "
         f"For each user, take the distance to the {new['k']}th nearest training user. A user is in a sparse area when "
         f"that distance is larger than for {new['threshold_quantile']:.0%} of training users, so about "
         f"{1 - new['threshold_quantile']:.0%} is expected",
         "Result": f"{pct(new['sparse_share'], 2)} (weekly {pct(min(weekly), 2)} to {pct(max(weekly), 2)})",
         "Check": f"{PASS if new['sparse_share'] <= sparse_cap else WATCH} (limit {sparse_cap:.0%})"},
        {"Diagnostic": "Can a model tell the groups apart?", "How it works": "A classifier tries to separate training users "
         "from monitoring users; AUC 0.5 means it cannot (full overlap), 1.0 means no overlap",
         "Result": f"AUC {new['domain_auc_logistic']:.2f} (logistic regression), {new['domain_auc_boosting']:.2f} "
                   "(gradient boosting)",
         "Check": f"{PASS if auc <= auc_cap else WATCH} (limit {auc_cap:g})"}])
    doc.text("**By stratum:**")
    doc.table([{"Stratum (coupon threshold, lifecycle)": stratum_name(s["stratum"]), "Monitoring users": f"{s['users']:,}",
                "Outside training range": pct(s["outside"], 2), "In a sparse area": pct(s["sparse"]),
                "Served a coupon and in a sparse area": pct(s["served_coupon_sparse"]),
                "Check": WATCH if max(s["sparse"], s["served_coupon_sparse"] or 0) > sparse_cap else PASS}
               for s in new["strata"]])
    text = (f"Check: ✓ Pass when at most {sparse_cap:.0%} of a stratum's users, and of its coupon users, are in sparse "
            "areas.")
    for s in sparse:
        text += (f" In {stratum_name(s['stratum'])}, {s['served_coupon_sparse_users']:,} of {s['served_coupon']:,} coupon "
                 "users are there: the policy gives them coupons on predictions with little training data nearby.")
    doc.text(text)


# Tab Out-of-distribution response ---------------------------------------------------------------

def ood_tab(doc: Doc, ctx: Context) -> None:
    checks, spec, cfg = _checks(ctx), ctx.spec, _thresholds(ctx)
    new, extreme, _effect = checks["new_user_overlap"], checks["extreme_effect"], checks["effect"]
    sparse, thin, cells = _sparse(ctx), _thin(ctx), _flagged_cells(checks)
    actions = _actions(ctx)
    online_outside = ctx.record.get("online", {}).get("resource_caps", {}).get("Candidate", {}).get("control_due_to_support")
    sparse_users = sum(s["served_coupon_sparse_users"] for s in sparse)
    served = extreme.get("served", 0)
    fallback = new["outside_share"] > spec["max_ood"] or new["sparse_share"] > cfg.get("max_sparse_share", 0.05)
    harm = any(a["status"] == "alert" for a in checks["alerts"])
    bullets = []
    if sparse:
        bullets.append(f"Step 1 (restrict): would remove {sparse_users:,} coupon users in {_names(sparse)}, who sit in "
                       "sparse areas.")
    if thin:
        bullets.append(f"Step 3 (exploration): raise exploration for {len(thin)} small strata, which have fewer than "
                       f"{spec['min_arm_n']} explored users per coupon.")
    if extreme.get("above") or cells:
        bullets.append(f"Step 4 (human review): review {extreme.get('above', 0):,} users "
                       f"({pct(extreme.get('share_above', 0), 2)} of coupon users) whose predicted effect is extreme"
                       + "".join(f", and the {stratum_name(s['stratum'])} {actions[c['arm']]} cell" for s, c in cells)
                       + ".")
    title = ("Out-of-distribution response · " + ("fall back to the default policy" if fallback or harm else
             "not triggered for the whole population") + (f"; {len(bullets)} steps apply to small groups" if bullets else ""))
    doc.review("FAIL" if fallback or harm else "PASS",
               title, [b.replace("$", "\\$") for b in bullets] or ["No step is triggered."])
    doc.text("What to do when monitoring finds users unlike the training data (out of distribution). The four steps go "
             "from narrow to broad. Each has a trigger, and each trigger comes from a check on this page.")
    incumbent = ctx.record.get("online", {}).get("design", {})
    restrict_now = ("Users outside the range already get no coupon"
                    + (f" ({online_outside:,} users in the online test, {new['outside_users']:,} in monitoring)"
                       if online_outside is not None else f" ({new['outside_users']:,} in monitoring)") + ". "
                    + (f"Not yet applied to sparse areas: it would cover {sparse_users:,} coupon users in {_names(sparse)}"
                       if sparse else "No stratum has many coupon users in sparse areas"))
    review_now = (f"{'Applies' if extreme.get('above') else 'Not triggered'}: {extreme.get('above', 0):,} of {served:,} "
                  f"coupon users ({pct(extreme.get('share_above', 0), 2)}) are above {100 * extreme['cap']:.1f} pp"
                  + (f" (highest {100 * extreme['max_chosen']:.1f} pp), {extreme['above_top_coupon']:,} of them with the "
                     f"{actions[-1]}" if extreme.get("above") else "")
                  + "".join(f". And the {stratum_name(s['stratum'])} {actions[c['arm']]} cell from the Effect tab"
                            for s, c in cells))
    doc.table([
        {"Step": "1 · Restrict the population", "What it does": "Do not use the uplift policy for out-of-distribution "
         "users. They get the default policy (step 2); everyone else keeps the uplift policy",
         "Trigger": "A user is outside the training range or in a sparse area (Policy tab, section 3)", "Now": restrict_now},
        {"Step": "2 · Fall back to the default policy", "What it does": "Go back to the safe baseline for a stratum or "
         f"for everyone: the incumbent policy (risk ranking, {incumbent.get('incumbent_action', 'the incumbent coupon')} "
         f"for the top {spec['coverage']:.0%}), or no coupon",
         "Trigger": f"More than {spec['max_ood']:.0%} of all users, or of a stratum's users, are out of distribution; "
                    "or a harm rule fires (Alert log)",
         "Now": ("Triggered" if fallback or harm else "Not triggered") + f": {pct(new['outside_share'], 3)} outside the "
                f"range, {pct(new['sparse_share'], 2)} in sparse areas, "
                + ("a harm rule fired" if harm else "no harm rule fired")},
        {"Step": "3 · Exploration bucket", "What it does": f"Keep giving random coupons to a share of users "
         f"({spec['online']['exploration_share']:.0%} now) to collect data on the new users, then retrain on it",
         "Trigger": f"Always on. Raise the share for a stratum where any coupon has fewer than {spec['min_arm_n']} explored "
                    "users, or where out-of-distribution users gather",
         "Now": (f"Applies: {_names(thin)} have fewer than {spec['min_arm_n']} explored users for at least one coupon "
                 "(Treatment tab). Raise their exploration share, or read them over more weeks") if thin else
                "Not triggered: every stratum has enough explored users"},
        {"Step": "4 · Human-in-the-loop guardrail", "What it does": "A person reviews extreme actions before they run: a "
         "coupon chosen because the model predicts a very high effect for a user (conditional average treatment effect, "
         "CATE) is capped at the default action until reviewed",
         "Trigger": f"The predicted effect of the chosen coupon is above the {extreme.get('quantile', 0.99):.0%} "
                    f"percentile of training users' best predicted effect ({100 * extreme['cap']:.1f} pp); or a "
                    "segment effect changed (Effect tab)", "Now": review_now}])


# Tab Alert log and promotion gate ---------------------------------------------------------------

STATUS = {"ok": "✓ OK", "watch": "⚠ Watch", "alert": "✗ Alert"}


def alert_tab(doc: Doc, ctx: Context) -> None:
    checks, spec = _checks(ctx), ctx.spec
    alerts = checks["alerts"]
    fired = [a for a in alerts if a["status"] == "alert"]
    watch = [a for a in alerts if a["status"] == "watch"]
    gate_rows = ctx.record.get("promotion_gates") or []
    failed = [g for g in gate_rows if not g["passed"]]
    bullets = [("None of the rollback rules fired: cumulative lift against the holdout and the long-window outcome are "
                "above their margins." if not fired else "Fired: " + "; ".join(a["monitor"] for a in fired) + ".")]
    if watch:
        bullets.append("Watch items: " + "; ".join(a["monitor"].lower() for a in watch) + ".")
    if gate_rows:
        bullets.append(f"Promotion gate: {len(failed)} of {len(gate_rows)} conditions not met"
                       + (" (" + ", ".join(g["gate"].split(". ", 1)[-1].lower() for g in failed) + ")" if failed else "")
                       + ". A simulated round is never promoted to serving.")
    doc.review("FAIL" if fired else "FLAG" if watch or failed else "PASS",
               "Alerts · " + (f"{len(fired)} alert(s) fired" if fired else "no rollback alert")
               + (f"; {len(watch)} watch items" if watch else ""), bullets)
    doc.section("Alert log")
    doc.table([{"Tab": a["tab"], "Monitor": a["monitor"], "Threshold": a["threshold"], "This round": a["value"],
                "Status": STATUS[a["status"]], "Action when it fires": a["action"]} for a in alerts])
    weeks = spec.get("monitoring_weeks", len(checks["weeks"]))
    doc.text(f"Cumulative rules use intervals adjusted for {weeks} weekly looks ({1 - 0.05 / weeks:.1%}).")
    doc.section("Promotion gate")
    gates(doc, ctx.record)
