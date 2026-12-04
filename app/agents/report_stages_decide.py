"""Report · stage 10, Record: what a later round needs to trace this one back (9: report_stages_monitor.py).

Layout (work/web_report_markdown_20261128/run003/10_record.md): a decision box, then two tabs. "1 Stage summary"
gives 2 to 5 bullets per stage from that stage's values in round.json (stages 8 and 9 reuse the bullets of
their own review boxes). "2 Round record" holds the round's identity, dates, versions, key settings and the
files to download, including five zips of grouped files (app/agents/report_bundles.py).
"""

from __future__ import annotations

import re

import pandas as pd

from app.agents import report_stages_monitor as monitor_page
from app.agents import report_stages_online as online_page
from app.agents.estimate_baseline import MODELS as MODEL_NAMES
from app.agents.report_bundles import BUNDLES, members
from app.agents.report_fmt import label, pct
from app.agents.report_format import Doc, data_link, esc, stage_link
from app.agents.report_stages import Context
from app.agents.report_stages_online import interval, signed
from app.agents.report_stages_policy import SCENARIOS, recommendation_reason


def _time(text: str | None) -> str:
    return pd.Timestamp(text).strftime("%Y-%m-%d %H:%M") if text else "—"


def _day(text: str | None) -> str:
    return text[:10] if text else "—"


def _gates_met(record: dict) -> tuple[int, int]:
    rows = record.get("promotion_gates") or []
    return sum(r["passed"] for r in rows), len(rows)


def record_stage(doc: Doc, ctx: Context) -> None:
    record, fields = ctx.record, ctx.fields
    met, total = _gates_met(record)
    kind = "simulated round, never promoted to serving" if record["simulation"] else "observed round"
    doc.box(f"Round decision · {record['decision'].capitalize()} ({kind})",
            esc(f"Round `{fields['round_id']}` · release {fields['release_id']} · read {_day(record['read_at'])}."
                + (f" Promotion gate: {met} of {total} conditions met." if total else "")))
    doc.tab("1 Stage summary")
    stage_summary(doc, ctx)
    doc.tab("2 Round record")
    round_record(doc, ctx)


# Tab 1 · Stage summary --------------------------------------------------------------------------

def _review_bullets(builder, ctx: Context) -> list[str]:
    """The bullets of a stage's own review box, written by its builder into a scratch page."""
    scratch = Doc("scratch")
    builder(scratch, ctx)
    box = next((b for b in scratch.blocks if b.startswith("> [!")), "")
    return [line[4:] for line in box.split("\n") if line.startswith("> - ")]


def _etl(ctx: Context) -> list[str]:
    stage = ctx.record["stages"]["ETL"]
    snaps, contract = stage["snapshots"], stage["contracts"]["first"]
    source = "the simulator" if stage.get("source") == "simulated" else "the warehouse"
    out = [f"Built two user snapshots from {source}: {snaps['first']['rows']:,} users for the first experiment and "
           f"{snaps['online']['rows']:,} for the policy test."]
    flow = ctx.record["stages"].get("Treatment", {}).get("snapshot", {}).get("cohort_flow")
    if flow:
        excluded = sum(flow["excluded"].values())
        out.append(f"{flow['screened']:,} users screened, {excluded:,} excluded ("
                   + ", ".join(k[0].lower() + k[1:] for k in flow["excluded"]) + ").")
    out.append(f"Point-in-time contract {'passed' if contract['status'] == 'pass' else 'failed'}: "
               f"{contract['duplicate_users']} duplicate keys, {contract['late_or_invalid_feature_rows']} late feature "
               f"rows; feature version {contract['feature_version']}.")
    return out


def _treatment(ctx: Context) -> list[str]:
    stage, actions = ctx.record["stages"]["Treatment"], ctx.record["actions"]
    table = stage["arm_table"]
    holdout = next((r for r in table if r["group"] < 0), None)
    arms = [r for r in table if r["group"] >= 0]
    out = [f"{sum(r['assigned'] for r in table):,} users randomized on {_day(stage['assigned_time'])}: "
           + (f"{holdout['planned_share']:.0%} long-term holdout, then " if holdout else "")
           + f"{len(arms)} equal arms ({', '.join(a.lower() if i == 0 else a for i, a in enumerate(actions))})."]
    out.append("Primary outcome rate: " + ", ".join(f"{r['action'].lower() if r['group'] == 0 else r['action']} "
                                                    f"{pct(r['rate'], 2)}" for r in arms) + ".")
    comps = ctx.record.get("treatment", {}).get("comparisons", {})
    if comps:
        out.append("Adjusted lift vs no coupon: " + "; ".join(
            f"{actions[int(a)].split(' ')[0]} {interval(c['primary_cuped'], unit='pp')}" for a, c in comps.items()) + ".")
        worst = min(comps.items(), key=lambda kv: kv[1]["profit"]["effect"])
        profit = worst[1]["profit"]
        out.append(f"Net contribution against no coupon is lowest for the {actions[int(worst[0])]}: "
                   f"{interval(profit, 1, 2, '$/user')}.")
    return out


def _diagnose(ctx: Context) -> list[str]:
    stage = ctx.record["stages"]["Data diagnose"]
    review = stage["review"]
    passed = sum(c.get("passed", c.get("status") == "pass") for c in review["checks"])
    out = [f"{passed} of {len(review['checks'])} checks pass; "
           + ("proceed to estimation." if review["verdict"] == "proceed" else f"verdict: {review['verdict']}.")]
    smd = max(abs(v) for comp in stage["balance_smd"].values() for v in comp.values() if isinstance(v, (int, float)))
    mature = 1 - stage["pending_primary"] / max(1, sum(stage["allocation"]["counts"].values()))
    out.append(f"Sample ratio p = {stage['allocation']['srm_p']:.3f}; largest pre-treatment |SMD| = {smd:.3f}; "
               f"{mature:.0%} of primary outcomes mature at the read.")
    return out


def _estimate(ctx: Context) -> list[str]:
    stage = ctx.record["stages"]["Estimate"]
    base = stage["prediction_baseline"]
    test = next(m for m in base["metrics"] if m["model"] == base["selected"] and m["split"] == "test")
    top = base["top"]
    out = [f"Baseline (no-coupon) model: {MODEL_NAMES.get(base['selected'], base['selected'])}, test ROC AUC {test['auc']:.3f}. "
           f"Its top {top['share']:.0%} retain at {pct(top['observed'])} against {pct(top['rest_observed'])} for the "
           "rest."]
    models = stage["uplift_models"]
    names = [label(c["model"]) for c in models["candidates"]]
    close = [label(c["model"]) for c in models["candidates"] if c["validation"]["within_one_se"]]
    out.append(f"{len(names)} uplift models were fit ({', '.join(names)}). "
               + (f"{len(close)} of them are within one standard error of the lowest validation DR loss, so "
                  "validation data cannot tell those apart." if len(close) > 1 else
                  "One model has a clearly lower validation DR loss."))
    out.append(f"Model with the lowest validation DR loss: **{label(models['selected'])}**. Stage 7 picks the model "
               "the policy uses.")
    return out


def _evaluate(ctx: Context) -> list[str]:
    ev = ctx.record["evaluation"]
    models = {k: v for k, v in ev["models"].items() if v.get("qini_ci")}
    zero = [k for k, v in models.items() if v["qini_ci"]["lower"] <= 0 <= v["qini_ci"]["upper"]]
    out = [f"On {ev['test_rows']:,} held-out test users, "
           + ("no model ranks users by coupon effect better than chance: every Qini interval contains 0."
              if len(zero) == len(models) else
              f"{len(models) - len(zero)} of {len(models)} models rank users better than chance (Qini interval above 0).")]
    blp = [v["blp"] for v in ev["models"].values() if v.get("blp")]
    if blp:
        right = sum(b["lower"] <= 1 <= b["upper"] and b["lower"] > 0 for b in blp)
        out.append(f"BLP slopes run from {signed(min(b['slope'] for b in blp))} to "
                   f"{signed(max(b['slope'] for b in blp))} (1 = right size, 0 = no signal). "
                   + (f"{right} of {len(blp)} models have a slope interval that contains 1 and excludes 0."
                      if right else "No model's slope interval contains 1 and excludes 0, so the predicted effect "
                                    "sizes are not reliable."))
    return out


def _policy(ctx: Context) -> list[str]:
    stage, actions = ctx.record["stages"]["Policy"], ctx.record["actions"]
    out = ["Compared three policy kinds: fixed coverage (top k%), threshold on predicted effect, and best action by "
           "net value score."]
    model = ctx.record.get("candidate_policy", {}).get("model") or stage.get("selected")
    coverage = stage["fixed_coverage"].get(model)
    if coverage:
        out.append(f"Best coverage k* for {label(model)}: " + ", ".join(
            f"{actions[int(a)]} {v['best_coverage']:.0%}" for a, v in coverage.items()) + ".")
    check = stage.get("calibration_check")
    if check:
        out.append(f"Calibration check: {check['passed']} of {len(check['rows'])} model and coupon pairs pass "
                   f"({check['status'].lower()}).")
    return out


def _budget(ctx: Context) -> list[str]:
    stage = ctx.record["stages"]["Budget optimize"]
    scenario, model = stage["recommended"], stage["chosen"][stage["recommended"]]
    item = stage["models"][model][scenario]
    seen = item["observed"]
    out = [f"Recommended strategy: **{dict(SCENARIOS)[scenario]}** with model **{label(model)}**, greedy allocation: "
           + (f"{item['test_plan']['users_with_coupon']:,} of {item['test_plan']['eligible']:,} held-out test users "
              "get a coupon." if "test_plan" in item else f"{item['users_with_coupon']:,} of {stage['users']:,} users "
              "get a coupon.")]
    out.append(f"Offline estimate against no coupon: {interval(seen['net_value'], 1, 3, '$/user')}"
               + (f"; net iROI {interval(seen['net_iroi'], 1, 2)}" if seen.get("net_iroi") else "") + ".")
    if stage.get("intervals_overlap"):
        out.append("Why: " + recommendation_reason(stage) + ".")
    return out


def _online(ctx: Context) -> list[str]:
    online = ctx.record["online"]
    design, shares = online.get("design", {}), online.get("planned_shares", {})
    out = [f"{design.get('users', 0):,} users from {_day(design.get('assigned_time'))}: "
           + ", ".join(f"{name.lower().replace('long-term ', '')} {shares[name]:.1%}".replace(".0%", "%")
                       for name in ("Candidate", "Incumbent", "Long-term holdout", "Exploration") if name in shares)
           + "."]
    out += _review_bullets(online_page.review, ctx)[1:4]
    out.append(f"Decision: **{online['decision'].capitalize()}**.")
    return out


def _monitor(ctx: Context) -> list[str]:
    if not ctx.record.get("monitoring", {}).get("checks"):
        return []
    met, total = _gates_met(ctx.record)
    bullets = [re.sub(r"\*\*(.+?)\*\* ?", "", b, count=1) if b.startswith("**To watch") else b
               for b in _review_bullets(monitor_page.review, ctx)]
    out = bullets[:4]
    if total:
        out.append(f"Promotion gate: {total - met} of {total} conditions not met.")
    return out


STAGES = ((1, "ETL", _etl), (2, "Treatment", _treatment), (3, "Data diagnose", _diagnose), (4, "Estimate", _estimate),
          (5, "Evaluate", _evaluate), (6, "Policy", _policy), (7, "Budget optimize", _budget),
          (8, "Online test", _online), (9, "Monitor", _monitor))


def stage_summary(doc: Doc, ctx: Context) -> None:
    for number, name, bullets in STAGES:
        doc.section(f"{number} · {name}")
        try:
            lines = bullets(ctx)
        except (KeyError, TypeError, ValueError, IndexError, StopIteration, AttributeError):
            lines = []
        if lines:
            doc.text("\n".join(f"- {line}" for line in lines))
        else:
            doc.text(f"No summary for this round. See [stage {number}]({stage_link(number)}).")


# Tab 2 · Round record ---------------------------------------------------------------------------

DESCRIPTIONS = {
    "report.md": "Round report: decision, stage results, promotion gate",
    "round.json": "Every value the stage pages show",
    "manifest.json": "IDs, versions and the SHA-256 hash of every file",
    "plan.yaml": "Experiment plan used for this round",
    "spec.json": "Resolved settings: arms, outcomes, features, seed",
    "runtime.json": "Python and package versions, code hashes",
    "model.joblib": "Every fitted model of the round (the policy uses one of them)",
    "candidate_policy.json": "The frozen candidate policy: model, strategy, coverage cap, budget",
    "heldout_policy_actions.parquet": "Candidate and incumbent action per held-out user",
}
BUNDLE_TEXT = {
    "stage_reports.zip": lambda n: f"{n[0]} … {n[-1]}",
    "first_experiment_data.zip": lambda n: ", ".join(_short(x, "first_") for x in n),
    "model_splits.zip": lambda n: ", ".join(x.removesuffix(".parquet") for x in n),
    "policy_test_data.zip": lambda n: ", ".join(_short(x, "online_") for x in n),
    "monitoring_weeks.zip": lambda n: _weeks(n),
}


def _short(name: str, prefix: str) -> str:
    return name.removesuffix(".parquet").removeprefix(prefix).replace("_", " ")


def _weeks(names: list[str]) -> str:
    weeks = sorted({int(re.match(r"week(\d+)_", n).group(1)) for n in names})
    per = len(names) // max(1, len(weeks))
    return f"week{weeks[0]} … week{weeks[-1]}: the same {per} tables per week"


def round_record(doc: Doc, ctx: Context) -> None:
    record, fields, spec = ctx.record, ctx.fields, ctx.spec
    doc.text("What a later round needs to trace this one back: which round it was, when it ran, which model, data and "
             "code produced the decision, and where the files are. When a later round changes the model or the data, "
             "compare its record with this one.")
    doc.section("Round identity")
    question = spec.get("summary", {}).get("question", "")
    doc.table([{"Item": k, "Value": v} for k, v in (
        ("Experiment", f"{fields['experiment_id']}" + (f": {question}" if question else "")),
        ("Round ID", fields["round_id"]), ("Release ID", fields["release_id"]),
        ("Parent release / rollback release", f"{fields['parent_release'] or 'none'} / {fields['rollback_release'] or 'none'}"),
        ("Data type", "Simulated users (" + spec.get("adapter", "").rsplit(":", 1)[-1] + ")" if record["simulation"]
         else "Observed users"),
        ("Random seed", spec.get("seed", "—")), ("Decision", record["decision"].capitalize()),
        ("Release gates passed", "Yes" if fields["gates_passed"] else "No"))])
    dates(doc, ctx)
    versions(doc, ctx)
    settings(doc, ctx)
    files(doc, ctx)


def dates(doc: Doc, ctx: Context) -> None:
    record = ctx.record
    treatment = record["stages"].get("Treatment", {})
    start = treatment.get("assigned_time")
    rows = []
    if start:
        t0 = pd.Timestamp(start)
        rows.append(("First experiment: campaign",
                     f"{t0:%Y-%m-%d %H:%M} to {t0 + pd.Timedelta(hours=treatment['campaign_window_h']):%Y-%m-%d %H:%M}"))
        mature = t0 + pd.Timedelta(hours=treatment["primary_window_h"] + treatment["label_lag_h"])
        rows.append(("First experiment: outcomes mature", f"{mature:%Y-%m-%d %H:%M}"))
    design = record.get("online", {}).get("design", {})
    if design:
        rows += [("Policy test: assigned", _time(design.get("assigned_time"))),
                 ("Policy test: early read", _time(design.get("early_read"))),
                 ("Policy test: final read", _time(design.get("final_read")))]
    snapshot = record["stages"].get("Record", {}).get("refreshed_snapshot")
    if snapshot:
        rows.append(("Refreshed snapshot for the next round", _time(snapshot["cutoff"])))
    checks = record.get("monitoring", {}).get("checks")
    if checks:
        cut = checks["cutoffs"]
        rows.append(("Monitoring weeks", f"{_day(cut[str(checks['weeks'][0])])} to {_day(cut[str(checks['weeks'][-1])])} "
                                         f"({len(checks['weeks'])} weeks)"))
    doc.section("Dates (UTC)")
    doc.table([{"Event": k, "Date": v} for k, v in rows])


def versions(doc: Doc, ctx: Context) -> None:
    record, fields = ctx.record, ctx.fields
    candidate = record.get("candidate_policy", {})
    version = (record.get("online", {}).get("model_version")
               or (record.get("monitoring", {}).get("weekly") or {}).get("model_version"))
    model = fields.get("policy_model") or fields.get("estimator")
    mlflow = fields.get("mlflow") or {}
    registered = (f"{mlflow['model_name']} version {mlflow['version']}" if mlflow.get("version") else
                  f"Not registered ({mlflow['error']})" if mlflow.get("error") else "Not registered (round not logged)")
    strategy = ("full budget" if candidate.get("strategy") == "full" else
                f"top-k, coverage cap {candidate['cap_share']:.1%}" if candidate else "—")
    doc.section("Versions")
    doc.table([{"Item": k, "Version": v} for k, v in (
        ("Experiment plan", f"{fields['plan_reference']}, {fields['plan_version']}"),
        ("Outcome definition", fields.get("outcome_version") or fields["plan_version"]),
        ("Feature contract", fields["feature_version"]),
        ("Policy model (stage 7)", f"{label(model)}" + (f", `{version}`" if version else "") if model else "—"),
        ("Policy strategy (stage 7)", strategy),
        ("MLflow registered model", registered),
        ("Budget optimizer", "Greedy, value per reserved cost" if "greedy" in fields["optimizer"] else fields["optimizer"]),
        ("Report format", fields["report_format"]),
        ("Python and packages", "runtime.json"))])


def settings(doc: Doc, ctx: Context) -> None:
    spec = ctx.spec
    online = ctx.record.get("online", {}).get("design", {})
    doc.section("Key settings (from the plan)", "A few of the plan's settings; the full list is in plan.yaml.")
    doc.table([{"Setting": k, "Value": v} for k, v in (
        ("First-experiment users", f"{spec['first_users']:,}"),
        ("Long-term holdout share", f"{spec['first_holdout_share']:.0%}"),
        ("Coupon arms", ", ".join(a["name"].replace(" coupon", "") if i else a["name"]
                                  for i, a in enumerate(spec["actions"]))),
        ("Primary outcome", spec["primary"]), ("Long-window guardrail", spec["long_outcome"]),
        ("Coverage cap in the plan", f"{spec['coverage']:.0%} of users (stage 7 sets the candidate's own cap)"),
        ("Budget per user", f"${spec['budget_per_user']:.2f}"),
        ("Policy-test users", f"{online['users']:,}" if online.get("users") else "—"))])


def files(doc: Doc, ctx: Context) -> None:
    results = {row["file"] for row in ctx.stored if row["kind"] == "Result"}
    results |= {"manifest.json", "10_record.md"}
    data = set(ctx.data_files)
    doc.section("Files to download", "Every file is listed with its SHA-256 hash in manifest.json, so a download can "
                "be checked.")
    rows, links = [], []
    for name, what in DESCRIPTIONS.items():
        if name in results:
            rows.append({"File": name, "What it holds": what})
            links.append((name, name))
    for bundle, (_, _, title) in BUNDLES.items():
        names = members(bundle, results, data)
        if names:
            rows.append({"File": f"{title} ({len(names)} files)", "What it holds": BUNDLE_TEXT[bundle](names)})
            links.append((bundle, bundle))
    if "refreshed_snapshot.parquet" in data:
        rows.append({"File": "refreshed_snapshot.parquet",
                     "What it holds": "User snapshot for the next round, with coupon history"})
        links.append(("refreshed_snapshot.parquet", data_link(ctx.release, "refreshed_snapshot.parquet")))
    doc.table(rows)
    for text, target in links:
        doc.download(text, target)
    doc.text(f"Results folder: `{ctx.shown('results')}`. Data folder: `{ctx.shown('data')}`.")
