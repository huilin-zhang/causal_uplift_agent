"""Report · the stage reports of a round, one builder per pipeline step.

Each builder writes the same sections, in the same order, as the stage page of the web app, because the
web app now draws these files and nothing else (docs/analysis_framework/report_files_plan.md). An
interactive control becomes an option group that holds every choice, so the file shows all of them.
Section numbers follow docs/analysis_framework/uplift_analysis_pipeline.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import altair as alt
import numpy as np
import pandas as pd

from app.agents.estimate_baseline import MODELS as MODEL_NAMES
from app.agents.report_charts import (
    RED,
    band_chart,
    finish,
    identity_scatter,
    roc_chart,
    uplift_matrix,
)
from app.agents.report_fmt import FEATURES, check, ci, label, money, num, pct, pp
from app.agents.report_format import Doc, data_link, esc_money, slug, stage_link


@dataclass
class Context:
    record: dict
    spec: dict                                     # spec.json of the round
    fields: dict                                   # manifest fields other than the file hashes
    data_files: set[str] = field(default_factory=set)
    stored: list[dict] = field(default_factory=list)  # stage 9: (file, kind, size, sha) of every other file

    @property
    def release(self) -> str:
        return self.record["release_id"]

    @property
    def experiment(self) -> str:
        return self.record["experiment_id"]

    @property
    def actions(self) -> list[str]:
        return self.record["actions"]

    def shown(self, kind: str, name: str = "") -> str:
        """A path inside the experiments folder, the same on every machine."""
        return f"{self.experiment}/{kind}/{self.release}" + (f"/{name}" if name else "")


# Stage 1 · ETL ---------------------------------------------------------------------------------

def etl(doc: Doc, ctx: Context) -> None:
    record = ctx.record
    data = record["stages"]["ETL"]
    simulated = data.get("source") == "simulated"
    doc.text("The ETL step builds the user snapshots the round reads. " +
             ("This is a simulated experiment, so the ETL step generates the users with the experiment's simulator."
              if simulated else "It extracts the source tables and transforms them into point-in-time features."))
    snapshots = data.get("snapshots", {})
    doc.metrics([("Source", "Simulated" if simulated else "Observed"),
                 ("First-experiment users", f"{snapshots.get('first', {}).get('rows', 0):,}"),
                 ("Policy-test users", f"{snapshots.get('online', {}).get('rows', 0):,}")])
    doc.table([{"Item": "Generator" if simulated else "Source", "Value": data.get("generator", "—")},
               {"Item": "Prepared by", "Value": "Airflow ETL task (staged data)" if data.get("staged")
                else "The round itself"}])
    if "snapshot" in record["stages"].get("Treatment", {}):
        doc.section("User snapshot")
        user_snapshot(doc, ctx)


def user_snapshot(doc: Doc, ctx: Context) -> None:
    data = ctx.record["stages"]["Treatment"]["snapshot"]
    doc.text("One row is one eligible user at the decision cutoff. Every feature uses only events that happened "
             "and arrived before that cutoff, so the snapshot shows what the system could know when it assigned coupons.")
    flow = data.get("cohort_flow")
    doc.metrics([("Screened users", f"{flow['screened']:,}" if flow else "—"),
                 ("Excluded", f"{sum(flow['excluded'].values()):,}" if flow else "—"),
                 ("Eligible snapshot", f"{data['rows']:,}"),
                 ("Duplicate keys", data["duplicate_users"]),
                 ("Late feature rows", data["late_or_invalid_feature_rows"])])
    doc.section("Snapshot record", "The decision time, the feature contract and where the file is stored.")
    file = data.get("file", "first_snapshot.parquet")
    times = lambda key, old: " to ".join(filter(None, (data.get(key) or data.get(old) or {}).values()))  # noqa: E731
    doc.table([{"Item": "Decision cutoff (UTC)", "Value": data["cutoff"]},
               {"Item": "Feature version", "Value": data["feature_version"]},
               {"Item": "Feature time (feature_time)", "Value": times("feature_time", "feature_at")},
               {"Item": "Availability time (available_time)", "Value": times("available_time", "available_at")},
               {"Item": "Hours between availability and cutoff",
                "Value": f"{data['hours_before_cutoff']['min']:.1f} to {data['hours_before_cutoff']['max']:.1f}"
                if "hours_before_cutoff" in data else "—"},
               {"Item": "Rule", "Value": "feature_time ≤ available_time ≤ cutoff < assignment"},
               {"Item": "Saved file", "Value": ctx.shown("data", file)}])
    if flow:
        doc.section("Cohort flow", "Upstream exclusions are simulated counts; excluded users are not modeled.")
        rows = [{"Step": "Screened restaurant users", "Users": flow["screened"]}]
        rows += [{"Step": f"Excluded · {reason}", "Users": -count} for reason, count in flow["excluded"].items()]
        rows.append({"Step": "Eligible snapshot", "Users": flow["eligible"]})
        doc.table(rows)
    if "sample_rows" in data:
        doc.section("User feature table (first 12 rows)",
                    "Each row carries its feature computation time and the time the values became available.")
        doc.table([{k: num(v) for k, v in row.items()} for row in data["sample_rows"]], "sample_rows")
        if file in ctx.data_files:
            doc.download("Download the full snapshot (Parquet)", data_link(ctx.release, file))
    if "summary" in data:
        doc.section("Summary statistics", "Feature distributions in the eligible snapshot.")
        stats = ("mean", "sd", "min", "p5", "p25", "p50", "p75", "p95", "max")
        rows = []
        for row in data["summary"]:
            out = {"feature": row["feature"], "description": FEATURES.get(row["feature"], "")}
            for key, value in row.items():
                if key == "feature":
                    continue
                out["missing" if key == "missing_share" else key] = (
                    pct(value, 2) if key == "missing_share" else f"{value:.2f}" if key in stats and value is not None
                    else num(value))
            rows.append(out)
        doc.table(rows, "summary")
    if data.get("categorical"):
        doc.section("Categorical features in the snapshot")
        total = data["rows"]
        field_names = {"prior_order_count_90d": "Prior 90-day order count"}
        doc.table([{"Field": field_names.get(name, name.replace("_", " ").capitalize()),
                    "Value": value, "Users": count, "Share": pct(count / total)}
                   for name, counts in data["categorical"].items() for value, count in counts.items()], "categorical")
        doc.caption(f"{len(data.get('strata', {}))} randomization strata (threshold band × lifecycle).")


# Stage 2 · Treatment ---------------------------------------------------------------------------

SNAPSHOT_NAMES = {"first": "First randomized experiment", "online": "Online uplift policy test cohort"}
STRATA_HEADING = f"{SNAPSHOT_NAMES['first']} · randomization strata"
STRATA_DEFINITIONS = (
    "- **New user:** no orders in the prior 90 days.\n"
    "- **Dormant user:** not a new user, with an average of 1.4 orders in the prior 90 days and 0 orders in the "
    "prior 28 days.\n"
    "- **Active user:** not a new or dormant user, with an average of 6 orders in the prior 90 days and a 45% "
    "chance for each 90-day order to fall in the prior 28 days.\n\n"
    "The threshold band is the user's rounded coupon qualification threshold, capped at $40 for reporting.")


def snapshots_and_strata(doc: Doc, ctx: Context) -> None:
    etl_data = ctx.record["stages"].get("ETL", {})
    snapshots, contracts = etl_data.get("snapshots", {}), etl_data.get("contracts", {})
    if not snapshots:
        return
    doc.section("Snapshots", "Each snapshot must pass the point-in-time contract before any later stage reads it.")
    doc.table([{"Snapshot": SNAPSHOT_NAMES.get(name, name), "Cutoff (UTC)": item["cutoff"][:16].replace("T", " "),
                **({"Cutoff (city time)": f'{item["cutoff_local"][:16].replace("T", " ")} {item["time_zone"]}'}
                   if "cutoff_local" in item else {}),
                "Users": item["rows"], "Contract": check(contracts.get(name, {}).get("status") == "pass"),
                "Duplicate keys": contracts.get(name, {}).get("duplicate_users", "—"),
                "Late feature rows": contracts.get(name, {}).get("late_or_invalid_feature_rows", "—"),
                "Saved file": ctx.shown("data", item["file"])} for name, item in snapshots.items()])
    status_names = {"active": "Active users", "dormant": "Dormant users", "new": "New users"}
    shown = False
    for snapshot_name in ("first", "online"):
        strata = contracts.get(snapshot_name, {}).get("strata", {})
        if not strata:
            continue
        rows = []
        for key, users in strata.items():
            threshold, separator, lifecycle = key.partition(":")
            if separator:
                rows.append({"Coupon threshold band": f"${threshold}",
                             "User status": status_names.get(lifecycle, lifecycle), "Users": users})
        rows.sort(key=lambda row: (int(row["Coupon threshold band"][1:]),
                                   {"Active users": 0, "Dormant users": 1, "New users": 2}.get(row["User status"], 3)))
        doc.section(f"{SNAPSHOT_NAMES[snapshot_name]} · randomization strata",
                    "Each row is a threshold-band and lifecycle segment used for stratified randomization.")
        doc.table(rows, f"strata_{snapshot_name}")
        shown = True
    if shown:
        doc.text("**Definitions**\n\n" + STRATA_DEFINITIONS)


def treatment(doc: Doc, ctx: Context) -> None:
    record, actions = ctx.record, ctx.actions
    stage = record["stages"]["Treatment"]
    doc.box("Treatment definition", esc_money(stage.get("definition", "")))
    doc.metrics([("Randomization unit", stage.get("unit", "user").capitalize()),
                 ("Assigned time (UTC)", (stage.get("assigned_time") or stage.get("assigned_at", ""))[:16].replace("T", " ")),
                 ("Campaign / primary window",
                  f"{stage.get('campaign_window_h', stage['primary_window_h'])} / {stage['primary_window_h']} h"),
                 ("Label lag", f"{stage.get('label_lag_h', 24)} h")])
    doc.section("Arms", "A 5% long-term holdout is drawn first; the four arms share the remaining 95% equally.")
    if "arm_table" in stage:
        doc.table([{"T": row["group"] if row["group"] >= 0 else "H", "Arm": row["action"],
                    "Planned share": pct(row["planned_share"]),
                    "Assigned": row["assigned"], "Coupon delivered": row["delivered"] if row["group"] > 0 else "—",
                    "Shown": row["shown"] if row["group"] > 0 else "—",
                    "Redeemed": row["redeemed"] if row["group"] > 0 else "—", "Mature outcomes": row["mature"],
                    "Primary outcome = 1": row["orderers"], "Primary outcome rate": pct(row["rate"], 2),
                    "Coupon cost / user": money(row["cost_per_user"], 3)} for row in stage["arm_table"]])
        doc.text("**Notes**\n\n"
                 "- **Primary outcome = 1** counts the users who completed a first order during the 7-day campaign "
                 "**and** completed a second order within 30 days of that first campaign order.\n"
                 "- **Primary outcome = 0** is every other mature user: no campaign order, or one order and no "
                 "second order in the window. These users are not missing. They are in Assigned and in Mature outcomes.\n"
                 "- **Primary outcome rate** = Primary outcome = 1 ÷ Mature outcomes.")
    snapshots_and_strata(doc, ctx)
    effects = record.get("treatment", {}).get("comparisons", {})
    if effects:
        doc.section("Effect of each coupon against no coupon (intention to treat)",
                    "Post-stratified difference (threshold band × lifecycle) with CUPED on orders_28d. Intervals are "
                    "Bonferroni-adjusted for three comparisons.")
        rows = []
        for arm, comp in effects.items():
            cuped = comp["primary_cuped"]
            rows.append({"Arm": actions[int(arm)], "Raw difference": pp(comp["raw_difference"]),
                         "Adjusted uplift (98.3% CI)": ci(cuped), "Adjusted p": f"{cuped['p_bonferroni']:.4f}",
                         "Extra coupon cost / user": ci(comp["cost"], 1, 3, "$"),
                         "Net contribution / user": ci(comp["profit"], 1, 3, "$"),
                         "Cost per extra ordering user": money(comp["incremental_user_cost"])})
        doc.table(rows)
    power = stage.get("design_power", {})
    if power.get("available"):
        doc.caption(f"Planned power: {power['per_arm']:,} users per arm give about {power['approximate_power']:.0%} "
                    f"power to detect +{power['minimum_effect'] * 100:.0f} pp at a {power['baseline']:.0%} baseline "
                    f"(two-sided α = {power['alpha_two_sided']:.4f}); {power['required_per_arm_at_80pct']:,} per arm "
                    "would give 80%.")
    doc.section("Design considerations")
    doc.table([
        {"Issue": "Context-dependent effects", "This round": "One decision per user at a single cutoff; strata are "
         "threshold band × lifecycle.", "What we do": "Same assignment probabilities in every stratum; "
         "post-stratified estimates and segment reads in stage 4."},
        {"Issue": "Repeated treatment", "This round": "First exposure: prior_delivery_count = 0 for every user.",
         "What we do": "The refreshed snapshot (stage 9, Record) records delivery count and days since delivery."},
        {"Issue": "Delayed feedback", "This round": f"Primary label matures {stage['primary_window_h']} + "
         f"{stage.get('label_lag_h', 24)} h after assignment; the long-window outcome at "
         f"{stage.get('long_window_h', 672)} + {stage.get('label_lag_h', 24)} h.",
         "What we do": "Keep pending labels missing; read only after maturity."},
        {"Issue": "Interference", "This round": "Coupons are personal and not shareable; no shared budget between users "
         "in the experiment.", "What we do": "User-level randomization and inference."}])


# Stage 3 · Data diagnose -----------------------------------------------------------------------

# Rounds recorded before these steps were renamed still carry the old names in round.json.
STEP_NAMES = {"5. Leakage and serving parity": "5. Leakage check", "6. Shift and support": "6. Covariate shift"}


def diagnostics(doc: Doc, ctx: Context) -> None:
    record = ctx.record
    data = record["stages"]["Data diagnose"]
    review = data.get("review")
    if review:
        ok = review["verdict"] == "proceed"
        doc.verdict(ok if review["verdict"] != "wait" else None,
                    f"Review · {'Pass — proceed to stage 4 (Estimate)' if ok else review['verdict'].capitalize()}",
                    review["summary"])
        doc.section("Seven diagnostic steps")
        doc.table([{"Step": STEP_NAMES.get(row["step"], row["step"]), "Result": check(row["passed"]),
                    "Evidence": row["result"], "Rule": row["rule"]} for row in review["checks"]])
    allocation = data["allocation"]
    doc.section("2 · Sample ratio", f"Chi-square goodness of fit on assigned users, p = {allocation['srm_p']:.3f}.")
    total = sum(allocation["counts"].values())
    names = {"-1": "Long-term holdout", **{str(i): a for i, a in enumerate(ctx.actions)}}
    doc.table([{"Group": names[arm], "Planned share": pct(share, 2), "Expected": round(share * total),
                "Observed": allocation["counts"][arm], "Observed share": pct(allocation["counts"][arm] / total, 2)}
               for arm, share in allocation["expected_shares"].items()])
    balance = data.get("balance_smd", {})
    if balance:
        doc.section("3 · Pre-treatment balance",
                    "Standardized mean difference for every arm pair. 0.10 is the review trigger.")
        frame = pd.DataFrame([{"Feature": feature, "Pair": pair, "SMD": value} for pair, values in balance.items()
                              for feature, value in values.items()])
        dots = alt.Chart(frame).mark_circle(size=45).encode(
            x=alt.X("SMD:Q", scale=alt.Scale(domain=[-0.15, 0.15])), y=alt.Y("Feature:N", title=None), color="Pair:N")
        limits = alt.Chart(pd.DataFrame({"x": [-0.1, 0.1]})).mark_rule(color=RED, strokeDash=[4, 4]).encode(x="x:Q")
        doc.figure("balance", finish(limits + dots, 300), "Standardized mean differences by feature and arm pair",
                   f"Largest absolute SMD: {frame['SMD'].abs().max():.3f}. Dashed lines mark ±0.10.")
    assignment = data.get("assignment_prediction")
    if assignment:
        link = stage_link(2, slug(STRATA_HEADING))
        doc.section("4 · Assignment predictability and overlap")
        doc.text("**Assignment prediction (ROC AUC)**")
        doc.text("A five-fold out-of-fold LightGBM model uses user attributes and strata to predict whether a user "
                 f"received the coupon for each coupon-vs-no-coupon pair ([stratum definition]({link})).")
        doc.table([{"Comparison": f"{ctx.actions[int(arm)]} vs {ctx.actions[0]}", "Users": item["n"],
                    "ROC AUC": f"{item['auc']:.3f}", "95% CI": f"[{item['lower']:.3f}, {item['upper']:.3f}]",
                    "Score range": f"{item['score_range'][0]:.3f}–{item['score_range'][1]:.3f}",
                    "Check": check(item["lower"] <= assignment["flag_lower_above"])}
                   for arm, item in assignment["arms"].items()])
        doc.text("**Propensity overlap.** Distribution of the same scores for each group. Both groups should "
                 "cluster around 0.5 and overlap fully.")
        doc.figure("propensity", _propensity_chart(ctx, assignment), "Fitted propensity by group for each comparison",
                   "Fitted propensity of control and treated users for each coupon against no coupon. The dashed "
                   "line is the designed propensity of 0.5.")
    leakage = data.get("leakage")
    if leakage:
        aucs = list(leakage["single_feature_outcome_auc"].values())
        fields, late = leakage["post_assignment_in_contract"], leakage["rows_available_after_assignment"]
        doc.section("5 · Leakage check")
        doc.text(f"- **Post-assignment fields in the feature contract:** {len(fields)}"
                 + (f" ({', '.join(fields)})" if fields else "") + "\n"
                 f"- **Feature rows available after assignment:** {late}\n"
                 f"- **Single-feature AUC:** {min(aucs):.3f} to {max(aucs):.3f} (take each pre-campaign feature "
                 "alone and check whether users with higher values reach the primary outcome more often. A feature "
                 "known before the campaign should not predict the outcome almost perfectly, so a value above "
                 f"{leakage['flag_auc_above']} would suggest leakage.)")
    shift = data.get("shift")
    if shift:
        doc.section("6 · Covariate shift check",
                    "Compare the distribution of features for users of the first coupon experiment and the users of "
                    "the later uplift policy test.")
        doc.table([{"Feature": name, "PSI": f"{value:.4f}", "Users outside range": shift["outside_by_feature"][name]}
                   for name, value in shift["feature_psi"].items()])
        doc.text("**PSI (Population Stability Index):** split each feature into 10 bins using the first-experiment "
                 "users, then sum (policy-test share − first-experiment share) × ln(policy-test share ÷ "
                 "first-experiment share) over the bins. 0 means identical distributions; above "
                 f"{ctx.spec.get('max_psi', 0.2)} flags a shift.")
    maturity = data.get("maturity")
    if maturity:
        doc.section("7 · Label maturity", f"Read at {data['read_at'][:16].replace('T', ' ')} UTC.")
        doc.table([{"Group": names[str(row["group"])], "Assigned": row["assigned"],
                    "Primary mature": pct(row["primary_mature"] / row["assigned"]),
                    "Long-window mature": pct(row["long_mature"] / row["assigned"])} for row in maturity])


def _propensity_chart(ctx: Context, assignment: dict):
    rows = []
    for arm, item in assignment["arms"].items():
        name = f"{ctx.actions[int(arm)]} vs no coupon"
        if "density" in item:
            grid = item["density"]["grid"]
            for group in ("control", "treated"):
                rows += [{"Comparison": name, "Group": group.capitalize(), "Score": x, "Density": d}
                         for x, d in zip(grid, item["density"][group], strict=True)]
    if rows:
        lo = min(0.3, min(i["score_range"][0] for i in assignment["arms"].values()) - 0.02)
        hi = max(0.7, max(i["score_range"][1] for i in assignment["arms"].values()) + 0.02)
        frame = pd.DataFrame(rows)
        frame = frame[frame["Score"].between(lo, hi)]
        base = alt.Chart(frame)
        curves = base.mark_area(opacity=0.35, line=True).encode(
            x=alt.X("Score:Q", title="Fitted propensity", scale=alt.Scale(domain=[lo, hi])),
            y=alt.Y("Density:Q", stack=None), color="Group:N")
        design = base.transform_filter((alt.datum.Group == "Control") & (alt.datum.Score > 0.499)
                                       & (alt.datum.Score < 0.501)).mark_rule(
            color=RED, strokeDash=[4, 4]).encode(x="Score:Q")
        chart = (curves + design).properties(width=210, height=160).facet(column=alt.Column("Comparison:N", title=None))
        return chart.configure_legend(orient="bottom", title=None)
    for arm, item in assignment["arms"].items():  # rounds saved before the density curve carry the histogram
        edges = item["histogram"]["edges"]
        for group in ("control", "treated"):
            counts = item["histogram"][group]
            rows += [{"Comparison": f"{ctx.actions[int(arm)]} vs no coupon", "Group": group.capitalize(),
                      "start": edges[i], "end": edges[i + 1], "Share": c / max(sum(counts), 1)}
                     for i, c in enumerate(counts)]
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(opacity=0.55).encode(
        x=alt.X("start:Q", title="Fitted propensity"), x2="end:Q",
        y=alt.Y("Share:Q", stack=None, axis=alt.Axis(format="%")), color="Group:N").properties(
        width=210, height=160).facet(column=alt.Column("Comparison:N", title=None))
    return chart.configure_legend(orient="bottom", title=None)


# Stage 4 · Estimate ----------------------------------------------------------------------------

CANDIDATE_TABLE = (  # (model, how it works, library) of the candidate models table
    ("s_learner", "One model with the coupon as an input. Score each user under every arm and subtract the no-coupon "
                  "score.", "LightGBM"),
    ("t_learner", "One model per arm. Effect = arm model minus the no-coupon model.", "LightGBM"),
    ("x_learner", "Imputed individual effects from the other arm's model, blended by the arm propensity.", "LightGBM"),
    ("uplift_tree", "A depth-4 tree whose leaves are readable segments; leaf effects re-estimated on held-back train "
                    "rows.", "scikit-learn"),
    ("causal_forest", "A forest whose splits look for where the coupon effect differs; honest splits and confidence "
                      "intervals.", "econml"),
)
CANDIDATE_NAMES = {"s_learner": "S-Learner", "t_learner": "T-Learner", "x_learner": "X-Learner",
                   "uplift_tree": "Uplift tree", "causal_forest": "Causal forest"}
SETTING_LABELS = {"trees_learning_rate_leaves": "Trees, learning rate, leaves",
                  "row_and_feature_sampling": "Row and feature sampling", "cross_fitting_folds": "Cross-fitting folds"}


def _signed(value: float, digits: int = 2) -> str:
    """A signed number with a true minus sign, such as −0.66."""
    return f"{value:+.{digits}f}".replace("-", "−")


def _pp(value: float, digits: int = 2) -> str:
    return f"{_signed(value * 100, digits)} pp"


def _arm_options(ctx: Context, default: int):
    return [(a, ctx.actions[a]) for a in range(1, len(ctx.actions))], default


def _utc(text: str) -> str:
    return f"{pd.Timestamp(text).tz_convert('UTC'):%Y-%m-%d %H:%M}"


def _prediction_baseline(doc: Doc, ctx: Context) -> None:
    """Prediction model trained on the label week before the campaign, and the three-tier strategy it ranks."""
    stage = ctx.record["stages"]["Estimate"]
    base, policy = stage.get("prediction_baseline"), stage.get("baseline_policy")
    if not base or "metrics" not in base:
        doc.note("This round has no order history before the campaign, so no prediction model was trained.")
        return
    share = base["top"]["share"]
    doc.section("Prediction model", "Who is likely to have a higher retention rate without a coupon?")
    doc.math("Y = f(X)")
    doc.math(r"""Y = \left\{
  \begin{aligned}
    1 &\quad \text{First order from START to END UTC, and a second order within DAYS days of it} \\
    0 &\quad \text{Every other user, including users with no order in the window}
  \end{aligned}
\right.""".replace("START", _utc(base["label_start"])).replace("END", _utc(base["label_end"]))
             .replace("DAYS", str(base["reorder_days"])))
    doc.text(f"- **X:** user features recorded up to {_utc(base['feature_time'])} UTC, built from the order log "
             "before that time.\n"
             f"- **Unit:** {base['users']:,} users. {base['not_registered']:,} had not signed up by "
             f"{_utc(base['feature_time'])} UTC; they are left out of training and of the checks below, and are "
             f"still ranked on {_utc(base['scored_at'])} UTC. For {base['signup_moved']:,} users the order log "
             "needed an earlier signup date than the snapshot's account age.\n"
             "- **Method:** Logistic regression, LightGBM.")
    splits = base["splits"]
    doc.section("Model checks",
                f"The {base['registered']:,} users who had signed up are split at random into train "
                f"({splits['train']:,}), validation ({splits['validation']:,}) and test ({splits['test']:,}). Both "
                "models are fit on train, the better one is chosen on validation, and the test numbers are reported "
                f"once. Y = 1 for {base['label_positives']:,} of them ({pct(base['label_rate'])}).")
    doc.table([{"Model": MODEL_NAMES[r["model"]], "Split": r["split"].capitalize(), "Users": f"{r['users']:,}",
                "ROC AUC": f"{r['auc']:.3f}", "LogLoss": f"{r['log_loss']:.4f}", "MSE": f"{r['mse']:.4f}",
                "MSE, constant rate": f"{r['mse_constant']:.4f}", "Mean predicted": pct(r["mean_predicted"]),
                "Observed Y = 1 rate": pct(r["observed"])} for r in base["metrics"]])
    top = base["top"]
    test = next(r for r in base["metrics"] if r["model"] == base["selected"] and r["split"] == "test")
    train = next(r for r in base["metrics"] if r["model"] == base["selected"] and r["split"] == "train")
    valid = next(r for r in base["metrics"] if r["model"] == base["selected"] and r["split"] == "validation")
    doc.text(f"MSE, constant rate: the MSE of giving every user the Y = 1 rate of the training users "
             f"({pct(base['train_rate'])}).\n\n"
             f"Selected model (lower validation LogLoss): **{MODEL_NAMES[base['selected']]}**.\n\n"
             f"- **Ranking.** Test ROC AUC {test['auc']:.3f}: the chance that a random user with Y = 1 gets a higher "
             "score than a random user with Y = 0 (0.5 is a coin flip).\n"
             f"- **Overfitting.** Train AUC {train['auc']:.3f} (in-sample, so optimistic) against test AUC "
             f"{test['auc']:.3f}; validation AUC {valid['auc']:.3f}.\n"
             f"- **Accuracy of the probabilities.** Test MSE {test['mse']:.4f} against {test['mse_constant']:.4f} "
             "for the constant rate; lower is better.\n"
             f"- **Calibration.** Mean predicted {pct(test['mean_predicted'])} against observed "
             f"{pct(test['observed'])} on test, and the decile chart below.\n"
             f"- **Top {share:.0%}.** The {top['users']:,} test users with the highest scores have an observed "
             f"Y = 1 rate of {pct(top['observed'])}, against {pct(top['rest_observed'])} for the other "
             f"{1 - share:.0%}; they hold {pct(top['positives_captured'])} of the test users with Y = 1.")
    deciles = pd.DataFrame(base["deciles"])
    doc.figure_row([("baseline_roc", roc_chart({MODEL_NAMES[base["selected"]]: base["roc"]}),
                     "ROC curve of the selected model on test"),
                    ("baseline_deciles", identity_scatter(deciles, "predicted", "observed", "Predicted Y = 1 rate",
                                                          "Observed Y = 1 rate"),
                     "Predicted against observed Y = 1 rate by score decile")],
                   "Left: ROC curve of the selected model on test. Right: predicted against observed Y = 1 rate in "
                   "each score decile of test users.")
    if not policy or "tiers" not in policy:
        return
    _baseline_strategy(doc, ctx, base, policy)


def _baseline_strategy(doc: Doc, ctx: Context, base: dict, policy: dict) -> None:
    actions, share = ctx.actions, policy["share"]
    tiers = policy["tiers"]
    names = ["highest", "middle", "lowest"] if len(tiers) == 3 else [str(i) for i in range(1, len(tiers) + 1)]
    parts = "thirds" if len(tiers) == 3 else f"{len(tiers)} equal parts"
    doc.section("Baseline strategy",
                f"- Rank all {policy['total_users']:,} users by predicted probability on {_utc(base['scored_at'])} "
                f"UTC, from high to low. The top {share:.0%} ({policy['chosen_users']:,} users) get the promotion.\n"
                f"- The chosen users are split into equal {parts} by predicted probability: "
                + ", ".join(f"the {name} {'third' if len(tiers) == 3 else 'part'} "
                            f"{'gets ' if i == 0 else ''}a {actions[t['arm']].removesuffix(' coupon')} coupon"
                            for i, (name, t) in enumerate(zip(names, tiers, strict=True))).replace(
                    f", the {names[-1]}", f" and the {names[-1]}") + ".")
    arms = ", ".join(["no coupon", *(a.removesuffix(" coupon") for a in actions[1:])])
    doc.text("**Estimated retention rate of the baseline strategy**")
    doc.text("1. **Retention model.** P(Y = 1) = g(X, T)\n"
             f"   - **Y:** the primary outcome from [02_treatment]({stage_link(2, 'arms')}).\n"
             f"   - **X:** user features at {_utc(base['scored_at'])} UTC.\n"
             f"   - **T:** the coupon ({arms}), used as an input.\n"
             "   - **Users:** the randomized arms of the coupon experiment.\n"
             "   - **Method:** LightGBM (the S-Learner in the Machine learning uplift model tab), with "
             f"{policy['folds']}-fold cross-fitting so no user is scored by a model that saw their own outcome.\n"
             f"2. **Score the chosen users.** For each of the {policy['chosen_users']:,} chosen users, predict "
             "retention with the coupon the strategy gives them, and with no coupon.\n"
             f"3. **Rates.** The rate of each {'third' if len(tiers) == 3 else 'part'} is the mean predicted "
             f"retention of its users. The other {1 - share:.0%} get no coupon under both policies, so their rate "
             "is the observed rate of not-chosen users in the no-coupon arm.")
    doc.box("", f"Strategy retention rate = {share:.0%} × (chosen users, predicted with their coupon) + "
                f"{1 - share:.0%} × (not chosen users, observed with no coupon)\n\n"
                f"Difference against no coupon = {share:.0%} × (chosen users: predicted with their coupon − "
                "predicted with no coupon)")
    doc.text(f"The 95% CI comes from {policy['bootstrap_draws']:,} bootstrap draws: resample the experiment users "
             "within each arm, refit the cross-fitted model and redo steps 2–3. As a check, each "
             f"{'third' if len(tiers) == 3 else 'part'}'s predicted rate is shown next to the observed rate of its "
             "users who were randomly given the same coupon.")
    rows = [{"Group": f"Chosen, {name} {'third' if len(tiers) == 3 else 'part'}", "Users": f"{t['users']:,}",
             "Coupon": actions[t["arm"]], "Predicted retention": pct(t["predicted"]),
             "Observed rate, same coupon (users)": f"{pct(t['observed_same_coupon']['rate'])} "
                                                   f"({t['observed_same_coupon']['users']:,})"}
            for name, t in zip(names, tiers, strict=True)]
    rest = policy["not_chosen"]
    rows.append({"Group": "Not chosen", "Users": f"{rest['users']:,}", "Coupon": "No coupon",
                 "Predicted retention": "Not scored",
                 "Observed rate, same coupon (users)": f"{pct(rest['observed_no_coupon']['rate'])} "
                                                       f"({rest['observed_no_coupon']['users']:,})"})
    doc.table(rows)

    def rate(value, interval):
        return f"{value:.2%} (95% CI {interval[0] * 100:.2f} to {interval[1] * 100:.2f})"

    diff, diff_ci = policy["difference"], policy["difference_ci"]
    doc.table([
        {"Policy": "No coupon for anyone", "Retention rate": rate(policy["no_coupon_rate"], policy["no_coupon_ci"]),
         "Coupon cost / user": money(0, 3)},
        {"Policy": "Baseline strategy", "Retention rate": rate(policy["strategy_rate"], policy["strategy_ci"]),
         "Coupon cost / user": money(policy["cost_per_user"], 3)},
        {"Policy": "Difference", "Retention rate": f"{_pp(diff)} (95% CI {_signed(diff_ci[0] * 100)} to "
                                                   f"{_signed(diff_ci[1] * 100)})",
         "Coupon cost / user": money(policy["cost_per_user"], 3)}])
    doc.text(f"Coupon cost / user = Σ (users in each {'third' if len(tiers) == 3 else 'part'} × redeemed coupon value "
             f"per user of that {'third' if len(tiers) == 3 else 'part'} in its coupon arm) ÷ "
             f"{policy['total_users']:,}.")
    predicted = [t["predicted"] - t["predicted_no_coupon"] for t in tiers]
    observed = [t["observed_same_coupon"]["rate"] - t["observed_no_coupon"]["rate"] for t in tiers]
    per_arm = np.mean([t["observed_same_coupon"]["users"] for t in tiers])

    def listed(values):
        text = [_signed(v * 100) for v in values]
        return ", ".join(text[:-1]) + f" and {text[-1]}" if len(text) > 1 else text[0]

    each = "third" if len(tiers) == 3 else "part"
    lines = [f"- **Result:** the strategy adds {_pp(diff)} retention at {money(policy['cost_per_user'], 3)} per user.",
             f"- **Predicted coupon effect:** {'almost none in any ' + each + ' (' if max(map(abs, predicted)) < 0.005 else ''}"
             f"{listed(predicted)} pp{')' if max(map(abs, predicted)) < 0.005 else ' in the ' + parts}.",
             f"- **Observed coupon effect:** {listed(observed)} pp in the experiment (about {per_arm:,.0f} users per "
             f"arm in each {each}). Reading the observed rates directly gives {_pp(policy['observed_difference'])} "
             f"(95% CI {_signed(policy['observed_difference_ci'][0] * 100)} to "
             f"{_signed(policy['observed_difference_ci'][1] * 100)})."]
    s_learner = next((c for c in ctx.record["stages"]["Estimate"].get("uplift_models", {}).get("candidates", [])
                      if c["model"] == "s_learner"), None)
    if abs(diff) < abs(policy["observed_difference"]) / 2:
        why = "- **Why they differ:** the model shrinks the coupon effect toward zero, in line with the Machine " \
              "learning uplift model tab"
        if s_learner and all(abs(e["median"]) < 1e-12 for e in s_learner["effects"].values()):
            why += ", where the S-Learner predicts a median effect of zero for every coupon"
        lines.append(why + ".")
    observed_ci = policy["observed_difference_ci"]
    if policy["zero_draws"]:
        lines.append(f"- **CI:** too narrow, because in {policy['zero_draws']} of {policy['bootstrap_draws']} "
                     "bootstrap draws the model does not use the coupon at all, so the difference is exactly 0. The "
                     "CI of the observed reading above does not have this problem.")
    elif diff_ci[1] - diff_ci[0] < (observed_ci[1] - observed_ci[0]) / 2:
        lines.append(f"- **CI:** much narrower than the CI of the observed reading ({_signed(observed_ci[0] * 100)} "
                     f"to {_signed(observed_ci[1] * 100)} pp), because the model shrinks the coupon effect toward "
                     "zero in every draw. It shows the model's uncertainty, not the uncertainty about the coupon "
                     "effect.")
    doc.text("**Findings**")
    doc.text("\n".join(lines))


def _cell_text(effect: dict | None) -> str:
    if not effect:
        return "—"
    text = f"{_pp(effect['effect'])} ({_signed(effect['lower'] * 100)} to {_signed(effect['upper'] * 100)})"
    return f"**{text}**" if effect["lower"] > 0 or effect["upper"] < 0 else text


def _segment_uplift(doc: Doc, ctx: Context) -> None:
    actions = ctx.actions
    segments = ctx.record["stages"]["Estimate"].get("segments")
    if not segments:
        doc.note("This round has no segment results.")
        return
    arms = actions[1:]
    rules = segments["rules"]
    example = rules[0]
    family = example["family"].split(" (")[0]
    p0, p1 = example["orders_control"] / example["n_control"], example["orders_arm"] / example["n_arm"]
    doc.text("Observed uplift of each coupon inside groups of users.")
    doc.text("**How each number in the matrices is calculated**")
    doc.text("- **Groups.** Every group is built only from features recorded before the coupon was sent (activity, "
             "lifecycle, past orders, membership).\n"
             "- **Uplift rate = coupon-arm retention rate − no-coupon retention rate, in the same group.** "
             f"E.g. {family} {example['segment']}, {actions[example['arm']]}: the no-coupon users retained at "
             f"{p0:.2%} ({example['orders_control']:,} of {example['n_control']:,}) and the "
             f"{actions[example['arm']]} users at {p1:.2%} ({example['orders_arm']:,} of {example['n_arm']:,}), so "
             f"uplift = {_pp(example['effect'])}.\n"
             "- **95% CI.** The range the true uplift is likely in, given the sample size: uplift ± 1.96 × "
             "√(p₁(1 − p₁)/n₁ + p₀(1 − p₀)/n₀), where p₁, n₁ are the coupon rate and users and p₀, n₀ the "
             "no-coupon rate and users. If the range contains 0, the data cannot tell the coupon apart from no "
             "effect. **Bold** marks a range that does not contain 0.\n"
             "- **Rows of different families overlap.** Each user is in one row of every family (engagement, "
             "lifecycle, order count, member), so rows from different families are different cuts of the same users "
             "and do not add up.")
    doc.section("Matrix 1 · Strata (rule-defined groups)",
                "Uses every randomized user. Cell: uplift against no coupon (95% CI).")
    keys = list(dict.fromkeys((r["family"], r["segment"]) for r in rules))
    families = list(dict.fromkeys(f for f, _ in keys))
    name = {key: f"{key[0].split(' (')[0]}: {key[1]}" for key in keys}
    shaded = {name[key] for key in keys if families.index(key[0]) % 2}
    cells = {(r["family"], r["segment"], r["arm"]): r for r in rules}
    doc.figure("segments_strata",
               uplift_matrix([{"Group": name[key], "Coupon arm": actions[a], "estimate": r["effect"] * 100,
                               "lower": r["lower"] * 100, "upper": r["upper"] * 100}
                              for key in keys for a in range(1, len(actions)) if (r := cells.get((*key, a)))],
                             [name[key] for key in keys], arms, shaded, height=330),
               "Uplift of each coupon against no coupon in each group, with 95% CIs",
               "Uplift of each coupon against no coupon in every rule-defined group, with 95% CIs. Shaded rows "
               "separate the feature families.")
    with doc.show():
        doc.table([{"Family": f, "Segment": s,
                    **{actions[a]: _cell_text(cells.get((f, s, a))) for a in range(1, len(actions))}}
                   for f, s in keys])
    doc.section("Matrix 2 · k-means clusters",
                f"k-means on the pre-treatment features, fit and read on all {segments['cluster_rows']:,} randomized "
                "users. Cell: uplift against no coupon (95% CI).")
    clusters = segments["clusters"]
    groups = [f"Cluster {c['cluster']}" for c in clusters]
    doc.figure("segments_clusters",
               uplift_matrix([{"Group": f"Cluster {c['cluster']}", "Coupon arm": actions[int(a)],
                               "estimate": e["effect"] * 100, "lower": e["lower"] * 100, "upper": e["upper"] * 100}
                              for c in clusters for a, e in c["effects"].items() if e], groups, arms, height=180),
               "Uplift of each coupon against no coupon in each k-means cluster, with 95% CIs",
               "Uplift of each coupon against no coupon in every k-means cluster, with 95% CIs.")
    with doc.show():
        doc.table([{"Cluster": c["cluster"], "Users": f"{c['users']:,}",
                    **{actions[a]: _cell_text(c["effects"].get(str(a))) for a in range(1, len(actions))}}
                   for c in clusters])
    doc.text("**Cluster profiles** (cluster centers; the feature values of a typical user in each cluster)")
    doc.table([{"Cluster": c["cluster"], "Users": f"{c['users']:,}",
                **{k.replace("_", " "): f"{round(v, 2) + 0.0:g}" for k, v in c["profile"].items()}} for c in clusters])


def _mlflow_note(record: dict) -> str:
    info = record.get("mlflow")
    if not info or "error" in info:
        return ("MLflow: this round was not logged." + (f" {info['error']}" if info else "")
                + " Rounds started from the web app, Airflow or `--mlflow` log every candidate.")
    return (f"MLflow: experiment **{info['experiment']}** (id {info['experiment_id']}), parent run "
            f"`{info['parent_run_id']}`, one nested run per candidate below. Each run logs the settings and results "
            "in this tab, read from round.json; the parent run stores round.json itself. Registered model "
            f"**{info['model_name']}** version **{info['version']}** holds the selected "
            f"{CANDIDATE_NAMES.get(info['selected'], label(info['selected']))}.")


def _uplift_models(doc: Doc, ctx: Context) -> None:
    record, actions = ctx.record, ctx.actions
    models = record["stages"]["Estimate"].get("uplift_models")
    if not models:
        doc.note("This round was recorded before the uplift candidates were saved with their settings.")
        return
    used = {c["model"] for c in models["candidates"]}
    doc.section("Candidate models")
    doc.table([{"Model": CANDIDATE_NAMES[name], "How it works": how, "Library": library,
                "Status": "Used" if name in used else "Not used"} for name, how, library in CANDIDATE_TABLE])
    if "x_learner" not in used:
        doc.text("Note: X-Learner is not used. The four arms are balanced, so its gain over the S- and T-Learner "
                 "would be small.")
    doc.section("Model results")
    doc.note(_mlflow_note(record), "NOTE")
    doc.text(f"Validation users: {models['validation_users']:,}. The test split is not used here.")
    arm_names = " / ".join(a.removesuffix(" coupon") for a in actions[1:])
    rows = []
    for c in models["candidates"]:
        v = c["validation"]
        gap = f"{v['gap_to_best']:+.5f} ± {v['gap_se']:.5f}" + (" (best)" if c["model"] == models["selected"] else "")
        rows.append({"Model": CANDIDATE_NAMES[c["model"]], "Validation DR loss": f"{v['dr_loss']:.5f}",
                     "Gap to best ± SE": gap, "Within 1 SE": "Yes" if v["within_one_se"] else "No",
                     f"Mean predicted effect ({arm_names})":
                         " / ".join(_signed(e["mean"] * 100) for e in c["effects"].values()) + " pp"})
    doc.table(rows)
    share = ctx.spec["actions"][1]["probability"] if ctx.spec.get("actions") else 0.25
    doc.text("**What the columns mean**")
    doc.text("- **DR target.** A noisy estimate of one user's coupon effect, built from the user's actual outcome. It "
             f"is unbiased because the arm shares are known ({share:.0%} each). For coupon k against no coupon:")
    doc.math(r"""\Gamma_{ik} = \hat\mu_k(X_i) - \hat\mu_0(X_i)
  + \frac{\mathbb{1}[T_i = k]\,\bigl(Y_i - \hat\mu_k(X_i)\bigr)}{SHARE}
  - \frac{\mathbb{1}[T_i = 0]\,\bigl(Y_i - \hat\mu_0(X_i)\bigr)}{SHARE}""".replace("SHARE", f"{share:g}"))
    doc.text(r"  $\hat\mu_k(X)$ is the predicted retention under coupon k and $\hat\mu_0(X)$ with no coupon (from the "
             r"T-Learner, the same for every model). $\mathbb{1}[T_i = k]$ is 1 if user i got coupon k, otherwise 0. "
             "Because the arm shares are known, a poor T-Learner fit adds noise to the targets but does not favour "
             "the T-Learner.", raw=True)
    doc.text(f"- **Validation DR loss.** How far the model's predicted effects are from the DR targets, averaged over "
             f"validation users and the {len(actions) - 1} coupons. Lower is better. The level (about "
             f"{models['candidates'][0]['validation']['dr_loss']:.2f}) is mostly noise in the targets; only the "
             "differences between models matter.")
    doc.math(rf"\text{{DR loss}} = \frac{{1}}{{{len(actions) - 1}n}} \sum_{{k=1}}^{{{len(actions) - 1}}} "
             r"\sum_{i=1}^{n} \bigl(\hat\tau_k(X_i) - \Gamma_{ik}\bigr)^2")
    doc.text(r"  $\hat\tau_k(X)$ is the model's predicted effect of coupon k.", raw=True)
    doc.text("- **Gap to best ± SE.** This model's loss minus the lowest loss. The SE (standard error) shows how much "
             "the gap would move with another sample of users. It compares the two models user by user:")
    doc.math(r"""\text{Gap} = \text{loss}(\text{model}) - \text{loss}(\text{best}), \qquad
\text{SE} = \frac{\operatorname{sd}(d_i)}{\sqrt{n}}, \quad
d_i = \text{squared error}_i(\text{model}) - \text{squared error}_i(\text{best})""")
    doc.text('- **Within 1 SE.** "Yes" if Gap ≤ SE. Models marked "Yes" cannot be told apart on validation data.\n\n'
             "- **Mean predicted effect.** The model's average predicted lift in retention for each coupon, in "
             "percentage points:")
    doc.math(r"\text{Mean effect}_k = \frac{1}{n} \sum_{i=1}^{n} \hat\tau_k(X_i)")
    shared = models["shared_settings"]
    doc.text(f"Shared settings of every LightGBM model: {shared['trees']} trees, learning rate "
             f"{shared['learning_rate']:g}, {shared['leaves']} leaves, at least {shared['min_users_per_leaf']} users "
             f"per leaf, {shared['row_sampling']:.0%} of rows and {shared['feature_sampling']:.0%} of features per "
             f"tree, seed {shared['seed']}. All models are fit on the {models['train_users']:,} train users.")
    runs = (record.get("mlflow") or {}).get("candidate_runs", {})
    tree_arm = ctx.spec.get("online", {}).get("incumbent_action", 2)
    for c in models["candidates"]:
        with doc.expand(CANDIDATE_NAMES[c["model"]]):
            doc.table([{"Setting": SETTING_LABELS.get(key, key.replace("_", " ").capitalize()), "Value": value}
                       for key, value in c["settings"].items()])
            doc.table([{"Coupon": actions[int(arm)], "Mean": _pp(e["mean"]), "10th pct": _pp(e["p10"]),
                        "Median": _pp(e["median"]), "90th pct": _pp(e["p90"]),
                        "Share below zero": pct(e["share_below_zero"])} for arm, e in c["effects"].items()])
            if c["model"] == "s_learner" and all(abs(e["median"]) < 1e-12 for e in c["effects"].values()):
                doc.text("The model almost never splits on the coupon arm, so it predicts close to zero effect for "
                         "most users.")
            rules = record["stages"]["Estimate"].get("uplift_tree_rules")
            if c["model"] == "uplift_tree" and rules:
                doc.text(f"Tree rules, {actions[tree_arm]} vs no coupon:")
                doc.text(f"```text\n{rules.strip()}\n```", raw=True)
            doc.text(f"MLflow run: `{runs[c['model']]}`." if c["model"] in runs else "MLflow run: not logged.")


def estimate(doc: Doc, ctx: Context) -> None:
    stage = ctx.record["stages"]["Estimate"]
    splits = stage["splits"]
    doc.text(f"Randomized users from the main experiment are split 60/20/20: {splits['train']:,} train, "
             f"{splits['validation']:,} validation (model selection) and {splits['test']:,} test (stage 5 only).")
    doc.tab("Prediction baseline")
    _prediction_baseline(doc, ctx)
    doc.tab("Segment uplift")
    _segment_uplift(doc, ctx)
    doc.tab("Machine learning uplift model")
    _uplift_models(doc, ctx)


# Stage 5 · Evaluate ----------------------------------------------------------------------------

def evaluate(doc: Doc, ctx: Context) -> None:
    record, actions = ctx.record, ctx.actions
    evaluation = record["evaluation"]
    models = evaluation["models"]
    arm = evaluation["benchmark_action"]
    selected = evaluation.get("selected", record["model_selection"]["selected"])
    doc.text(f"All numbers use the {evaluation.get('test_rows', 0):,} test users that no model or rule saw. Ranking, "
             f"calibration and value use the {actions[arm]} arm against no coupon; intervals are 95% paired, "
             "stratified user bootstrap unless noted.")
    doc.section("Scorecard")
    doc.table([{"Model": label(name), "Selected": "✓" if name == selected else "",
                "ROC AUC": f"{m['factual_auc']:.3f}", "LogLoss": f"{m['factual_log_loss']:.3f}",
                "PEHE": f"{m['pehe']:.4f}" if m.get("pehe") is not None else "—",
                "Qini [95% CI]": f"{m['qini']:+.4f} [{m['qini_ci']['lower']:+.4f}, {m['qini_ci']['upper']:+.4f}]"
                if m.get("qini_ci") else f"{m['qini']:+.4f}",
                "AUUC": f"{m['auuc']:.4f}", "RATE (AUTOC, 5–100%)": f"{m['rate_autoc']:.4f}",
                "BLP slope": f"{m['blp']['slope']:.2f} ± {1.96 * m['blp']['slope_se']:.2f}" if m.get("blp") else "—"}
               for name, m in models.items()])

    doc.tab("1 Outcome prediction")
    doc.text("ROC AUC and LogLoss of the factual outcome prediction, by assigned arm. Good outcome prediction is "
             "necessary but says nothing about effect accuracy.")
    doc.figure("roc", roc_chart({actions[int(a)]: curve for a, curve in evaluation.get("roc_selected", {}).items()}),
               "ROC curves of the selected model by assigned arm",
               f"ROC curve of the selected model ({label(selected)}) for the factual outcome, by assigned arm.")
    doc.table([{"Model": label(name), **{actions[int(a)]: f"{v['auc']:.3f} / {v['log_loss']:.3f}"
                                          for a, v in m.get("by_arm", {}).items()}}
               for name, m in models.items() if m.get("by_arm")])
    doc.caption("Cells show ROC AUC / LogLoss.")

    doc.tab("2 Effect accuracy")
    doc.text(f"PEHE against the simulator's known effects ({evaluation.get('pehe_convention', 'root convention')}). "
             "Real experiments cannot compute this.")
    doc.table([{"Model": label(name), **{actions[int(a)]: f"{v * 100:.2f} pp" for a, v in (m.get("pehe_by_arm") or {}).items()},
                "All arms": f"{m['pehe'] * 100:.2f} pp" if m.get("pehe") is not None else "—"}
               for name, m in models.items() if m.get("pehe") is not None])
    scattered = [n for n, m in models.items() if m.get("scatter")]
    if scattered:
        default = selected if selected in scattered else scattered[0]
        for name in doc.options([(n, label(n)) for n in scattered], default):
            scatter = models[name]["scatter"]
            doc.figure(f"effect_{name}",
                       identity_scatter(pd.DataFrame({"true": scatter["true"], "predicted": scatter["predicted"]}),
                                        "true", "predicted", f"True effect of {actions[arm]}", "Predicted effect"),
                       f"True against predicted effect, {label(name)}",
                       f"{label(name)}: 800 sampled test users. Points on the dashed line are exact.")

    doc.tab("3 Ranking")
    coverage = evaluation["coverage_axis"]
    paired = evaluation.get("paired", {}).get("qini_selected_minus_risk")
    groups = [("default", "Selected and risk ranking", [selected, "risk"]), ("all", "All models", list(models))]
    for key in doc.options([(k, text) for k, text, _ in groups], "default"):
        names = [n for n in next(g for g in groups if g[0] == key)[2] if n in models]
        rows = [{"Coverage": c, "Series": label(name), "Gain": g}
                for name in names for c, g in zip(coverage, models[name]["gain_curve"], strict=True)]
        total = models[selected]["gain_curve"][-1]
        rows += [{"Coverage": c, "Series": "Random targeting", "Gain": c * total} for c in coverage]
        chart = alt.Chart(pd.DataFrame(rows)).mark_line(point=True).encode(
            x=alt.X("Coverage:Q", axis=alt.Axis(format="%")),
            y=alt.Y("Gain:Q", title="Extra ordering users per eligible user"), color="Series:N",
            strokeDash=alt.condition(alt.datum.Series == "Random targeting", alt.value([4, 4]), alt.value([0])))
        doc.figure(f"gain_{key}", finish(chart), "Cumulative gain curves",
                   "DR-estimated cumulative gain when the top share is given the coupon. Qini is the area between a "
                   "curve and the random line." + (f" Selected minus risk ranking: Qini {ci(paired, 1, 4, '')}." if paired else ""))
        toc = [{"Coverage": c, "Series": label(name), "TOC": t}
               for name in names for c, t in zip(coverage[1:], models[name].get("toc_curve", []), strict=False)]
        if toc:
            chart = alt.Chart(pd.DataFrame(toc)).mark_line().encode(
                x=alt.X("Coverage:Q", axis=alt.Axis(format="%")),
                y=alt.Y("TOC:Q", title="Top-share effect minus average effect", axis=alt.Axis(format="%")),
                color="Series:N")
            doc.figure(f"toc_{key}", finish(chart, 220), "Targeting operating characteristic curves",
                       "Targeting operating characteristic. RATE (AUTOC) is its average over 5–100% coverage; "
                       "the top 5% is left out by the 21-point grid.")

    doc.tab("4 Calibration")
    model = models[selected]
    for choice in doc.options(*_arm_options(ctx, arm)):
        bins = model.get("calibration_by_arm", {}).get(str(choice), [])
        if bins:
            data = pd.DataFrame(bins).assign(lower=lambda d: d.estimated_effect - 1.96 * d.se,
                                              upper=lambda d: d.estimated_effect + 1.96 * d.se)
            doc.figure(f"calibration_arm{choice}",
                       identity_scatter(data, "predicted_effect", "estimated_effect", "Mean predicted uplift",
                                        "DR-estimated uplift (95% CI)", "lower", "upper"),
                       f"Calibration of predicted uplift, {actions[choice]}",
                       f"{actions[choice]}: mean predicted uplift against the DR-estimated uplift in each score bin, "
                       "with 95% intervals. Points on the dashed line are calibrated.")
            doc.table([{"Bin": i + 1, "Users": b["n"], f"{actions[choice]} users": b["n_arm"], "Control users": b["n_control"],
                        "Predicted": pp(b["predicted_effect"]), "Estimated": pp(b["estimated_effect"]),
                        "95% CI": f"{(b['estimated_effect'] - 1.96 * b['se']) * 100:+.2f} to "
                                  f"{(b['estimated_effect'] + 1.96 * b['se']) * 100:+.2f}"} for i, b in enumerate(bins)])
        else:
            doc.note("The selected model gives every user the same score, so there is nothing to calibrate by bin.")
    if model.get("calibration_test"):
        test_ = model["calibration_test"]
        doc.caption(f"Per-bin check for {actions[arm]}: χ² = {test_['chi_square']:.1f} on {test_['df']} bins, "
                    f"p = {test_['p']:.3f}. A small p means the predicted effects disagree with the measured ones.")
    if model.get("blp"):
        blp = model["blp"]
        doc.caption(f"Best linear predictor for {actions[arm]}: slope {blp['slope']:.2f} (SE {blp['slope_se']:.2f}). "
                    "A slope near 1 means score differences match effect differences; above 0 means the ranking carries signal.")

    doc.tab("5 Policy value")
    value = evaluation.get("value_by_coverage")
    if value:
        metrics = [("profit", "Net contribution $/user"), ("outcome", "Extra ordering users")]
        for metric in doc.options(metrics, "profit"):
            rows = [{**point, "Series": name} for name, curves in value["curves"].items() for point in curves[metric]]
            doc.figure(f"value_{metric}",
                       band_chart(rows, "coverage", "Per eligible user vs no coupon", rule=0.0,
                                  y_format="$.2f" if metric == "profit" else "%"),
                       f"Policy value by coverage, {dict(metrics)[metric]}",
                       f"{value['note']} Operating coverage {pct(value['operating_coverage'], 0)}.")
    offline = record.get("offline_policy")
    if offline:
        doc.section("Budgeted candidate against the incumbent (same users)",
                    f"{offline['method']}. Values are per eligible user.")
        doc.table([{"Quantity": text, "Estimate [95% CI]": ci(offline[key], scale, digits, unit)}
                   for text, key, scale, digits, unit in (
                       ("Extra ordering users: candidate vs no coupon", "candidate_increment", 100, 2, "pp"),
                       ("Extra ordering users: incumbent vs no coupon", "incumbent_increment", 100, 2, "pp"),
                       ("Candidate minus incumbent", "outcome_difference", 100, 2, "pp"),
                       ("Net contribution: candidate vs no coupon", "candidate_profit", 1, 3, "$"),
                       ("Net contribution: candidate minus incumbent", "profit_difference", 1, 3, "$"),
                       ("Coupon cost: candidate vs no coupon", "candidate_cost", 1, 3, "$"))])

    doc.tab("6 Online incrementality")
    online = record.get("online", {})
    effect = online.get("effects", {}).get("outcome")
    doc.text("Level 6 comes from the independent randomized policy test in stage 8. Offline levels choose the "
             "candidate; only the online test shows its real increment.")
    if effect:
        doc.metrics([("Candidate minus incumbent, primary outcome", ci(effect))])
        doc.caption(f"Final read, intention to treat. Decision: {online['decision']}. See stage 8 for guardrails.")

    doc.tab("Promotion gate")
    gates(doc, record)


def gates(doc: Doc, record: dict) -> None:
    rows = record.get("promotion_gates")
    if not rows:
        doc.note("Promotion gates are recorded for rounds run after this report version.")
        return
    passed = all(row["passed"] for row in rows)
    doc.verdict(passed, "Promotion gate · " + ("all seven conditions pass" if passed else
                                               f"{sum(not r['passed'] for r in rows)} of 7 conditions not met"),
                "Conditions from Uplift System Notes section 4.1. A simulated round is never promoted to serving.")
    doc.table([{"Condition": row["gate"], "Result": check(row["passed"]), "Evidence": row["evidence"]} for row in rows])
