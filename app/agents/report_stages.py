"""Report · the stage reports of a round, one builder per pipeline step.

Each builder writes the same sections, in the same order, as the stage page of the web app, because the
web app now draws these files and nothing else (docs/analysis_framework/report_files_plan.md). An
interactive control becomes an option group that holds every choice, so the file shows all of them.
Section numbers follow docs/analysis_framework/uplift_analysis_pipeline.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import altair as alt
import pandas as pd

from app.agents.report_charts import (
    BLUE,
    RED,
    band_chart,
    error_bars,
    finish,
    histogram,
    identity_scatter,
    roc_chart,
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
        doc.table([{"Step": row["step"], "Result": check(row["passed"]), "Evidence": row["result"], "Rule": row["rule"]}
                   for row in review["checks"]])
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
        doc.section("4 · Assignment predictability and overlap",
                    "A five-fold out-of-fold LightGBM model uses user attributes and strata to predict whether a user "
                    f"received the coupon for each coupon-vs-no-coupon pair ([stratum definition]({link})). "
                    "Coupons were given in equal shares in every stratum, so the true AUC is "
                    "0.50 (a coin flip) and every user's chance of a coupon is 0.50. If assignment was random, the "
                    "model cannot beat a coin flip, and its scores should cluster around 0.5 for both groups.")
        doc.table([{"Comparison": f"{ctx.actions[int(arm)]} vs {ctx.actions[0]}", "Users": item["n"],
                    "ROC AUC": f"{item['auc']:.3f}", "95% CI": f"[{item['lower']:.3f}, {item['upper']:.3f}]",
                    "Score range": f"{item['score_range'][0]:.3f}–{item['score_range'][1]:.3f}",
                    "Check": check(item["lower"] <= assignment["flag_lower_above"])}
                   for arm, item in assignment["arms"].items()])
        doc.figure("propensity", _propensity_chart(ctx, assignment), "Fitted propensity by group for each comparison",
                   "Fitted propensity of control and treated users for each coupon against no coupon. The dashed "
                   "line is the designed propensity of 0.5.")
    leakage = data.get("leakage")
    if leakage:
        doc.section("5 · Leakage and serving parity",
                    f"Post-assignment fields in the feature contract: {leakage['post_assignment_in_contract'] or 'none'}. "
                    f"Rows available after assignment: {leakage['rows_available_after_assignment']}. A single feature "
                    f"that predicts the outcome with AUC above {leakage['flag_auc_above']} would suggest leakage.")
        bars = pd.DataFrame({"Feature": list(leakage["single_feature_outcome_auc"]),
                             "AUC": list(leakage["single_feature_outcome_auc"].values())})
        chart = alt.Chart(bars).mark_bar(color=BLUE).encode(x=alt.X("AUC:Q", scale=alt.Scale(domain=[0.5, 1])),
                                                            y=alt.Y("Feature:N", sort="-x", title=None))
        rule = alt.Chart(pd.DataFrame({"x": [leakage["flag_auc_above"]]})).mark_rule(
            color=RED, strokeDash=[4, 4]).encode(x="x:Q")
        doc.figure("leakage", finish(chart + rule, 240), "Single-feature outcome AUC",
                   f"Outcome AUC of each feature alone; highest {bars['AUC'].max():.3f}. The dashed line is the "
                   f"leakage flag at {leakage['flag_auc_above']}.")
    shift = data.get("shift")
    if shift:
        doc.section("6 · Shift and support", f"Next serving cohort against this snapshot: "
                    f"{pct(shift['outside_share'], 2)} of users fall outside the training range of at least one feature.")
        doc.table([{"Feature": name, "PSI": f"{value:.4f}", "Users outside range": shift["outside_by_feature"][name]}
                   for name, value in shift["feature_psi"].items()])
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

DESCRIPTIONS = {
    "constant": "Same train-set A/B difference for everyone (no-targeting reference)",
    "cluster": "k-means on features, then the A/B difference within each cluster",
    "s_learner": "One LightGBM with the arm as an input; score each user under every arm",
    "t_learner": "One LightGBM per arm; arm model minus the shared control model",
    "x_learner": "Imputed individual effects from the other arm's model, blended by the 50/50 pair propensity",
    "uplift_tree": "Depth-4 transformed-outcome tree; leaf effects re-estimated on held-back train rows",
    "causal_forest": "econml CausalForestDML, multi-valued treatment, known prior propensity, honest splits",
    "h2o_uplift_forest": "H2O UpliftDRF (KL split, 50 trees), one forest per coupon arm vs control"}


def _selection_reason(record: dict) -> str:
    selection = record["model_selection"]
    losses = selection["validation_dr_loss"]
    paired = selection.get("paired_vs_best") or {n: {"difference": v - min(losses.values()), "se": 0.0}
                                                for n, v in losses.items()}
    chosen = selection["selected"]
    within = [label(n) for n in selection.get("within_one_se", [])]
    text = (f"{label(chosen)} has the lowest validation DR loss among the servable models "
            f"({losses[chosen]:.5f} on {selection.get('validation_rows', 0):,} validation users). ")
    if selection.get("best_overall") and selection["best_overall"] != chosen:
        text += (f"{label(selection['best_overall'])} scored lower but is not servable by the Python "
                 "policy service, so it stays an offline benchmark. ")
    if len(within) > 1:
        text += (f"The losses of {', '.join(within)} are within one standard error of the best, so the "
                 "validation data cannot clearly separate them; the held-out scorecard in stage 5 is the deciding evidence. ")
    runner = min((n for n in losses if n != chosen), key=losses.get, default=None)
    if runner:
        text += (f"Runner-up: {label(runner)} (+{paired[runner]['difference']:.5f}, "
                 f"SE {paired[runner]['se']:.5f}).")
    return text


def _arm_options(ctx: Context, default: int):
    return [(a, ctx.actions[a]) for a in range(1, len(ctx.actions))], default


def estimate(doc: Doc, ctx: Context) -> None:
    record, actions = ctx.record, ctx.actions
    stage = record["stages"]["Estimate"]
    splits = stage["splits"]
    doc.text(f"Randomized users from the main experiment are split 60/20/20: {splits['train']:,} train, "
             f"{splits['validation']:,} validation (model selection) and {splits['test']:,} test (stage 5 only).")
    doc.tab("4.1 Prediction baseline")
    base = stage.get("prediction_baseline")
    if base:
        doc.text("A control-only LightGBM model predicts who orders without a coupon. It answers who is likely to "
                 "order, not who a coupon changes.")
        doc.metrics([("Held-out control users", f"{base['rows']:,}"), ("ROC AUC", f"{base['auc']:.3f}"),
                     ("LogLoss", f"{base['log_loss']:.3f}"), ("Primary outcome without treatment", pct(base["base_rate"]))])
        deciles = pd.DataFrame(base["deciles"])
        doc.figure_row([("baseline_roc", roc_chart({"Control outcome model": base["roc"]}), "ROC curve of the control outcome model"),
                        ("baseline_deciles", identity_scatter(deciles, "predicted", "observed", "Predicted primary outcome",
                                                              "Observed primary outcome"),
                         "Predicted against observed primary outcome by decile")],
                       "Left: ROC curve of the control outcome model. Right: predicted against observed primary outcome "
                       "in each score decile of held-out control users.")
    doc.tab("4.1 Segment uplift")
    segments = stage.get("segments")
    if segments:
        doc.text("Uplift inside groups defined before treatment. Rule segments use every randomized user; k-means "
                 "clusters are fit on train and read on held-out users. "
                 f"{segments['note']} Family of {segments['family_size']} comparisons, adjusted α = "
                 f"{segments['adjusted_alpha']:.4f}.")
        for arm in doc.options(*_arm_options(ctx, 2)):
            rows = [row for row in segments["rules"] if row["arm"] == arm]
            doc.table([{"Family": r["family"], "Segment": r["segment"],
                        "No coupon": f"{r['orders_control']:,} / {r['n_control']:,} ({r['orders_control'] / r['n_control']:.1%})",
                        actions[arm]: f"{r['orders_arm']:,} / {r['n_arm']:,} ({r['orders_arm'] / r['n_arm']:.1%})",
                        "Uplift": pp(r["effect"]), "95% CI": f"{r['lower'] * 100:+.2f} to {r['upper'] * 100:+.2f}",
                        "Adjusted CI": f"{r['adj_lower'] * 100:+.2f} to {r['adj_upper'] * 100:+.2f}",
                        "Sparse": "Yes" if r["sparse"] else ""} for r in rows], f"segments_arm{arm}")
            doc.figure(f"segments_arm{arm}",
                       error_bars([{"Segment": f"{r['family'].split(' (')[0]}: {r['segment']}", "estimate": r["effect"],
                                    "lower": r["lower"], "upper": r["upper"]} for r in rows], "Segment",
                                  "Uplift (probability)"),
                       f"Segment uplift of {actions[arm]} with 95% intervals",
                       f"Uplift of {actions[arm]} against no coupon in each rule segment, with 95% intervals.")
        doc.section("k-means clusters", f"Read on {segments['cluster_rows']:,} held-out users. Profiles are cluster centers.")
        rows = []
        for c in segments["clusters"]:
            row = {"Cluster": c["cluster"], "Users": c["users"],
                   **{k.replace("_", " "): round(v, 2) for k, v in c["profile"].items()}}
            for arm in range(1, len(actions)):
                effect = c["effects"].get(str(arm))
                row[f"Uplift · {actions[arm]}"] = pp(effect["effect"]) if effect else "—"
                row[f"95% CI · {actions[arm]}"] = (f"{effect['lower'] * 100:+.2f} to {effect['upper'] * 100:+.2f}"
                                                   if effect else "—")
            rows.append(row)
        doc.table(rows, "clusters")
    doc.tab("4.2 ML uplift models")
    selection = record["model_selection"]
    doc.verdict(True, f"Selected model · {label(selection['selected'])}", _selection_reason(record))
    doc.section("Why these candidates", "Uplift System Notes section 3.2: choose by data situation.")
    doc.table([{"Data situation": "Randomized experiment with known 25% arm shares",
                "Implication": "Propensities are known, so DR targets and X-Learner weights use design values."},
               {"Data situation": "Balanced arms (about 7,100 train users each)",
                "Implication": "S- and T-Learners are reasonable baselines; X-Learner's imbalance advantage is small."},
               {"Data situation": "Binary primary outcome, small effects (1–5 pp), 10 features",
                "Implication": "Strong regularization; tree ensembles and an honest causal forest for nonlinear effects."},
               {"Data situation": "Operations wants readable rules",
                "Implication": "An honest uplift tree gives segment rules; H2O's uplift forest is an independent check."}])
    doc.section("Candidates and validation loss",
                "Selection metric: mean squared distance to doubly robust (DR) targets on validation users, over the "
                "three coupon arms. Lower is better. The test split is not used here.")
    best_loss = min(selection["validation_dr_loss"].values())
    rows = []
    for name, loss in sorted(selection["validation_dr_loss"].items(), key=lambda item: item[1]):
        paired = selection.get("paired_vs_best", {}).get(name, {"difference": loss - best_loss, "se": 0.0})
        rows.append({"Model": label(name), "How it works": DESCRIPTIONS.get(name, ""),
                     "Validation DR loss": f"{loss:.5f}",
                     "Gap to best ± SE": f"{paired['difference']:+.5f} ± {paired['se']:.5f}",
                     "Within 1 SE": "Yes" if name in selection.get("within_one_se", []) else "",
                     "Servable": "Yes" if name in selection.get("servable", [name]) else "Offline only",
                     "Selected": "✓" if name == selection["selected"] else ""})
    doc.table(rows)
    if stage.get("uplift_tree_rules"):
        doc.details("Uplift tree rules (15% coupon vs no coupon)", stage["uplift_tree_rules"])
    doc.tab("Effect distribution")
    dist = stage.get("effect_distribution")
    if dist:
        doc.text(f"Predicted effect of each coupon for held-out users, from the selected model "
                 f"({label(dist['model'])}). These are model predictions; stage 5 checks them against randomized outcomes.")
        doc.table([{"Arm": actions[int(arm)], "Mean": pp(item["mean"]), "10th pct": pp(item["p10"]),
                    "Median": pp(item["median"]), "90th pct": pp(item["p90"]),
                    "Share below zero": pct(item["share_negative"]),
                    "Simulator true mean": pp(item.get("true_mean")),
                    "Forest median CI width": pp(item.get("forest_interval_width"))} for arm, item in dist["arms"].items()])
        doc.figure("effect_distribution",
                   histogram(dist["edges"], {actions[int(arm)]: item["histogram"] for arm, item in dist["arms"].items()},
                             "Predicted uplift (probability)", ".0%"),
                   "Distribution of predicted uplift by coupon arm",
                   "Share of held-out users at each level of predicted uplift, for every coupon arm.")
        doc.section("Average predicted uplift by segment")
        doc.table([{"Family": row["family"], "Segment": row["segment"], "Users": row["users"],
                    **{actions[int(arm)]: pp(row[arm]) for arm in ("1", "2", "3")}} for row in dist["by_segment"]],
                  "uplift_by_segment")
    doc.tab("MLflow and H2O")
    mlflow_section(doc, ctx)
    h2o = stage.get("h2o", {})
    doc.section("H2O uplift random forest")
    if h2o.get("status") == "fitted":
        result = record["evaluation"]["models"].get("h2o_uplift_forest", {})
        doc.text(f"Fitted with H2O {h2o['version']} in {h2o['seconds']} s ({h2o['settings']}). H2O's forest takes a "
                 "binary treatment, so one forest is fit per coupon arm against no coupon. Its predictions enter "
                 "validation selection and the stage 5 scorecard; serving would need its MOJO and Java, so the "
                 "Python policy service does not use it.")
        if result:
            doc.metrics([("Validation DR loss", f"{record['model_selection']['validation_dr_loss']['h2o_uplift_forest']:.5f}"),
                         ("Test Qini", f"{result['qini']:+.5f}"), ("Test AUUC", f"{result['auuc']:.5f}"),
                         ("PEHE", f"{result['pehe']:.4f}" if result.get("pehe") is not None else "—")])
    else:
        doc.note(f"H2O was not run: {h2o.get('reason', 'not recorded for this round')}.")


def mlflow_section(doc: Doc, ctx: Context) -> None:
    record = ctx.record
    doc.section("MLflow tracking")
    info = record.get("mlflow")
    if not info or "error" in (info or {}):
        doc.note("This round was not logged to MLflow." + (f" {info['error']}" if info else "")
                 + " Rounds started from the web app, Airflow or `--mlflow` log every candidate.")
        return
    doc.text(f"Experiment **{info['experiment']}** (id {info['experiment_id']}). One parent run for the round and one "
             f"nested run per candidate. Registered model **{info['model_name']}** version **{info['version']}** "
             f"holds the selected {label(info['selected'])}.")
    doc.table([{"Run": "Round (parent)", "Run ID": info["parent_run_id"]}]
              + [{"Run": label(name), "Run ID": run} for name, run in info["candidate_runs"].items()])
    # The values the round logged for each candidate (ml_workflow._mlflow), read from round.json.
    selection, models = record["model_selection"], record["evaluation"]["models"]
    best = min(selection["validation_dr_loss"].values())
    rows = []
    for name, loss in selection["validation_dr_loss"].items():
        result = models.get(name, {})
        gap = selection.get("paired_vs_best", {}).get(name, {}).get("difference", loss - best)
        rows.append({"Learner": label(name), "Selected": "✓" if name == selection["selected"] else "",
                     "validation_dr_loss": f"{loss:.5f}", "validation_dr_loss_minus_best": f"{gap:.5f}",
                     **{f"test_{key}": "—" if result.get(key) is None else f"{result[key]:.5f}"
                        for key in ("qini", "auuc", "rate_autoc", "factual_auc", "factual_log_loss", "pehe")}})
    doc.table(rows)
    doc.caption("Metrics logged to MLflow for each candidate. Open the MLflow UI: "
                f"`.venv\\Scripts\\mlflow ui --backend-store-uri {info['tracking_uri']}` then visit http://127.0.0.1:5000.")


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
