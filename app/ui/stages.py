"""Stage reports for a recorded round. Each render_* function draws one pipeline stage from round.json.

Section numbers follow docs/analysis_framework/uplift_analysis_pipeline.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.agents.record import data_folder
from app.core.config import ROOT

BLUE, GREY, ORANGE, GREEN, RED = "#2350D8", "#8A93A3", "#D9822B", "#1E8E5A", "#C23B3B"
FEATURES = {
    "account_days": "Days since the account was created",
    "lifetime_orders": "Completed restaurant orders since sign-up",
    "order_recency_days": "Days since the last completed order (91 = none in 90 days)",
    "orders_7d": "Completed orders in the 7 days before the cutoff",
    "orders_28d": "Completed orders in the 28 days before the cutoff (also the CUPED covariate)",
    "subtotal_median_90d": "Median food subtotal of orders in the last 90 days, US$",
    "threshold_hit_share": "Share of past orders that reached the user's threshold",
    "active_days_7d": "Days with an app session in the last 7 days",
    "coupon_order_share_28d": "Share of last-28-day orders that used a coupon",
    "member": "Paid membership at the cutoff (1 = yes)",
}
MODEL_LABELS = {"constant": "Constant effect", "cluster": "k-means segment uplift", "s_learner": "S-Learner",
                "t_learner": "T-Learner", "x_learner": "X-Learner", "uplift_tree": "Uplift tree (honest)",
                "causal_forest": "Causal forest", "h2o_uplift_forest": "H2O uplift random forest",
                "risk": "Risk ranking (incumbent)"}


# Formatting ------------------------------------------------------------------------------------

def pct(value, digits=1) -> str:
    return "—" if value is None else f"{value:.{digits}%}"


def pp(value, digits=2) -> str:
    return "—" if value is None else f"{value * 100:+.{digits}f} pp"


def ci(stat: dict | None, scale: float = 100, digits: int = 2, unit: str = "pp") -> str:
    if not stat:
        return "Pending"
    point = stat.get("effect", stat.get("estimate"))
    return f"{point * scale:+.{digits}f} [{stat['lower'] * scale:+.{digits}f}, {stat['upper'] * scale:+.{digits}f}] {unit}".strip()


def money(value, digits=2) -> str:
    return "—" if value is None else f"${value:,.{digits}f}"


def shown(path: Path) -> str:
    """Path relative to the project when inside it, otherwise absolute."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def lead(text: str) -> None:
    st.html(f'<p class="stage-lead">{text}</p>')


def heading(text: str, note: str = "") -> None:
    st.html(f'<h3 class="h3 stage-section">{text}</h3>' + (f'<p class="stage-note">{note}</p>' if note else ""))


def verdict(passed: bool | None, title: str, body: str) -> None:
    kind = "pass" if passed else "wait" if passed is None else "fail"
    st.html(f'<div class="review-box review-{kind}"><b>{title}</b><p>{body}</p></div>')


def table(rows, **config) -> None:
    data = pd.DataFrame(rows)
    for name in data.select_dtypes(include="object").columns:
        # Arrow needs one type per column; mixed numbers and labels such as "—" are shown as text.
        if data[name].map(type).nunique() > 1:
            data[name] = data[name].map(lambda v: "" if v is None else str(v))
    st.dataframe(data, hide_index=True, width="stretch", **config)


def check(ok: bool) -> str:
    return "✓ Pass" if ok else "× Fail"


@st.cache_data(show_spinner=False, max_entries=24)
def read_frame(path: str, mtime: float, rows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(path, nrows=rows)


def frame(folder: Path, name: str, rows: int | None = None) -> pd.DataFrame | None:
    path = folder / name
    return read_frame(str(path), path.stat().st_mtime, rows) if path.is_file() else None


# Charts ----------------------------------------------------------------------------------------

def _chart(chart: alt.Chart, height: int = 260) -> None:
    st.altair_chart(chart.properties(height=height).configure_axis(labelFontSize=11, titleFontSize=12)
                    .configure_legend(orient="bottom", title=None, labelFontSize=11), width="stretch")


def roc_chart(curves: dict[str, dict]) -> None:
    rows = [{"Model": name, "FPR": f, "TPR": t} for name, curve in curves.items()
            for f, t in zip(curve["fpr"], curve["tpr"], strict=True)]
    lines = alt.Chart(pd.DataFrame(rows)).mark_line().encode(
        x=alt.X("FPR:Q", title="False-positive rate"), y=alt.Y("TPR:Q", title="True-positive rate"), color="Model:N")
    diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color=GREY).encode(
        x="x:Q", y="y:Q")
    _chart(diagonal + lines)


def band_chart(rows: list[dict], x: str, y_title: str, color: str = "Series", rule: float | None = None,
               x_format: str = "%", y_format: str = "") -> None:
    data = pd.DataFrame(rows)
    base = alt.Chart(data).encode(x=alt.X(f"{x}:Q", title=x.capitalize(), axis=alt.Axis(format=x_format)),
                                  color=alt.Color(f"{color}:N"))
    layers = [base.mark_area(opacity=0.15).encode(y="lower:Q", y2="upper:Q"),
              base.mark_line(point=True).encode(y=alt.Y("estimate:Q", title=y_title,
                                                        axis=alt.Axis(format=y_format)))]
    if rule is not None:
        layers.append(alt.Chart(pd.DataFrame({"y": [rule]})).mark_rule(strokeDash=[4, 4], color=GREY).encode(y="y:Q"))
    _chart(alt.layer(*layers))


def error_bars(rows: list[dict], category: str, title: str, color: str | None = None, rule: float = 0.0) -> None:
    data = pd.DataFrame(rows)
    encode = {"y": alt.Y(f"{category}:N", title=None, sort=None)}
    colour = alt.Color(f"{color}:N") if color else alt.value(BLUE)
    bars = alt.Chart(data).mark_rule().encode(x=alt.X("lower:Q", title=title), x2="upper:Q", color=colour, **encode)
    points = alt.Chart(data).mark_point(filled=True, size=50).encode(x="estimate:Q", color=colour, **encode)
    zero = alt.Chart(pd.DataFrame({"x": [rule]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(x="x:Q")
    if color:
        bars, points = bars.encode(yOffset=f"{color}:N"), points.encode(yOffset=f"{color}:N")
    _chart(zero + bars + points, height=max(160, 28 * data[category].nunique() * (1 + bool(color))))


def histogram(edges: list[float], series: dict[str, list[int]], x_title: str, x_format: str = ".2f") -> None:
    rows = [{"Group": name, "start": edges[i], "end": edges[i + 1], "Share": count / max(sum(counts), 1)}
            for name, counts in series.items() for i, count in enumerate(counts)]
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(opacity=0.55).encode(
        x=alt.X("start:Q", title=x_title, axis=alt.Axis(format=x_format)), x2="end:Q",
        y=alt.Y("Share:Q", stack=None, axis=alt.Axis(format="%")), color="Group:N")
    _chart(chart, 200)


def identity_scatter(points: pd.DataFrame, x: str, y: str, x_title: str, y_title: str,
                     low: str | None = None, high: str | None = None) -> None:
    lo = float(min(points[x].min(), points[low or y].min()))
    hi = float(max(points[x].max(), points[high or y].max()))
    line = alt.Chart(pd.DataFrame({"a": [lo, hi]})).mark_line(strokeDash=[4, 4], color=GREY).encode(x="a:Q", y="a:Q")
    dots = alt.Chart(points).mark_circle(size=30 if low is None else 70, opacity=0.5 if low is None else 1,
                                         color=BLUE).encode(
        x=alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(format="%")),
        y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(format="%")))
    layers = [line, dots]
    if low:
        layers.append(alt.Chart(points).mark_rule(color=BLUE).encode(x=f"{x}:Q", y=f"{low}:Q", y2=f"{high}:Q"))
    _chart(alt.layer(*layers), 280)


# Stage 1 · ETL ---------------------------------------------------------------------------------

def etl(record: dict, folder: Path) -> None:
    data = record["stages"]["ETL"]
    simulated = data.get("source") == "simulated"
    lead("The ETL step builds the user snapshots the round reads. " +
         ("This is a simulated experiment, so the ETL step generates the users with the experiment's simulator."
          if simulated else "It extracts the source tables and transforms them into point-in-time features."))
    snapshots = data.get("snapshots", {})
    contracts = data.get("contracts", {})
    cols = st.columns(3)
    cols[0].metric("Source", "Simulated" if simulated else "Observed")
    cols[1].metric("First-experiment users", f"{snapshots.get('first', {}).get('rows', 0):,}")
    cols[2].metric("Policy-test users", f"{snapshots.get('online', {}).get('rows', 0):,}")
    heading("Snapshots", "Each snapshot must pass the point-in-time contract before any later stage reads it.")
    names = {"first": "First randomized experiment", "online": "Online policy test cohort"}
    table([{"Snapshot": names.get(name, name), "Cutoff (UTC)": item["cutoff"][:16].replace("T", " "),
            "Users": item["rows"], "Contract": check(contracts.get(name, {}).get("status") == "pass"),
            "Duplicate keys": contracts.get(name, {}).get("duplicate_users", "—"),
            "Late feature rows": contracts.get(name, {}).get("late_or_invalid_feature_rows", "—"),
            "Saved file": shown(data_folder(folder) / item["file"])} for name, item in snapshots.items()])
    table([{"Item": "Generator" if simulated else "Source", "Value": data.get("generator", "—")},
           {"Item": "Prepared by", "Value": "Airflow ETL task (staged data)" if data.get("staged")
            else "The round itself"}])


# Stage 2 · Treatment: the user snapshot ---------------------------------------------------------

def user_snapshot(record: dict, folder: Path) -> None:
    data = record["stages"]["Treatment"]["snapshot"]
    stage_key = "Treatment_snapshot"
    lead("One row is one eligible user at the decision cutoff. Every feature uses only events that happened "
         "and arrived before that cutoff, so the snapshot shows what the system could know when it assigned coupons.")
    flow = data.get("cohort_flow")
    cols = st.columns(5)
    cols[0].metric("Screened users", f"{flow['screened']:,}" if flow else "—")
    cols[1].metric("Excluded", f"{sum(flow['excluded'].values()):,}" if flow else "—")
    cols[2].metric("Eligible snapshot", f"{data['rows']:,}")
    cols[3].metric("Duplicate keys", data["duplicate_users"])
    cols[4].metric("Late feature rows", data["late_or_invalid_feature_rows"])
    heading("Snapshot record", "The decision time, the feature contract and where the file is stored.")
    path = shown(data_folder(folder) / data.get("file", "first_snapshot.csv.gz"))
    table([{"Item": "Decision cutoff (UTC)", "Value": data["cutoff"]},
           {"Item": "Feature version", "Value": data["feature_version"]},
           {"Item": "Feature time (feature_at)", "Value": " to ".join(filter(None, data.get("feature_at", {}).values()))},
           {"Item": "Availability time (available_at)", "Value": " to ".join(filter(None, data.get("available_at", {}).values()))},
           {"Item": "Hours between availability and cutoff",
            "Value": f"{data['hours_before_cutoff']['min']:.1f} to {data['hours_before_cutoff']['max']:.1f}"
            if "hours_before_cutoff" in data else "—"},
           {"Item": "Rule", "Value": "feature_at ≤ available_at ≤ cutoff < assignment"},
           {"Item": "Saved file", "Value": path}])
    if flow:
        heading("Cohort flow", "Upstream exclusions are simulated counts; excluded users are not modeled.")
        rows = [{"Step": "Screened restaurant users", "Users": flow["screened"]}]
        rows += [{"Step": f"Excluded · {reason}", "Users": -count} for reason, count in flow["excluded"].items()]
        rows.append({"Step": "Eligible snapshot", "Users": flow["eligible"]})
        table(rows)
    if "sample_rows" in data:
        heading("User feature table (first 12 rows)",
                "Each row carries its feature computation time and the time the values became available.")
        sample = pd.DataFrame(data["sample_rows"])
        st.dataframe(sample, hide_index=True, width="stretch")
        snapshot = data_folder(folder) / data.get("file", "first_snapshot.csv.gz")
        if snapshot.is_file():
            # Deferred data: the file is read only when the button is clicked, not on every render.
            st.download_button("Download the full snapshot (csv.gz)", lambda: snapshot.read_bytes(),
                               file_name=snapshot.name, key=f"download_{stage_key}", on_click="ignore")
    if "summary" in data:
        heading("Summary statistics", "Feature distributions in the eligible snapshot.")
        summary = pd.DataFrame(data["summary"])
        summary.insert(1, "description", summary["feature"].map(FEATURES))
        st.dataframe(summary, hide_index=True, width="stretch", column_config={
            "missing_share": st.column_config.NumberColumn("missing", format="percent"),
            **{name: st.column_config.NumberColumn(name, format="%.2f")
               for name in ("mean", "sd", "min", "p5", "p25", "p50", "p75", "p95", "max")}})
    if data.get("categorical"):
        heading("Segments in the snapshot")
        total = data["rows"]
        table([{"Field": name.replace("_", " ").capitalize(), "Value": value, "Users": count, "Share": pct(count / total)}
               for name, counts in data["categorical"].items() for value, count in counts.items()])
        strata = data.get("strata", {})
        st.caption(f"{len(strata)} randomization strata (threshold band × lifecycle).")


# Stage 2 · Treatment: assignment -------------------------------------------------------------

def treatment(record: dict, folder: Path) -> None:
    stage = record["stages"]["Treatment"]
    if "snapshot" in stage:
        heading("User snapshot")
        user_snapshot(record, folder)
        heading("Assignment")
    actions = record["actions"]
    st.html(f'<div class="definition"><b>Treatment definition</b><p>{stage.get("definition", "")}</p></div>')
    cols = st.columns(4)
    cols[0].metric("Randomization unit", stage.get("unit", "user").capitalize())
    cols[1].metric("Assigned at (UTC)", stage.get("assigned_at", "")[:16].replace("T", " "))
    cols[2].metric("Primary window", f"{stage['primary_window_h']} h")
    cols[3].metric("Label lag", f"{stage.get('label_lag_h', 24)} h")
    heading("Arms", "A 5% long-term holdout is drawn first; the four arms share the remaining 95% equally.")
    coupon = {0: "–", 1: "$1.50 off", 2: "$4.00 off", 3: "$6.50 off"}
    if "arm_table" in stage:
        rows = [{"T": row["group"] if row["group"] >= 0 else "H", "Arm": row["action"],
                 "At a $25 threshold": coupon.get(row["group"], "–"), "Planned share": pct(row["planned_share"]),
                 "Assigned": row["assigned"], "Coupon delivered": row["delivered"] if row["group"] > 0 else "—",
                 "Shown": row["shown"] if row["group"] > 0 else "—",
                 "Redeemed": row["redeemed"] if row["group"] > 0 else "—", "Mature outcomes": row["mature"],
                 "Ordering users": row["orderers"], "Order rate": pct(row["rate"], 2),
                 "Coupon cost / user": money(row["cost_per_user"], 3)} for row in stage["arm_table"]]
        table(rows)
    effects = record.get("treatment", {}).get("comparisons", {})
    if effects:
        heading("Effect of each coupon against no coupon (intention to treat)",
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
        table(rows)
    power = stage.get("design_power", {})
    if power.get("available"):
        st.caption(f"Planned power: {power['per_arm']:,} users per arm give about {power['approximate_power']:.0%} power "
                   f"to detect +{power['minimum_effect'] * 100:.0f} pp at a {power['baseline']:.0%} baseline "
                   f"(two-sided α = {power['alpha_two_sided']:.4f}); {power['required_per_arm_at_80pct']:,} per arm "
                   "would give 80%.")
    heading("Design considerations")
    table([
        {"Issue": "Context-dependent effects", "This round": "One decision per user at a single cutoff; strata are "
         "threshold band × lifecycle.", "What we do": "Same assignment probabilities in every stratum; "
         "post-stratified estimates and segment reads in stage 4."},
        {"Issue": "Repeated treatment", "This round": "First exposure: prior_delivery_count = 0 for every user.",
         "What we do": "The refreshed snapshot (stage 9, Record) records delivery count and days since delivery."},
        {"Issue": "Delayed feedback", "This round": f"Primary label matures {stage['primary_window_h']} + "
         f"{stage.get('label_lag_h', 24)} h after assignment; 28-day orders at {stage.get('long_window_h', 672)} + "
         f"{stage.get('label_lag_h', 24)} h.", "What we do": "Keep pending labels missing; read only after maturity."},
        {"Issue": "Interference", "This round": "Coupons are personal and not shareable; no shared budget between users "
         "in the experiment.", "What we do": "User-level randomization and inference."}])


# Stage 3 · Data diagnose ---------------------------------------------------------------------

def diagnostics(record: dict, folder: Path) -> None:
    data = record["stages"]["Data diagnose"]
    review = data.get("review")
    if review:
        ok = review["verdict"] == "proceed"
        verdict(ok if review["verdict"] != "wait" else None,
                f"Review · {'Pass — proceed to stage 4 (Estimate)' if ok else review['verdict'].capitalize()}",
                review["summary"])
        heading("Seven diagnostic steps")
        table([{"Step": row["step"], "Result": check(row["passed"]), "Evidence": row["result"], "Rule": row["rule"]}
               for row in review["checks"]])
    allocation = data["allocation"]
    heading("2 · Sample ratio", f"Chi-square goodness of fit on assigned users, p = {allocation['srm_p']:.3f}.")
    total = sum(allocation["counts"].values())
    names = {"-1": "Long-term holdout", **{str(i): a for i, a in enumerate(record["actions"])}}
    table([{"Group": names[arm], "Planned share": pct(share, 2), "Expected": round(share * total),
            "Observed": allocation["counts"][arm], "Observed share": pct(allocation["counts"][arm] / total, 2)}
           for arm, share in allocation["expected_shares"].items()])
    balance = data.get("balance_smd", {})
    if balance:
        heading("3 · Pre-treatment balance", "Standardized mean difference for every arm pair. 0.10 is the review trigger.")
        rows = [{"Feature": feature, "Pair": pair, "SMD": value} for pair, values in balance.items()
                for feature, value in values.items()]
        frame_ = pd.DataFrame(rows)
        dots = alt.Chart(frame_).mark_circle(size=45).encode(
            x=alt.X("SMD:Q", scale=alt.Scale(domain=[-0.15, 0.15])), y=alt.Y("Feature:N", title=None), color="Pair:N")
        limits = alt.Chart(pd.DataFrame({"x": [-0.1, 0.1]})).mark_rule(color=RED, strokeDash=[4, 4]).encode(x="x:Q")
        _chart(limits + dots, 300)
    assignment = data.get("assignment_prediction")
    if assignment:
        heading("4 · Assignment predictability and overlap",
                f"{assignment['method']}. With equal shares in every stratum the true AUC is 0.50 and the pair "
                "propensity is 0.50, so the out-of-fold scores should overlap around 0.5.")
        table([{"Comparison": f"{record['actions'][int(arm)]} vs {record['actions'][0]}", "Users": item["n"],
                "ROC AUC": f"{item['auc']:.3f}", "95% CI": f"[{item['lower']:.3f}, {item['upper']:.3f}]",
                "Score range": f"{item['score_range'][0]:.3f}–{item['score_range'][1]:.3f}",
                "Check": check(item["lower"] <= assignment["flag_lower_above"])}
               for arm, item in assignment["arms"].items()])
        rows = []
        for arm, item in assignment["arms"].items():
            edges = item["histogram"]["edges"]
            for group in ("control", "treated"):
                counts = item["histogram"][group]
                rows += [{"Comparison": f"{record['actions'][int(arm)]} vs no coupon", "Group": group.capitalize(),
                          "start": edges[i], "end": edges[i + 1], "Share": c / max(sum(counts), 1)}
                         for i, c in enumerate(counts)]
        # One faceted chart instead of one chart per arm keeps the page light in the browser.
        chart = alt.Chart(pd.DataFrame(rows)).mark_bar(opacity=0.55).encode(
            x=alt.X("start:Q", title="Fitted propensity"), x2="end:Q",
            y=alt.Y("Share:Q", stack=None, axis=alt.Axis(format="%")), color="Group:N").properties(
            width=210, height=160).facet(column=alt.Column("Comparison:N", title=None))
        st.altair_chart(chart.configure_legend(orient="bottom", title=None))
    leakage = data.get("leakage")
    if leakage:
        heading("5 · Leakage and serving parity",
                f"Post-assignment fields in the feature contract: {leakage['post_assignment_in_contract'] or 'none'}. "
                f"Rows available after assignment: {leakage['rows_available_after_assignment']}. A single feature "
                f"that predicts the outcome with AUC above {leakage['flag_auc_above']} would suggest leakage.")
        bars = pd.DataFrame({"Feature": list(leakage["single_feature_outcome_auc"]),
                             "AUC": list(leakage["single_feature_outcome_auc"].values())})
        chart = alt.Chart(bars).mark_bar(color=BLUE).encode(x=alt.X("AUC:Q", scale=alt.Scale(domain=[0.5, 1])),
                                                            y=alt.Y("Feature:N", sort="-x", title=None))
        rule = alt.Chart(pd.DataFrame({"x": [leakage["flag_auc_above"]]})).mark_rule(color=RED, strokeDash=[4, 4]).encode(x="x:Q")
        _chart(chart + rule, 240)
    shift = data.get("shift")
    if shift:
        heading("6 · Shift and support", f"Next serving cohort against this snapshot: {pct(shift['outside_share'], 2)} "
                "of users fall outside the training range of at least one feature.")
        table([{"Feature": name, "PSI": f"{value:.4f}", "Users outside range": shift["outside_by_feature"][name]}
               for name, value in shift["feature_psi"].items()])
    maturity = data.get("maturity")
    if maturity:
        heading("7 · Label maturity", f"Read at {data['read_at'][:16].replace('T', ' ')} UTC.")
        table([{"Group": names[str(row["group"])], "Assigned": row["assigned"],
                "Primary mature": pct(row["primary_mature"] / row["assigned"]),
                "28-day mature": pct(row["long_mature"] / row["assigned"])} for row in maturity])


# Stage 4 · Estimate ----------------------------------------------------------------------------

def _selection_reason(record: dict) -> str:
    selection = record["model_selection"]
    losses = selection["validation_dr_loss"]
    paired = selection.get("paired_vs_best") or {n: {"difference": v - min(losses.values()), "se": 0.0}
                                                for n, v in losses.items()}
    chosen = selection["selected"]
    within = [MODEL_LABELS.get(n, n) for n in selection.get("within_one_se", [])]
    text = (f"{MODEL_LABELS.get(chosen, chosen)} has the lowest validation DR loss among the servable models "
            f"({losses[chosen]:.5f} on {selection.get('validation_rows', 0):,} validation users). ")
    if selection.get("best_overall") and selection["best_overall"] != chosen:
        text += (f"{MODEL_LABELS.get(selection['best_overall'])} scored lower but is not servable by the Python "
                 "policy service, so it stays an offline benchmark. ")
    if len(within) > 1:
        text += (f"The losses of {', '.join(within)} are within one standard error of the best, so the "
                 "validation data cannot clearly separate them; the held-out scorecard in stage 5 is the deciding evidence. ")
    runner = min((n for n in losses if n != chosen), key=losses.get, default=None)
    if runner:
        text += (f"Runner-up: {MODEL_LABELS.get(runner, runner)} (+{paired[runner]['difference']:.5f}, "
                 f"SE {paired[runner]['se']:.5f}).")
    return text


def estimate(record: dict, folder: Path) -> None:
    stage = record["stages"]["Estimate"]
    actions = record["actions"]
    splits = stage["splits"]
    lead(f"Randomized users from the main experiment are split 60/20/20: {splits['train']:,} train, "
         f"{splits['validation']:,} validation (model selection) and {splits['test']:,} test (stage 5 only).")
    tabs = st.tabs(["4.1 Prediction baseline", "4.1 Segment uplift", "4.2 ML uplift models", "Effect distribution",
                    "MLflow and H2O"])
    with tabs[0]:
        base = stage.get("prediction_baseline")
        if base:
            lead("A control-only LightGBM model predicts who orders without a coupon. It answers who is likely to "
                 "order, not who a coupon changes.")
            cols = st.columns(4)
            cols[0].metric("Held-out control users", f"{base['rows']:,}")
            cols[1].metric("ROC AUC", f"{base['auc']:.3f}")
            cols[2].metric("LogLoss", f"{base['log_loss']:.3f}")
            cols[3].metric("Order rate without coupon", pct(base["base_rate"]))
            left, right = st.columns(2)
            with left:
                roc_chart({"Control outcome model": base["roc"]})
            with right:
                deciles = pd.DataFrame(base["deciles"])
                identity_scatter(deciles, "predicted", "observed", "Predicted order rate", "Observed order rate")
            st.caption("Right: predicted against observed order rate in each score decile of held-out control users.")
    with tabs[1]:
        segments = stage.get("segments")
        if segments:
            lead("Uplift inside groups defined before treatment. Rule segments use every randomized user; k-means "
                 "clusters are fit on train and read on held-out users. "
                 f"{segments['note']} Family of {segments['family_size']} comparisons, adjusted α = "
                 f"{segments['adjusted_alpha']:.4f}.")
            arm = st.segmented_control("Coupon arm", [1, 2, 3], default=2, format_func=lambda a: actions[a],
                                       key=f"segment_arm_{record['release_id']}") or 2
            rows = [row for row in segments["rules"] if row["arm"] == arm]
            table([{"Family": r["family"], "Segment": r["segment"],
                    "No coupon": f"{r['orders_control']:,} / {r['n_control']:,} ({r['orders_control'] / r['n_control']:.1%})",
                    actions[arm]: f"{r['orders_arm']:,} / {r['n_arm']:,} ({r['orders_arm'] / r['n_arm']:.1%})",
                    "Uplift": pp(r["effect"]), "95% CI": f"{r['lower'] * 100:+.2f} to {r['upper'] * 100:+.2f}",
                    "Adjusted CI": f"{r['adj_lower'] * 100:+.2f} to {r['adj_upper'] * 100:+.2f}",
                    "Sparse": "Yes" if r["sparse"] else ""} for r in rows])
            error_bars([{"Segment": f"{r['family'].split(' (')[0]}: {r['segment']}", "estimate": r["effect"],
                         "lower": r["lower"], "upper": r["upper"]} for r in rows], "Segment", "Uplift (probability)")
            heading("k-means clusters", f"Read on {segments['cluster_rows']:,} held-out users. Profiles are cluster centers.")
            cluster_rows = []
            for c in segments["clusters"]:
                effect = c["effects"].get(str(arm))
                cluster_rows.append({"Cluster": c["cluster"], "Users": c["users"],
                                     **{k.replace("_", " "): round(v, 2) for k, v in c["profile"].items()},
                                     "Uplift": pp(effect["effect"]) if effect else "—",
                                     "95% CI": f"{effect['lower'] * 100:+.2f} to {effect['upper'] * 100:+.2f}" if effect else "—"})
            table(cluster_rows)
    with tabs[2]:
        selection = record["model_selection"]
        verdict(True, f"Selected model · {MODEL_LABELS.get(selection['selected'], selection['selected'])}",
                _selection_reason(record))
        heading("Why these candidates", "Uplift System Notes section 3.2: choose by data situation.")
        table([{"Data situation": "Randomized experiment with known 25% arm shares",
                "Implication": "Propensities are known, so DR targets and X-Learner weights use design values."},
               {"Data situation": "Balanced arms (about 7,100 train users each)",
                "Implication": "S- and T-Learners are reasonable baselines; X-Learner's imbalance advantage is small."},
               {"Data situation": "Binary 7-day outcome, small effects (1–5 pp), 10 features",
                "Implication": "Strong regularization; tree ensembles and an honest causal forest for nonlinear effects."},
               {"Data situation": "Operations wants readable rules",
                "Implication": "An honest uplift tree gives segment rules; H2O's uplift forest is an independent check."}])
        heading("Candidates and validation loss",
                "Selection metric: mean squared distance to doubly robust (DR) targets on validation users, over the "
                "three coupon arms. Lower is better. The test split is not used here.")
        rows = []
        descriptions = {
            "constant": "Same train-set A/B difference for everyone (no-targeting reference)",
            "cluster": "k-means on features, then the A/B difference within each cluster",
            "s_learner": "One LightGBM with the arm as an input; score each user under every arm",
            "t_learner": "One LightGBM per arm; arm model minus the shared control model",
            "x_learner": "Imputed individual effects from the other arm's model, blended by the 50/50 pair propensity",
            "uplift_tree": "Depth-4 transformed-outcome tree; leaf effects re-estimated on held-back train rows",
            "causal_forest": "econml CausalForestDML, multi-valued treatment, known prior propensity, honest splits",
            "h2o_uplift_forest": "H2O UpliftDRF (KL split, 50 trees), one forest per coupon arm vs control"}
        best_loss = min(selection["validation_dr_loss"].values())
        for name, loss in sorted(selection["validation_dr_loss"].items(), key=lambda item: item[1]):
            paired = selection.get("paired_vs_best", {}).get(name, {"difference": loss - best_loss, "se": 0.0})
            rows.append({"Model": MODEL_LABELS.get(name, name), "How it works": descriptions.get(name, ""),
                         "Validation DR loss": round(loss, 5),
                         "Gap to best ± SE": f"{paired['difference']:+.5f} ± {paired['se']:.5f}",
                         "Within 1 SE": "Yes" if name in selection.get("within_one_se", []) else "",
                         "Servable": "Yes" if name in selection.get("servable", [name]) else "Offline only",
                         "Selected": "✓" if name == selection["selected"] else ""})
        table(rows)
        if stage.get("uplift_tree_rules"):
            with st.expander("Uplift tree rules (15% coupon vs no coupon)"):
                st.code(stage["uplift_tree_rules"], language="text")
    with tabs[3]:
        dist = stage.get("effect_distribution")
        if dist:
            lead(f"Predicted effect of each coupon for held-out users, from the selected model "
                 f"({MODEL_LABELS.get(dist['model'], dist['model'])}). These are model predictions; stage 5 checks "
                 "them against randomized outcomes.")
            table([{"Arm": actions[int(arm)], "Mean": pp(item["mean"]), "10th pct": pp(item["p10"]),
                    "Median": pp(item["median"]), "90th pct": pp(item["p90"]),
                    "Share below zero": pct(item["share_negative"]),
                    "Simulator true mean": pp(item.get("true_mean")),
                    "Forest median CI width": pp(item.get("forest_interval_width"))} for arm, item in dist["arms"].items()])
            histogram(dist["edges"], {actions[int(arm)]: item["histogram"] for arm, item in dist["arms"].items()},
                      "Predicted uplift (probability)", ".0%")
            heading("Average predicted uplift by segment")
            table([{"Family": row["family"], "Segment": row["segment"], "Users": row["users"],
                    **{actions[int(arm)]: pp(row[arm]) for arm in ("1", "2", "3")}} for row in dist["by_segment"]])
    with tabs[4]:
        mlflow_panel(record)
        h2o = stage.get("h2o", {})
        heading("H2O uplift random forest")
        if h2o.get("status") == "fitted":
            result = record["evaluation"]["models"].get("h2o_uplift_forest", {})
            lead(f"Fitted with H2O {h2o['version']} in {h2o['seconds']} s ({h2o['settings']}). H2O's forest takes a "
                 "binary treatment, so one forest is fit per coupon arm against no coupon. Its predictions enter "
                 "validation selection and the stage 5 scorecard; serving would need its MOJO and Java, so the "
                 "Python policy service does not use it.")
            if result:
                cols = st.columns(4)
                cols[0].metric("Validation DR loss", f"{record['model_selection']['validation_dr_loss']['h2o_uplift_forest']:.5f}")
                cols[1].metric("Test Qini", f"{result['qini']:+.5f}")
                cols[2].metric("Test AUUC", f"{result['auuc']:.5f}")
                cols[3].metric("PEHE", f"{result['pehe']:.4f}" if result.get("pehe") is not None else "—")
        else:
            st.info(f"H2O was not run: {h2o.get('reason', 'not recorded for this round')}.")


@st.cache_data(ttl=60, show_spinner=False)
def _mlflow_runs(release: str) -> list[dict]:
    from app.core.config import get_settings
    from app.services.registry import round_runs

    cfg = get_settings()
    cfg = {**cfg, "mlflow": {**cfg["mlflow"], "experiment": "coupon_order_rate_01-rounds"}}
    return [row for row in round_runs(cfg, 200) if row.get("release") == release]


def mlflow_panel(record: dict) -> None:
    heading("MLflow tracking")
    info = record.get("mlflow")
    if not info or "error" in (info or {}):
        st.info("This round was not logged to MLflow." + (f" {info['error']}" if info else "")
                + " Rounds started from the web app, Airflow or `--mlflow` log every candidate.")
        return
    lead(f"Experiment <b>{info['experiment']}</b> (id {info['experiment_id']}). One parent run for the round and one "
         f"nested run per candidate. Registered model <b>{info['model_name']}</b> version <b>{info['version']}</b> "
         f"holds the selected {MODEL_LABELS.get(info['selected'], info['selected'])}.")
    table([{"Run": "Round (parent)", "Run ID": info["parent_run_id"]}]
          + [{"Run": MODEL_LABELS.get(name, name), "Run ID": run} for name, run in info["candidate_runs"].items()])
    if st.button("Load metrics from the MLflow store", key=f"mlflow_{record['release_id']}"):
        runs = _mlflow_runs(record["release_id"])
        if runs:
            table([{"Learner": MODEL_LABELS.get(r["learner"], r["learner"]), "Selected": r.get("selected"),
                    **{k: round(v, 5) for k, v in r.items() if isinstance(v, float)}} for r in runs])
        else:
            st.warning("No runs found in the MLflow store for this release.")
    st.caption(f"Open the MLflow UI: `.venv\\Scripts\\mlflow ui --backend-store-uri {info['tracking_uri']}` "
               "then visit http://127.0.0.1:5000.")


# Stage 5 · Evaluate ----------------------------------------------------------------------------

def evaluate(record: dict, folder: Path) -> None:
    evaluation = record["evaluation"]
    models = evaluation["models"]
    actions = record["actions"]
    arm = evaluation["benchmark_action"]
    selected = evaluation.get("selected", record["model_selection"]["selected"])
    lead(f"All numbers use the {evaluation.get('test_rows', 0):,} test users that no model or rule saw. Ranking, "
         f"calibration and value use the {actions[arm]} arm against no coupon; intervals are 95% paired, "
         "stratified user bootstrap unless noted.")
    heading("Scorecard")
    table([{"Model": MODEL_LABELS.get(name, name), "Selected": "✓" if name == selected else "",
            "ROC AUC": round(m["factual_auc"], 3), "LogLoss": round(m["factual_log_loss"], 3),
            "PEHE": round(m["pehe"], 4) if m.get("pehe") is not None else None,
            "Qini [95% CI]": f"{m['qini']:+.4f} [{m['qini_ci']['lower']:+.4f}, {m['qini_ci']['upper']:+.4f}]"
            if m.get("qini_ci") else f"{m['qini']:+.4f}",
            "AUUC": round(m["auuc"], 4), "RATE (AUTOC, 5–100%)": round(m["rate_autoc"], 4),
            "BLP slope": f"{m['blp']['slope']:.2f} ± {1.96 * m['blp']['slope_se']:.2f}" if m.get("blp") else "—"}
           for name, m in models.items()])
    tabs = st.tabs(["1 Outcome prediction", "2 Effect accuracy", "3 Ranking", "4 Calibration", "5 Policy value",
                    "6 Online incrementality", "Promotion gate"])
    with tabs[0]:
        lead("ROC AUC and LogLoss of the factual outcome prediction, by assigned arm. Good outcome prediction is "
             "necessary but says nothing about effect accuracy.")
        roc_chart({actions[int(a)]: curve for a, curve in evaluation.get("roc_selected", {}).items()})
        table([{"Model": MODEL_LABELS.get(name, name),
                **{actions[int(a)]: f"{v['auc']:.3f} / {v['log_loss']:.3f}" for a, v in m.get("by_arm", {}).items()}}
               for name, m in models.items() if m.get("by_arm")])
        st.caption("Cells show ROC AUC / LogLoss.")
    with tabs[1]:
        lead(f"PEHE against the simulator's known effects ({evaluation.get('pehe_convention', 'root convention')}). "
             "Real experiments cannot compute this.")
        table([{"Model": MODEL_LABELS.get(name, name),
                **{actions[int(a)]: f"{v * 100:.2f} pp" for a, v in (m.get("pehe_by_arm") or {}).items()},
                "All arms": f"{m['pehe'] * 100:.2f} pp" if m.get("pehe") is not None else "—"}
               for name, m in models.items() if m.get("pehe") is not None])
        choice = st.selectbox("Model", [n for n, m in models.items() if m.get("scatter")], index=None,
                              placeholder=MODEL_LABELS.get(selected, selected), format_func=MODEL_LABELS.get,
                              key=f"scatter_{record['release_id']}") or selected
        scatter = models[choice].get("scatter")
        if scatter:
            identity_scatter(pd.DataFrame({"true": scatter["true"], "predicted": scatter["predicted"]}),
                             "true", "predicted", f"True effect of {actions[arm]}", "Predicted effect")
            st.caption("800 sampled test users. Points on the dashed line are exact.")
    with tabs[2]:
        coverage = evaluation["coverage_axis"]
        names = st.multiselect("Models", list(models), default=[selected, "risk"], format_func=MODEL_LABELS.get,
                               key=f"gain_{record['release_id']}")
        rows = [{"Coverage": c, "Series": MODEL_LABELS.get(name, name), "Gain": g}
                for name in names for c, g in zip(coverage, models[name]["gain_curve"], strict=True)]
        total = models[selected]["gain_curve"][-1]
        rows += [{"Coverage": c, "Series": "Random targeting", "Gain": c * total} for c in coverage]
        chart = alt.Chart(pd.DataFrame(rows)).mark_line(point=True).encode(
            x=alt.X("Coverage:Q", axis=alt.Axis(format="%")),
            y=alt.Y("Gain:Q", title="Extra ordering users per eligible user"), color="Series:N",
            strokeDash=alt.condition(alt.datum.Series == "Random targeting", alt.value([4, 4]), alt.value([0])))
        _chart(chart)
        paired = evaluation.get("paired", {}).get("qini_selected_minus_risk")
        st.caption("DR-estimated cumulative gain when the top share is given the coupon. Qini is the area between a "
                   "curve and the random line." + (f" Selected minus risk ranking: Qini {ci(paired, 1, 4, '')}." if paired else ""))
        toc = [{"Coverage": c, "Series": MODEL_LABELS.get(name, name), "TOC": t}
               for name in names for c, t in zip(coverage[1:], models[name].get("toc_curve", []), strict=False)]
        if toc:
            chart = alt.Chart(pd.DataFrame(toc)).mark_line().encode(
                x=alt.X("Coverage:Q", axis=alt.Axis(format="%")),
                y=alt.Y("TOC:Q", title="Top-share effect minus average effect", axis=alt.Axis(format="%")), color="Series:N")
            _chart(chart, 220)
            st.caption("Targeting operating characteristic. RATE (AUTOC) is its average over 5–100% coverage; "
                       "the top 5% is left out by the 21-point grid.")
    with tabs[3]:
        model = models[selected]
        choice = st.segmented_control("Coupon arm", [1, 2, 3], default=arm, format_func=lambda a: actions[a],
                                      key=f"calibration_arm_{record['release_id']}") or arm
        bins = model.get("calibration_by_arm", {}).get(str(choice), [])
        if bins:
            data = pd.DataFrame(bins).assign(lower=lambda d: d.estimated_effect - 1.96 * d.se,
                                              upper=lambda d: d.estimated_effect + 1.96 * d.se)
            identity_scatter(data, "predicted_effect", "estimated_effect", "Mean predicted uplift",
                             "DR-estimated uplift (95% CI)", "lower", "upper")
            table([{"Bin": i + 1, "Users": b["n"], f"{actions[choice]} users": b["n_arm"], "Control users": b["n_control"],
                    "Predicted": pp(b["predicted_effect"]), "Estimated": pp(b["estimated_effect"]),
                    "95% CI": f"{(b['estimated_effect'] - 1.96 * b['se']) * 100:+.2f} to "
                              f"{(b['estimated_effect'] + 1.96 * b['se']) * 100:+.2f}"} for i, b in enumerate(bins)])
        else:
            st.info("The selected model gives every user the same score, so there is nothing to calibrate by bin.")
        if model.get("calibration_test"):
            test_ = model["calibration_test"]
            st.caption(f"Per-bin check for {actions[arm]}: χ² = {test_['chi_square']:.1f} on {test_['df']} bins, "
                       f"p = {test_['p']:.3f}. A small p means the predicted effects disagree with the measured ones.")
        if model.get("blp"):
            blp = model["blp"]
            st.caption(f"Best linear predictor for {actions[arm]}: slope {blp['slope']:.2f} (SE {blp['slope_se']:.2f}). "
                       "A slope near 1 means score differences match effect differences; above 0 means the ranking carries signal.")
    with tabs[4]:
        value = evaluation.get("value_by_coverage")
        if value:
            metric = st.segmented_control("Value", ["profit", "outcome"], default="profit",
                                          format_func=lambda m: "Net contribution $/user" if m == "profit"
                                          else "Extra ordering users", key=f"value_{record['release_id']}") or "profit"
            rows = [{**point, "Series": name} for name, curves in value["curves"].items() for point in curves[metric]]
            band_chart(rows, "coverage", "Per eligible user vs no coupon", rule=0.0,
                       y_format="$.2f" if metric == "profit" else "%")
            st.caption(f"{value['note']} Operating coverage {pct(value['operating_coverage'], 0)}.")
        offline = record.get("offline_policy")
        if offline:
            heading("Budgeted candidate against the incumbent (same users)",
                    f"{offline['method']}. Values are per eligible user.")
            table([{"Quantity": label, "Estimate [95% CI]": ci(offline[key], scale, digits, unit)}
                   for label, key, scale, digits, unit in (
                       ("Extra ordering users: candidate vs no coupon", "candidate_increment", 100, 2, "pp"),
                       ("Extra ordering users: incumbent vs no coupon", "incumbent_increment", 100, 2, "pp"),
                       ("Candidate minus incumbent", "outcome_difference", 100, 2, "pp"),
                       ("Net contribution: candidate vs no coupon", "candidate_profit", 1, 3, "$"),
                       ("Net contribution: candidate minus incumbent", "profit_difference", 1, 3, "$"),
                       ("Coupon cost: candidate vs no coupon", "candidate_cost", 1, 3, "$"))])
    with tabs[5]:
        online = record.get("online", {})
        effect = online.get("effects", {}).get("outcome")
        lead("Level 6 comes from the independent randomized policy test in stage 8. Offline levels choose the "
             "candidate; only the online test shows its real increment.")
        if effect:
            st.metric("Candidate minus incumbent, order rate", ci(effect), help="Final read, intention to treat.")
            st.caption(f"Decision: {online['decision']}. See stage 8 for guardrails.")
    with tabs[6]:
        gates(record)


def gates(record: dict) -> None:
    rows = record.get("promotion_gates")
    if not rows:
        st.info("Promotion gates are recorded for rounds run after this report version.")
        return
    passed = all(row["passed"] for row in rows)
    verdict(passed, "Promotion gate · " + ("all seven conditions pass" if passed else
                                            f"{sum(not r['passed'] for r in rows)} of 7 conditions not met"),
            "Conditions from Uplift System Notes section 4.1. A simulated round is never promoted to serving.")
    table([{"Condition": row["gate"], "Result": check(row["passed"]), "Evidence": row["evidence"]} for row in rows])


# Stage 6 · Policy ------------------------------------------------------------------------------

def policy(record: dict, folder: Path) -> None:
    stage = record["stages"]["Policy"]
    actions = record["actions"]
    lead("Net value of giving action w to user x: NetValue(x, w) = predicted extra gross value − expected coupon cost, "
         "in US$ per user. Only actions with positive predicted uplift are allowed; everyone else keeps no coupon.")
    table([{"Setting": "Objective", "Value": stage["objective"]},
           {"Setting": "Coverage cap", "Value": pct(stage["coverage_cap"], 0)},
           {"Setting": "Budget", "Value": "US$1.00 reserved discount per eligible user"},
           {"Setting": "Fallback", "Value": f"{stage['fallback']} (no coupon) for unsupported users"},
           {"Setting": "Incumbent", "Value": stage["incumbent"]}])
    rules = stage.get("rules")
    if rules:
        heading("Decision rules on the same held-out users", rules["note"])
        table([{"Rule": r["rule"], "Coverage": pct(r["coverage"]),
                "Action mix": " · ".join(f"{k} {v:,}" for k, v in r["actions"].items() if v and k != actions[0]),
                "Extra ordering users [95% CI]": ci(r["incremental_orderers"]),
                "Net contribution $/user [95% CI]": ci(r["incremental_profit"], 1, 3, ""),
                "Coupon cost $/user": f"{r['incremental_cost']['estimate']:.3f}",
                "Net iROI [95% CI]": ci(r["net_iroi"], 1, 2, "") if r["net_iroi"] else "—",
                "Model-expected net $/user": round(r["expected_net"], 3)} for r in rules["rules"]])
        error_bars([{"Rule": r["rule"], **r["incremental_profit"]} for r in rules["rules"]], "Rule",
                   "Net contribution per eligible user vs no coupon (US$)")
    comparisons = record.get("treatment", {}).get("comparisons", {})
    arms = record.get("treatment", {}).get("arms", {})
    if comparisons:
        heading("Treatment response curve", "Measured effect of each coupon level in the randomized experiment "
                "(all users), with the cost it adds. Gains that shrink as the discount grows mean the extra spend "
                "buys less.")
        rows = [{"level": 0, "Arm": actions[0], "estimate": 0.0, "lower": 0.0, "upper": 0.0}]
        rows += [{"level": int(a), "Arm": actions[int(a)], "estimate": c["primary_cuped"]["effect"],
                  "lower": c["primary_cuped"]["lower"], "upper": c["primary_cuped"]["upper"]} for a, c in comparisons.items()]
        data = pd.DataFrame(rows)
        base = alt.Chart(data).encode(x=alt.X("Arm:N", sort=None, title=None))
        _chart(base.mark_line(point=True, color=BLUE).encode(y=alt.Y("estimate:Q", title="Uplift in order rate",
                                                                     axis=alt.Axis(format="%")))
               + base.mark_rule(color=BLUE).encode(y="lower:Q", y2="upper:Q"), 240)
        previous = 0.0
        table_rows = []
        for a, c in comparisons.items():
            effect = c["primary_cuped"]["effect"]
            table_rows.append({"Arm": actions[int(a)], "Uplift": pp(effect), "Marginal vs previous level": pp(effect - previous),
                               "Coupon cost / user": money(arms[a]["cost"], 3),
                               "Net contribution / user vs control": ci(c["profit"], 1, 3, "$"),
                               "Cost per extra ordering user": money(c["incremental_user_cost"])})
            previous = effect
        table(table_rows)
    predicted = stage.get("predicted_by_action")
    if predicted:
        st.caption("Selected model's mean predicted uplift: " + " · ".join(f"{k} {pp(v)}" for k, v in predicted.items()
                                                                         if k != actions[0]))


# Stage 7 · Budget optimize -------------------------------------------------------------------

def budget(record: dict, folder: Path) -> None:
    stage = record["stages"]["Budget optimize"]
    plan, comparison = stage["candidate"], stage.get("comparison")
    cols = st.columns(5)
    cols[0].metric("Eligible users", f"{plan['eligible']:,}")
    cols[1].metric("Budget (reserved $)", money(plan["budget"], 0))
    cols[2].metric("Utilization", pct(plan["budget_utilization"]))
    cols[3].metric("Coverage (cap)", f"{pct(plan['coverage'])} ({pct(plan['cap'] / plan['eligible'], 0)})")
    cols[4].metric("Expected net value", money(plan["expected_net"], 0))
    lead("Each user gets at most one action, total reserved discount stays within the budget, and at most the "
         "coverage cap is treated. " + (comparison["constraint"] if comparison else ""))
    heading("Action mix", "Candidate (net value) against incumbent (risk ranking with a fixed coupon).")
    table([{"Policy": name, **{record["actions"][int(a)]: n for a, n in item["actions"].items()},
            "Reserved $": round(item["reserved_cost"], 0), "Expected coupon cost $": round(item["expected_cost"], 0),
            "Expected extra ordering users": round(item["expected_incremental_outcomes"], 1)}
           for name, item in (("Candidate", plan), ("Incumbent", stage["incumbent"]))])
    if comparison:
        heading("Greedy against exact allocation (multiple-choice knapsack)", comparison["value_unit"] + ".")
        table([{"Method": "Greedy (net value per reserved $)" if name == "greedy" else "Exact MILP (HiGHS)",
                "Status": m["status"], "Objective $": round(m.get("objective", 0), 1), "Reserved $": round(m.get("reserved", 0), 1),
                "Treated": m.get("treated"), "Expected extra ordering users": round(m.get("expected_incremental_orderers", 0), 1),
                "Seconds": m.get("seconds"),
                "Mix": " · ".join(f"{k} {v:,}" for k, v in m.get("actions", {}).items())} for name, m in comparison["methods"].items()])
        if comparison.get("gap") is not None:
            st.caption(f"The exact solution is {comparison['gap']:.1%} higher than greedy on the same matrix. Greedy "
                       "ranks by value per reserved dollar, but here the 20% coverage cap binds, so treatment slots are "
                       "the scarce resource and taking a user's cheap coupon first can block a better one. The frozen "
                       "policy of this round keeps greedy; the next round should register the exact solver (greedy as "
                       "fallback) before it sees outcomes.")
        heading("Value matrix sample", "Rows for users whose greedy and exact choices differ, plus treated and untreated examples.")
        table([{"User": r["user_id"], "Action": r["action"], "Predicted uplift": pp(r["effect"]),
                "Reserved $": r["reserved_cost"], "Expected cost $": round(r["expected_cost"], 3),
                "Extra gross $": round(r["gross"], 3), "Net $": round(r["net"], 3),
                "Greedy": "✓" if r["greedy"] else "", "Exact": "✓" if r["exact"] else ""} for r in comparison["sample"]])
        heading("Budget sweep (greedy, model-expected values)")
        sweep = pd.DataFrame(comparison["sweep"])
        _chart(alt.Chart(sweep).mark_line(point=True, color=BLUE).encode(
            x=alt.X("budget_per_user:Q", title="Budget per eligible user (US$)"),
            y=alt.Y("objective_per_user:Q", title="Expected net value per user (US$)")), 220)


# Stage 8 · Online test -----------------------------------------------------------------------

def online_test(record: dict, folder: Path) -> None:
    online = record.get("online")
    if not online:
        st.info("The policy test did not run in this round.")
        return
    stage = record["stages"]["Online test"]
    decision = online["decision"]
    verdict(decision == "advance" or None if decision in ("advance", "hold", "wait") else False,
            f"Final read · {decision.capitalize()}",
            {"advance": "Primary lift clears the minimum and all guardrails hold. Advance one rollout stage.",
             "hold": "No guardrail is broken, but the primary interval does not clear the minimum useful lift. "
                     "Keep the incumbent and collect more evidence.",
             "wait": "Outcomes are not mature yet.", "revert": "A harm rule was crossed. Roll back to the incumbent.",
             "investigate": "A data or execution check failed."}.get(decision, ""))
    lead(f"A new, independent population of {stage['population']:,} simulated users was randomized between the frozen "
         "candidate policy and the incumbent. The estimand is the effect of operating the policy end to end, "
         "Δ = E[Y(candidate) − Y(incumbent)], read as a difference in means over all assigned users.")
    shares = online.get("planned_shares", {})
    power = online.get("planned_power", {})
    margins = record_spec(folder)
    table([{"Item": "Split", "Value": " · ".join(f"{k} {v:.1%}" for k, v in shares.items())},
           {"Item": "Assigned / final read (UTC)", "Value": f"{stage['assigned_at'][:16]} / {stage['final_read'][:16]}"},
           {"Item": "Shadow scoring parity", "Value": check(stage.get("shadow_scoring_parity", False))},
           {"Item": "Planned power", "Value": f"{power.get('approximate_power', 0):.0%} to detect +{margins['minimum_lift'] * 100:.1f} pp at α 0.05"
            if power.get("available") else "—"}])
    if "effects" in online:
        heading("Readout · final")
        arms = online["arms"]
        effects = online["effects"]
        rows = [{"Metric": "Assigned users", "Incumbent": f"{arms['Incumbent']['n']:,}",
                 "Candidate": f"{arms['Candidate']['n']:,}", "Candidate − incumbent [95% CI]": "Planned 50 / 50",
                 "Acceptance rule": "Allocation and delivery checks pass",
                 "Result": check(online["audit"]["status"] != "investigate")}]
        primary = effects["outcome"]
        rows.append({"Metric": "7-day order rate", "Incumbent": pct(arms["Incumbent"]["outcome"], 2),
                     "Candidate": pct(arms["Candidate"]["outcome"], 2), "Candidate − incumbent [95% CI]": ci(primary),
                     "Acceptance rule": f"Lower bound ≥ +{margins['minimum_lift'] * 100:.1f} pp",
                     "Result": check(primary["lower"] >= margins["minimum_lift"])})
        rows.append({"Metric": "Coupon cost per user", "Incumbent": money(arms["Incumbent"]["cost"], 3),
                     "Candidate": money(arms["Candidate"]["cost"], 3),
                     "Candidate − incumbent [95% CI]": ci(effects["cost"], 1, 3, "$"),
                     "Acceptance rule": "Within reserved budget", "Result": check(not any("cost" in a for a in online.get("alerts", [])))})
        rows.append({"Metric": "Net contribution per user", "Incumbent": money(arms["Incumbent"]["profit"], 3),
                     "Candidate": money(arms["Candidate"]["profit"], 3),
                     "Candidate − incumbent [95% CI]": ci(effects["profit"], 1, 3, "$"),
                     "Acceptance rule": f"Lower bound ≥ −${margins['profit_margin']:.2f}",
                     "Result": check(effects["profit"]["lower"] >= -margins["profit_margin"])})
        rows.append({"Metric": "28-day orders per user", "Incumbent": f"{arms['Incumbent']['long_outcome']:.3f}",
                     "Candidate": f"{arms['Candidate']['long_outcome']:.3f}",
                     "Candidate − incumbent [95% CI]": ci(effects["long_outcome"], 1, 3, ""),
                     "Acceptance rule": f"Lower bound ≥ −{margins['long_margin']:.2f}",
                     "Result": check(effects["long_outcome"]["lower"] >= -margins["long_margin"])})
        table(rows)
        if online.get("cost_per_incremental_outcome") is not None:
            st.caption(f"Cost per extra ordering user: {money(online['cost_per_incremental_outcome'])}.")
        early = online.get("early", {})
        st.caption(f"Early read at the 7-day maturity: {early.get('decision')} (28-day guardrail still pending).")
        holdout = online.get("versus_holdout")
        if holdout:
            heading("Each policy against the long-term holdout (no coupon)")
            table([{"Policy": name, "Order rate [95% CI]": ci(v["outcome"]), "Net contribution $": ci(v["profit"], 1, 3, ""),
                    "28-day orders": ci(v["long_outcome"], 1, 3, "")} for name, v in holdout.items()])
    audit = online["audit"]
    heading("Execution checks")
    names = {"-2": "Exploration", "-1": "Long-term holdout", "0": "Incumbent", "1": "Candidate"}
    table([{"Group": names.get(k, k), "Assigned": v["assigned"], "Coupons intended": v["intended"],
            "Delivered": v["delivered"], "Delivery failure": pct(v["failure_rate"], 2),
            "Checkout error": pct(v.get("checkout_error")), "Cancel or refund": pct(v.get("cancel_or_refund"))}
           for k, v in audit.get("delivery", {}).items()])
    st.caption(f"Policy split test p = {audit['allocation']['srm_p']:.3f}. Alerts: {', '.join(online.get('alerts', [])) or 'none'}.")
    heading("Rollout stages")
    table([{"Stage": "Shadow", "Check": "Frozen model reloaded and scores matched exactly", "Status": check(stage.get("shadow_scoring_parity", False))},
           {"Stage": "Canary", "Check": "Delivery, logging and cost within limits", "Status": check(not online.get("alerts"))},
           {"Stage": "Policy test", "Check": "Primary and guardrails against margins", "Status": decision.capitalize()},
           {"Stage": "Ramp", "Check": "Reviewer approval with verified rollback", "Status": "Blocked: simulated evidence"}])


@st.cache_data(show_spinner=False)
def _spec(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def record_spec(folder: Path) -> dict:
    path = folder / "spec.json"
    return _spec(str(path), path.stat().st_mtime)["online"]


# Stage 9 · Record: version control ---------------------------------------------------------

def version_control(record: dict, folder: Path, manifest: dict) -> None:
    lead("Every file of the round is hashed into manifest.json, so the evidence can be checked and the release can "
         "be rolled back to its parent.")
    table([{"Reference": "Round", "Value": manifest["round_id"]}, {"Reference": "Release", "Value": manifest["release_id"]},
           {"Reference": "Parent / rollback", "Value": f"{manifest['parent_release'] or 'none'} / {manifest['rollback_release'] or 'none'}"},
           {"Reference": "Plan", "Value": f"{manifest['plan_reference']} ({manifest['plan_version']})"},
           {"Reference": "Feature contract", "Value": manifest["feature_version"]},
           {"Reference": "Estimator", "Value": MODEL_LABELS.get(manifest["estimator"], manifest["estimator"])},
           {"Reference": "MLflow model", "Value": f"{manifest['mlflow']['model_name']} v{manifest['mlflow']['version']}"
            if manifest.get("mlflow") and "version" in manifest["mlflow"] else "Not registered"},
           {"Reference": "Optimizer", "Value": manifest["optimizer"]},
           {"Reference": "Decision / gates passed", "Value": f"{manifest['decision']} / {manifest['gates_passed']}"},
           {"Reference": "Results folder", "Value": shown(folder)},
           {"Reference": "Data folder", "Value": shown(data_folder(folder))}])
    heading("Stored files", "Data and evidence for this round. CSV files are gzip-compressed.")
    rows = []
    for kind, base, hashes in (("Result", folder, manifest["artifacts"]),
                               ("Data", data_folder(folder), manifest.get("data", {}))):
        for name, sha in hashes.items():
            path = base / name
            rows.append({"File": name, "Kind": kind,
                         "Size (KB)": round(path.stat().st_size / 1024, 1) if path.is_file() else None,
                         "SHA-256": sha[:16] + "…"})
    table(rows)


# Stage 9 · Record: the refreshed user snapshot -----------------------------------------------

def refresh(record: dict, folder: Path) -> None:
    data = record["stages"]["Record"]["refreshed_snapshot"]
    cols = st.columns(4)
    cols[0].metric("Users in new snapshot", f"{data['rows']:,}")
    cols[1].metric("Kept from policy test", f"{data.get('retained', 0):,}")
    cols[2].metric("Entering", f"{data.get('entering', 0):,}")
    cols[3].metric("Leaving", f"{data.get('leaving', 0):,}")
    history = data.get("treatment_history")
    shift = data.get("shift_vs_training")
    table([{"Check": "Cohort transition", "Result": f"{data.get('retained', 0):,} stay, {data.get('leaving', 0):,} leave, "
            f"{data.get('entering', 0):,} enter", "Follow-up": "Compare newcomers with the training population."},
           {"Check": "Treatment history", "Result": f"{pct(history['any_prior_delivery'])} had a delivered coupon; "
            f"{pct(history['delivered_last_7_days'])} in the last 7 days" if history else "—",
            "Follow-up": "Exposure count and days since delivery enter the snapshot for the next round."},
           {"Check": "Outcome maturity", "Result": f"Policy test read at {data.get('previous_read', '')[:16]} with both windows mature",
            "Follow-up": "Link the mature readout; newer cohorts stay pending."},
           {"Check": "Shift against training", "Result": f"{pct(shift['outside_share'], 2)} outside support, max PSI "
            f"{shift['max_psi']:.3f}" if shift else "—", "Follow-up": "Fallback to control for unsupported users."},
           {"Check": "Versions", "Result": f"New snapshot at {data['cutoff'][:16]} with {data['feature_version']}",
            "Follow-up": "New data reference, same feature definitions."}])
    if history:
        heading("Prior coupon deliveries")
        counts = pd.DataFrame({"Deliveries": list(history["prior_delivery_counts"]),
                               "Users": list(history["prior_delivery_counts"].values())})
        _chart(alt.Chart(counts).mark_bar(color=BLUE).encode(x=alt.X("Deliveries:N"), y="Users:Q"), 180)
    if data.get("summary"):
        heading("Summary statistics of the new snapshot")
        st.dataframe(pd.DataFrame(data["summary"]), hide_index=True, width="stretch")


# Stage 10 · Monitor --------------------------------------------------------------------------

def monitoring(record: dict, folder: Path) -> None:
    data = record["monitoring"]
    weekly = data.get("weekly")
    verdict(data["status"] == "pass" and not (weekly or {}).get("alerts"),
            f"Monitoring · {data['status']}", f"Owner: {data['owner']}. Refreshed snapshot: "
            f"{pct(data['outside_share'], 2)} outside training support. " +
            ("Weekly alerts: none." if weekly and not weekly["alerts"] else ""))
    if not weekly:
        psi = pd.Series(data["feature_psi"], name="PSI").sort_values(ascending=False)
        st.bar_chart(psi)
        return
    thresholds = weekly["thresholds"]
    lead(f"{len(weekly['weeks'])} simulated production weeks with the {weekly['serving_policy'].lower()} policy serving, "
         f"a {pct(thresholds['holdout_share'], 0)} holdout and exploration traffic. {weekly['note']} Read at "
         f"{weekly['read_at'][:10]}.")
    weeks = weekly["weeks"]
    tabs = st.tabs(["Data", "Treatment", "Effect", "Policy", "Alert log"])
    with tabs[0]:
        st.caption("Have inputs shifted? Are outcomes mature enough to read?")
        rows = [{"week": w["week"], "Series": "Outside support", "value": w["data"]["outside_share"]} for w in weeks]
        rows += [{"week": w["week"], "Series": "Max PSI", "value": w["data"]["max_psi"]} for w in weeks]
        trend(rows, "Share / PSI", [thresholds["max_ood"], thresholds["max_psi"]])
        table([{"Week": w["week"], "Cohort cutoff": w["cutoff"][:10],
                "7-day read": (w.get("primary_read_at") or "")[:10], "28-day read": (w.get("long_read_at") or "pending")[:10],
                "Users": w["users"], "Outside support": pct(w["data"]["outside_share"], 2),
                "Max PSI": f"{w['data']['max_psi']:.4f} ({w['data']['top_psi_feature']})",
                "7-day labels mature": pct(w["data"]["primary_mature"], 0), "28-day labels mature": pct(w["data"]["long_mature"], 0)}
               for w in weeks])
    with tabs[1]:
        st.caption("Does the treatment rate match expectations? Do holdout and exploration keep their shares and support?")
        rows = [{"week": w["week"], "Series": s, "value": v} for w in weeks for s, v in (
            ("Treated share (serving)", w["treatment"]["treated_share_serving"]),
            ("Holdout share", w["treatment"]["holdout_share"]), ("Exploration share", w["treatment"]["exploration_share"]))]
        trend(rows, "Share of users", [thresholds["holdout_share"]])
        table([{"Week": w["week"], **{k: pct(v) for k, v in w["treatment"]["serving_action_mix"].items()},
                "Smallest exploration arm": pct(w["treatment"]["exploration_min_action_share"]),
                "Delivery failure": pct(w["treatment"]["delivery_failure"], 2),
                "Budget used": pct(w["treatment"]["budget_utilization"])} for w in weeks])
    with tabs[2]:
        st.caption("Has measured uplift or predicted effect changed? Measured lift compares serving users with the holdout.")
        rows = [{"week": w["week"], **w["effect"]["lift_vs_holdout"], "estimate": w["effect"]["lift_vs_holdout"]["effect"],
                 "Series": "Weekly lift vs holdout (95%)"} for w in weeks if w["effect"]["lift_vs_holdout"]]
        rows += [{"week": w["week"], **w["effect"]["cumulative_lift"], "estimate": w["effect"]["cumulative_lift"]["effect"],
                  "Series": f"Cumulative lift ({weekly.get('cumulative_confidence', 0.95):.1%})"}
                 for w in weeks if w["effect"].get("cumulative_lift")]
        rows += [{"week": w["week"], "estimate": w["effect"]["predicted_effect_treated"] * (w["treatment"]["treated_share_serving"]),
                  "lower": None, "upper": None, "Series": "Predicted lift (model)"} for w in weeks
                 if w["effect"]["predicted_effect_treated"] is not None]
        band_chart(rows, "week", "Order-rate lift", rule=-thresholds["harm_margin"], x_format="d", y_format="%")
        st.caption(f"Dashed line: harm margin −{thresholds['harm_margin'] * 100:.1f} pp. The rollback rule reads the "
                   "cumulative interval, adjusted for the planned number of weekly looks. Predicted lift = mean "
                   "predicted effect of treated users × treated share.")
        segments = sorted({k for w in weeks for k in w["effect"]["segments"]})
        table([{"Segment": s, **{f"Week {w['week']}": f"{pp(w['effect']['segments'][s]['observed_lift']['effect'], 1)} "
                                                    f"(pred {pp(w['effect']['segments'][s]['predicted_effect_treated'], 1)})"
                                 for w in weeks if s in w["effect"]["segments"] and w["effect"]["segments"][s]["observed_lift"]}}
               for s in segments])
        st.caption("Cells: measured lift vs holdout (predicted effect among treated users). Segment holdouts are small.")
    with tabs[3]:
        st.caption("Has cost per extra outcome risen? Has a long-term guardrail been reached?")
        rows = [{"week": w["week"], "Series": "Net contribution vs holdout ($/user)",
                 "estimate": w["effect"]["profit_vs_holdout"]["effect"], "lower": w["effect"]["profit_vs_holdout"]["lower"],
                 "upper": w["effect"]["profit_vs_holdout"]["upper"]} for w in weeks if w["effect"]["profit_vs_holdout"]]
        rows += [{"week": w["week"], "Series": "28-day orders vs holdout", "estimate": w["policy"]["long_vs_holdout"]["effect"],
                  "lower": w["policy"]["long_vs_holdout"]["lower"], "upper": w["policy"]["long_vs_holdout"]["upper"]}
                 for w in weeks if w["policy"]["long_vs_holdout"]]
        band_chart(rows, "week", "Difference vs holdout", rule=0.0, x_format="d")
        table([{"Week": w["week"], "Coupon cost per user": money(w["policy"]["cost_per_user"], 3),
                "Cost per extra ordering user": money(w["policy"]["cost_per_incremental_orderer"]),
                "28-day orders vs holdout": ci(w["policy"]["long_vs_holdout"], 1, 3, "") if w["policy"]["long_vs_holdout"]
                else "Pending",
                "Cumulative 28-day orders (adjusted)": ci(w["policy"].get("cumulative_long"), 1, 3, "")
                if w["policy"].get("cumulative_long") else "Pending"} for w in weeks])
    with tabs[4]:
        alerts = weekly["alerts"] + data.get("alerts", [])
        if alerts:
            table(alerts)
        else:
            st.success("No monitor crossed its threshold.")
        table([{"Monitor": "Outside support", "Threshold": pct(thresholds["max_ood"], 0), "Action": "Fall back to control"},
               {"Monitor": "Feature PSI", "Threshold": thresholds["max_psi"], "Action": "Investigate drift"},
               {"Monitor": "Holdout share", "Threshold": f"{pct(thresholds['holdout_share'], 0)} ± 1 pp", "Action": "Check assignment"},
               {"Monitor": "Cumulative lift vs holdout", "Threshold": f"adjusted upper bound < −{thresholds['harm_margin'] * 100:.1f} pp",
                "Action": "Pause ramp, roll back"},
               {"Monitor": "Cumulative 28-day orders", "Threshold": f"adjusted upper bound < −{thresholds['long_margin']}",
                "Action": "Review guardrail"}])


def trend(rows: list[dict], title: str, rules: list[float]) -> None:
    chart = alt.Chart(pd.DataFrame(rows)).mark_line(point=True).encode(
        x=alt.X("week:O", title="Week"), y=alt.Y("value:Q", title=title), color="Series:N")
    lines = alt.Chart(pd.DataFrame({"y": rules})).mark_rule(color=RED, strokeDash=[4, 4]).encode(y="y:Q")
    _chart(chart + lines, 220)


RENDERERS = {0: etl, 1: treatment, 2: diagnostics, 3: estimate, 4: evaluate, 5: policy, 6: budget,
             7: online_test, 9: monitoring}


def render(stage: int, record: dict, folder: Path, manifest: dict) -> bool:
    """Draw a stage report. Returns False when the round has no evidence for the stage."""
    if stage == 8:
        version_control(record, folder, manifest)
        if "refreshed_snapshot" in record["stages"].get("Record", {}):
            heading("Refreshed user snapshot", "The ETL step rebuilds the snapshot after the policy test, "
                    "with each user's coupon exposure history, for the next round.")
            refresh(record, folder)
        return True
    needs = {0: "ETL", 1: "Treatment", 2: "Data diagnose", 3: "Estimate", 4: "evaluation", 5: "Policy",
             6: "Budget optimize", 7: "online", 9: "monitoring"}
    key = needs.get(stage)
    if key is None or (key not in record["stages"] and key not in record):
        return False
    RENDERERS[stage](record, folder)
    return True

