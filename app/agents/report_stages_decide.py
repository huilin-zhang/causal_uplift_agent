"""Report · stage reports 9 and 10: Monitor and Record (8: report_stages_online.py; 6, 7: report_stages_policy.py).

Same rule as report_stages.py: every section of the web app's stage page, in the same order.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

from app.agents.report import RECORD_STEM
from app.agents.report_charts import BLUE, band_chart, finish, trend
from app.agents.report_fmt import ci, label, money, pct, pp
from app.agents.report_format import Doc
from app.agents.report_stages import Context, gates

# Stage 10 · Record ------------------------------------------------------------------------------

SELF_HASH_NOTE = (f"This list leaves out the files of this Record report ({RECORD_STEM}.*) and manifest.json: a file "
                  "cannot hold its own hash. manifest.json hashes all of them.")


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


# Stage 9 · Monitor ----------------------------------------------------------------------------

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
        doc.tab("Promotion gate")
        gates(doc, ctx.record)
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

    doc.tab("Promotion gate")
    gates(doc, ctx.record)
