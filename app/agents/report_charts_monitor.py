"""Report · charts of stage 9 (Monitor) and of stage 8 Tab 4 (online policy against the prediction baseline).

Hand-written Vega-Lite specs, ported from work/web_report_markdown_20261128/run003/work/build_monitor_figures.py
and build_baseline_figure.py. Each builder takes values from round.json and returns a RawSpec.
"""

from __future__ import annotations

from app.agents.report_charts import VEGA_LITE, RawSpec

BLUE, ORANGE, AQUA, DARK, LIGHT, GRAY, INK, MUTED = ("#257de0", "#f47230", "#00b894", "#1f5fbf", "#9cc3ef",
                                                      "#8c8c8c", "#191919", "#666666")
AXIS = {"labelFontSize": 11, "titleFontSize": 12, "labelColor": MUTED, "titleColor": MUTED,
        "gridColor": "#e7e7e7", "domainColor": "#c2c2c2", "tickColor": "#c2c2c2"}
CONFIG = {"view": {"stroke": None}, "background": "#ffffff", "axis": AXIS,
          "legend": {"orient": "bottom", "title": None, "labelColor": INK, "labelFontSize": 11},
          "title": {"anchor": "start", "fontSize": 14, "color": INK, "subtitleColor": MUTED, "subtitleFontSize": 11}}


def _spec(body: dict) -> RawSpec:
    return RawSpec({"$schema": f"https://vega.github.io/schema/vega-lite/{VEGA_LITE.replace('_', '.')}.json",
                    "config": CONFIG, **body})


def stratum_label(stratum: str) -> str:
    threshold, lifecycle = stratum.split(":")
    return f"${threshold} threshold, {lifecycle}"


def feature_psi(features: list[dict], weekly: dict, structure: dict, watch: float, drift: float) -> RawSpec:
    """PSI per feature on a log scale: pooled (blue) and each week (gray), with the watch and drift lines."""
    rows, order = [], []
    for f in features:
        order.append(f["feature"])
        rows.append({"feature": f["feature"], "kind": "All weeks pooled", "psi": max(f["psi"], 1e-5)})
        rows += [{"feature": f["feature"], "kind": "One week", "psi": max(values[f["feature"]], 1e-5)}
                 for values in weekly.values()]
    for key, label in (("lifecycle", "User mix: lifecycle"), ("stratum", "User mix: strata")):
        order.append(label)
        rows.append({"feature": label, "kind": "All weeks pooled", "psi": max(structure[key]["psi"], 1e-5)})
        rows.append({"feature": label, "kind": "One week", "psi": max(structure[key]["max_week_psi"], 1e-5)})
    domain = [1e-5, max(0.5, 2 * drift)]
    scale = {"type": "log", "domain": domain}
    kinds = ["All weeks pooled", "One week"]
    return _spec({
        "title": {"text": "Feature drift: PSI per feature",
                  "subtitle": f"Blue: all weeks pooled. Gray: each week. Dashed lines: {watch:g} (watch) and "
                              f"{drift:g} (drift)."},
        "width": 620, "height": 330,
        "layer": [
            {"data": {"values": [{"v": watch}, {"v": drift}]}, "mark": {"type": "rule", "strokeDash": [4, 3], "color": GRAY},
             "encoding": {"x": {"field": "v", "type": "quantitative", "scale": scale}}},
            *({"data": {"values": [{"v": v, "t": t}]},
               "mark": {"type": "text", "y": -8, "align": align, "fontSize": 11, "color": MUTED},
               "encoding": {"x": {"field": "v", "type": "quantitative", "scale": scale}, "text": {"field": "t"}}}
              for v, t, align in ((watch, f"{watch:g} watch ", "right"), (drift, f" {drift:g} drift", "left"))),
            {"data": {"values": rows}, "mark": {"type": "point", "filled": True, "stroke": "#ffffff", "strokeWidth": 2},
             "encoding": {"x": {"field": "psi", "type": "quantitative", "title": "PSI against training users (log scale)",
                                "scale": scale, "axis": {"format": "~g", "values": [1e-5, 1e-4, 1e-3, 0.01, watch, drift]}},
                          "y": {"field": "feature", "type": "nominal", "sort": order, "title": None,
                                "axis": {"labelColor": INK}},
                          "color": {"field": "kind", "type": "nominal", "scale": {"domain": kinds, "range": [BLUE, "#b5b5b5"]}},
                          "size": {"field": "kind", "type": "nominal", "scale": {"domain": kinds, "range": [110, 40]},
                                   "legend": None},
                          "order": {"field": "kind", "sort": "descending"},
                          "tooltip": [{"field": "feature"}, {"field": "kind"}, {"field": "psi", "format": ".5f"}]}}]})


def coupon_mix(baseline: list[float], weeks: list[dict], actions: list[str]) -> RawSpec:
    """Weekly share of serving users given each coupon (solid) against the online test's candidate arm (dashed)."""
    palette = (BLUE, ORANGE, AQUA, DARK)
    names = actions[1:]
    colors = {name: palette[i % len(palette)] for i, name in enumerate(names)}
    refs = [{"name": name, "share": 100 * baseline[i]} for i, name in enumerate(names, start=1)]
    lines = [{"name": name, "week": w["week"], "share": 100 * w["mix"][i]}
             for i, name in enumerate(names, start=1) for w in weeks]
    top = max([r["share"] for r in refs + lines] + [1.0])
    color = {"field": "name", "type": "nominal", "scale": {"domain": names, "range": list(colors.values())},
             "legend": {"symbolType": "stroke", "symbolStrokeWidth": 3}}
    last = weeks[-1]["week"]
    return _spec({
        "title": {"text": "Share of serving users given each coupon, by week",
                  "subtitle": "Solid: monitoring weeks. Dashed: the same policy in the online test (baseline). The "
                              "no-coupon share is set by the policy's coverage cap."},
        "width": 620, "height": 240,
        "layer": [
            {"data": {"values": refs}, "mark": {"type": "rule", "strokeDash": [5, 4], "strokeWidth": 1.5, "opacity": 0.8},
             "encoding": {"y": {"field": "share", "type": "quantitative"}, "color": color}},
            {"data": {"values": lines},
             "mark": {"type": "line", "strokeWidth": 2,
                      "point": {"filled": True, "size": 64, "stroke": "#ffffff", "strokeWidth": 2}},
             "encoding": {"x": {"field": "week", "type": "ordinal", "title": "Monitoring week", "axis": {"labelAngle": 0}},
                          "y": {"field": "share", "type": "quantitative", "title": "Share of serving users (%)",
                                "scale": {"domain": [0, round(top * 1.2 + 0.5)]}},
                          "color": color, "tooltip": [{"field": "name"}, {"field": "week"},
                                                      {"field": "share", "format": ".2f"}]}},
            {"data": {"values": [row for row in lines if row["week"] == last]},
             "mark": {"type": "text", "align": "left", "dx": 10, "fontSize": 11, "color": INK},
             "encoding": {"x": {"field": "week", "type": "ordinal"}, "y": {"field": "share", "type": "quantitative"},
                          "text": {"field": "name"}}}]})


def propensity_overlap(hist: dict, extreme: float) -> RawSpec:
    groups = ["Served a coupon by the policy", "Random no coupon (holdout + exploration)"]
    totals = (sum(hist["treated"]) or 1, sum(hist["control"]) or 1)
    bars = []
    for i in range(len(hist["treated"])):
        lo, hi = hist["edges"][i], hist["edges"][i + 1]
        for group, key, total in zip(groups, ("treated", "control"), totals, strict=True):
            bars.append({"bin": f"{lo:.2f}", "lo": lo, "hi": hi, "group": group, "n": hist[key][i],
                         "share": 100 * hist[key][i] / total})
    return _spec({
        "title": {"text": "Overlap: chance of being served a coupon, given the user's features",
                  "subtitle": f"Each bar: share of that group's users in a 0.05-wide score bin. Coupon users above "
                              f"{extreme:g} would have no similar control users."},
        "width": 620, "height": 220, "data": {"values": bars}, "mark": {"type": "bar", "cornerRadiusEnd": 2},
        "encoding": {"x": {"field": "bin", "type": "ordinal",
                           "title": "Score: estimated chance of being served a coupon (balanced, 0.5 = no information)",
                           "axis": {"labelAngle": 0, "values": ["0.00", "0.25", "0.50", "0.75", f"{extreme:.2f}"]}},
                     "xOffset": {"field": "group", "sort": groups},
                     "y": {"field": "share", "type": "quantitative", "title": "Share of the group (%)"},
                     "color": {"field": "group", "type": "nominal", "scale": {"domain": groups, "range": [BLUE, ORANGE]},
                               "legend": {"labelLimit": 400}},
                     "tooltip": [{"field": "group"}, {"field": "lo", "title": "from"}, {"field": "hi", "title": "to"},
                                 {"field": "n", "title": "users"},
                                 {"field": "share", "format": ".1f", "title": "% of group"}]}})


def arm_effects(arms: list[dict], actions: list[str]) -> RawSpec:
    sources = ["First coupon experiment", "Monitoring weeks"]
    points = []
    for a in arms:
        for source, key in zip(sources, ("first", "monitor"), strict=True):
            d = a[key]
            if d:
                points.append({"arm": actions[a["arm"]], "src": source, "e": 100 * d["effect"],
                               "lo": 100 * d["lower"], "hi": 100 * d["upper"]})
    y = {"field": "arm", "type": "nominal", "title": None, "sort": actions[1:], "axis": {"labelColor": INK}}
    color = {"field": "src", "type": "nominal", "scale": {"domain": sources, "range": [GRAY, BLUE]}}
    return _spec({
        "title": {"text": "Coupon effect on the primary outcome, per arm",
                  "subtitle": "Coupon − no coupon, pp, with 95% intervals. Both reads come from random assignment."},
        "width": 560, "height": 180, "data": {"values": points},
        "layer": [
            {"data": {"values": [{"z": 0}]}, "mark": {"type": "rule", "color": GRAY},
             "encoding": {"x": {"field": "z", "type": "quantitative"}}},
            {"mark": {"type": "rule", "strokeWidth": 2.5},
             "encoding": {"y": y, "yOffset": {"field": "src", "sort": sources},
                          "x": {"field": "lo", "type": "quantitative", "title": "Effect (pp)"}, "x2": {"field": "hi"},
                          "color": color}},
            {"mark": {"type": "point", "filled": True, "size": 80, "stroke": "#ffffff", "strokeWidth": 2, "opacity": 1},
             "encoding": {"y": y, "yOffset": {"field": "src", "sort": sources},
                          "x": {"field": "e", "type": "quantitative"}, "color": color,
                          "tooltip": [{"field": "arm"}, {"field": "src"}, {"field": "e", "format": "+.2f", "title": "pp"},
                                      {"field": "lo", "format": "+.2f"}, {"field": "hi", "format": "+.2f"}]}}]})


def segment_changes(segments: list[dict], actions: list[str], cells: int) -> RawSpec:
    rows, order = [], []
    for s in segments:
        order.append(stratum_label(s["stratum"]))
        for c in s["cells"]:
            ch = c["change"]
            if not ch:
                continue
            excludes = ch["lower"] > 0 or ch["upper"] < 0
            rows.append({"stratum": stratum_label(s["stratum"]), "arm": actions[c["arm"]], "e": 100 * ch["effect"],
                         "lo": 100 * ch["lower"], "hi": 100 * ch["upper"],
                         "sig": "Interval excludes 0" if excludes else "Interval includes 0"})
    color = {"field": "sig", "type": "nominal",
             "scale": {"domain": ["Interval excludes 0", "Interval includes 0"], "range": [DARK, LIGHT]}}
    y = {"field": "stratum", "type": "nominal", "sort": order, "title": None, "axis": {"labelColor": INK}}
    return _spec({
        "title": {"text": "Change in coupon effect per stratum: monitoring − first experiment",
                  "subtitle": f"pp, with intervals adjusted for {cells} comparisons (Bonferroni). Dark blue: the "
                              "interval excludes 0."},
        "data": {"values": rows},
        "facet": {"column": {"field": "arm", "type": "nominal", "sort": actions[1:], "title": None,
                             "header": {"labelFontSize": 12, "labelColor": INK, "labelFontWeight": "bold"}}},
        "spec": {"width": 200, "height": 330, "layer": [
            {"mark": {"type": "rule", "color": GRAY}, "encoding": {"x": {"datum": 0, "type": "quantitative"}}},
            {"mark": {"type": "rule", "strokeWidth": 2.5},
             "encoding": {"y": y, "x": {"field": "lo", "type": "quantitative", "title": "Change (pp)"},
                          "x2": {"field": "hi"}, "color": color}},
            {"mark": {"type": "point", "filled": True, "size": 64, "stroke": "#ffffff", "strokeWidth": 2, "opacity": 1},
             "encoding": {"y": y, "x": {"field": "e", "type": "quantitative"}, "color": color,
                          "tooltip": [{"field": "stratum"}, {"field": "arm"},
                                      {"field": "e", "format": "+.1f", "title": "change pp"},
                                      {"field": "lo", "format": "+.1f"}, {"field": "hi", "format": "+.1f"}]}}]},
        "resolve": {"scale": {"x": "shared", "y": "shared"}}})


TARGET_LABELS = {"order_and_reorder_rate_30d": ("Primary: order + reorder rate", 100, "pp"),
                 "post_campaign_order_rate_31_60d": ("Guardrail: order rate, days 31–60 after", 100, "pp"),
                 "cancellation_rate_7d": ("Guardrail: cancellation rate, days 0–7", 100, "pp"),
                 "refund_rate_7d": ("Guardrail: refund rate, days 0–7", 100, "pp"),
                 "average_profit_per_user": ("Guardrail: contribution per user, to the primary read", 1, "$"),
                 "manual_support_ticket_volume": ("Guardrail: support tickets per 1,000 users", 1, "per 1,000")}


def target_variables(targets: list[dict]) -> RawSpec:
    sources = ["Online test (candidate − holdout)", "Monitoring (serving − holdout)"]
    rows, order = [], []
    for t in targets:
        if t["name"] not in TARGET_LABELS or not t["monitor"] or not t["online"]:
            continue
        text, scale, unit = TARGET_LABELS[t["name"]]
        text = f"{text} ({unit})"
        order.append(text)
        for source, key in zip(sources, ("online", "monitor"), strict=True):
            d = t[key]
            rows.append({"metric": text, "src": source, "e": scale * d["effect"], "lo": scale * d["lower"],
                         "hi": scale * d["upper"]})
    color = {"field": "src", "type": "nominal", "scale": {"domain": sources, "range": [GRAY, BLUE]}}
    return _spec({
        "title": {"text": "Policy target variables: policy − no-coupon holdout",
                  "subtitle": "Each panel has its own scale and unit. Gray: online test. Blue: monitoring weeks. "
                              "95% intervals."},
        "data": {"values": rows},
        "facet": {"row": {"field": "metric", "type": "nominal", "sort": order, "title": None,
                          "header": {"labelAngle": 0, "labelAlign": "left", "labelAnchor": "start", "labelOrient": "top",
                                     "labelFontSize": 12, "labelColor": INK, "labelFontWeight": "bold"}}},
        "spec": {"width": 520, "height": 44, "layer": [
            {"mark": {"type": "rule", "color": GRAY}, "encoding": {"x": {"datum": 0, "type": "quantitative"}}},
            {"mark": {"type": "rule", "strokeWidth": 2.5},
             "encoding": {"y": {"field": "src", "type": "nominal", "sort": sources, "title": None, "axis": None},
                          "x": {"field": "lo", "type": "quantitative", "title": None}, "x2": {"field": "hi"},
                          "color": color}},
            {"mark": {"type": "point", "filled": True, "size": 64, "stroke": "#ffffff", "strokeWidth": 2, "opacity": 1},
             "encoding": {"y": {"field": "src", "type": "nominal", "sort": sources},
                          "x": {"field": "e", "type": "quantitative"}, "color": color,
                          "tooltip": [{"field": "metric"}, {"field": "src"}, {"field": "e", "format": "+.3f"},
                                      {"field": "lo", "format": "+.3f"}, {"field": "hi", "format": "+.3f"}]}}]},
        "resolve": {"scale": {"x": "independent"}}, "spacing": 14})


def baseline_lifts(rows: list[dict]) -> RawSpec:
    """Stage 8 Tab 4: lift against no coupon per rate outcome, baseline observed (orange) vs online (blue).

    rows: label, source ("Baseline strategy, observed" or "Online policy, measured"), e, lo, hi (pp).
    """
    sources = ["Baseline strategy, observed", "Online policy, measured"]
    order = list(dict.fromkeys(r["label"] for r in rows))
    for r in rows:
        r["text"] = f"{r['e']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]".replace("-", "−")
    color = {"field": "src", "type": "nominal", "scale": {"domain": sources, "range": [ORANGE, BLUE]},
             "legend": {"orient": "top"}}
    y = {"field": "label", "type": "nominal", "sort": order, "title": None, "axis": {"labelColor": INK, "labelLimit": 320}}
    return _spec({
        "title": {"text": "Lift against no coupon: baseline strategy (first experiment) and online policy",
                  "subtitle": "Percentage points with 95% intervals. Each lift is measured against no coupon in its "
                              "own users and time."},
        "width": 420, "height": {"step": 34}, "data": {"values": rows},
        "layer": [
            {"mark": {"type": "rule", "color": GRAY}, "encoding": {"x": {"datum": 0, "type": "quantitative"}}},
            {"mark": {"type": "rule", "strokeWidth": 2.5},
             "encoding": {"y": y, "yOffset": {"field": "src", "sort": sources},
                          "x": {"field": "lo", "type": "quantitative", "title": "Lift against no coupon (pp)"},
                          "x2": {"field": "hi"}, "color": color}},
            {"mark": {"type": "point", "filled": True, "size": 70, "stroke": "#ffffff", "strokeWidth": 2, "opacity": 1},
             "encoding": {"y": y, "yOffset": {"field": "src", "sort": sources},
                          "x": {"field": "e", "type": "quantitative"}, "color": color,
                          "tooltip": [{"field": "label"}, {"field": "src"}, {"field": "text", "title": "pp [95% CI]"}]}},
            {"mark": {"type": "text", "align": "left", "dx": 8, "fontSize": 10, "color": MUTED},
             "encoding": {"y": y, "yOffset": {"field": "src", "sort": sources},
                          "x": {"field": "hi", "type": "quantitative"}, "text": {"field": "text"}}}]})
