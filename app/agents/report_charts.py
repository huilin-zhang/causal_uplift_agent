"""Report · chart builders and their file formats.

Every chart of the stage reports is built here or in the stage builders with Altair, then saved twice:
<stem>.<name>.vl.json holds the interactive Vega-Lite spec the web app draws, and <stem>.<name>.svg the
static picture any Markdown viewer shows. The SVG is rendered from the JSON bytes, so the two cannot differ.

Output must be byte-stable, because manifest.json hashes it: JSON keys are sorted, floats are rounded to
six significant digits, and no chart uses Altair params or selections (their names come from a global counter).
"""

from __future__ import annotations

import json
import math
import re

import altair as alt
import pandas as pd

BLUE, GREY, ORANGE, GREEN, RED = "#2350D8", "#8A93A3", "#D9822B", "#1E8E5A", "#C23B3B"
VEGA_LITE = "v6_4"   # the Vega-Lite version Altair 6.3 writes
SVG_WIDTH = 640      # the web app stretches charts to the column; a static picture needs a width

alt.data_transformers.disable_max_rows()


# File formats ------------------------------------------------------------------------------------

def _rounded(value):
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(f"{value:.6g}")
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


def spec_dict(chart: alt.TopLevelMixin) -> dict:
    return _rounded(chart.to_dict())


def spec_bytes(chart: alt.TopLevelMixin) -> bytes:
    text = json.dumps(spec_dict(chart), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def is_faceted(spec: dict) -> bool:
    """True for a chart of several panels (facet or concat): its panels carry their own widths."""
    return any(key in spec for key in ("facet", "columns", "vconcat", "hconcat", "concat"))


def svg_bytes(spec: bytes) -> bytes:
    import vl_convert

    data = json.loads(spec)
    if not is_faceted(data) and "width" not in data:
        data["width"] = SVG_WIDTH
    svg = vl_convert.vegalite_to_svg(data, vl_version=VEGA_LITE)
    # Vega numbers clip paths with a counter that runs on within a process (clip1, clip41, ...): renumber them in
    # order of appearance so the same spec always gives the same bytes.
    ids: dict[str, str] = {}
    pattern = re.compile(r"\bclip\d+\b")
    return pattern.sub(lambda m: ids.setdefault(m.group(0), f"clip{len(ids) + 1}"), svg).encode("utf-8")


# Chart builders (moved from app/ui/stages.py) ------------------------------------------------------

def finish(chart, height: int = 260):
    return (chart.properties(height=height).configure_axis(labelFontSize=11, titleFontSize=12)
            .configure_legend(orient="bottom", title=None, labelFontSize=11))


def roc_chart(curves: dict[str, dict]):
    rows = [{"Model": name, "FPR": f, "TPR": t} for name, curve in curves.items()
            for f, t in zip(curve["fpr"], curve["tpr"], strict=True)]
    lines = alt.Chart(pd.DataFrame(rows)).mark_line().encode(
        x=alt.X("FPR:Q", title="False-positive rate"), y=alt.Y("TPR:Q", title="True-positive rate"), color="Model:N")
    diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color=GREY).encode(
        x="x:Q", y="y:Q")
    return finish(diagonal + lines)


def band_chart(rows: list[dict], x: str, y_title: str, color: str = "Series", rule: float | None = None,
               x_format: str = "%", y_format: str = ""):
    data = pd.DataFrame(rows)
    base = alt.Chart(data).encode(x=alt.X(f"{x}:Q", title=x.capitalize(), axis=alt.Axis(format=x_format)),
                                  color=alt.Color(f"{color}:N"))
    layers = [base.mark_area(opacity=0.15).encode(y="lower:Q", y2="upper:Q"),
              base.mark_line(point=True).encode(y=alt.Y("estimate:Q", title=y_title, axis=alt.Axis(format=y_format)))]
    if rule is not None:
        layers.append(alt.Chart(pd.DataFrame({"y": [rule]})).mark_rule(strokeDash=[4, 4], color=GREY).encode(y="y:Q"))
    return finish(alt.layer(*layers))


def error_bars(rows: list[dict], category: str, title: str, color: str | None = None, rule: float = 0.0):
    data = pd.DataFrame(rows)
    encode = {"y": alt.Y(f"{category}:N", title=None, sort=None)}
    colour = alt.Color(f"{color}:N") if color else alt.value(BLUE)
    bars = alt.Chart(data).mark_rule().encode(x=alt.X("lower:Q", title=title), x2="upper:Q", color=colour, **encode)
    points = alt.Chart(data).mark_point(filled=True, size=50).encode(x="estimate:Q", color=colour, **encode)
    zero = alt.Chart(pd.DataFrame({"x": [rule]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(x="x:Q")
    if color:
        bars, points = bars.encode(yOffset=f"{color}:N"), points.encode(yOffset=f"{color}:N")
    return finish(zero + bars + points, height=max(160, 28 * data[category].nunique() * (1 + bool(color))))


def histogram(edges: list[float], series: dict[str, list[int]], x_title: str, x_format: str = ".2f"):
    rows = [{"Group": name, "start": edges[i], "end": edges[i + 1], "Share": count / max(sum(counts), 1)}
            for name, counts in series.items() for i, count in enumerate(counts)]
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(opacity=0.55).encode(
        x=alt.X("start:Q", title=x_title, axis=alt.Axis(format=x_format)), x2="end:Q",
        y=alt.Y("Share:Q", stack=None, axis=alt.Axis(format="%")), color="Group:N")
    return finish(chart, 200)


def identity_scatter(points: pd.DataFrame, x: str, y: str, x_title: str, y_title: str,
                     low: str | None = None, high: str | None = None):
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
    return finish(alt.layer(*layers), 280)


def trend(rows: list[dict], title: str, rules: list[float]):
    chart = alt.Chart(pd.DataFrame(rows)).mark_line(point=True).encode(
        x=alt.X("week:O", title="Week"), y=alt.Y("value:Q", title=title), color="Series:N")
    lines = alt.Chart(pd.DataFrame({"y": rules})).mark_rule(color=RED, strokeDash=[4, 4]).encode(y="y:Q")
    return finish(chart + lines, 220)


MATRIX_DARK, MATRIX_LIGHT = "#1a5fbf", "#86ade0"  # CI excludes 0 (bold in the table) / CI includes 0


def uplift_matrix(rows: list[dict], groups: list[str], arms: list[str], shaded: set[str] = frozenset(),
                  height: int | None = None):
    """Uplift with 95% CI of each coupon (one panel each, shared scales) for every group.

    rows: {"Group", "Coupon arm", "estimate", "lower", "upper"} in percentage points. Groups in `shaded` get a grey
    band across every panel, so the rows of one feature family are easy to follow.
    """
    data = pd.DataFrame(rows)
    data["Clear of 0"] = (data["lower"].gt(0) | data["upper"].lt(0)).map(
        {True: "Range excludes 0", False: "Range includes 0"})
    data["band"] = data["Group"].isin(shaded).astype(int)
    y = alt.Y("Group:N", sort=groups, title=None,
              axis=alt.Axis(grid=False, labelColor="#191919", labelFontSize=11.5, labelPadding=10, labelLimit=320))
    color = alt.Color("Clear of 0:N", legend=None,
                      scale=alt.Scale(domain=["Range excludes 0", "Range includes 0"], range=[MATRIX_DARK, MATRIX_LIGHT]))
    tooltip = [alt.Tooltip("Group:N"), alt.Tooltip("Coupon arm:N"),
               alt.Tooltip("estimate:Q", title="Uplift (pp)", format="+.2f"),
               alt.Tooltip("lower:Q", title="95% CI low (pp)", format="+.2f"),
               alt.Tooltip("upper:Q", title="95% CI high (pp)", format="+.2f")]
    base = alt.Chart(data)
    layers = []
    if shaded:
        layers.append(base.transform_filter("datum.band == 1").mark_rect(color="#f3f5f8").encode(y=y))
    layers += [
        base.mark_rule(color="#8c8c8c", strokeWidth=1).encode(x=alt.datum(0)),
        base.mark_rule(strokeWidth=2.5, strokeCap="round").encode(
            x=alt.X("lower:Q", title="Uplift rate (pp)", axis=alt.Axis(grid=True, format="d", tickCount=5)),
            x2="upper:Q", y=y, color=color, tooltip=tooltip),
        base.mark_point(filled=True, size=80, opacity=1, stroke="#ffffff", strokeWidth=1.5).encode(
            x="estimate:Q", y=y, color=color, tooltip=tooltip),
    ]
    chart = alt.layer(*layers).properties(width=190, height=height or max(150, 30 * len(groups))).facet(
        column=alt.Column("Coupon arm:N", sort=arms, header=alt.Header(title=None)), spacing=18,
    ).resolve_scale(x="shared", y="shared").properties(
        title=alt.Title("Coupon vs No Coupon Uplift Rate and 95% Confidence Interval",
                        subtitle="Dot = uplift, line = 95% CI. Dark blue: the range excludes 0.", anchor="middle"))
    return chart.configure_axis(labelColor="#666666", titleColor="#666666", labelFontSize=11, titleFontSize=11,
                                titleFontWeight="normal", domain=False, ticks=False, gridColor="#e7e7e7",
                                gridWidth=1, labelPadding=6).configure_header(
        labelColor="#191919", labelFontSize=12, labelFontWeight=600, labelPadding=6).configure_title(
        color="#191919", fontSize=15, fontWeight=600, subtitleColor="#666666", subtitleFontSize=11,
        subtitlePadding=6, offset=14).configure_view(stroke=None).configure(
        font="Segoe UI, Helvetica, Arial, sans-serif", background="#ffffff")


# Stage 5 · Evaluate ------------------------------------------------------------------------------

PURPLE = "#7A4CC2"
MODEL_COLORS = (GREY, BLUE, ORANGE, PURPLE, GREEN, RED)  # Constant effect first (grey, dashed), then the models
STACKED_TITLE = {"titleAngle": 0, "titleAlign": "right", "titleBaseline": "middle"}


def uplift_curves(rows: list[dict], order: list[str], title: str, dashed: str):
    """Cumulative DR gain by share targeted, one line per model; `dashed` (the constant effect) equals random."""
    color = alt.Color("Model:N", sort=order, scale=alt.Scale(domain=order, range=list(MODEL_COLORS[:len(order)])))
    chart = alt.Chart(pd.DataFrame(rows)).mark_line(point=True).encode(
        x=alt.X("Share:Q", title="Share of users targeted", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Gain:Q", title=["Cumulative", "incremental", "outcome"], axis=alt.Axis(**STACKED_TITLE)),
        color=color, order=alt.Order("Share:Q"),
        strokeDash=alt.condition(alt.datum.Model == dashed, alt.value([5, 4]), alt.value([0])),
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("Share:Q", format=".0%"), alt.Tooltip("Gain:Q", format="+.4f")])
    return finish(chart.properties(title=title), 280)


def calibration_panels(rows: list[dict], order: list[str], domain: tuple[float, float], title: str):
    """Bin-level calibration: one panel per model, shared axes, dashed y = x, points with 95% bars."""
    lo, hi = domain
    lines = [{"Panel": panel, "kind": "line", "Predicted": v, "Measured": v} for panel in order for v in (lo, hi)]
    data = pd.DataFrame([{**row, "kind": "bin"} for row in rows] + lines)
    x = alt.X("Predicted:Q", title="Mean predicted effect", scale=alt.Scale(domain=[lo, hi]), axis=alt.Axis(format=".0%"))
    y = alt.Y("Measured:Q", title="Measured effect (DR)", scale=alt.Scale(domain=[lo, hi]), axis=alt.Axis(format=".0%"))
    tooltip = [alt.Tooltip("Panel:N", title="Model"), alt.Tooltip("Bin:O"), alt.Tooltip("Users:Q", format=","),
               alt.Tooltip("Coupon users:Q", format=","), alt.Tooltip("Control users:Q", format=","),
               alt.Tooltip("Predicted:Q", title="Predicted effect", format="+.2%"),
               alt.Tooltip("Measured:Q", title="Measured effect", format="+.2%"),
               alt.Tooltip("lower:Q", title="95% CI low", format="+.2%"),
               alt.Tooltip("upper:Q", title="95% CI high", format="+.2%")]
    base = alt.Chart()
    layer = alt.layer(
        base.transform_filter("datum.kind == 'line'").mark_line(strokeDash=[4, 4], color=GREY).encode(x=x, y=y),
        base.transform_filter("datum.kind == 'bin'").mark_rule(color=BLUE).encode(x=x, y="lower:Q", y2="upper:Q",
                                                                                  tooltip=tooltip),
        base.transform_filter("datum.kind == 'bin'").mark_point(filled=True, size=60, color=BLUE, opacity=1).encode(
            x=x, y=y, tooltip=tooltip),
        data=data).properties(width=190, height=190)
    chart = layer.facet(facet=alt.Facet("Panel:N", sort=order, title=None), columns=3).properties(
        title=alt.Title(title, anchor="middle"))
    return chart.configure_axis(labelFontSize=11, titleFontSize=12).configure_header(labelFontSize=12,
                                                                                     labelFontWeight=600)


def seed_dots(runs: list[dict], intervals: list[dict], order: list[str], title: str):
    """One row per model: a dot per seed run, behind it the bootstrap 95% CI of the round's own seed."""
    y = alt.Y("Model:N", sort=order, title=None)
    bars = alt.Chart(pd.DataFrame(intervals)).mark_rule(color=GREY, opacity=0.45, size=10).encode(
        x=alt.X("lower:Q", title=title), x2="upper:Q", y=y,
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("lower:Q", title="95% CI low", format="+.4f"),
                 alt.Tooltip("upper:Q", title="95% CI high", format="+.4f")])
    dots = alt.Chart(pd.DataFrame(runs)).mark_point(filled=True, size=55, color=BLUE, opacity=0.85).encode(
        x="Qini:Q", y=y, tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("Seed:N"), alt.Tooltip("Qini:Q", format="+.4f")])
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(x="x:Q")
    return finish(zero + bars + dots, height=36 * len(order))


# Stages 6 and 7 · Policy and Budget optimize --------------------------------------------------------

PANEL_WIDTH = 560


def _panels(chart):
    return chart.configure_axis(labelFontSize=11, titleFontSize=12).configure_legend(
        orient="bottom", title=None, labelFontSize=11).configure_title(fontSize=13, anchor="start")


def margin_chart(curve: list[dict], best: float, title: str):
    """Marginal benefit and marginal cost by coverage k; dashed line at k*, the profit up to k* shaded."""
    data = pd.DataFrame(curve)
    names = {"marginal_benefit": "Marginal benefit", "marginal_cost": "Marginal cost"}
    long = data.melt("coverage", list(names), var_name="Line", value_name="value")
    long["Line"] = long["Line"].map(names)
    x = alt.X("coverage:Q", title="Coverage k (share of the N users)", axis=alt.Axis(format="%"),
              scale=alt.Scale(domain=[0, 1]))
    layers = []
    if best > 0:
        layers.append(alt.Chart(data[data["coverage"] <= best + 1e-9]).mark_area(opacity=0.25, color=GREEN).encode(
            x=x, y="marginal_benefit:Q", y2="marginal_cost:Q"))
    layers.append(alt.Chart(long).mark_line().encode(
        x=x, y=alt.Y("value:Q", title="US$ per user"),
        color=alt.Color("Line:N", scale=alt.Scale(domain=list(names.values()), range=[BLUE, ORANGE])),
        tooltip=[alt.Tooltip("Line:N"), alt.Tooltip("coverage:Q", title="k", format=".0%"),
                 alt.Tooltip("value:Q", title="US$ per user", format="$.3f")]))
    if best > 0:
        layers.append(alt.Chart(pd.DataFrame({"x": [best]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(x="x:Q"))
    return finish(alt.layer(*layers).properties(title=title), 280)


def _band(rows: list[dict], y_title: str, y_format: str, color: str = BLUE, rules=(), height: int = 150,
          title: str | None = None):
    data = pd.DataFrame(rows)
    x = alt.X("coverage:Q", title="Top k (share of test users)", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]))
    base = alt.Chart(data).encode(x=x)
    tooltip = [alt.Tooltip("coverage:Q", title="Top k", format=".0%"),
               alt.Tooltip("estimate:Q", title="Estimate", format=y_format or ".3f"),
               alt.Tooltip("lower:Q", title="95% CI low", format=y_format or ".3f"),
               alt.Tooltip("upper:Q", title="95% CI high", format=y_format or ".3f")]
    layers = [base.mark_area(opacity=0.18, color=color).encode(y="lower:Q", y2="upper:Q"),
              base.mark_line(point=True, color=color).encode(
                  y=alt.Y("estimate:Q", title=y_title, axis=alt.Axis(format=y_format)), tooltip=tooltip)]
    for value, colour in rules:
        layers.append(alt.Chart(pd.DataFrame({"y": [value]})).mark_rule(color=colour, strokeDash=[4, 4]).encode(y="y:Q"))
    chart = alt.layer(*layers).properties(width=PANEL_WIDTH, height=height)
    return chart.properties(title=title) if title else chart


def policy_value_panels(points: list[dict], harm: float, title: str):
    """Four panels on one x-axis (top k): incremental outcome (predicted and observed), coupon cost, cost per extra
    outcome, and net iROI. Observed values are doubly robust with 95% bands."""
    x = alt.X("coverage:Q", title="Top k (share of test users)", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]))
    observed = [{"coverage": p["coverage"], "Series": "Observed (doubly robust)", "estimate": p["outcome"]["estimate"] * 100,
                 "lower": p["outcome"]["lower"] * 100, "upper": p["outcome"]["upper"] * 100} for p in points]
    predicted = [{"coverage": p["coverage"], "Series": "Predicted", "estimate": p["predicted"] * 100,
                  "lower": None, "upper": None} for p in points]
    series = alt.Color("Series:N", scale=alt.Scale(domain=["Predicted", "Observed (doubly robust)"], range=[ORANGE, BLUE]))
    tooltip = [alt.Tooltip("Series:N"), alt.Tooltip("coverage:Q", title="Top k", format=".0%"),
               alt.Tooltip("estimate:Q", title="pp", format="+.2f"), alt.Tooltip("lower:Q", title="95% CI low", format="+.2f"),
               alt.Tooltip("upper:Q", title="95% CI high", format="+.2f")]
    a = alt.layer(
        alt.Chart(pd.DataFrame(observed)).mark_area(opacity=0.18, color=BLUE).encode(x=x, y="lower:Q", y2="upper:Q"),
        alt.Chart(pd.DataFrame(observed + predicted)).mark_line(point=True).encode(
            x=x, y=alt.Y("estimate:Q", title="pp of users"), color=series, tooltip=tooltip),
        alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color=GREY).encode(y="y:Q"),
        alt.Chart(pd.DataFrame({"y": [-harm * 100]})).mark_rule(color=RED, strokeDash=[4, 4]).encode(y="y:Q"),
    ).properties(width=PANEL_WIDTH, height=170, title="A. Incremental outcome")
    b = _band([{"coverage": p["coverage"], **p["cost"]} for p in points], "US$ per user", "$.3f",
              title="B. Treatment cost")
    ratio = pd.DataFrame([{"coverage": p["coverage"], "estimate": p["cost_per_outcome"],
                           "Band": "Outcome band clear of 0" if p["outcome_clear_of_zero"] else "Outcome band contains 0"}
                          for p in points if p["cost_per_outcome"] is not None])
    if ratio.empty:
        ratio = pd.DataFrame({"coverage": [], "estimate": [], "Band": []})
    c = alt.Chart(ratio).mark_point(filled=True, size=55).encode(
        x=x, y=alt.Y("estimate:Q", title="US$ per extra outcome", axis=alt.Axis(format="$.0f")),
        color=alt.Color("Band:N", scale=alt.Scale(domain=["Outcome band clear of 0", "Outcome band contains 0"],
                                                  range=[BLUE, GREY])),
        tooltip=[alt.Tooltip("coverage:Q", title="Top k", format=".0%"),
                 alt.Tooltip("estimate:Q", title="US$ per extra outcome", format="$.2f"), alt.Tooltip("Band:N")],
    ).properties(width=PANEL_WIDTH, height=150, title="C. Cost per incremental outcome")
    d = _band([{"coverage": p["coverage"], **p["net_iroi"]} for p in points if p["net_iroi"]], "Net iROI", ".2f",
              rules=((0.0, GREY),), title="D. Net incremental ROI")
    chart = alt.vconcat(a, b, c, d, spacing=18).resolve_scale(color="independent").properties(
        title=alt.Title(title, anchor="start", fontSize=14))
    return _panels(chart)


def guardrail_panels(panels: list[dict], title: str):
    """One small panel per guardrail: its level among all eligible users by top k, with a dashed limit line."""
    charts = [_band(p["rows"], p["y_title"], p["format"], rules=((p["limit"], RED),) if p["limit"] is not None else (),
                    height=150, title=p["title"]).properties(width=250) for p in panels]
    chart = alt.concat(*charts, columns=3, spacing=18).properties(title=alt.Title(title, anchor="start", fontSize=14))
    return _panels(chart)


# Stage 8 · Online test --------------------------------------------------------------------------

class RawSpec:
    """A hand-written Vega-Lite spec, saved like an Altair chart (Doc.figure calls to_dict)."""

    def __init__(self, spec: dict):
        self.spec = spec

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self.spec))


GUARDRAIL_COLORS = {"cancellation_rate_7d": "#257de0", "refund_rate_7d": "#f47230", "average_profit_per_user": "#00b894"}
_AXIS = {"labelFontSize": 11, "titleFontSize": 12, "labelColor": "#666666", "titleColor": "#666666",
         "gridColor": "#e7e7e7", "domainColor": "#c2c2c2", "tickColor": "#c2c2c2"}


def _signed(value: float) -> str:
    return ("+" if value >= 0 else "−") + f"{abs(value):.2f}"


def maturity_timeline(rows: list[dict]):
    """A time axis with one point per outcome window. Above each point, one text card per outcome that matures
    there: short name, candidate − incumbent in pp, and the 95% interval. Blue = the interval excludes zero.

    rows: window (axis label), label, effect, lower, upper (fractions), in the order of the axis. The windows sit at
    equal steps on a quantitative x scale, so the chart stretches to the page width; y is in pixels.
    """
    card, gap = 56, 24
    windows = list(dict.fromkeys(r["window"] for r in rows))
    tallest = max(sum(1 for r in rows if r["window"] == w) for w in windows)
    axis_y = 12 + tallest * card + (tallest - 1) * gap + 26
    texts, links = [], []
    for i, window in enumerate(windows):
        here = [r for r in rows if r["window"] == window]
        for k, row in enumerate(reversed(here)):            # k = 0 is the card nearest the axis
            effect, lower, upper = (100 * row[key] for key in ("effect", "lower", "upper"))
            top = axis_y - 26 - card - k * (card + gap)
            clear = lower > 0 or upper < 0
            texts += [{"x": i, "y": top + 7, "t": row["label"], "size": 13, "weight": "bold", "color": "#191919"},
                      {"x": i, "y": top + 28, "t": f"{_signed(effect)} pp", "size": 13, "weight": "normal",
                       "color": "#1f5fbf" if clear else "#191919"},
                      {"x": i, "y": top + 46, "t": f"[{_signed(lower)}, {_signed(upper)}]", "size": 11,
                       "weight": "normal", "color": "#666666"}]
        links.append({"x": i, "y": axis_y - 20, "y2": axis_y})
        texts.append({"x": i, "y": axis_y + 22, "t": window, "size": 11, "weight": "bold", "color": "#191919"})
    x_scale = {"domain": [-0.5, len(windows) - 0.5]}

    def x(name="x"):
        return {"field": name, "type": "quantitative", "scale": x_scale, "axis": None}

    def y(name="y"):
        return {"field": name, "type": "quantitative", "scale": None}

    layers = [
        {"data": {"values": [{"x": -0.45, "x2": len(windows) - 0.55, "y": axis_y}]},
         "mark": {"type": "rule", "color": "#8c8c8c", "strokeWidth": 1.5},
         "encoding": {"x": x(), "x2": {"field": "x2"}, "y": y()}},
        {"data": {"values": links}, "mark": {"type": "rule", "color": "#c2c2c2", "strokeWidth": 1},
         "encoding": {"x": x(), "y": y(), "y2": {"field": "y2"}}},
        {"data": {"values": [{"x": link["x"], "y": axis_y} for link in links]},
         "mark": {"type": "point", "filled": True, "size": 60, "color": "#191919", "opacity": 1},
         "encoding": {"x": x(), "y": y()}},
        {"data": {"values": [{"x": (len(windows) - 1) / 2, "y": axis_y + 46,
                              "t": "Outcome window (day the outcome matures, counted from treatment start)"}]},
         "mark": {"type": "text", "align": "center", "baseline": "middle", "fontSize": 11, "color": "#666666"},
         "encoding": {"x": x(), "y": y(), "text": {"field": "t"}}}]
    for size, weight in dict.fromkeys((t["size"], t["weight"]) for t in texts):
        layers.append({"data": {"values": [t for t in texts if (t["size"], t["weight"]) == (size, weight)]},
                       "mark": {"type": "text", "align": "center", "baseline": "middle", "fontSize": size,
                                "fontWeight": weight},
                       "encoding": {"x": x(), "y": y(), "text": {"field": "t"},
                                    "color": {"field": "color", "type": "nominal", "scale": None}}})
    return RawSpec({"$schema": f"https://vega.github.io/schema/vega-lite/{VEGA_LITE.replace('_', '.')}.json",
                    "config": {"view": {"stroke": None}, "background": "#ffffff"},
                    "width": 180 * len(windows), "height": axis_y + 58, "layer": layers})


def weekly_guardrail_chart(panels: list[dict], end_day: float, period_days: float):
    """Guardrails by 7-day week: one panel per unit, one colored line per guardrail with a band of the same
    color (its 95% interval), direct labels at the right end, and the policy test period shaded gray.

    panels: title, y_title, format, rows (name, day, week, estimate, lower, upper).
    """
    ticks = sorted({0, *(r["day"] for p in panels for r in p["rows"])})
    names = list(dict.fromkeys(r["name"] for p in panels for r in p["rows"]))

    def panel(p: dict) -> dict:
        rows = p["rows"]
        low = min(r["lower"] for r in rows)
        high = max(r["upper"] for r in rows)
        pad = (high - low) * 0.1 or 0.1
        last = [r for r in rows if r["day"] == max(x["day"] for x in rows)]
        # The panels share one color scale, so every panel lists every guardrail of the chart.
        color = {"field": "name", "type": "nominal",
                 "scale": {"domain": names, "range": [GUARDRAIL_COLORS.get(n, BLUE) for n in names]},
                 "legend": {"orient": "bottom", "title": None, "labelColor": "#191919", "labelFontSize": 11,
                            "symbolType": "stroke", "symbolStrokeWidth": 3, "symbolOpacity": 1}}
        x = {"field": "day", "type": "quantitative", "scale": {"domain": [0, end_day + 1]},
             "title": "Days after treatment start (end of each 7-day week)", "axis": {"values": ticks}}
        return {"width": 860, "height": 200, "title": p["title"], "data": {"values": rows}, "layer": [
            {"mark": {"type": "rect", "color": "#f2f2f2"}, "data": {"values": [{"x": 0, "x2": period_days}]},
             "encoding": {"x": {"field": "x", "type": "quantitative"}, "x2": {"field": "x2"}}},
            {"mark": {"type": "text", "align": "left", "baseline": "top", "dx": 4, "dy": 4, "fontSize": 10,
                      "color": "#666666"}, "data": {"values": [{"x": 0, "t": "policy test period"}]},
             "encoding": {"x": {"field": "x", "type": "quantitative"}, "y": {"value": 0}, "text": {"field": "t"}}},
            {"mark": {"type": "rule", "color": "#c2c2c2", "strokeWidth": 1},
             "encoding": {"y": {"datum": 0, "type": "quantitative"}}},
            {"mark": {"type": "area", "opacity": 0.15},
             "encoding": {"x": x, "y": {"field": "lower", "type": "quantitative", "title": p["y_title"],
                                        "scale": {"domain": [low - pad, high + pad]},
                                        "axis": {"format": p["format"], "tickCount": 5}},
                          "y2": {"field": "upper"}, "color": color}},
            {"mark": {"type": "line", "strokeWidth": 2, "strokeJoin": "round", "strokeCap": "round",
                      "point": {"filled": True, "size": 40}},
             "encoding": {"x": {"field": "day", "type": "quantitative"},
                          "y": {"field": "estimate", "type": "quantitative"}, "color": color,
                          "tooltip": [{"field": "name"}, {"field": "week"}, {"field": "estimate"},
                                      {"field": "lower"}, {"field": "upper"}]}},
            {"data": {"values": last}, "mark": {"type": "text", "align": "left", "dx": 8, "fontSize": 10,
                                                "color": "#191919"},
             "encoding": {"x": {"field": "day", "type": "quantitative"},
                          "y": {"field": "estimate", "type": "quantitative"}, "text": {"field": "name"}}}]}

    return RawSpec({"$schema": f"https://vega.github.io/schema/vega-lite/{VEGA_LITE.replace('_', '.')}.json",
                    "config": {"view": {"stroke": None}, "background": "#ffffff", "axis": _AXIS,
                               "title": {"fontSize": 12, "color": "#191919", "anchor": "start"}},
                    "vconcat": [panel(p) for p in panels], "spacing": 28})
