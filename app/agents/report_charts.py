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
    return "facet" in spec or "columns" in spec


def svg_bytes(spec: bytes) -> bytes:
    import vl_convert

    data = json.loads(spec)
    if not is_faceted(data) and "width" not in data:
        data["width"] = SVG_WIDTH
    return vl_convert.vegalite_to_svg(data, vl_version=VEGA_LITE).encode("utf-8")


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
