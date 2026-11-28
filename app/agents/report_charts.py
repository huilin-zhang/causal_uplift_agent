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
