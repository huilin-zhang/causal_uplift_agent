"""The stage report format: what the writer produces, the parser reads back, and the parser refuses."""

from __future__ import annotations

import altair as alt
import pandas as pd
import pytest

from app.agents.report_charts import spec_bytes, svg_bytes
from app.agents.report_format import MAX_ROWS, Doc, parse, slug


def _chart():
    return alt.Chart(pd.DataFrame({"x": [0.1, 0.2, 0.30000000000000004], "y": [1, 2, 3]})).mark_line().encode(
        x="x:Q", y="y:Q")


def _doc() -> Doc:
    doc = Doc("05_evaluate")
    doc.title("Step 5 · Evaluate · exp · run001")
    doc.text("Source paragraph.")
    doc.text("Costs $1.50 per user.")
    doc.section("Scorecard", "A note under the heading.")
    doc.table([{"Model": "A | B", "Cost": "$2.00"}])
    doc.tab("3 Ranking")
    doc.metrics([("Users", "1,000"), ("Rate", "5.0%")])
    for arm in doc.options([(1, "5% coupon"), (2, "15% coupon")], 2):
        doc.figure(f"gain_arm{arm}", _chart(), "Gain", f"Gain curve of arm {arm}.")
    doc.caption("After the group.")
    doc.tab("Promotion gate")
    doc.verdict(False, "Promotion gate · 1 of 7 conditions not met", "Body.")
    doc.box("Definition", "Inline $Y$ math.\n\n$$\na = b\n$$")
    doc.details("Rules", "if x > 1:\n  give coupon")
    doc.note("No evidence.", "WARNING")
    return doc


def test_writer_and_parser_agree():
    files = _doc().files()
    page = parse(files["05_evaluate.md"].decode("utf-8"))
    assert page.title == "Step 5 · Evaluate · exp · run001" and page.source == "Source paragraph."
    assert page.headings() == ["Scorecard", "Tab: 3 Ranking", "Tab: Promotion gate"]
    assert [name for name, _ in page.tabs] == ["3 Ranking", "Promotion gate"]
    assert page.figures() == ["05_evaluate.gain_arm1.svg", "05_evaluate.gain_arm2.svg"]
    for figure in page.figures():
        assert figure in files and figure.replace(".svg", ".vl.json") in files
    ranking = page.tabs[0][1]
    assert [b.kind for b in ranking] == ["callout", "options", "caption"]
    options = ranking[1].items
    assert [(o.label, o.default) for o in options] == [("5% coupon", False), ("15% coupon", True)]
    assert [b.kind for b in options[0].blocks] == ["figures", "caption"]
    assert ranking[0].rows == [["Users", "1,000"], ["Rate", "5.0%"]]
    gate = [b.items[0] for b in page.tabs[1][1] if b.kind == "callout"]
    assert gate == ["FAIL", "BOX", "DETAILS", "WARNING"]


def test_show_and_expand_groups_hold_their_blocks():
    doc = Doc("04_estimate")
    doc.title("Step 4 · Estimate · exp · run001")
    doc.text("Source.")
    doc.tab("Segment uplift")
    doc.figure("segments_strata", _chart(), "Matrix", "Uplift with 95% CIs.")
    with doc.show():
        doc.table([{"Segment": "Low", "5% coupon": "**+1.20 pp (+0.10 to +2.30)**"}])
    with doc.expand("T-Learner"):
        doc.table([{"Setting": "Trees", "Value": "120"}])
        doc.text("```text\n|--- x <= 1\n```", raw=True)
    with doc.expand("S-Learner"):
        doc.text("MLflow run: not logged.")
    doc.text("After the groups.")
    page = parse(doc.files()["04_estimate.md"].decode("utf-8"))
    blocks = page.tabs[0][1]
    assert [b.kind for b in blocks] == ["figures", "caption", "options", "options", "options", "text"]
    show, first, second = blocks[2:5]
    assert (show.title, show.items[0].label) == ("Show", "Show table values")
    assert show.items[0].blocks[0].rows[1][1] == "**+1.20 pp (+0.10 to +2.30)**"
    assert [(b.title, b.items[0].label) for b in (first, second)] == [("Expand", "T-Learner"), ("Expand", "S-Learner")]
    assert [b.kind for b in first.items[0].blocks] == ["table", "code"]
    with pytest.raises(ValueError, match="inside another group"):
        parse("# T\n\nSource.\n\n#### Show: a\n\nx\n\n#### Option: b\n\ny\n")


def test_dollars_and_pipes_are_escaped_and_read_back():
    files = _doc().files()
    text = files["05_evaluate.md"].decode("utf-8")
    assert "Costs \\$1.50 per user." in text and "| A \\| B | \\$2.00 |" in text
    assert "Inline $Y$ math." in text  # a BOX keeps its LaTeX
    table = next(b for b in parse(text).all_blocks() if b.kind == "table")
    assert table.rows == [["Model", "Cost"], ["A | B", "$2.00"]]


def test_long_tables_keep_25_rows_inline_and_all_rows_in_a_csv():
    doc = Doc("01_etl")
    doc.title("Step 1")
    doc.text("Source.")
    doc.table([{"User": i, "Value": f"{i * 1.5:.1f}"} for i in range(40)], "users")
    files = doc.files()
    page = parse(files["01_etl.md"].decode("utf-8"))
    table, more = [b for b in page.blocks if b.kind in ("table", "more_rows")]
    assert len(table.rows) == MAX_ROWS + 1
    assert more.text == "15 more rows" and more.items == ["01_etl.users.csv"]
    csv = files["01_etl.users.csv"].decode("utf-8").splitlines()
    assert len(csv) == 41 and csv[1:MAX_ROWS + 1] == [",".join(r) for r in table.rows[1:]]
    with pytest.raises(ValueError, match="needs a name"):
        Doc("x").table([{"a": i} for i in range(30)])


def test_files_are_byte_stable():
    first, second = _doc().files(), _doc().files()
    assert first == second
    assert all(b"\r\n" not in content for name, content in first.items() if not name.endswith(".svg"))
    spec = spec_bytes(_chart())
    assert b"0.3," in spec or b"0.3\n" in spec  # floats rounded to six significant digits
    assert svg_bytes(spec) == svg_bytes(spec) and svg_bytes(spec).lstrip().startswith(b"<svg")


@pytest.mark.parametrize("text, message", [
    ("Step\n", "starts with"),
    ("# T\n\nsrc\n\n> [!BOGUS] x\n", "Unknown callout"),
    ("# T\n\nsrc\n\n## Tab: A\n\n## B\n", "after a tab"),
    ("# T\n\nsrc\n\n![a](x.svg)\n", "without a caption"),
    ("# T\n\nsrc\n\n##### Deep\n", "Unknown heading"),
    ("# T\n\nsrc\n\n| a | b |\n|---|---|\n| 1 |\n", "different numbers"),
])
def test_parser_refuses_unknown_structure(text, message):
    with pytest.raises(ValueError, match=message):
        parse(text)


def test_writer_refuses_bad_and_duplicate_file_names():
    doc = Doc("05_evaluate")
    doc.figure("roc", _chart(), "ROC", "Caption.")
    with pytest.raises(ValueError, match="Duplicate"):
        doc.figure("roc", _chart(), "ROC", "Caption.")
    with pytest.raises(ValueError, match="Invalid"):
        doc.figure("Bad Name", _chart(), "ROC", "Caption.")


def test_slug_is_ascii_and_stable():
    assert slug("First randomized experiment · randomization strata") == \
        "first-randomized-experiment-randomization-strata"


def test_flag_review_box_with_bullets_round_trips():
    from app.agents.report_format import Doc, parse

    doc = Doc("08_online_test")
    doc.title("Step 8 · Online test · x · r")
    doc.text("Source.")
    doc.review("FLAG", "Final read · Advance", ["First week: +0.44 pp, higher.", "Cost $3.85 per order."])
    page = parse(doc.files()["08_online_test.md"].decode("utf-8"))
    box = next(b for b in page.all_blocks() if b.kind == "callout")
    assert box.items == ["FLAG"] and box.title == "Final read · Advance"
    assert box.text.split("\n") == ["- First week: +0.44 pp, higher.", r"- Cost \$3.85 per order."]
