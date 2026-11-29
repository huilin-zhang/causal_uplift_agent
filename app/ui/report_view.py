"""Draw a stage report from its files in the release's results folder.

The web app shows exactly what the stage report files hold (app/agents/report_format.py describes the
format): tabs, option groups for interactive choices, parts shown on a toggle (such as a chart's table
values), expandable sections, metric tiles, review boxes, tables, and the interactive Vega-Lite chart behind
each figure. Every file is checked against manifest.json before it is shown.
"""

from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode

import pandas as pd
import streamlit as st

from app.agents.record import data_folder, verify
from app.agents.report import STAGE_FILES
from app.agents.report_charts import is_faceted
from app.agents.report_format import Block, parse, slug, unesc

STAGE_LINK = re.compile(r"\]\((\d\d)_[a-z_]+\.md(#[a-z0-9-]+)?\)")
PLAN_LINK = re.compile(r"\]\(\.\./\.\./plan/([A-Za-z0-9_-]+)\.md\)")
BOLD_CELL = re.compile(r"^\*\*[^*]+\*\*$")


@st.cache_data(show_spinner=False, max_entries=256)
def _verified(folder: str, name: str, mtime: int) -> bytes:
    """A results-folder file, after its hash matched the manifest."""
    verify(Path(folder), (name,))
    return (Path(folder) / name).read_bytes()


def read(folder: Path, name: str) -> bytes:
    return _verified(str(folder), name, (folder / name).stat().st_mtime_ns)


@st.cache_data(show_spinner=False, max_entries=64)
def _page(folder: str, name: str, mtime: int):
    return parse(read(Path(folder), name).decode("utf-8"))


def _spec(folder: Path, svg: str) -> dict:
    return json.loads(read(folder, svg.removesuffix(".svg") + ".vl.json"))


class View:
    def __init__(self, folder: Path, manifest: dict, stem: str, run_id: str):
        self.folder, self.manifest, self.stem, self.run_id, self.count = folder, manifest, stem, run_id, 0

    def key(self, kind: str) -> str:
        self.count += 1
        return f"{kind}_{self.run_id}_{self.stem}_{self.count}"

    def links(self, text: str) -> str:
        """Links between stage reports and to the plan become links inside the app."""
        def stage(match):
            params = {"page": "run", "run": self.run_id, "stage": str(int(match.group(1)))}
            return f"](?{urlencode(params)}{match.group(2) or ''})"

        text = STAGE_LINK.sub(stage, text)
        return PLAN_LINK.sub(lambda m: f"](?{urlencode({'page': 'plan', 'run': self.run_id, 'plan': m.group(1)})})", text)

    def download(self, label: str, target: str) -> None:
        """A download of a file of this release: a results file, or a data file by its relative link."""
        path = PurePosixPath(target)
        if len(path.parts) == 1 and path.name in self.manifest["artifacts"]:
            name, base = path.name, self.folder
        elif path.parts[:3] == ("..", "..", "data") and len(path.parts) == 5 and path.parts[3] == self.folder.name \
                and path.name in self.manifest.get("data", {}):
            name, base = path.name, data_folder(self.folder)
        else:
            st.caption(f"{label} (file not in this release)")
            return

        def content(name=name, base=base) -> bytes:
            verify(self.folder, (name,))
            return (base / name).read_bytes()

        # Deferred data: the file is read and checked only when the button is clicked.
        st.download_button(label, content, file_name=name, key=self.key("download"), on_click="ignore")

    def table(self, rows: list[list[str]]) -> None:
        """A table. One with **bold** cells (such as a CI that excludes 0) is drawn static, so the bold shows."""
        frame = pd.DataFrame(rows[1:], columns=rows[0])
        if any(BOLD_CELL.match(cell) for row in rows[1:] for cell in row):
            # st.table renders Markdown in cells; escape every other Markdown character so it shows as written.
            plain = frame.map(lambda cell: cell if BOLD_CELL.match(cell) else cell.replace("*", "\*"))
            st.table(plain, hide_index=True)
        else:
            st.dataframe(frame, hide_index=True, width="stretch")

    def figures(self, items) -> None:
        columns = st.columns(len(items)) if len(items) > 1 else [st.container()]
        for column, (alt, svg) in zip(columns, items, strict=True):
            spec = _spec(self.folder, svg)
            with column:
                st.vega_lite_chart(spec=spec, width="content" if is_faceted(spec) else "stretch", alt=unesc(alt))

    def callout(self, block: Block) -> None:
        kind = block.items[0]
        title = unesc(block.title)
        if kind == "METRICS":
            for column, (name, value) in zip(st.columns(len(block.rows)), block.rows, strict=True):
                column.metric(name, value)
        elif kind in ("PASS", "WAIT", "FAIL"):
            style = {"PASS": "pass", "WAIT": "wait", "FAIL": "fail"}[kind]
            st.html(f'<div class="review-box review-{style}"><b>{escape(title)}</b>'
                    f'<p>{escape(unesc(block.text))}</p></div>')
        elif kind in ("NOTE", "WARNING", "SUCCESS"):
            {"NOTE": st.info, "WARNING": st.warning, "SUCCESS": st.success}[kind](self.links(block.text))
        elif kind == "BOX":
            with st.container(border=True):
                if title:
                    st.markdown(f"**{block.title}**")
                for index, part in enumerate(re.split(r"^\$\$$", block.text, flags=re.MULTILINE)):
                    if index % 2:
                        st.latex(part.strip())
                    elif part.strip():
                        st.markdown(self.links(part.strip()))
        elif kind == "DETAILS":
            with st.expander(title):
                st.code("\n".join(block.text.split("\n")[1:-1]), language="text")

    def blocks(self, blocks: list[Block]) -> None:
        for block in blocks:
            if block.kind == "heading":
                st.html(f'<h3 class="h3 stage-section" id="{slug(block.text)}">{escape(unesc(block.text))}</h3>')
            elif block.kind == "text":
                st.markdown(self.links(block.text))
            elif block.kind == "caption":
                st.caption(self.links(block.text))
            elif block.kind == "more_rows":
                st.caption(block.text + " in the full table.")
                self.download(f"Download the full table ({block.items[0]})", block.items[0])
            elif block.kind == "table":
                self.table(block.rows)
            elif block.kind == "figures":
                self.figures(block.items)
            elif block.kind == "callout":
                self.callout(block)
            elif block.kind == "math":
                st.latex(block.text)
            elif block.kind == "code":
                st.code(block.text, language="text")
            elif block.kind == "download":
                self.download(block.text, block.items[0])
            elif block.kind == "options" and block.title == "Show":
                part = block.items[0]
                if st.toggle(part.label, key=self.key("show")):
                    self.blocks(part.blocks)
            elif block.kind == "options" and block.title == "Expand":
                part = block.items[0]
                with st.expander(unesc(part.label)):
                    self.blocks(part.blocks)
            elif block.kind == "options":
                labels = [option.label for option in block.items]
                default = next((o.label for o in block.items if o.default), labels[0])
                for tab, option in zip(st.tabs(labels, default=default), block.items, strict=True):
                    with tab:
                        self.blocks(option.blocks)


def stem(stage: int) -> str:
    """The file stem of a stage (0-based index), such as 05_evaluate."""
    return STAGE_FILES[stage][1].removesuffix(".md")


def render(folder: Path, manifest: dict, stage: int, run_id: str) -> None:
    """Draw stage `stage` (0-based) of a release from its report file."""
    name = STAGE_FILES[stage][1]
    page = _page(str(folder), name, (folder / name).stat().st_mtime_ns)
    view = View(folder, manifest, stem(stage), run_id)
    view.blocks(page.blocks)
    if page.tabs:
        for tab, (_, blocks) in zip(st.tabs([name for name, _ in page.tabs]), page.tabs, strict=True):
            with tab:
                view.blocks(blocks)
    st.caption(page.source)
