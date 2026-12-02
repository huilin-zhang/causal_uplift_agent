"""Report · the Markdown format of the stage reports: one writer (Doc) and one strict parser (parse).

A stage report is ordinary Markdown that any viewer can read, written with a small fixed set of
conventions so the web app can draw it with tabs, metric tiles, review boxes and interactive charts:

    # Step N · Stage · experiment · release      title (line 1), then the source paragraph
    ## Tab: <name>                               starts a tab
    ## <title>                                   a section before the first tab (never after one)
    ### <title>                                  a section inside a tab
    #### Default option: <x> / #### Option: <x>  one choice of an interactive control (an option group);
    <!-- end options -->                         ends the group
    #### Show: <label>                            blocks the web app hides until the reader turns on the
                                                 <label> toggle (such as a chart's table values); ends with
                                                 <!-- end options -->
    #### Expand: <label>                          an expandable section; ends with <!-- end options -->
    > [!KIND] <title>                            a callout: METRICS (lines "> - Label: value"), PASS, WAIT,
                                                 FAIL, FLAG (review boxes; body lines "> - " are bullets), NOTE, WARNING, SUCCESS, BOX (bordered
                                                 Markdown with $$ math) and DETAILS (one fenced code block)
    ![alt](<stem>.<name>.svg)                    a figure; a same-named .vl.json holds the interactive spec.
                                                 Several image links in one paragraph form one row.
    _<text>_                                     a caption; every figure is followed by one
    | a | b |                                    a table, at most 25 rows; a longer one is followed by
                                                 "_N more rows: [<stem>.<name>.csv](<stem>.<name>.csv)_"
    $$ ... $$                                    display math
    [label](<file>)                              alone in a paragraph: a download of a release file

Links to NN_stage.md#anchor and ../../plan/<plan>.md become links inside the app. Every other "$" is
written as "\\$", and "|" inside a table cell as "\\|". The parser raises ValueError on anything else.
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field

from app.agents.report_charts import spec_bytes, svg_bytes

MAX_ROWS = 25
KINDS = {"METRICS", "PASS", "WAIT", "FAIL", "FLAG", "NOTE", "WARNING", "SUCCESS", "BOX", "DETAILS"}
END_OPTIONS = "<!-- end options -->"
NAME = re.compile(r"^[a-z0-9_]+$")
IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+\.svg)\)$")
LINK_ONLY = re.compile(r"^\[([^\]]+)\]\(([^)\s#]+)\)$")
GROUP_HEADING = re.compile(r"#### (Default option|Option|Show|Expand): (.+)")
SINGLE = ("Show", "Expand")  # groups that hold one part: a hidden part, or an expandable section
MORE_ROWS = re.compile(r"^_(\d[\d,]*) more rows: \[([^\]]+)\]\(([^)\s]+\.csv)\)_$")


def slug(text: str) -> str:
    """Anchor of a heading: lower case ASCII words joined by hyphens."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def esc(text) -> str:
    """Text for a paragraph, caption or cell: "$" escaped so no viewer reads it as math."""
    return re.sub(r"(?<!\\)\$", r"\\$", str(text))


def esc_money(text: str) -> str:
    """Markdown that holds LaTeX: escape only "$" before a digit (a dollar amount)."""
    return re.sub(r"(?<!\\)\$(?=\d)", r"\\$", text)


def unesc(text: str) -> str:
    return text.replace("\\$", "$").replace("\\|", "|")


def stage_link(number: int, anchor: str = "") -> str:
    from app.agents.report import STAGE_FILES

    return STAGE_FILES[number - 1][1] + (f"#{anchor}" if anchor else "")


def plan_link(plan: str) -> str:
    return f"../../plan/{plan}.md"


def data_link(release: str, name: str) -> str:
    return f"../../data/{release}/{name}"


# Writer ---------------------------------------------------------------------------------------

class Doc:
    """One stage report. Blocks are separated by blank lines; files() returns the Markdown and its figures."""

    def __init__(self, stem: str):
        self.stem, self.blocks, self._files, self._tab, self._options = stem, [], {}, False, False

    def _add(self, text: str) -> None:
        self.blocks.append(text.rstrip("\n"))

    def _name(self, name: str, ext: str) -> str:
        if not NAME.fullmatch(name):
            raise ValueError(f"Invalid report file name: {name}")
        file = f"{self.stem}.{name}.{ext}"
        if file in self._files:
            raise ValueError(f"Duplicate report file: {file}")
        return file

    def title(self, text: str) -> None:
        self._add(f"# {text}")

    def text(self, markdown: str, raw: bool = False) -> None:
        if markdown.strip():
            self._add(markdown if raw else esc(markdown))

    def caption(self, text: str) -> None:
        self._add(f"_{esc(text).strip()}_")

    def section(self, title: str, note: str = "") -> None:
        self._end_options()
        self._add(("### " if self._tab else "## ") + title)
        if note:
            self.text(note)

    def tab(self, name: str) -> None:
        self._end_options()
        self._tab = True
        self._add(f"## Tab: {name}")

    def options(self, labels, default):
        """Yield each choice of an interactive control; the web app shows them as tabs."""
        self._end_options()
        self._options = True
        for value, text in labels:
            self._add(f"#### {'Default option' if value == default else 'Option'}: {text}")
            yield value
        self._end_options()

    @contextmanager
    def _single(self, kind: str, label: str):
        self._end_options()
        self._options = True
        self._add(f"#### {kind}: {label}")
        yield
        self._end_options()

    def show(self, label: str = "Show table values"):
        """Blocks written inside `with doc.show():` stay hidden on the web page until the toggle is on."""
        return self._single("Show", label)

    def expand(self, label: str):
        """Blocks written inside `with doc.expand(label):` form an expandable section on the web page."""
        return self._single("Expand", label)

    def _end_options(self) -> None:
        if self._options:
            self._options = False
            self._add(END_OPTIONS)

    def _callout(self, kind: str, title: str, body: list[str]) -> None:
        lines = [f"> [!{kind}]" + (f" {title}" if title else "")]
        lines += [f"> {line}" if line else ">" for line in body]
        self._add("\n".join(lines))

    def metrics(self, pairs) -> None:
        self._callout("METRICS", "", [f"- {esc(name)}: {esc(value)}" for name, value in pairs])

    def verdict(self, passed: bool | None, title: str, body: str) -> None:
        self._callout("PASS" if passed else "WAIT" if passed is None else "FAIL", esc(title), [esc(body)])

    def review(self, kind: str, title: str, bullets: list[str]) -> None:
        """A review box (PASS, WAIT, FAIL or FLAG) whose body is a bullet list."""
        if kind not in ("PASS", "WAIT", "FAIL", "FLAG"):
            raise ValueError(f"Not a review box: {kind}")
        self._callout(kind, esc(title), [f"- {esc(line)}" for line in bullets])

    def note(self, text: str, kind: str = "NOTE") -> None:
        self._callout(kind, "", [esc(text)])

    def box(self, title: str, markdown: str) -> None:
        self._callout("BOX", esc(title), markdown.strip("\n").split("\n"))

    def details(self, title: str, code: str) -> None:
        self._callout("DETAILS", esc(title), ["```text", *code.rstrip("\n").split("\n"), "```"])

    def math(self, latex: str) -> None:
        self._add(f"$$\n{latex.strip()}\n$$")

    def download(self, label: str, target: str) -> None:
        self._add(f"[{esc(label)}]({target})")

    def table(self, rows: list[dict], name: str | None = None) -> None:
        if not rows:
            return
        columns = list(dict.fromkeys(key for row in rows for key in row))
        cells = [[_cell(row.get(c)) for c in columns] for row in rows]
        head = [_cell(c) for c in columns]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(columns)]
        lines += ["| " + " | ".join(row) + " |" for row in cells[:MAX_ROWS]]
        self._add("\n".join(lines))
        if len(rows) > MAX_ROWS:
            if not name:
                raise ValueError(f"A table of {len(rows)} rows needs a name for its CSV file.")
            file = self._name(name, "csv")
            out = io.StringIO()
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow([unesc(c) for c in head])
            writer.writerows([unesc(c) for c in row] for row in cells)
            self._files[file] = out.getvalue().encode("utf-8")
            self._add(f"_{len(rows) - MAX_ROWS:,} more rows: [{file}]({file})_")

    def _chart(self, name: str, chart) -> str:
        svg = self._name(name, "svg")
        spec = spec_bytes(chart)
        self._files[self._name(name, "vl.json")] = spec
        self._files[svg] = svg_bytes(spec)
        return svg

    def figure(self, name: str, chart, alt: str, caption: str) -> None:
        self.figure_row([(name, chart, alt)], caption)

    def figure_row(self, charts, caption: str) -> None:
        links = [f"![{esc(alt)}]({self._chart(name, chart)})" for name, chart, alt in charts]
        self._add("\n".join(links))
        self.caption(caption)

    def files(self) -> dict[str, bytes]:
        self._end_options()
        text = "\n\n".join(self.blocks) + "\n"
        return {f"{self.stem}.md": text.encode("utf-8"), **self._files}


def _cell(value) -> str:
    text = "" if value is None else str(value)
    return esc(text).replace("|", "\\|").replace("\n", " ")


# Parser ---------------------------------------------------------------------------------------

@dataclass
class Block:
    kind: str        # heading, text, caption, more_rows, table, figures, callout, math, code, download, options
    text: str = ""
    level: int = 0
    title: str = ""  # options: Option (tabs of a control), Show (a hidden part) or Expand (a section)
    rows: list[list[str]] = field(default_factory=list)
    items: list = field(default_factory=list)     # figures: [(alt, file)]; options: [Option]; more_rows: [file]


@dataclass
class Option:
    label: str
    default: bool
    blocks: list[Block] = field(default_factory=list)
    kind: str = "Option"     # Option (one tab of a control), Show (a hidden part) or Expand (a section)


@dataclass
class Page:
    title: str
    source: str
    blocks: list[Block]                      # before the first tab
    tabs: list[tuple[str, list[Block]]]

    def all_blocks(self):
        def walk(blocks):
            for block in blocks:
                yield block
                if block.kind == "options":
                    for option in block.items:
                        yield from walk(option.blocks)
        yield from walk(self.blocks)
        for _, blocks in self.tabs:
            yield from walk(blocks)

    def figures(self) -> list[str]:
        return [file for b in self.all_blocks() if b.kind == "figures" for _, file in b.items]

    def headings(self) -> list[str]:
        out = []
        for b in self.blocks:
            if b.kind == "heading":
                out.append(b.text)
        for name, blocks in self.tabs:
            out.append(f"Tab: {name}")
            out += [b.text for b in blocks if b.kind == "heading"]
        return out


def _table(lines: list[str]) -> list[list[str]]:
    def split(line: str) -> list[str]:
        body = line.strip()
        if not (body.startswith("|") and body.endswith("|")):
            raise ValueError(f"Malformed table row: {line}")
        return [unesc(c.strip()) for c in re.split(r"(?<!\\)\|", body[1:-1])]

    if len(lines) < 2 or not re.fullmatch(r"\|(\s*:?-+:?\s*\|)+", lines[1].replace(" ", "")):
        raise ValueError("A table needs a header and a separator row.")
    rows = [split(lines[0]), *(split(line) for line in lines[2:])]
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Table rows have different numbers of cells.")
    return rows


def _callout(lines: list[str]) -> Block:
    body = [line[2:] if line.startswith("> ") else line[1:] for line in lines]
    match = re.fullmatch(r"\[!([A-Z]+)\](?: (.*))?", body[0])
    if not match or match.group(1) not in KINDS:
        raise ValueError(f"Unknown callout: {lines[0]}")
    kind, title, rest = match.group(1), match.group(2) or "", body[1:]
    block = Block("callout", title=title, level=0, text="\n".join(rest))
    block.items = [kind]
    if kind == "METRICS":
        pairs = []
        for line in rest:
            item = re.fullmatch(r"- (.+?): (.*)", line)
            if not item:
                raise ValueError(f"Malformed metric: {line}")
            pairs.append((unesc(item.group(1)), unesc(item.group(2))))
        block.rows = [list(p) for p in pairs]
    if kind == "DETAILS" and not (rest and rest[0].startswith("```") and rest[-1] == "```"):
        raise ValueError("A DETAILS callout holds one fenced code block.")
    return block


def parse(text: str) -> Page:
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or not lines[0].startswith("# "):
        raise ValueError("A stage report starts with its '# ' title.")
    title, i = lines[0][2:].strip(), 1
    intro: list[Block] = []
    tabs: list[tuple[str, list[Block]]] = []
    target = intro
    group: Block | None = None
    source = None

    def put(block: Block) -> None:
        (group.items[-1].blocks if group else target).append(block)

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("#### "):
            match = GROUP_HEADING.fullmatch(line)
            if not match:
                raise ValueError(f"Unknown heading: {line}")
            kind = "Option" if match.group(1).endswith("ption") else match.group(1)
            if group is not None and (kind in SINGLE or group.title in SINGLE):
                raise ValueError(f"A '{kind}' heading inside another group: {line}")
            if group is None:
                group = Block("options", title=kind)
                target.append(group)
            group.items.append(Option(match.group(2), match.group(1) == "Default option", kind=kind))
            i += 1
            continue
        if line == END_OPTIONS:
            if group is None:
                raise ValueError("End of options without a group.")
            group, i = None, i + 1
            continue
        if line.startswith("#"):
            group = None
            if line.startswith("## Tab: "):
                tabs.append((line[8:].strip(), []))
                target = tabs[-1][1]
            elif line.startswith("## "):
                if tabs:
                    raise ValueError(f"A '## ' section after a tab: {line}")
                intro.append(Block("heading", text=line[3:].strip(), level=2))
            elif line.startswith("### "):
                target.append(Block("heading", text=line[4:].strip(), level=3))
            else:
                raise ValueError(f"Unknown heading: {line}")
            i += 1
            continue
        if line.startswith(">"):
            start = i
            while i < len(lines) and lines[i].startswith(">"):
                i += 1
            put(_callout(lines[start:i]))
            continue
        if line.startswith("|"):
            start = i
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            put(Block("table", rows=_table(lines[start:i])))
            continue
        if line.startswith("```"):
            end = lines.index("```", i + 1)
            put(Block("code", text="\n".join(lines[i + 1:end])))
            i = end + 1
            continue
        if line == "$$":
            end = lines.index("$$", i + 1)
            put(Block("math", text="\n".join(lines[i + 1:end])))
            i = end + 1
            continue
        start = i
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", ">", "|", "```", "$$", "<!--")):
            i += 1
        paragraph = lines[start:i]
        joined = "\n".join(paragraph)
        if source is None and not intro and not tabs:
            source = joined
            continue
        images = [IMAGE.fullmatch(p) for p in paragraph]
        if all(images):
            put(Block("figures", items=[(m.group(1), m.group(2)) for m in images]))
            continue
        if any(images):
            raise ValueError("A figure paragraph holds only image links.")
        more = MORE_ROWS.fullmatch(joined)
        if more:
            put(Block("more_rows", text=f"{more.group(1)} more rows", items=[more.group(3)]))
            continue
        if joined.startswith("_") and joined.endswith("_") and len(joined) > 2:
            put(Block("caption", text=joined[1:-1]))
            continue
        link = LINK_ONLY.fullmatch(joined)
        if link and not link.group(2).endswith(".md"):
            put(Block("download", text=unesc(link.group(1)), items=[link.group(2)]))
            continue
        put(Block("text", text=joined))
    for blocks in [intro, *(b for _, b in tabs)]:
        _check_figures(blocks)
    return Page(title, source or "", intro, tabs)


def _check_figures(blocks: list[Block]) -> None:
    for index, block in enumerate(blocks):
        if block.kind == "options":
            for option in block.items:
                _check_figures(option.blocks)
        if block.kind == "figures" and (index + 1 >= len(blocks) or blocks[index + 1].kind != "caption"):
            raise ValueError(f"Figure without a caption: {block.items[0][1]}")
