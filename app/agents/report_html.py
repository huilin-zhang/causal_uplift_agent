"""Report · export a release's stage reports as one self-contained HTML file, on request.

The page is built from the same files the web app draws (the stage Markdown and its figures), so it adds
nothing new: it is written to results/<release>/exports/report.html, outside the manifest, and states which
manifest it was built from. Figures are inlined as SVG, so the file opens offline with no script library.
Formulas are shown as their LaTeX source.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

from markdown_it import MarkdownIt

from app.agents.record import digest, verify
from app.agents.report import STAGE_FILES, stage_file
from app.agents.report_format import Block, parse, slug, unesc

EXPORTS = "exports"
_md = MarkdownIt("commonmark", {"html": False}).enable("table")

STYLE = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;max-width:1180px;margin:0 auto;padding:24px;color:#1d2433}
h1{font-size:1.6rem} h2{font-size:1.25rem;border-top:1px solid #d9dde5;padding-top:18px;margin-top:36px}
h3{font-size:1.05rem;margin-top:22px} table{border-collapse:collapse;margin:10px 0;font-size:.85rem;display:block;overflow-x:auto}
th,td{border:1px solid #d9dde5;padding:4px 8px;text-align:left;vertical-align:top} th{background:#f3f5f8}
.caption,.source{color:#5b6475;font-size:.85rem} figure{margin:12px 0} figure svg{max-width:100%;height:auto}
.row{display:flex;gap:16px;flex-wrap:wrap} .metrics{display:flex;gap:28px;flex-wrap:wrap;margin:10px 0}
.metrics div{min-width:120px} .metrics b{display:block;font-size:1.35rem}
.callout{border-left:4px solid #8a93a3;background:#f6f7f9;padding:8px 14px;margin:12px 0}
.PASS,.SUCCESS{border-color:#1e8e5a} .FAIL{border-color:#c23b3b} .WAIT,.WARNING{border-color:#d9822b} .NOTE{border-color:#2350d8}
.tabs>input{display:none} .tabs>label{display:inline-block;padding:6px 12px;margin:0 4px -1px 0;border:1px solid #d9dde5;
border-radius:6px 6px 0 0;cursor:pointer;background:#f3f5f8;font-size:.9rem}
.tabs>input:checked+label{background:#fff;border-bottom-color:#fff;font-weight:600}
.tabs>.panel{display:none;border:1px solid #d9dde5;padding:6px 16px;border-radius:0 6px 6px 6px}
pre{background:#f3f5f8;padding:10px;overflow-x:auto;font-size:.8rem} nav a{margin-right:12px}
"""


class _Html:
    def __init__(self, folder: Path):
        self.folder, self.count = folder, 0

    def text(self, markdown: str) -> str:
        return _md.render(unesc(markdown))

    def tabs(self, labels: list[str], bodies: list[str], default: int = 0) -> str:
        self.count += 1
        group = f"t{self.count}"
        parts, panels = [], []
        for index, (text, body) in enumerate(zip(labels, bodies, strict=True)):
            ident = f"{group}_{index}"
            checked = " checked" if index == default else ""
            parts.append(f'<input type="radio" name="{group}" id="{ident}"{checked}>'
                         f'<label for="{ident}">{escape(unesc(text))}</label>')
            panels.append(f'<div class="panel" data-for="{ident}">{body}</div>')
        css = "".join(f"#{group}_{i}:checked~.panel[data-for={group}_{i}]{{display:block}}" for i in range(len(labels)))
        return f'<style>{css}</style><div class="tabs">{"".join(parts)}{"".join(panels)}</div>'

    def blocks(self, blocks: list[Block]) -> str:
        out = []
        for block in blocks:
            if block.kind == "heading":
                out.append(f'<h3 id="{slug(block.text)}">{escape(unesc(block.text))}</h3>')
            elif block.kind == "text":
                out.append(self.text(block.text))
            elif block.kind in ("caption", "more_rows"):
                extra = f" ({escape(block.items[0])} in the results folder)" if block.kind == "more_rows" else ""
                out.append(f'<p class="caption">{escape(unesc(block.text))}{extra}</p>')
            elif block.kind == "table":
                head = "".join(f"<th>{escape(c)}</th>" for c in block.rows[0])
                body = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in row) + "</tr>" for row in block.rows[1:])
                out.append(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
            elif block.kind == "figures":
                figures = [f'<figure>{self.svg(file)}</figure>' for _, file in block.items]
                out.append(f'<div class="row">{"".join(figures)}</div>')
            elif block.kind == "callout":
                out.append(self.callout(block))
            elif block.kind in ("math", "code"):
                out.append(f"<pre>{escape(block.text)}</pre>")
            elif block.kind == "download":
                out.append(f'<p class="caption">{escape(block.text)}: {escape(block.items[0])}</p>')
            elif block.kind == "options":
                labels = [option.label for option in block.items]
                default = next((i for i, o in enumerate(block.items) if o.default), 0)
                out.append(self.tabs(labels, [self.blocks(o.blocks) for o in block.items], default))
        return "\n".join(out)

    def svg(self, name: str) -> str:
        text = (self.folder / name).read_text(encoding="utf-8")
        return text[text.index("<svg"):] if "<svg" in text else ""

    def callout(self, block: Block) -> str:
        kind = block.items[0]
        title = f"<b>{escape(unesc(block.title))}</b>" if block.title else ""
        if kind == "METRICS":
            tiles = "".join(f"<div>{escape(name)}<b>{escape(value)}</b></div>" for name, value in block.rows)
            return f'<div class="metrics">{tiles}</div>'
        if kind == "DETAILS":
            code = "\n".join(block.text.split("\n")[1:-1])
            return f"<details><summary>{escape(unesc(block.title))}</summary><pre>{escape(code)}</pre></details>"
        body = block.text.replace("$$", "\n$$\n") if kind == "BOX" else block.text
        return f'<div class="callout {kind}">{title}{self.text(body)}</div>'


def export_html(folder: Path) -> Path:
    """Write results/<release>/exports/report.html from the release's verified stage reports."""
    manifest = verify(folder)
    builder = _Html(folder)
    title = f"{manifest['experiment_id']} · {manifest['release_id']}"
    nav, sections = [], []
    for number, (stage, _, _) in enumerate(STAGE_FILES, 1):
        page = parse((folder / stage_file(manifest, stage)).read_text(encoding="utf-8"))
        anchor = f"step-{number}"
        nav.append(f'<a href="#{anchor}">{number} · {escape(stage)}</a>')
        body = builder.blocks(page.blocks)
        if page.tabs:
            body += builder.tabs([n for n, _ in page.tabs], [builder.blocks(b) for _, b in page.tabs])
        sections.append(f'<section id="{anchor}"><h2>Step {number} · {escape(stage)}</h2>{body}'
                        f'<p class="source">{escape(unesc(page.source))}</p></section>')
    built_from = (f"Built from manifest.json (SHA-256 {digest(folder / 'manifest.json')[:16]}…) of release "
                  f"{manifest['release_id']}. The stage reports in the results folder are the record; this page is a copy.")
    html = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{escape(title)}</title>'
            f"<style>{STYLE}</style></head><body><h1>{escape(title)}</h1>"
            f'<p class="source">{escape(built_from)}</p><nav>{"".join(nav)}</nav>{"".join(sections)}</body></html>\n')
    out = folder / EXPORTS / "report.html"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(html.encode("utf-8"))
    return out
