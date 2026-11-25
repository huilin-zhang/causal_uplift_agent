"""Retrieval over Markdown and YAML files: the tech-knowledge cards and the experiments folder.

Each markdown file is split at "## " headings; each section is one chunk. A YAML file (an
experiment's plan.yaml) is split at "# --- Title" comment lines, or at top-level keys when it has none.
Files and folders whose names start with "_" or "." (templates, staging) are skipped.
TF-IDF with cosine similarity is enough for about a hundred chunks and needs
no embedding model or network. Every hit keeps its file and heading, so the
agent can cite where a statement came from. The LLM layer reaches this index
through the RAG plugin (app/llm/rag.py), not directly.
Code guide: section "Knowledge retrieval" (sec:rag).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion


@dataclass
class Hit:
    source: str
    section: str
    text: str
    score: float

    def citation(self) -> str:
        return f"{self.source} > {self.section}"


def split_yaml(path: Path) -> list[tuple[str, str]]:
    text = path.read_text(encoding="utf-8").splitlines()
    marked = any(line.startswith("# ---") for line in text)
    sections, title, lines = [], path.stem, []
    for line in text:
        if marked and line.startswith("# ---"):
            new_title = line.strip("# -").strip()
        elif not marked and line[:1].isalpha() and ":" in line:
            new_title = line.split(":", 1)[0]
        else:
            lines.append(line)
            continue
        if any(item.strip() and not item.startswith("#") for item in lines):
            sections.append((title, "\n".join(lines).strip()))
        title, lines = new_title, ([] if marked else [line])
    if any(item.strip() and not item.startswith("#") for item in lines):
        sections.append((title, "\n".join(lines).strip()))
    return sections


def skipped(relative: Path) -> bool:
    """Templates (_template) and working folders (.staging, .building-*) hold no knowledge."""
    return any(part.startswith(("_", ".")) for part in relative.parts)


def split_sections(path: Path) -> list[tuple[str, str]]:
    if path.suffix in {".yaml", ".yml"}:
        return split_yaml(path)
    sections, title, lines = [], path.stem, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if lines:
                sections.append((title, "\n".join(lines).strip()))
            title, lines = line[3:].strip(), []
        elif not line.startswith("# "):
            lines.append(line)
    if lines:
        sections.append((title, "\n".join(lines).strip()))
    return [(t, body) for t, body in sections if body]


def folder_documents(folder: Path, exclude: tuple[str, ...] = ()) -> list[tuple[str, Path, str]]:
    """(source, path, label) for every Markdown file in a folder; the source is relative to the folder."""
    root = Path(folder)
    return [(path.relative_to(root).as_posix(), path, "") for path in sorted(root.rglob("*.md"))
            if path.name not in exclude and not skipped(path.relative_to(root))]


class KnowledgeBase:
    def __init__(self, folder: Path | None = None, exclude: tuple[str, ...] = ("AGENTS.md", "CLAUDE.md"),
                 documents: list[tuple[str, Path, str]] | None = None):
        """Index the Markdown files of `folder`, or an explicit list of (source, path, label) documents.

        `exclude` names files that hold writing instructions, not knowledge. A document's label (for example
        its experiment id) is searched with its text, so a question can name the experiment.
        """
        self.chunks: list[tuple[str, str, str]] = []
        labels = []
        for source, path, label in documents if documents is not None else folder_documents(folder, exclude):
            for section, body in split_sections(path):
                self.chunks.append((source, section, body))
                labels.append(label)
        corpus = [f"{label} {s} {b}".strip() for label, (_, s, b) in zip(labels, self.chunks, strict=True)]
        # Word terms match English names such as "X-learner"; character n-grams match
        # Chinese text, which has no spaces between words.
        self.vectorizer = FeatureUnion([
            ("word", TfidfVectorizer(token_pattern=r"(?u)\b[\w-]+\b", stop_words="english",
                                     ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)),
        ])
        self.matrix = self.vectorizer.fit_transform(corpus) if corpus else None

    def search(self, query: str, k: int = 3, min_score: float = 0.05) -> list[Hit]:
        if self.matrix is None:
            return []
        sims = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()
        order = sims.argsort()[::-1][:k]
        return [
            Hit(self.chunks[i][0], self.chunks[i][1], self.chunks[i][2], float(sims[i]))
            for i in order
            if sims[i] >= min_score
        ]
