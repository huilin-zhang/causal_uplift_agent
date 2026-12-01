"""RAG plugin: retrieve cited sections from the knowledge folders.

`paths.knowledge` lists the folders: the tech-knowledge cards (docs/tech knowledge) and the experiments
folder. From an experiments folder the plugin reads each experiment's Markdown files (plan/plan.md, generated
from plan.yaml, and data/data_generation.md), plus the step reports of its active release and its newest
`rag.max_releases` releases. Release reports enter the index only when their hashes match the release manifest, and their
citations carry the experiment and release (experiments/<id>/results/<release>/<step>.md).

The index is built once per document state and reused, so the explainer does not re-read every file for
each question. Editing, adding or removing a file changes the state and rebuilds the index on the next call.
Code guide: section "LLM plugins" (sec:llm-plugins).
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.agents.catalog import PLAN, PLAN_DIR
from app.agents.record import DATA, RESULTS, active_release, list_releases, read_json, release_folder, verify
from app.core.config import ROOT
from app.llm.plugins import Passage
from app.services.knowledge import KnowledgeBase, folder_documents, skipped

logger = logging.getLogger(__name__)

Document = tuple[str, Path, str]  # (citation source, file, label searched with the text)


def _source(path: Path, folder: Path) -> str:
    """Cite a file by its path from the project root, so a reader can open it."""
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.relative_to(folder).as_posix()


def _is_experiments(folder: Path) -> bool:
    return any(folder.glob(f"*/{PLAN_DIR}/{PLAN}"))


def experiment_documents(root: Path, exclude: tuple[str, ...], max_releases: int) -> list[Document]:
    docs = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if (not path.is_file() or path.suffix != ".md" or path.name in exclude
                or skipped(relative)):
            continue
        if len(relative.parts) > 3 and relative.parts[1] in (RESULTS, DATA):
            continue  # files of one release: added below, after their hashes are checked
        docs.append((_source(path, root), path, relative.parts[0]))
    for experiment in sorted(p.name for p in root.iterdir() if p.is_dir() and not skipped(Path(p.name))):
        try:
            folders = list_releases(root, experiment)[:max_releases]
            active = active_release(root, experiment)
        except ValueError:  # a folder name that is not an experiment id
            continue
        if active:
            folders.append(release_folder(root, experiment, active))
        for folder in dict.fromkeys(folders):
            try:
                names = _verified_reports(folder, exclude)
            except (ValueError, OSError, KeyError):
                continue
            docs += [(_source(folder / name, root), folder / name, f"{experiment} {folder.name}") for name in names]
    return docs


def _verified_reports(folder: Path, exclude: tuple[str, ...]) -> list[str]:
    """Markdown reports of a release whose hashes match its manifest."""
    names = [name for name in read_json(folder / "manifest.json")["artifacts"]
             if name.endswith(".md") and name not in exclude]
    verify(folder, tuple(names))
    return names


def folder_index_documents(folder: Path, exclude: tuple[str, ...], max_releases: int) -> list[Document]:
    if _is_experiments(folder):
        return experiment_documents(folder, exclude, max_releases)
    return [(_source(path, folder), path, label) for _, path, label in folder_documents(folder, exclude)]


def documents(folders: list[Path], exclude: tuple[str, ...], max_releases: int) -> list[Document]:
    return [doc for folder in folders for doc in folder_index_documents(folder, exclude, max_releases)]


def _state(docs: list[Document]) -> tuple:
    return tuple((source, path.stat().st_mtime_ns, label) for source, path, label in docs)


@lru_cache(maxsize=8)
def _index(state: tuple, paths: tuple[Path, ...]) -> KnowledgeBase:
    return KnowledgeBase(documents=[(source, path, label) for (source, _, label), path in zip(state, paths, strict=True)])


class RagPlugin:
    name = "rag"

    def __init__(self, settings: dict[str, Any]):
        cfg = settings.get("rag", {})
        folders = settings["paths"]["knowledge"]
        listed = [Path(f) for f in (folders if isinstance(folders, list) else [folders])]
        # docs/ is local-only and absent from a fresh clone, so a missing folder is skipped, not fatal.
        self.folders = [f for f in listed if f.is_dir()]
        missing = [f for f in listed if not f.is_dir()]
        if missing:
            logger.warning("Knowledge folder not found, skipped: %s", ", ".join(map(str, missing)))
        if not self.folders:
            raise FileNotFoundError(f"Knowledge folder not found: {', '.join(map(str, missing))}")
        self.exclude = tuple(cfg.get("exclude", ()))
        self.min_score = float(cfg.get("min_score", 0.05))
        self.max_releases = int(cfg.get("max_releases", 3))
        self.experiment_min_score = float(cfg.get("experiment_min_score", self.min_score))

    def retrieve(self, query: str, k: int) -> list[Passage]:
        # One index per folder, so experiment files do not change the term weights of the knowledge cards.
        hits = []
        for folder in self.folders:
            docs = folder_index_documents(folder, self.exclude, self.max_releases)
            if docs:
                kb = _index(_state(docs), tuple(path for _, path, _ in docs))
                floor = self.experiment_min_score if _is_experiments(folder) else self.min_score
                hits += kb.search(query, k=k, min_score=max(floor, self.min_score))
        hits.sort(key=lambda h: h.score, reverse=True)
        return [Passage(text=h.text, citation=h.citation(), score=h.score, plugin=self.name) for h in hits[:k]]
