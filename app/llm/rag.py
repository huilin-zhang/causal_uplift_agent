"""RAG plugin: retrieve cited sections from the knowledge folders.

`paths.knowledge` lists the folders: the tech-knowledge cards (docs/tech knowledge) and the experiments
folder. From an experiments folder the plugin reads each experiment's Markdown files (plan/plan.md, generated
from plan.yaml, and data/data_generation.md), plus the step reports of its active release and its newest
`rag.max_releases` releases. Release reports enter the index only when their hashes match the release manifest, and their
citations carry the experiment and release (experiments/<id>/results/<release>/<step>.md).

The index is built once per document state and reused, so the explainer does not re-read every file for
each question. Editing, adding or removing a file changes the state and rebuilds the index on the next call.

Every passage carries source metadata (doc_type, experiment_id, plan_id, release_id, stage), so
`retrieve_scoped` can keep only passages of the resolved experiment, run or plan version. When a LlamaIndex
snapshot is published (app/llm/vector_index.py) and `rag.vector` is on, `retrieve_scoped` also searches it and
merges both candidate lists by reciprocal rank fusion. TF-IDF keeps IDs, field names and abbreviations such
as CATE or AUUC findable; vectors find paraphrases and cross-language matches. If the vector search fails,
the TF-IDF candidates of the same scope answer alone. `retrieve` (two arguments) stays TF-IDF only.
Code guide: section "LLM plugins" (sec:llm-plugins).
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.agents.catalog import PLAN, PLAN_DIR
from app.agents.record import DATA, RESULTS, active_release, list_releases, read_json, release_folder, verify
from app.core.config import ROOT
from app.llm.plugins import Passage, RetrievalScope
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


def source_metadata(path: Path, folder: Path, experiments: bool) -> dict[str, str]:
    """doc_type and, where they apply, experiment_id, plan_id, release_id and stage of one indexed file."""
    if not experiments:
        return {"doc_type": "knowledge"}
    parts = path.relative_to(folder).parts
    if len(parts) == 1:
        return {"doc_type": "guide"}
    meta = {"experiment_id": parts[0]}
    if len(parts) == 3 and parts[1] == PLAN_DIR:
        return {**meta, "doc_type": "plan", "plan_id": path.stem}
    if len(parts) == 4 and parts[1] == RESULTS:
        stage = path.stem.split("_", 1)[0]
        return {**meta, "doc_type": "report", "release_id": parts[2], "stage": stage}
    if len(parts) >= 3 and parts[1] == DATA:
        return {**meta, "doc_type": "data_note"}
    return {**meta, "doc_type": "research"}


def corpus(settings: dict[str, Any]) -> list[tuple[str, Path, dict[str, str]]]:
    """(citation source, file, metadata) for every file the RAG plugin may cite. Shared with the vector index."""
    cfg = settings.get("rag", {})
    folders = settings["paths"]["knowledge"]
    listed = [Path(f) for f in (folders if isinstance(folders, list) else [folders])]
    exclude, max_releases = tuple(cfg.get("exclude", ())), int(cfg.get("max_releases", 3))
    found = []
    for folder in (f for f in listed if f.is_dir()):
        experiments = _is_experiments(folder)
        found += [(source, path, source_metadata(path, folder, experiments))
                  for source, path, _ in folder_index_documents(folder, exclude, max_releases)]
    return found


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
        self.settings = settings
        self.vector = bool(cfg.get("vector", False))
        self.candidates = int(cfg.get("candidates", 8))
        self.keep = int(cfg.get("keep", 6))
        self.vector_min_score = float(cfg.get("vector_min_score", 0.65))
        self.keyword_weight = float(cfg.get("keyword_weight", 0.5))
        self.keyword_strong_score = float(cfg.get("keyword_strong_score", 0.15))
        self.last_route = "tfidf"  # what the last scoped search used: tfidf, hybrid or tfidf-fallback
        # Acronyms the cards spell out but never abbreviate: "What does ITT mean?" also searches
        # "intention-to-treat". Matched as whole words, case-sensitive, so "ate" or "hte" stay as they are.
        self.aliases = {str(a): str(b) for a, b in (cfg.get("aliases") or {}).items()}

    def expand(self, query: str) -> str:
        """The query plus the spelled-out form of each alias it contains."""
        extra = [full for short, full in self.aliases.items()
                 if re.search(rf"(?<![\w-]){re.escape(short)}(?![\w-])", query) and full.lower() not in query.lower()]
        return f"{query} ({'; '.join(extra)})" if extra else query

    def _hits(self, query: str, k: int | None, scoped: bool = False) -> list[tuple[object, dict[str, str]]]:
        """TF-IDF hits with their metadata. One index per folder, so experiment files do not change the term
        weights of the knowledge cards. k=None returns every hit above the score floor. A scoped search uses
        the general floor for experiment files too: its document types already keep them off term questions."""
        hits = []
        for folder in self.folders:
            docs = folder_index_documents(folder, self.exclude, self.max_releases)
            if docs:
                experiments = _is_experiments(folder)
                kb = _index(_state(docs), tuple(path for _, path, _ in docs))
                meta = {source: source_metadata(path, folder, experiments) for source, path, _ in docs}
                floor = self.experiment_min_score if experiments and not scoped else self.min_score
                found = kb.search(query, k=k or len(kb.chunks), min_score=max(floor, self.min_score))
                hits += [(hit, {**meta[hit.source], "source_path": hit.source, "section": hit.section})
                         for hit in found]
        hits.sort(key=lambda pair: pair[0].score, reverse=True)
        return hits

    def retrieve(self, query: str, k: int) -> list[Passage]:
        return [Passage(text=h.text, citation=h.citation(), score=h.score, plugin=self.name, metadata=meta)
                for h, meta in self._hits(self.expand(query), k)[:k]]

    def retrieve_scoped(self, query: str, k: int, scope: RetrievalScope, vector=None) -> list[Passage]:
        """Passages inside `scope`: TF-IDF candidates, fused with vector candidates when a snapshot is published."""
        query = self.expand(query)
        keyword = [Passage(h.text, h.citation(), h.score, self.name, meta)
                   for h, meta in self._hits(query, None, scoped=True) if scope.allows(meta)][:self.candidates]
        self.last_route = "tfidf"
        if not (self.vector or vector):
            return keyword[:k]
        try:
            from app.llm.vector_index import VectorRetriever

            retriever = vector or VectorRetriever(self.settings)
            hashes = _current_hashes(self.settings)
            dense = [Passage(text, f"{source} > {section}", score, self.name, meta)
                     for source, section, text, score, meta in retriever.search(query, self.candidates, hashes)
                     if scope.allows(meta)][:self.candidates]
        except Exception as exc:  # no snapshot, package, key or network: same scope, keywords only
            logger.info("Vector search unavailable (%s: %s); using TF-IDF in the same scope.", type(exc).__name__, exc)
            self.last_route = "tfidf-fallback"
            return keyword[:k]
        self.last_route = "hybrid"
        fused = fuse([keyword, dense], keep=max(k, 1) if k else self.keep, weights=[self.keyword_weight, 1.0])
        if scope.doc_types and scope.doc_types <= OPEN_DOMAIN:
            # Open questions (terms, background): keep a passage only if one retriever found it clearly
            # relevant, so "What is AUUC?" or an off-topic question gets no answer instead of a near miss.
            strong = {_section_key(p) for p in dense if p.score >= self.vector_min_score}
            strong |= {_section_key(p) for p in keyword if p.score >= self.keyword_strong_score}
            fused = [p for p in fused if _section_key(p) in strong]
        return fused


OPEN_DOMAIN = frozenset({"knowledge", "guide", "research"})


def _section_key(passage: Passage) -> tuple[str, str]:
    """Source file and "## " section: vector chunks are finer than TF-IDF sections, so dedupe on the section."""
    meta = passage.metadata
    source, _, section = passage.citation.partition(" > ")
    return meta.get("source_path", source), meta.get("top_section", meta.get("section", section))


def fuse(rankings: list[list[Passage]], keep: int, constant: int = 60,
         weights: list[float] | None = None) -> list[Passage]:
    """Weighted reciprocal rank fusion: score = sum of weight / (constant + rank). One passage per section."""
    scores: dict[tuple[str, str], float] = {}
    best: dict[tuple[str, str], Passage] = {}
    for ranking, weight in zip(rankings, weights or [1.0] * len(rankings), strict=True):
        for rank, passage in enumerate(ranking, 1):
            key = _section_key(passage)
            scores[key] = scores.get(key, 0.0) + weight / (constant + rank)
            if key not in best or len(passage.text) > len(best[key].text):
                best[key] = passage
    order = sorted(scores, key=scores.get, reverse=True)[:keep]
    return [Passage(best[key].text, best[key].citation, scores[key], best[key].plugin, best[key].metadata)
            for key in order]


def _current_hashes(settings: dict[str, Any]) -> dict[str, str]:
    docs = corpus(settings)
    return _hashes(tuple((source, str(path), path.stat().st_mtime_ns) for source, path, _ in docs))


@lru_cache(maxsize=4)
def _hashes(state: tuple) -> dict[str, str]:
    from app.llm.vector_index import file_hash

    return {source: file_hash(Path(path)) for source, path, _ in state}
