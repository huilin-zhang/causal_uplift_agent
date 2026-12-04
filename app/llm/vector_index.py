"""Vector index for the RAG plugin: LlamaIndex `VectorStoreIndex` with Gemini embeddings.

The corpus is the same as the TF-IDF index (app/llm/rag.py `documents`): the knowledge cards, each
experiment's Markdown files, and the verified stage reports of its active and newest runs. Nothing else
is sent to the embedding service: no customer rows, credentials, models or archives.

    python -m pipelines.run_pipeline rag-index build     # build a snapshot, check it, then publish it
    python -m pipelines.run_pipeline rag-index status    # what the published snapshot holds

Snapshots live in `rag.index_dir` (artifacts/rag/snapshots/<time>/). A snapshot is published by
rewriting the CURRENT pointer file only after every chunk has one vector of the expected size, so a failed
build leaves the previous snapshot in use. A rebuild reuses the vectors of unchanged chunks.

Offline the build also writes a serving copy: `vectors.npy` (one float32 row per chunk, scaled to length 1)
and `rows.json` (each row's source, section, text and metadata). Online the retriever reads only these two
files: about 5 MB, loaded in well under a second, then one matrix product per question (about 0.1 ms for
430 rows). It is the same exact cosine search the LlamaIndex store does, without rebuilding its Python
objects. The LlamaIndex snapshot stays the build's record; a snapshot built before the serving copy existed
is still searched through LlamaIndex.

At question time a hit is kept only if its source file is still in the corpus with the hash recorded in
the snapshot, so deleted, edited or no-longer-verified files never answer, even before the next build.
`llama-index-core` and `llama-index-embeddings-google-genai` are optional (pip install -e ".[rag]");
without them, or without a published snapshot or GEMINI_API_KEY, the RAG plugin uses TF-IDF only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

CHUNKER_VERSION = "headings-v1"
MATRIX = "vectors.npy"  # serving copy: one unit-length float32 row per chunk
ROWS = "rows.json"      # the chunk behind each row, in the same order
MAX_CHARS = 1800
HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    section: str          # heading path, "Parent > Child"
    text: str
    metadata: dict[str, str]


def _paragraphs(body: str) -> list[str]:
    """Blocks separated by blank lines; a fenced code block or $$ formula stays one block."""
    blocks, current, fenced = [], [], False
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped == "$$":
            fenced = not fenced
        if not line.strip() and not fenced:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_table(block: str, limit: int) -> list[str]:
    """A long Markdown table is split by rows; every part repeats the header and separator rows."""
    lines = block.splitlines()
    if lines[0].lstrip().startswith("<table"):
        rows_at = [i for i, line in enumerate(lines) if line.lstrip().startswith("<tr") and "<td" in line]
        if not rows_at:
            return [block]
        head, rows, tail = lines[:rows_at[0]], lines[rows_at[0]:rows_at[-1] + 1], lines[rows_at[-1] + 1:]
        parts, current = [], []
        for row in rows:
            if current and len("\n".join(head + current + [row] + tail)) > limit:
                parts.append("\n".join(head + current + tail))
                current = []
            current.append(row)
        return parts + ["\n".join(head + current + tail)]
    separator = next((i for i, line in enumerate(lines) if i and TABLE_RULE.match(line)), None)
    if separator is None:
        return [block]
    head, rows, parts, current = lines[:separator + 1], lines[separator + 1:], [], []
    for row in rows:
        if current and len("\n".join(head + current + [row])) > limit:
            parts.append("\n".join(head + current))
            current = []
        current.append(row)
    if current:
        parts.append("\n".join(head + current))
    return parts


def _joined_to_next(block: str) -> bool:
    """A formula or a lead-in line stays with the block after it (its variable definitions or list)."""
    stripped = block.rstrip()
    return stripped.endswith(("$$", ":", "：")) or stripped.startswith("$$")


def chunk_markdown(text: str, limit: int = MAX_CHARS) -> list[tuple[str, str]]:
    """(heading path, body) pieces. Sections split at headings; long sections at paragraph boundaries."""
    return [(" > ".join(h for h in heads if h) or "Introduction", body) for heads, body in chunk_sections(text, limit)]


def chunk_sections(text: str, limit: int = MAX_CHARS) -> list[tuple[list[str], str]]:
    """(headings by level, body) pieces; headings[1] is the "## " section the TF-IDF index uses."""
    sections: list[tuple[list[str], list[str]]] = []
    path: list[str] = []
    lines: list[str] = []
    fenced = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
        match = None if fenced else HEADING.match(line)
        if match:
            sections.append((list(path), lines))
            level = len(match.group(1))
            path = path[:level - 1]
            path += [""] * (level - 1 - len(path)) + [match.group(2)]
            lines = []
        else:
            lines.append(line)
    sections.append((list(path), lines))
    pieces = []
    for heads, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        blocks = []
        for block in _paragraphs(body):
            blocks += _split_table(block, limit) if len(block) > limit else [block]
        current: list[str] = []
        for index, block in enumerate(blocks):
            current.append(block)
            size = len("\n\n".join(current))
            following = blocks[index + 1] if index + 1 < len(blocks) else None
            if following is None:
                break
            if size + len(following) > limit and not _joined_to_next(block):
                pieces.append((heads, "\n\n".join(current)))
                current = []
        if current:
            pieces.append((heads, "\n\n".join(current)))
    return pieces


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corpus_chunks(settings: dict[str, Any]) -> tuple[list[Chunk], dict[str, str]]:
    """Chunks of the RAG corpus, and the hash of every source file."""
    from app.llm.rag import corpus

    chunks, hashes = [], {}
    for source, path, metadata in corpus(settings):
        hashes[source] = file_hash(path)
        for part, (heads, body) in enumerate(chunk_sections(path.read_text(encoding="utf-8"))):
            section = " > ".join(h for h in heads if h) or "Introduction"
            top = heads[1] if len(heads) > 1 and heads[1] else path.stem  # TF-IDF names the intro by the file
            text = f"{section}\n\n{body}"
            key = hashlib.sha256(f"{source}\x00{section}\x00{part}\x00{body}".encode()).hexdigest()[:24]
            chunks.append(Chunk(key, source, section, text,
                                {**metadata, "source_path": source, "section": section, "top_section": top}))
    return chunks, hashes


def _embed_model(settings: dict[str, Any], *, query: bool = False):
    from google.genai import types
    from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    return GoogleGenAIEmbedding(
        model_name=settings.get("rag", {}).get("embedding_model", "gemini-embedding-001"), api_key=key,
        http_options=types.HttpOptions(timeout=10_000 if query else 60_000),
        retries=1, embed_batch_size=100)


@lru_cache(maxsize=2)
def _query_model(model_name: str, key: str):
    """One query-embedding client per process (model, key), instead of a new client per question."""
    return _embed_model({"rag": {"embedding_model": model_name}}, query=True)  # raises when the key is empty


def preload(settings: dict[str, Any]) -> bool:
    """Load the published serving copy and the query-embedding client before the first question.
    The plan asks for the index to be loaded at startup. Returns False when vector search is off or
    unavailable; the first question then falls back the usual way."""
    if not settings.get("rag", {}).get("vector"):
        return False
    try:
        VectorRetriever(settings)
        return True
    except Exception as exc:  # no snapshot, package or key: TF-IDF only, as at question time
        logger.info("Vector index not preloaded (%s: %s).", type(exc).__name__, exc)
        return False


def index_dir(settings: dict[str, Any]) -> Path:
    folder = Path(settings.get("rag", {}).get("index_dir", "artifacts/rag"))
    if not folder.is_absolute():
        from app.core.config import ROOT

        folder = ROOT / folder
    return folder


def current_snapshot(settings: dict[str, Any]) -> Path | None:
    pointer = index_dir(settings) / "CURRENT"
    if not pointer.is_file():
        return None
    folder = index_dir(settings) / "snapshots" / pointer.read_text(encoding="utf-8").strip()
    return folder if (folder / "corpus.json").is_file() else None


def _previous_vectors(settings: dict[str, Any]) -> dict[str, list[float]]:
    snapshot = current_snapshot(settings)
    if snapshot is None:
        return {}
    try:
        store = json.loads((snapshot / "default__vector_store.json").read_text(encoding="utf-8"))
        return store.get("embedding_dict", {})
    except (OSError, ValueError):
        return {}


def _cache_path(settings: dict[str, Any]) -> Path:
    return index_dir(settings) / "embedding_cache.json"


def _cache(settings: dict[str, Any]) -> dict[str, list[float]]:
    """Vectors embedded by an earlier build that did not finish (chunk ID → vector). IDs hash the chunk text."""
    try:
        return json.loads(_cache_path(settings).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _embed_paced(settings: dict[str, Any], model, todo: list[Chunk], known: dict[str, list[float]]) -> dict:
    """Embed the chunks without vectors, at most `rag.embed_per_minute` per minute (the free Gemini tier allows
    100 requests a minute and counts each text). Progress is saved after each batch, so a failed build resumes."""
    import time

    per_minute = int(settings.get("rag", {}).get("embed_per_minute", 90))
    vectors = dict(known)
    cache = _cache(settings)
    for start in range(0, len(todo), per_minute):
        batch = todo[start:start + per_minute]
        began = time.monotonic()
        for attempt in range(6):
            try:
                found = model.get_text_embedding_batch([c.text for c in batch])
                break
            except Exception as exc:  # a quota error says how long to wait
                if "429" not in str(exc) and "RESOURCE_EXHAUSTED" not in str(exc) or attempt == 5:
                    raise
                wait = re.search(r"retry in ([\d.]+)s", str(exc))
                logger.info("Embedding quota reached; waiting %.0f s.", float(wait.group(1)) + 1 if wait else 60)
                time.sleep(float(wait.group(1)) + 1 if wait else 60)
        if len(found) != len(batch):
            raise RuntimeError("The embedding service returned a different number of vectors than texts.")
        for chunk, vector in zip(batch, found, strict=True):
            vectors[chunk.id] = cache[chunk.id] = vector
        _cache_path(settings).parent.mkdir(parents=True, exist_ok=True)
        _cache_path(settings).write_text(json.dumps(cache), encoding="utf-8")
        logger.info("Embedded %d of %d new chunks.", min(start + per_minute, len(todo)), len(todo))
        if start + per_minute < len(todo):
            time.sleep(max(0.0, 61 - (time.monotonic() - began)))
    return vectors


def build(settings: dict[str, Any], embed_model=None) -> Path:
    """Build a snapshot, check it, then publish it. Returns the snapshot folder."""
    from llama_index.core import StorageContext, VectorStoreIndex
    from llama_index.core.schema import TextNode

    chunks, hashes = corpus_chunks(settings)
    if not chunks:
        raise RuntimeError("The RAG corpus is empty.")
    model = embed_model or _embed_model(settings)
    previous = {**_previous_vectors(settings), **_cache(settings)} if embed_model is None else {}
    reused = sum(c.id in previous for c in chunks)
    vectors_by_id = _embed_paced(settings, model, [c for c in chunks if c.id not in previous], previous)
    nodes = [TextNode(id_=c.id, text=c.text, metadata=c.metadata, embedding=vectors_by_id[c.id],
                      excluded_embed_metadata_keys=list(c.metadata), excluded_llm_metadata_keys=list(c.metadata))
             for c in chunks]
    index = VectorStoreIndex(nodes, embed_model=model, show_progress=False)
    vectors = index.vector_store.to_dict()["embedding_dict"]
    sizes = {len(vector) for vector in vectors.values()}
    if set(vectors) != {c.id for c in chunks} or len(sizes) != 1:
        raise RuntimeError("Snapshot check failed: every chunk needs exactly one vector of one size.")
    root = index_dir(settings)
    name = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder = root / "snapshots" / name
    folder.mkdir(parents=True)
    index.storage_context.persist(persist_dir=str(folder))
    model_name = getattr(model, "model_name", type(model).__name__)
    (folder / "corpus.json").write_text(json.dumps({
        "built_at": datetime.now(UTC).isoformat(), "chunker": CHUNKER_VERSION, "embedding_model": model_name,
        "dimension": sizes.pop(), "chunks": len(chunks), "reused_vectors": reused, "files": hashes,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_matrix(folder, chunks, vectors)
    StorageContext.from_defaults(persist_dir=str(folder))  # the saved snapshot must load before it is published
    matrix, rows = _read_matrix(folder)
    if matrix.shape != (len(chunks), len(next(iter(vectors.values())))) or len(rows) != len(chunks) \
            or not np.isfinite(matrix).all():
        raise RuntimeError("Snapshot check failed: the serving matrix does not match the chunks.")
    temporary = root / "CURRENT.tmp"
    temporary.write_text(name, encoding="utf-8")
    os.replace(temporary, root / "CURRENT")
    _cache_path(settings).unlink(missing_ok=True)  # the published snapshot now holds every vector
    return folder


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1, so a dot product is the cosine similarity. A zero row stays zero."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def _write_matrix(folder: Path, chunks: list[Chunk], vectors: dict[str, list[float]]) -> None:
    """The serving copy: the chunk vectors as one float32 matrix, and the chunk behind each row."""
    matrix = _unit_rows(np.asarray([vectors[c.id] for c in chunks], dtype=np.float32))
    np.save(folder / MATRIX, matrix, allow_pickle=False)
    rows = [{"id": c.id, "source": c.source, "section": c.section,
             "text": c.text.split("\n\n", 1)[1] if "\n\n" in c.text else c.text, "metadata": c.metadata}
            for c in chunks]
    (folder / ROWS).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def _read_matrix(folder: Path) -> tuple[np.ndarray, list[dict]]:
    matrix = np.load(folder / MATRIX, allow_pickle=False)
    return matrix, json.loads((folder / ROWS).read_text(encoding="utf-8"))


def status(settings: dict[str, Any]) -> dict:
    snapshot = current_snapshot(settings)
    if snapshot is None:
        return {"published": None}
    info = json.loads((snapshot / "corpus.json").read_text(encoding="utf-8"))
    _, hashes = corpus_chunks(settings)
    stale = sorted(s for s, h in info["files"].items() if hashes.get(s) != h)
    missing = sorted(set(hashes) - set(info["files"]))
    return {"published": snapshot.name, **{k: v for k, v in info.items() if k != "files"},
            "files": len(info["files"]), "stale_files": stale, "new_files": missing,
            "serving": "numpy" if (snapshot / MATRIX).is_file() else "llamaindex (rebuild to add vectors.npy)"}


@lru_cache(maxsize=2)
def _load_matrix(folder: str) -> tuple[np.ndarray, list[dict], dict]:
    """The serving copy of a snapshot, read once per process."""
    matrix, rows = _read_matrix(Path(folder))
    info = json.loads((Path(folder) / "corpus.json").read_text(encoding="utf-8"))
    return matrix, rows, info


@lru_cache(maxsize=2)
def _load(folder: str):
    """A snapshot without the serving copy (built before it existed), through LlamaIndex: several seconds."""
    from llama_index.core import StorageContext, load_index_from_storage
    from llama_index.core.embeddings import MockEmbedding

    info = json.loads((Path(folder) / "corpus.json").read_text(encoding="utf-8"))
    # A placeholder of the right size keeps LlamaIndex from loading its default (OpenAI) model; the query
    # embedding model is passed to the retriever at search time.
    index = load_index_from_storage(StorageContext.from_defaults(persist_dir=folder),
                                    embed_model=MockEmbedding(embed_dim=info["dimension"]))
    return index, info


class VectorRetriever:
    """Searches the published snapshot. Raises when no snapshot, package or key is available."""

    def __init__(self, settings: dict[str, Any], embed_model=None):
        snapshot = current_snapshot(settings)
        if snapshot is None:
            raise FileNotFoundError("No published RAG snapshot; run: python -m pipelines.run_pipeline rag-index build")
        if (snapshot / MATRIX).is_file():
            self.matrix, self.rows, self.info = _load_matrix(str(snapshot))
            self.index = None
        else:
            self.index, self.info = _load(str(snapshot))
        self.embed_model = embed_model or _query_model(
            settings.get("rag", {}).get("embedding_model", "gemini-embedding-001"), os.environ.get("GEMINI_API_KEY", ""))

    def search(self, query: str, k: int, current_hashes: dict[str, str]) -> list[tuple[str, str, str, float, dict]]:
        """(source, section, text, score, metadata), best first, from sources unchanged since the build."""
        top = max(k * 4, 24)
        if self.index is None:
            vector = _unit_rows(np.asarray(self.embed_model.get_query_embedding(query), dtype=np.float32))
            scores = self.matrix @ vector
            hits = []
            for row in np.argsort(-scores, kind="stable")[:top]:
                chunk = self.rows[row]
                if current_hashes.get(chunk["source"]) != self.info["files"].get(chunk["source"]):
                    continue  # deleted, edited or no longer verified since the snapshot was built
                hits.append((chunk["source"], chunk["section"], chunk["text"], float(scores[row]),
                             dict(chunk["metadata"])))
            return hits
        retriever = self.index.as_retriever(similarity_top_k=top, embed_model=self.embed_model)
        hits = []
        for result in retriever.retrieve(query):
            meta = dict(result.node.metadata)
            source = meta.get("source_path", "")
            if current_hashes.get(source) != self.info["files"].get(source):
                continue  # deleted, edited or no longer verified since the snapshot was built
            text = result.node.get_content()
            section = meta.get("section", "")
            body = text.split("\n\n", 1)[1] if text.startswith(section) and "\n\n" in text else text
            hits.append((source, section, body, float(result.score or 0.0), meta))
        return hits
