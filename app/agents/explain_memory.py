"""Explain · round memory: keeps lessons across rounds.

Each finished round is remembered in an index of deterministic facts (round_memory.db). The next
round records the lessons from earlier ones, and the Explain step reads the same facts to answer
questions about earlier rounds.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from app.agents.record import digest, read_json, release_folder, verify


@dataclass(frozen=True)
class Source:
    id: str
    text: str
    citation: str


def round_facts(record: dict) -> list[Source]:
    source = f"{record['experiment_id']}/results/{record['release_id']}/round.json"
    facts = [Source("decision", f"Online decision: {record['decision']}. "
                    f"Evidence type: {'simulation' if record['simulation'] else 'observed'}.", source + "#decision")]
    if "treatment" in record:
        for action, result in record["treatment"]["comparisons"].items():
            estimate = result["primary_cuped"]
            if estimate:
                facts.append(Source(f"treatment-{action}",
                                    f"{record['actions'][int(action)]}: stratified CUPED lift "
                                    f"{estimate['effect']:+.2%} [{estimate['lower']:+.2%}, {estimate['upper']:+.2%}].",
                                    source + f"#treatment/comparisons/{action}"))
    if "online" in record:
        early = record["online"]["early"]["decision"]
        facts.append(Source("online-early", f"The early policy read decision was {early}.", source + "#online/early"))
        for metric, stats in record["online"].get("effects", {}).items():
            if stats:
                facts.append(Source(f"online-{metric}", f"Policy test {metric} difference (candidate minus incumbent): "
                                    f"{stats['effect']:+.4f} [{stats['lower']:+.4f}, {stats['upper']:+.4f}].",
                                    source + f"#online/effects/{metric}"))
    if "model_selection" in record:
        facts.append(Source("model", f"Selected estimator: {record['model_selection']['selected']} "
                            "by validation doubly robust effect loss.", source + "#model_selection"))
    if "monitoring" in record:
        m = record["monitoring"]
        facts.append(Source("monitor", f"Monitoring status: {m['status']}. Outside training support: "
                            f"{m['outside_share']:.2%}.", source + "#monitoring"))
    if record.get("blocked_reason"):
        facts.append(Source("blocked", record["blocked_reason"], source + "#blocked_reason"))
    return facts


def remember(folder: Path, root: Path) -> None:
    """Index aggregate, deterministic facts. Releases remain the source of truth."""
    verify(folder, ("round.json",))
    record = read_json(folder / "round.json")
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / "round_memory.db")) as conn, conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS lessons (
                    experiment TEXT, release TEXT, recorded_at TEXT, evidence_digest TEXT, facts TEXT,
                    PRIMARY KEY (experiment, release))""")
        conn.execute("INSERT OR IGNORE INTO lessons VALUES (?, ?, ?, ?, ?)",
                     (record["experiment_id"], record["release_id"], record["read_at"],
                      digest(folder / "round.json"), json.dumps([source.__dict__ for source in round_facts(record)])))


def history(root: Path, experiment: str, omit_release: str | None = None) -> list[Source]:
    db = root / "round_memory.db"
    if not db.is_file():
        return []
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute("SELECT release,evidence_digest FROM lessons WHERE experiment=? AND release<>? "
                            "ORDER BY recorded_at DESC,release DESC LIMIT 5", (experiment, omit_release or "")).fetchall()
    sources = []
    for release, saved_digest in rows:
        try:
            folder = release_folder(root, experiment, release)
            manifest = verify(folder, ("round.json",))
        except (ValueError, OSError, KeyError):
            continue
        if saved_digest == manifest["artifacts"]["round.json"]:
            sources.extend(Source(f"{release}-{item.id}", item.text, item.citation)
                           for item in round_facts(read_json(folder / "round.json")))
    return sources


def lessons(root: Path, experiment: str, omit_release: str | None = None) -> list[dict]:
    """Lessons hand-off: facts from the last verified rounds of this experiment, for the next round.

    Advisory only. The round records them and the report prints them; no gate or decision reads them.
    """
    return [{"text": s.text, "citation": s.citation} for s in history(root, experiment, omit_release)]
