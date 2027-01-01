"""Fast manual annotation: queue loading, SQLite labels, export."""

from __future__ import annotations

import json
import random
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .diff import strip_wiki_markup

_SCHEMA = """
CREATE TABLE IF NOT EXISTS labels (
    revid INTEGER PRIMARY KEY,
    label TEXT NOT NULL CHECK(label IN ('bad','good','skip')),
    note TEXT DEFAULT '',
    source TEXT DEFAULT '',
    annotator TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_labels_label ON labels(label);
"""


class AnnotationStore:
    def __init__(self, path: str | Path = "data/annotations.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.path), timeout=30, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.executescript(_SCHEMA)
            columns = {
                row["name"]
                for row in self.conn.execute("PRAGMA table_info(labels)").fetchall()
            }
            if "annotator" not in columns:
                self.conn.execute(
                    "ALTER TABLE labels ADD COLUMN annotator TEXT NOT NULL DEFAULT ''"
                )
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def upsert(
        self,
        revid: int,
        label: str,
        note: str = "",
        source: str = "",
        annotator: str = "",
    ) -> None:
        if label not in {"bad", "good", "skip"}:
            raise ValueError("label must be bad, good, or skip")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            self.conn.execute(
                "INSERT INTO labels(revid,label,note,source,annotator,updated_at) "
                "VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(revid) DO UPDATE SET label=excluded.label, "
                "note=excluded.note, source=excluded.source, "
                "annotator=excluded.annotator, updated_at=excluded.updated_at",
                (
                    int(revid),
                    label,
                    note[:2000],
                    source[:200],
                    annotator[:255],
                    now,
                ),
            )
            self.conn.commit()

    def delete(self, revid: int) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM labels WHERE revid=?", (int(revid),))
            self.conn.commit()

    def labels(self) -> dict[int, dict]:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM labels").fetchall()
        return {int(row["revid"]): dict(row) for row in rows}

    def stats(self, total: int) -> dict:
        labels = self.labels()
        counts = {"bad": 0, "good": 0, "skip": 0}
        for row in labels.values():
            counts[row["label"]] = counts.get(row["label"], 0) + 1
        done = len(labels)
        return {
            "total": total,
            "done": done,
            "remaining": max(0, total - done),
            "bad": counts.get("bad", 0),
            "good": counts.get("good", 0),
            "skip": counts.get("skip", 0),
            "percent": round(100.0 * done / total, 2) if total else 0.0,
        }

    def export(self, path: str | Path) -> int:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = self.labels()
        with out.open("w", encoding="utf-8") as fh:
            for revid, row in sorted(rows.items()):
                fh.write(
                    json.dumps(
                        {
                            "revid": revid,
                            "label": row["label"],
                            "note": row["note"],
                            "source": row["source"],
                            "annotator": row["annotator"],
                            "updated_at": row["updated_at"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return len(rows)


def load_queue(
    path: str | Path,
    *,
    limit: int = 0,
    shuffle: bool = False,
    seed: int = 20261114,
) -> list[dict]:
    source = Path(path)
    items: list[dict] = []
    if not source.is_file():
        return items
    with source.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            revid = int(row.get("revid", 0) or 0)
            if not revid:
                continue
            added = str(row.get("added", "") or "")
            removed = str(row.get("removed", "") or "")
            items.append(
                {
                    "revid": revid,
                    "title": str(row.get("title", "")),
                    "user": str(row.get("user", "")),
                    "timestamp": str(row.get("timestamp", "")),
                    "comment": str(row.get("comment", "")),
                    "source": str(row.get("source", "")),
                    "score": row.get("score"),
                    "added": strip_wiki_markup(added, 900),
                    "removed": strip_wiki_markup(removed, 900),
                    "context_old": strip_wiki_markup(str(row.get("context_old", "") or ""), 900),
                    "context_new": strip_wiki_markup(str(row.get("context_new", "") or ""), 900),
                    "added_chars": int(row.get("added_chars", len(added)) or 0),
                    "removed_chars": int(row.get("removed_chars", len(removed)) or 0),
                    "url": (
                        f"https://zh.wikipedia.org/w/index.php?diff={revid}"
                        f"&oldid={row.get('parentid', 0)}"
                    ),
                }
            )
    if shuffle:
        random.Random(seed).shuffle(items)
    if limit and limit > 0:
        items = items[:limit]
    return items
