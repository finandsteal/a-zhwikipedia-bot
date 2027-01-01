"""SQLite-backed deduplication, audit trail, and rate-limit state."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS seen (
    revid INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    score REAL,
    action TEXT,
    reasons TEXT
);
CREATE TABLE IF NOT EXISTS actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    iso TEXT NOT NULL,
    revid INTEGER,
    title TEXT,
    user TEXT,
    score REAL,
    action TEXT NOT NULL,
    dry_run INTEGER NOT NULL DEFAULT 0,
    detail TEXT,
    revert_revid INTEGER
);
CREATE INDEX IF NOT EXISTS idx_actions_ts ON actions(ts);
CREATE INDEX IF NOT EXISTS idx_actions_user ON actions(user, ts);
CREATE INDEX IF NOT EXISTS idx_actions_title ON actions(title, ts);
CREATE TABLE IF NOT EXISTS warnings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    user TEXT NOT NULL,
    revid INTEGER,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_warnings_user ON warnings(user, ts);
CREATE TABLE IF NOT EXISTS errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    message TEXT NOT NULL
);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.path), timeout=30, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.executescript(_SCHEMA)
            columns = {
                row[1] for row in self.conn.execute("PRAGMA table_info(actions)")
            }
            if "revert_revid" not in columns:
                self.conn.execute(
                    "ALTER TABLE actions ADD COLUMN revert_revid INTEGER"
                )
            # Toolforge NFS is not a good place for WAL; allow DELETE there.
            journal = os.environ.get("ZWVB_SQLITE_JOURNAL", "WAL").strip().upper()
            if journal not in {"WAL", "DELETE", "TRUNCATE", "PERSIST"}:
                journal = "WAL"
            self.conn.execute(f"PRAGMA journal_mode={journal}")
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ------------------------------------------------------------------- seen
    def is_seen(self, revid: int) -> bool:
        with self._lock:
            row = self.conn.execute(
                "SELECT 1 FROM seen WHERE revid=?", (int(revid),)
            ).fetchone()
        return row is not None

    def mark_seen(self, revid: int, *, score: float | None = None,
                  action: str = "", reasons: list[str] | None = None) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT OR IGNORE INTO seen(revid, ts, score, action, reasons) "
                "VALUES(?,?,?,?,?)",
                (
                    int(revid),
                    time.time(),
                    score,
                    action,
                    json.dumps(reasons or [], ensure_ascii=False),
                ),
            )
            self.conn.commit()

    # ---------------------------------------------------------------- actions
    def record_action(
        self,
        *,
        revid: int,
        title: str,
        user: str,
        score: float,
        action: str,
        dry_run: bool,
        detail: str = "",
        revert_revid: int | None = None,
    ) -> None:
        now = time.time()
        iso = datetime.fromtimestamp(now, tz=timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            self.conn.execute(
                "INSERT INTO actions(ts, iso, revid, title, user, score, action, dry_run, detail, revert_revid) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (now, iso, int(revid), title, user, float(score), action,
                 1 if dry_run else 0, detail, revert_revid),
            )
            self.conn.commit()

    def find_action(self, revid: int, action: str) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM actions WHERE revid=? AND action=? "
                "ORDER BY id DESC LIMIT 1",
                (int(revid), action),
            ).fetchone()
        return dict(row) if row else None

    def find_revert_action(self, revid: int) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM actions WHERE revid=? AND dry_run=0 "
                "AND action IN ('revert','rollback') "
                "AND revert_revid IS NOT NULL ORDER BY id DESC LIMIT 1",
                (int(revid),),
            ).fetchone()
        return dict(row) if row else None

    def count_actions(self, since_seconds: float) -> int:
        cutoff = time.time() - since_seconds
        with self._lock:
            row = self.conn.execute(
                "SELECT COUNT(*) AS n FROM actions "
                "WHERE ts >= ? AND action IN ('revert','rollback')",
                (cutoff,),
            ).fetchone()
        return int(row["n"] if row else 0)

    def last_action_for_user(self, user: str) -> float | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT MAX(ts) AS ts FROM actions "
                "WHERE user=? AND action IN ('revert','rollback')",
                (user,),
            ).fetchone()
        return float(row["ts"]) if row and row["ts"] is not None else None

    def last_action_for_title(self, title: str) -> float | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT MAX(ts) AS ts FROM actions "
                "WHERE title=? AND action IN ('revert','rollback')",
                (title,),
            ).fetchone()
        return float(row["ts"]) if row and row["ts"] is not None else None

    def count_reverts_for_user_title(self, user: str, title: str) -> int:
        """Count real (non-dry-run) reverts of this user on this page."""
        with self._lock:
            row = self.conn.execute(
                "SELECT COUNT(*) AS n FROM actions "
                "WHERE user=? AND title=? AND dry_run=0 "
                "AND action IN ('revert','rollback')",
                (user, title),
            ).fetchone()
        return int(row["n"] if row else 0)

    # --------------------------------------------------------------- warnings
    def record_warning(self, *, user: str, revid: int, detail: str = "") -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO warnings(ts, user, revid, detail) VALUES(?,?,?,?)",
                (time.time(), user, int(revid), detail),
            )
            self.conn.commit()

    def count_warnings(self, user: str, since_seconds: float) -> int:
        cutoff = time.time() - since_seconds
        with self._lock:
            row = self.conn.execute(
                "SELECT COUNT(*) AS n FROM warnings WHERE user=? AND ts>=?",
                (user, cutoff),
            ).fetchone()
        return int(row["n"] if row else 0)

    def last_warning(self, user: str) -> float | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT MAX(ts) AS ts FROM warnings WHERE user=?", (user,)
            ).fetchone()
        return float(row["ts"]) if row and row["ts"] is not None else None

    # ----------------------------------------------------------------- errors
    def record_error(self, message: str) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO errors(ts, message) VALUES(?,?)",
                (time.time(), message[:2000]),
            )
            self.conn.commit()

    # -------------------------------------------------------------- reporting
    def recent_actions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM actions ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(row) for row in rows]

    def counts_since(self, since_seconds: float) -> dict[str, int]:
        cutoff = time.time() - since_seconds
        with self._lock:
            rows = self.conn.execute(
                "SELECT action, COUNT(*) AS n FROM actions WHERE ts >= ? GROUP BY action",
                (cutoff,),
            ).fetchall()
        return {str(row["action"]): int(row["n"]) for row in rows}

    def recent_errors(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM errors ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(row) for row in rows]
