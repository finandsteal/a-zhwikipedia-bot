"""Collect normal temporary-account edits as negatives (reduces temp bias)."""

from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from vandalbot.config import load_config
from vandalbot.types import Edit
from vandalbot.wiki import MediaWikiClient

REVERT = re.compile(r"(?i)(回退|撤銷|撤销|还原|還原|rv\b|revert|rollback|undo)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sections_hard.jsonl")
    parser.add_argument("--out", default="data/temp_neg_rows.jsonl")
    parser.add_argument("--count", type=int, default=1500)
    parser.add_argument("--days", type=int, default=60)
    args = parser.parse_args()

    existing = {int(r["revid"]) for r in (json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").split("\n") if l)}
    cfg = load_config("config/config.toml")
    cl = MediaWikiClient(cfg.wiki, cfg.auth, allow_writes=False)
    now = datetime.now(timezone.utc)
    rows: list[dict] = []
    seen: set[int] = set()
    for rc in cl.recent_changes(
        start=(now - timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        end=(now - timedelta(days=args.days)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        namespaces=(0,), show="!bot", max_items=8000,
    ):
        edit = Edit.from_recentchange(rc)
        if not edit or edit.revid in existing or edit.revid in seen:
            continue
        if not edit.user.startswith("~"):
            continue
        if edit.tag_set & {"mw-reverted", "mw-undo", "mw-rollback", "mw-manual-revert"}:
            continue
        if REVERT.search(edit.comment or ""):
            continue
        seen.add(edit.revid)
        rows.append({**edit.to_dict(), "label": 0, "weight": 3.0, "source": "temp_negative"})
        if len(rows) >= args.count * 2:
            break
    random.Random(20261114).shuffle(rows)
    rows = rows[: args.count]
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} temp negatives -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
