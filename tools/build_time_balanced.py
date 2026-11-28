"""Collect time-balanced negatives: every hour of the last N days."""
from __future__ import annotations
import argparse, json, random, re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from vandalbot.config import load_config
from vandalbot.types import Edit
from vandalbot.wiki import MediaWikiClient
REVERT = re.compile(r"(?i)(回退|撤銷|撤销|还原|還原|rv\b|revert|rollback|undo)")
def iso(d): return d.strftime("%Y-%m-%dT%H:%M:%SZ")
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--per-hour", type=int, default=4)
    ap.add_argument("--out", default="data/time_balanced_rows.jsonl")
    args = ap.parse_args()
    cfg = load_config("config/config.toml")
    cl = MediaWikiClient(cfg.wiki, cfg.auth, allow_writes=False)
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    by_hour = defaultdict(list)
    for offset in range(3, 3 + args.days * 24):
        end = now - timedelta(hours=offset)
        start = end - timedelta(hours=1)
        for rc in cl.recent_changes(start=iso(end), end=iso(start), namespaces=(0,), show="!bot", max_items=120):
            e = Edit.from_recentchange(rc)
            if not e:
                continue
            if e.tag_set & {"mw-reverted", "mw-undo", "mw-rollback", "mw-manual-revert"}:
                continue
            if REVERT.search(e.comment or ""):
                continue
            by_hour[offset].append(e)
        print(f"hour -{offset}: {len(by_hour[offset])}", flush=True)
    rows = []
    for groups in by_hour.values():
        random.Random(20261114 + len(groups)).shuffle(groups)
        for e in groups[: args.per_hour]:
            rows.append({**e.to_dict(), "label": 0, "weight": 3.0, "source": "time_balanced_negative"})
    Path(args.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows -> {args.out}")
if __name__ == "__main__":
    main()
