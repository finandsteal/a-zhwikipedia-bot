"""Backfill review_queue.jsonl records from audit.jsonl.

Older review entries only contain the diff URL and score.  The audit log has
the stripped ``added``/``removed`` text, so copy those fields back into the
review queue so the annotator UI can show diffs for historical items too.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", default="reports/review_queue.jsonl")
    parser.add_argument("--audit", default="reports/audit.jsonl")
    args = parser.parse_args(argv)

    queue_path = Path(args.queue)
    audit_path = Path(args.audit)
    queue = _load(queue_path)
    audit = _load(audit_path)
    by_key: dict[tuple[int, str], dict] = {}
    by_revid: dict[int, dict] = {}
    for row in audit:
        revid = int(row.get("revid", 0) or 0)
        if not revid:
            continue
        by_key[(revid, str(row.get("ts", "")))] = row
        by_revid[revid] = row

    changed = 0
    for row in queue:
        revid = int(row.get("revid", 0) or 0)
        source = by_key.get((revid, str(row.get("ts", "")))) or by_revid.get(revid)
        if source is None:
            continue
        before = json.dumps(row, ensure_ascii=False, sort_keys=True)
        for key in ("added", "removed", "comment", "edit_timestamp"):
            if key in source and key not in row:
                row[key] = source[key]
        if "timestamp" not in row and "edit_timestamp" in source:
            row["timestamp"] = source["edit_timestamp"]
        row.setdefault("source", "review")
        if json.dumps(row, ensure_ascii=False, sort_keys=True) != before:
            changed += 1

    tmp = queue_path.with_suffix(queue_path.suffix + ".tmp")
    tmp.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in queue),
        encoding="utf-8",
    )
    os.replace(tmp, queue_path)
    print(f"enriched {changed}/{len(queue)} review records from {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
