"""Mark revisions as hard negatives (label=0) and add them to the GBDT dataset."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from vandalbot.config import load_config
from vandalbot.diff import extract_diff
from vandalbot.features import NUMERIC_FEATURES, build_feature_bundle
from vandalbot.sections import feature_names, maintenance_features, section_changes
from vandalbot.types import Edit
from vandalbot.wiki import MediaWikiClient


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def make_record(client: MediaWikiClient, revid: int, weight: float) -> dict | None:
    revs = client.get_revisions([revid], content=True)
    cur = revs.get(revid)
    if not cur or cur.get("content") is None:
        return None
    pid = int(cur.get("parentid", 0) or 0)
    parent = client.get_revisions([pid], content=True).get(pid) if pid else None
    if pid and (not parent or parent.get("content") is None):
        return None
    old = str(parent["content"]) if parent else ""
    new = str(cur["content"])
    edit = Edit(
        revid=revid, parentid=pid, title=str(cur.get("title", "")),
        user=str(cur.get("user", "")), timestamp=str(cur.get("timestamp", "")),
        comment=str(cur.get("comment", "")), tags=tuple(cur.get("tags", []) or ()),
        old_size=int(parent.get("size", 0) if parent else 0),
        new_size=int(cur.get("size", 0)), ns=int(cur.get("ns", 0) or 0),
        pageid=int(cur.get("pageid", 0) or 0), is_new=pid == 0,
        is_anon=bool(cur.get("is_anon", False)),
    )
    diff = extract_diff(old, new, max_chars=2000)
    bundle = build_feature_bundle(edit, diff)
    changes, sec = section_changes(old, new)
    sec.values.update(maintenance_features(edit, old, new, sec.values))
    return {
        **edit.to_dict(),
        "label": 0, "weight": weight, "source": "hard_negative",
        "section_changes": [c.to_dict() for c in changes],
        "section_features": sec.values,
        "section_titles": list(sec.changed_titles),
        "numeric_features": {n: float(bundle.numeric[i]) for i, n in enumerate(NUMERIC_FEATURES)},
        "full_added_chars": diff.added_chars,
        "full_removed_chars": diff.removed_chars,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revid", type=int, nargs="+", required=True)
    parser.add_argument("--data", default="data/sections_v2.jsonl")
    parser.add_argument("--out", default="data/sections_hard.jsonl")
    parser.add_argument("--weight", type=float, default=5.0)
    parser.add_argument("--note", default="manual hard negative")
    args = parser.parse_args()

    rows = load(Path(args.data))
    by_id = {int(r["revid"]): r for r in rows}
    cfg = load_config("config/config.toml")
    client = MediaWikiClient(cfg.wiki, cfg.auth, allow_writes=False)
    changed = 0
    for revid in args.revid:
        if revid in by_id:
            by_id[revid]["label"] = 0
            by_id[revid]["weight"] = args.weight
            by_id[revid]["source"] = "hard_negative"
            by_id[revid]["hard_negative_note"] = args.note
            changed += 1
        else:
            record = make_record(client, revid, args.weight)
            if record:
                record["hard_negative_note"] = args.note
                by_id[revid] = record
                changed += 1
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        for row in sorted(by_id.values(), key=lambda r: r["timestamp"]):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"updated={changed} total={len(by_id)} -> {out}")
    print("retrain: .venv-gbdt/bin/python -m tools.train_gbdt --data", out, "--out artifacts_gbdt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
