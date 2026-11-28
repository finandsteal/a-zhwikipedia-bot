"""Build positives from trusted patrollers' revert/rollback contributions.

A rollback/undo edit by a trusted patroller is a strong (not perfect) signal
that the *parent revision* was bad.  We label that parent revision as positive
and keep the baseline negatives time-matched, then compare against baseline.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import re
from collections import Counter
from pathlib import Path

from tools.build_dataset import Candidate, _load_jsonl, fetch_and_write
from vandalbot.config import load_config
from vandalbot.types import Edit, parse_timestamp
from vandalbot.wiki import MediaWikiClient

REVERT_COMMENT = re.compile(
    r"(?i)(回退|撤銷|撤销|还原|還原|rv\b|revert|rollback|undo)"
)
ROLLBACK_TAGS = {"mw-rollback", "mw-undo", "mw-manual-revert"}


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def iter_contribs(client: MediaWikiClient, user: str):
    cont: dict = {}
    total = 0
    while True:
        data = client._request(
            {
                "action": "query",
                "list": "usercontribs",
                "ucuser": user,
                "ucprop": "ids|title|timestamp|comment|tags|sizes|flags",
                "uclimit": "500",
                "ucdir": "older",
                "ucnamespace": "0",
                **cont,
            }
        )
        rows = data.get("query", {}).get("usercontribs", [])
        total += len(rows)
        for row in rows:
            yield row
        if total % 5000 < 500:
            print(f"  {user}: scanned {total}", flush=True)
        cont = data.get("continue") or {}
        if not cont:
            break


def is_revert(row: dict) -> bool:
    tags = {str(t).casefold() for t in row.get("tags", [])}
    comment = str(row.get("comment") or "")
    return bool(tags & ROLLBACK_TAGS) or bool(REVERT_COMMENT.search(comment))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--users", nargs="+", default=["溿", "XiaoFui", "ChemicalCatalyst", "Rastinition", "LimiEi", "就是一隻狐狸", "Sakurase"])
    parser.add_argument("--base", default="data/dataset.jsonl")
    parser.add_argument("--extra", default="data/patroller_extra.jsonl")
    parser.add_argument("--out", default="data/dataset_patroller.jsonl")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--max-per-user", type=int, default=0)
    args = parser.parse_args()

    config = load_config(args.config)
    client = MediaWikiClient(config.wiki, config.auth, allow_writes=False)
    base = _load_jsonl(Path(args.base))
    base_by_revid = {int(r["revid"]): r for r in base}

    actions: dict[int, dict] = {}
    per_user = Counter()
    for user in args.users:
        print(f"scanning {user}...", flush=True)
        for row in iter_contribs(client, user):
            if int(row.get("revid", 0) or 0) == 0:
                continue
            if not is_revert(row):
                continue
            parent = int(row.get("parentid", 0) or 0)
            if parent == 0:
                continue
            # Keep the first patroller for a parent; dedupe repeated reverts.
            if parent in actions:
                continue
            if args.max_per_user and per_user[user] >= args.max_per_user:
                continue
            actions[parent] = {
                "patroller": user,
                "parentid": parent,
                "revert_revid": int(row["revid"]),
                "title": str(row.get("title", "")),
                "timestamp": str(row.get("timestamp", "")),
                "comment": str(row.get("comment", "")),
            }
            per_user[user] += 1
        print(f"  {user}: revert-like actions so far {per_user[user]}", flush=True)

    print(f"unique reverted parents: {len(actions)} {dict(per_user)}", flush=True)
    if args.scan_only:
        return 0
    if not actions:
        print("no actions", flush=True)
        return 1

    parent_ids = list(actions)
    meta = client.get_revisions(parent_ids, content=False)
    candidates: list[Candidate] = []
    skipped_base_pos = 0
    skipped_conflict = 0
    missing = 0
    for parent, action in actions.items():
        info = meta.get(parent)
        if not info:
            missing += 1
            continue
        if parent in base_by_revid:
            if int(base_by_revid[parent].get("label", 0)) == 1:
                skipped_base_pos += 1
            else:
                skipped_conflict += 1
            continue
        user = str(info.get("user", ""))
        edit = Edit(
            revid=parent,
            parentid=int(info.get("parentid", 0) or 0),
            title=str(info.get("title", action["title"])),
            user=user,
            timestamp=str(info.get("timestamp", action["timestamp"])),
            comment=str(info.get("comment", "")),
            tags=tuple(info.get("tags", []) or ()),
            new_size=int(info.get("size", 0) or 0),
            ns=int(info.get("ns", 0) or 0),
            pageid=int(info.get("pageid", 0) or 0),
            is_new=int(info.get("parentid", 0) or 0) == 0,
            is_anon=bool(info.get("is_anon")) or _is_ip(user),
            is_temp=user.startswith("~"),
            source=f"patroller_revert:{action['patroller']}",
            label=1,
            weight=2.0,
        )
        candidates.append(
            Candidate(
                edit=edit,
                label=1,
                source=f"patroller_revert:{action['patroller']}",
                weight=2.0,
            )
        )

    print(
        f"candidates={len(candidates)} missing_meta={missing} "
        f"already_positive={skipped_base_pos} baseline_negative_conflicts={skipped_conflict}",
        flush=True,
    )
    extra_path = Path(args.extra)
    if extra_path.exists():
        extra_path.unlink()
    counts = fetch_and_write(
        client, candidates, out_path=extra_path, workers=args.workers
    )
    extra = _load_jsonl(extra_path)
    print(f"extra rows: {counts} -> {len(extra)}", flush=True)

    merged = {int(r["revid"]): r for r in base}
    for row in extra:
        merged.setdefault(int(row["revid"]), row)
    rows = sorted(merged.values(), key=lambda r: r["timestamp"])
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"merged total={len(rows)} -> {out}", flush=True)
    print("extra sources:", dict(Counter(r.get("source") for r in extra)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
