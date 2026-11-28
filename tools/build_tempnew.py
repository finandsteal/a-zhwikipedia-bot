"""Experimental dataset: all reverted edits by temporary/new accounts.

The production dataset samples at most 1,800 `mw-reverted` positives.  This
script deliberately keeps *every* reverted edit made by:

* a MediaWiki temporary account (``~2026-...``), or
* a registered account that was at most ``--new-days`` old (default 30) or had
  at most ``--new-edits`` edits (default 50) at collection time.

It then merges those rows with the existing dataset.  This is an experiment:
the extra labels are noisier than VIP reports, and the resulting class balance
is deliberately different.  Evaluate it against the baseline on the *same*
post-cutoff rows; do not assume more data is automatically better.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tools.build_dataset import (
    Candidate,
    _iso,
    _load_jsonl,
    _normalise_edit,
    fetch_and_write,
)
from vandalbot.config import AuthConfig, load_config
from vandalbot.types import Edit, parse_timestamp
from vandalbot.wiki import MediaWikiClient


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def collect_reverted_pool(
    client: MediaWikiClient,
    *,
    days: int,
    existing: set[int],
) -> dict[int, Edit]:
    now = datetime.now(timezone.utc)
    pool: dict[int, Edit] = {}
    for offset in range(3, days):
        day_end = now - timedelta(days=offset)
        day_start = day_end - timedelta(days=1)
        for rc in client.recent_changes(
            start=_iso(day_end),
            end=_iso(day_start),
            namespaces=(0,),
            show="!bot",
            tag="mw-reverted",
            max_items=500,
        ):
            edit = Edit.from_recentchange(rc)
            if edit is None or edit.revid in existing or edit.revid in pool:
                continue
            if edit.is_bot or edit.ns != 0:
                continue
            if edit.user.casefold().endswith("bot"):
                continue
            pool[edit.revid] = _normalise_edit(edit)
    print(f"reverted pool: {len(pool)} edits", flush=True)
    return pool


def classify_users(
    client: MediaWikiClient,
    edits: list[Edit],
    *,
    new_days: int,
    new_edits: int,
    include_ips: bool,
) -> tuple[list[Edit], dict[str, str]]:
    """Return the temp/new subset and a reason map for diagnostics."""
    registered: list[str] = []
    reasons: dict[str, str] = {}
    selected: list[Edit] = []
    selected_ids: set[int] = set()
    for edit in edits:
        if edit.is_temp or edit.user.startswith("~"):
            selected.append(edit)
            selected_ids.add(edit.revid)
            reasons[edit.user] = "temp"
        elif _is_ip(edit.user):
            if include_ips:
                selected.append(edit)
                selected_ids.add(edit.revid)
                reasons[edit.user] = "ip"
        else:
            registered.append(edit.user)

    unique = list(dict.fromkeys(registered))
    print(f"registered users to inspect: {len(unique)}", flush=True)
    infos = client.get_user_info(unique)
    for edit in edits:
        if edit.revid in selected_ids or _is_ip(edit.user):
            continue
        info = infos.get(edit.user)
        if not info or info.get("missing") or info.get("invalid"):
            continue
        is_new = False
        registration = info.get("registration")
        if registration:
            age_days = (parse_timestamp(edit.timestamp) - parse_timestamp(str(registration))).days
            if age_days <= new_days:
                is_new = True
                reasons[edit.user] = f"new:{age_days}d"
        if not is_new:
            editcount = int(info.get("editcount", 0) or 0)
            if editcount <= new_edits:
                is_new = True
                reasons[edit.user] = f"low-edits:{editcount}"
        if is_new:
            selected.append(edit)
            selected_ids.add(edit.revid)
    print(
        f"selected temp/new: {len(selected)} "
        f"(temp={sum(1 for r in reasons.values() if r == 'temp')}, "
        f"new={sum(1 for r in reasons.values() if r.startswith('new'))}, "
        f"low-edits={sum(1 for r in reasons.values() if r.startswith('low'))}, "
        f"ip={sum(1 for r in reasons.values() if r == 'ip')})",
        flush=True,
    )
    return selected, reasons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--base", default="data/dataset.jsonl")
    parser.add_argument("--extra", default="data/tempnew_extra.jsonl")
    parser.add_argument("--out", default="data/dataset_tempnew.jsonl")
    parser.add_argument("--days", type=int, default=35)
    parser.add_argument("--new-days", type=int, default=30)
    parser.add_argument("--new-edits", type=int, default=50)
    parser.add_argument("--include-ips", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-extra", type=int, default=0, help="0 = no cap")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    client = MediaWikiClient(config.wiki, config.auth, allow_writes=False)
    base_rows = _load_jsonl(Path(args.base))
    existing = {int(r["revid"]) for r in base_rows}
    pool = collect_reverted_pool(client, days=args.days, existing=existing)
    selected, reasons = classify_users(
        client,
        list(pool.values()),
        new_days=args.new_days,
        new_edits=args.new_edits,
        include_ips=args.include_ips,
    )
    if args.max_extra and len(selected) > args.max_extra:
        selected = random.Random(20261114).sample(selected, args.max_extra)
    candidates = [
        Candidate(
            edit=Edit(
                **{
                    **edit.__dict__,
                    "source": "reverted_tempnew",
                    "label": 1,
                    "weight": 0.8,
                }
            ),
            label=1,
            source="reverted_tempnew",
            weight=0.8,
        )
        for edit in selected
    ]

    extra_path = Path(args.extra)
    if extra_path.exists():
        extra_path.unlink()
    counts = fetch_and_write(
        client, candidates, out_path=extra_path, workers=args.workers
    )
    extra_rows = _load_jsonl(extra_path)
    print(f"extra rows written: {counts} -> {len(extra_rows)}", flush=True)

    merged: dict[int, dict] = {int(r["revid"]): r for r in base_rows}
    added = 0
    for row in extra_rows:
        revid = int(row["revid"])
        if revid in merged:
            continue
        merged[revid] = row
        added += 1
    out_rows = sorted(merged.values(), key=lambda r: r["timestamp"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"merged: base={len(base_rows)} added={added} total={len(out_rows)} -> {out} "
        f"reasons={len(reasons)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
