"""Add reverted edits by anonymous IP users to the temp/new experiment."""

from __future__ import annotations

import argparse
import ipaddress
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tools.build_dataset import (
    Candidate,
    _iso,
    _load_jsonl,
    _normalise_edit,
    fetch_and_write,
)
from vandalbot.config import load_config
from vandalbot.types import Edit
from vandalbot.wiki import MediaWikiClient


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def collect_ip_pool(
    client: MediaWikiClient,
    *,
    days: int,
    excluded: set[int],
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
            if edit is None or edit.revid in excluded or edit.revid in pool:
                continue
            if edit.is_bot or edit.ns != 0 or not _is_ip(edit.user):
                continue
            pool[edit.revid] = _normalise_edit(edit)
    print(f"reverted IP pool: {len(pool)} edits", flush=True)
    return pool


def _merge(base: list[dict], *extras: list[dict]) -> list[dict]:
    merged = {int(r["revid"]): r for r in base}
    for rows in extras:
        for row in rows:
            merged.setdefault(int(row["revid"]), row)
    return sorted(merged.values(), key=lambda r: r["timestamp"])


def _write(rows: list[dict], path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--base", default="data/dataset.jsonl")
    parser.add_argument("--tempnew", default="data/tempnew_extra.jsonl")
    parser.add_argument("--out", default="data/ip_extra.jsonl")
    parser.add_argument("--all-out", default="data/dataset_tempnew_ip.jsonl")
    parser.add_argument("--ip-only-out", default="data/dataset_ip_only.jsonl")
    parser.add_argument("--days", type=int, default=35)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    config = load_config(args.config)
    client = MediaWikiClient(config.wiki, config.auth, allow_writes=False)
    base = _load_jsonl(Path(args.base))
    tempnew = _load_jsonl(Path(args.tempnew))
    excluded = {int(r["revid"]) for r in base} | {int(r["revid"]) for r in tempnew}
    pool = collect_ip_pool(client, days=args.days, excluded=excluded)
    candidates = [
        Candidate(
            edit=Edit(**{**e.__dict__, "source": "reverted_ip", "label": 1, "weight": 0.8}),
            label=1,
            source="reverted_ip",
            weight=0.8,
        )
        for e in pool.values()
    ]
    out = Path(args.out)
    if out.exists():
        out.unlink()
    counts = fetch_and_write(client, candidates, out_path=out, workers=args.workers)
    ip_rows = _load_jsonl(out)
    print(f"ip extra: {counts} -> {len(ip_rows)}", flush=True)

    all_rows = _merge(base, tempnew, ip_rows)
    ip_only = _merge(base, ip_rows)
    _write(all_rows, args.all_out)
    _write(ip_only, args.ip_only_out)
    print(
        f"all(tempnew+ip)={len(all_rows)} -> {args.all_out}; "
        f"ip_only={len(ip_only)} -> {args.ip_only_out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
