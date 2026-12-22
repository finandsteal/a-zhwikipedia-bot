"""Collect production-distribution edits from older recent changes.

The offline dataset's random negatives are mostly established users, while the
bot's real candidate stream is dominated by temporary and new accounts.  This
tool samples recent changes made by users that the bot would not pre-filter
(temporary accounts and users without trusted groups) and labels them with
``mw-reverted`` / later manual revert records.

Only dates older than the live train/validation window are intended for use;
the sampled rows can be added to training without touching live evaluation.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from tools.build_dataset import (
    Candidate,
    REVERT_COMMENT,
    _iso,
    _load_jsonl,
    _normalise_edit,
    fetch_and_write,
)
from vandalbot.config import AuthConfig, load_config
from vandalbot.types import Edit
from vandalbot.wiki import MediaWikiClient

TRUSTED_GROUPS = {
    "bot",
    "autoconfirmed",
    "extendedconfirmed",
    "autoreviewer",
    "patroller",
    "rollbacker",
    "sysop",
}
COUNTER_TAGS = {"mw-undo", "mw-rollback", "mw-manual-revert"}
POSITIVE_TAGS = {"mw-reverted"}
REVERT_TAGS = ("mw-manual-revert", "mw-undo", "mw-rollback")


def _dates(start: str, end: str, step: int) -> list[date]:
    first = date.fromisoformat(start)
    last = date.fromisoformat(end)
    out = []
    while first <= last:
        out.append(first)
        first += timedelta(days=step)
    return out


def _revert_targets(client: MediaWikiClient, day: date) -> dict[int, set[str]]:
    start = datetime.combine(day, time.min, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    targets: dict[int, set[str]] = {}
    for tag in REVERT_TAGS:
        params = {
            "action": "query",
            "list": "recentchanges",
            "rcprop": "ids|title|user|timestamp|tags",
            "rclimit": "500",
            "rcdir": "older",
            "rctag": tag,
            "rcnamespace": "0",
            "rcstart": _iso(end),
            "rcend": _iso(start),
        }
        cont: dict = {}
        while True:
            data = client._request({**params, **cont})
            for rc in data.get("query", {}).get("recentchanges", []):
                old = int(rc.get("old_revid", 0) or 0)
                if old:
                    targets.setdefault(old, set()).add(str(rc.get("user", "")))
            cont = data.get("continue") or {}
            if not cont:
                break
    return targets


def _day_edits(client: MediaWikiClient, day: date) -> list[Edit]:
    start = datetime.combine(day, time.min, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    edits: list[Edit] = []
    for rc in client.recent_changes(
        start=_iso(end),
        end=_iso(start),
        namespaces=(0,),
        show="!bot",
        max_items=20_000,
    ):
        edit = Edit.from_recentchange(rc)
        if edit is not None and not edit.is_bot and edit.ns == 0:
            edits.append(edit)
    return edits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--start", help="first UTC date, YYYY-MM-DD")
    parser.add_argument("--end", help="last UTC date, YYYY-MM-DD")
    parser.add_argument("--dates", default="", help="comma-separated explicit UTC dates")
    parser.add_argument("--step", type=int, default=3)
    parser.add_argument("--base", default="data/dataset.jsonl")
    parser.add_argument("--live", default="data/dataset_live.jsonl")
    parser.add_argument("--existing", nargs="*", default=[])
    parser.add_argument("--out", default="data/dataset_production.jsonl")
    parser.add_argument("--max-negatives", type=int, default=8000)
    parser.add_argument("--max-positives", type=int, default=0, help="0 = keep all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    client = MediaWikiClient(config.wiki, AuthConfig(mode="none"), allow_writes=False)
    existing = {int(row["revid"]) for row in _load_jsonl(Path(args.base))}
    existing |= {int(row["revid"]) for row in _load_jsonl(Path(args.live))}
    for extra in args.existing:
        existing |= {int(row["revid"]) for row in _load_jsonl(Path(extra))}
    user_cache: dict[str, dict] = {}
    positives: list[tuple[Edit, str]] = []
    negatives: list[tuple[Edit, str]] = []
    seen: set[int] = set()

    if args.dates:
        dates = [date.fromisoformat(part.strip()) for part in args.dates.split(",") if part.strip()]
    else:
        if not args.start or not args.end:
            raise SystemExit("--start and --end are required unless --dates is given")
        dates = _dates(args.start, args.end, args.step)
    print(f"dates: {', '.join(d.isoformat() for d in dates)}", flush=True)
    for day in dates:
        edits = _day_edits(client, day)
        revert_targets = _revert_targets(client, day)
        registered = [
            e.user
            for e in edits
            if e.user and not e.is_temp and not e.user.startswith("~")
        ]
        missing = [u for u in dict.fromkeys(registered) if u not in user_cache]
        if missing:
            infos = client.get_user_info(missing)
            for user, info in infos.items():
                user_cache[user] = info
        day_counts = Counter()
        for edit in edits:
            if edit.revid in existing or edit.revid in seen:
                continue
            seen.add(edit.revid)
            is_temp = edit.is_temp or edit.user.startswith("~")
            if not is_temp:
                if edit.is_anon:
                    pass
                else:
                    info = user_cache.get(edit.user)
                    if not info or info.get("missing"):
                        day_counts["unknown_user"] += 1
                        continue
                    groups = set(info.get("groups") or ())
                    if groups & TRUSTED_GROUPS:
                        day_counts["trusted_group"] += 1
                        continue
            tags = set(edit.tag_set)
            if tags & COUNTER_TAGS:
                day_counts["counter_tag"] += 1
                continue
            revert_users = revert_targets.get(edit.revid, set())
            other_revert = any(user != edit.user for user in revert_users)
            if other_revert or (tags & POSITIVE_TAGS):
                positives.append((edit, "production_reverted"))
                day_counts["positive"] += 1
            elif revert_users:
                day_counts["self_only_revert"] += 1
                continue
            elif REVERT_COMMENT.search(edit.comment or ""):
                day_counts["revert_comment"] += 1
                continue
            else:
                negatives.append((edit, "production_survived"))
                day_counts["negative"] += 1
        print(day.isoformat(), dict(day_counts), flush=True)

    rng = random.Random(args.seed)
    if args.max_negatives and len(negatives) > args.max_negatives:
        negatives = rng.sample(negatives, args.max_negatives)
    if args.max_positives and len(positives) > args.max_positives:
        positives = rng.sample(positives, args.max_positives)
    selected = positives + negatives
    rng.shuffle(selected)
    print(
        f"selected positives={len(positives)} negatives={len(negatives)} "
        f"total={len(selected)}",
        flush=True,
    )
    items = [
        Candidate(
            edit=_normalise_edit(
                Edit(**{**edit.__dict__, "source": source, "label": label, "weight": 1.0})
            ),
            label=label,
            source=source,
            weight=1.0,
        )
        for label, group in ((1, positives), (0, negatives))
        for edit, source in group
    ]
    out = Path(args.out)
    if out.exists():
        out.unlink()
    counts = fetch_and_write(
        client,
        items,
        out_path=out,
        max_chars=2000,
        workers=args.workers,
    )
    print(f"write result: {counts} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
