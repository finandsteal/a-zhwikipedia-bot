"""Build a labelled revision-diff dataset from zh.wikipedia.

Positive sources
----------------
1. Accepted [[WP:VIP]] reports with explicit diff links (high precision,
   small volume).
2. Edits carrying the ``mw-reverted`` change tag (high volume, noisier: some
   are good-faith reverts in content disputes).

Negative source
---------------
Random mainspace edits that survived at least three days and were not
counter-vandalism actions.  This is a weak label, but it is the standard
practical approximation for a first model.

The script is resumable: pass ``--resume`` to skip revision ids already present
in the output file.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from vandalbot.config import AuthConfig, WikiConfig, load_config
from vandalbot.diff import extract_diff
from vandalbot.features import paragraph_context
from vandalbot.types import Edit
from vandalbot.wiki import MediaWikiClient

REVERT_COMMENT = re.compile(
    r"(?i)(回退|撤銷|撤销|还原|還原|rv\b|revert|rollback|undid|undo)"
)
IGNORE_TAGS = {"mw-undo", "mw-rollback", "mw-manual-revert", "mw-reverted"}


@dataclass
class Candidate:
    edit: Edit
    label: int
    source: str
    weight: float
    vip_users: tuple[str, ...] = ()


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def _matches_user(reported: str, actual: str) -> bool:
    reported = reported.removeprefix("User:").strip()
    if not reported or not actual:
        return False
    if "/" in reported:
        try:
            network = ipaddress.ip_network(reported, strict=False)
            return ipaddress.ip_address(actual) in network
        except ValueError:
            return False
    if _is_ip(reported):
        return reported == actual
    return reported.casefold() == actual.casefold()


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _load_existing(path: Path) -> set[int]:
    return {int(row["revid"]) for row in _load_jsonl(path) if row.get("revid")}


def _normalise_edit(edit: Edit) -> Edit:
    user = edit.user
    is_anon = edit.is_anon or _is_ip(user)
    is_temp = edit.is_temp or user.startswith("~")
    return Edit(
        **{
            **edit.__dict__,
            "is_anon": is_anon,
            "is_temp": is_temp,
        }
    )


def collect_vip_candidates(
    client: MediaWikiClient,
    vip_path: Path,
    *,
    existing: set[int],
) -> dict[int, Candidate]:
    reports = [r for r in _load_jsonl(vip_path) if r.get("accepted") and r.get("diff_ids")]
    by_revid: dict[int, list[str]] = {}
    for report in reports:
        for revid in report["diff_ids"]:
            by_revid.setdefault(int(revid), []).append(report["username"])
    revids = [r for r in by_revid if r not in existing]
    print(f"VIP: {len(reports)} accepted reports, {len(by_revid)} unique diffs, "
          f"{len(revids)} to verify", flush=True)
    meta = client.get_revisions(revids, content=False)
    candidates: dict[int, Candidate] = {}
    mismatched = 0
    for revid, info in meta.items():
        users = by_revid.get(revid, [])
        actual = str(info.get("user", ""))
        if not any(_matches_user(u, actual) for u in users):
            mismatched += 1
            continue
        edit = _normalise_edit(
            Edit(
                revid=revid,
                parentid=int(info.get("parentid", 0) or 0),
                title=str(info.get("title", "")),
                user=actual,
                timestamp=str(info.get("timestamp", "")),
                comment=str(info.get("comment", "")),
                tags=tuple(info.get("tags", []) or ()),
                old_size=0,
                new_size=int(info.get("size", 0) or 0),
                ns=int(info.get("ns", 0) or 0),
                pageid=int(info.get("pageid", 0) or 0),
                is_new=int(info.get("parentid", 0) or 0) == 0,
                is_minor=bool(info.get("is_minor", False)),
                is_anon=bool(info.get("is_anon", False)),
                source="vip",
                label=1,
                weight=2.0,
            )
        )
        candidates[revid] = Candidate(
            edit=edit, label=1, source="vip", weight=2.0, vip_users=tuple(users)
        )
    print(f"VIP: verified {len(candidates)}, mismatched/skipped {mismatched}", flush=True)
    return candidates


def collect_reverted_candidates(
    client: MediaWikiClient,
    *,
    days: int,
    max_pos: int,
    existing: set[int],
) -> dict[int, Candidate]:
    now = datetime.now(timezone.utc)
    pool: dict[int, Candidate] = {}
    # Query one day at a time.  A single 35-day recentchanges query is
    # dominated by the newest ~12 hours (zhwiki has ~6k mainspace edits/day),
    # which would make the training set wildly unrepresentative.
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
            edit = _normalise_edit(
                Edit(**{**edit.__dict__, "source": "reverted", "label": 1, "weight": 1.0})
            )
            pool[edit.revid] = Candidate(
                edit=edit, label=1, source="reverted", weight=1.0
            )
    rng = random.Random(20261114)
    items = list(pool.values())
    if len(items) > max_pos:
        items = rng.sample(items, max_pos)
    out = {c.edit.revid: c for c in items}
    print(f"mw-reverted: pool={len(pool)} collected={len(out)}", flush=True)
    return out

def collect_negative_candidates(
    client: MediaWikiClient,
    *,
    days: int,
    negatives: int,
    existing: set[int],
    positive_users: set[str],
    positive_ids: set[int],
) -> dict[int, Candidate]:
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
            max_items=400,
        ):
            edit = Edit.from_recentchange(rc)
            if edit is None or edit.revid in existing or edit.revid in positive_ids:
                continue
            if edit.is_bot or edit.ns != 0:
                continue
            if edit.user.casefold() in positive_users:
                continue
            if edit.tag_set & IGNORE_TAGS:
                continue
            if REVERT_COMMENT.search(edit.comment or ""):
                continue
            pool[edit.revid] = _normalise_edit(edit)
    rng = random.Random(20261114)
    items = list(pool.values())
    if len(items) > negatives:
        items = rng.sample(items, negatives)
    out: dict[int, Candidate] = {}
    for edit in items:
        edit = Edit(**{**edit.__dict__, "source": "random", "label": 0, "weight": 1.0})
        out[edit.revid] = Candidate(edit=edit, label=0, source="random", weight=1.0)
    print(f"negatives: pool={len(pool)} sampled={len(out)}", flush=True)
    return out

def fetch_and_write(
    client: MediaWikiClient,
    candidates: list[Candidate],
    *,
    out_path: Path,
    max_chars: int = 900,
    chunk: int = 16,
    workers: int = 6,
) -> dict[str, int]:
    """Fetch revision pairs in parallel and append labelled diff rows.

    Read-only parallelism is polite here: each worker has its own session and
    obeys ``wiki.min_interval`` plus MediaWiki's ``maxlag``.  Content is the
    bottleneck (roughly 20-60 KB per revision), not CPU.
    """
    counts = {"written": 0, "missing": 0, "empty": 0}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if out_path.exists() and out_path.stat().st_size > 0 else "w"
    local = threading.local()
    lock = threading.Lock()
    completed = 0

    def get_client() -> MediaWikiClient:
        if not hasattr(local, "client"):
            local.client = MediaWikiClient(
                client.wiki, client.auth, allow_writes=False
            )
        return local.client

    def work(batch: list[Candidate]) -> tuple[list[str], dict[str, int]]:
        records: list[str] = []
        result = {"written": 0, "missing": 0, "empty": 0}
        worker_client = get_client()
        revids = [c.edit.revid for c in batch]
        parentids = [c.edit.parentid for c in batch if c.edit.parentid]
        # One combined request for current + parent revisions halves the
        # round-trips when the batch is small.
        all_ids = list(dict.fromkeys(revids + parentids))
        fetched = worker_client.get_revisions(all_ids, content=True)
        current = {revid: fetched.get(revid) for revid in revids}
        parents = {revid: fetched.get(revid) for revid in parentids}
        for candidate in batch:
            edit = candidate.edit
            cur = current.get(edit.revid)
            if not cur or cur.get("content") is None:
                result["missing"] += 1
                continue
            old_text = ""
            if edit.parentid:
                parent = parents.get(edit.parentid)
                if not parent or parent.get("content") is None:
                    result["missing"] += 1
                    continue
                old_text = str(parent["content"])
            new_text = str(cur["content"])
            diff = extract_diff(old_text, new_text, max_chars=max_chars)
            if diff.changed_chars == 0:
                result["empty"] += 1
                continue
            record = {
                **edit.to_dict(),
                "old_size": int(
                    parents.get(edit.parentid, {}).get("size", edit.old_size)
                    if edit.parentid
                    else 0
                ),
                "new_size": int(cur.get("size", edit.new_size)),
                "added": diff.added,
                "removed": diff.removed,
                "added_chars": diff.added_chars,
                "removed_chars": diff.removed_chars,
                "old_chars": diff.old_chars,
                "new_chars": diff.new_chars,
                "paragraph_context": paragraph_context(old_text, new_text),
                "source": candidate.source,
                "label": candidate.label,
                "weight": candidate.weight,
                "vip_users": list(candidate.vip_users),
            }
            records.append(json.dumps(record, ensure_ascii=False))
            result["written"] += 1
        return records, result

    batches = [candidates[i:i + chunk] for i in range(0, len(candidates), chunk)]
    with out_path.open(mode, encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = {executor.submit(work, batch): batch for batch in batches}
            for future in as_completed(futures):
                records, result = future.result()
                for line in records:
                    fh.write(line + "\n")
                fh.flush()
                for key, value in result.items():
                    counts[key] += value
                with lock:
                    completed += len(futures[future])
                print(
                    f"  content {min(completed, len(candidates))}/{len(candidates)} "
                    f"written={counts['written']} missing={counts['missing']} "
                    f"empty={counts['empty']}",
                    flush=True,
                )
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--vip", default="data/vip_reports.jsonl")
    parser.add_argument("--out", default="data/dataset.jsonl")
    parser.add_argument("--days", type=int, default=35)
    parser.add_argument("--max-pos", type=int, default=3200)
    parser.add_argument("--negatives", type=int, default=3200)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        wiki = config.wiki
    except Exception:
        wiki = WikiConfig()
    client = MediaWikiClient(wiki, AuthConfig(mode="none"), allow_writes=False)
    out_path = Path(args.out)
    existing = _load_existing(out_path) if args.resume and not args.refresh else set()
    if args.refresh and out_path.exists():
        out_path.unlink()

    vip = collect_vip_candidates(client, Path(args.vip), existing=existing)
    reverted = collect_reverted_candidates(
        client, days=args.days, max_pos=args.max_pos, existing=existing
    )
    # VIP entries override weaker mw-reverted labels.
    positives = {**reverted, **vip}
    positive_users = {c.edit.user.casefold() for c in positives.values()}
    negatives = collect_negative_candidates(
        client,
        days=args.days,
        negatives=args.negatives,
        existing=existing,
        positive_users=positive_users,
        positive_ids=set(positives),
    )
    candidates = list(positives.values()) + list(negatives.values())
    random.Random(20261114).shuffle(candidates)
    print(f"total candidates: {len(candidates)} (pos={len(positives)}, neg={len(negatives)})")
    counts = fetch_and_write(
        client, candidates, out_path=out_path, workers=args.workers
    )
    print(f"done: {counts} -> {out_path}")
    rows = _load_jsonl(out_path)
    labels = {}
    sources = {}
    for row in rows:
        labels[row.get("label")] = labels.get(row.get("label"), 0) + 1
        sources[row.get("source")] = sources.get(row.get("source"), 0) + 1
    print(f"dataset labels={labels} sources={sources} rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
