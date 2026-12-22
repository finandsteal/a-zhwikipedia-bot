"""Build a labelled dataset from the bot's real live candidate stream.

The live shadow test showed that the training/test distribution differs from
the candidates the bot actually scores.  This tool turns the bot's ``seen``
candidates into production-distribution training rows using reversible
on-wiki signals:

* ``mw-reverted`` on the revision, or
* a later manual/undo/rollback revert by a different user.

Self-only reverts are excluded as ambiguous.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.build_dataset import Candidate, _load_jsonl, _normalise_edit, fetch_and_write
from vandalbot.config import AuthConfig, load_config
from vandalbot.types import Edit
from vandalbot.wiki import MediaWikiClient


def _label(info: dict, revid: int, reverts: dict) -> tuple[int | None, str]:
    tags = set(info.get("tags") or [])
    if "mw-reverted" in tags:
        return 1, "mw_reverted"
    records = reverts.get(str(revid)) or []
    other = [r for r in records if r.get("user") != info.get("user")]
    if other:
        return 1, "manual_revert"
    if records:
        return None, "self_only"
    return 0, "survived"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--candidates", default="data/live_shadow_candidates.jsonl")
    parser.add_argument("--revisions", default="data/live_shadow_revisions.json")
    parser.add_argument("--reverts", default="data/live_revert_tags.json")
    parser.add_argument("--out", default="data/dataset_live.jsonl")
    parser.add_argument("--min-age-days", type=float, default=0.0)
    parser.add_argument("--negative-weight", type=float, default=1.0)
    parser.add_argument("--positive-weight", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    import datetime

    config = load_config(args.config)
    client = MediaWikiClient(
        config.wiki, AuthConfig(mode="none"), allow_writes=False
    )
    candidates = _load_jsonl(Path(args.candidates))
    revisions = json.loads(Path(args.revisions).read_text(encoding="utf-8"))
    reverts = json.loads(Path(args.reverts).read_text(encoding="utf-8"))
    cutoff = datetime.datetime.now(datetime.timezone.utc).timestamp() - (
        args.min_age_days * 86400
    )

    counts = {"pos": 0, "neg": 0, "skipped": 0, "self_only": 0}
    items: list[Candidate] = []
    for record in candidates:
        if float(record.get("ts", 0)) >= cutoff:
            counts["skipped"] += 1
            continue
        revid = int(record["revid"])
        info = revisions.get(str(revid))
        if not info:
            counts["skipped"] += 1
            continue
        label, reason = _label(info, revid, reverts)
        if label is None:
            counts["self_only"] += 1
            continue
        source = "live_reverted" if label == 1 else "live_survived"
        weight = args.positive_weight if label == 1 else args.negative_weight
        parentid = int(info.get("parentid", 0) or 0)
        user = str(info.get("user", ""))
        edit = Edit(
            revid=revid,
            parentid=parentid,
            title=str(info.get("title", "")),
            user=user,
            timestamp=str(info.get("timestamp", "")),
            comment=str(info.get("comment", "")),
            tags=tuple(info.get("tags", []) or ()),
            old_size=0,
            new_size=int(info.get("size", 0) or 0),
            ns=int(info.get("ns", 0) or 0),
            pageid=int(info.get("pageid", 0) or 0),
            is_new=parentid == 0,
            is_minor=bool(info.get("is_minor", False)),
            is_anon=bool(info.get("is_anon", False)),
            is_temp=user.startswith("~"),
            source=source,
            label=label,
            weight=weight,
        )
        items.append(
            Candidate(
                edit=_normalise_edit(edit),
                label=label,
                source=source,
                weight=weight,
            )
        )
        counts["pos" if label == 1 else "neg"] += 1

    print(f"candidates={len(candidates)} selected={len(items)} {counts}", flush=True)
    out_path = Path(args.out)
    fetched = fetch_and_write(
        client,
        items,
        out_path=out_path,
        max_chars=2000,
        workers=args.workers,
    )
    print(f"written={fetched}", flush=True)
    rows = _load_jsonl(out_path)
    by_revid = {int(row["revid"]): row for row in rows}
    for record in candidates:
        revid = int(record["revid"])
        info = revisions.get(str(revid)) or {}
        label, reason = _label(info, revid, reverts)
        if label is None:
            continue
        row = by_revid.get(revid)
        if row is None:
            continue
        row["live_score"] = record.get("score")
        row["live_action"] = record.get("action")
        row["live_reasons"] = record.get("reasons")
        row["label_reason"] = reason
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"enriched {len(rows)} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
