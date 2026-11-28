"""Use trusted patrollers' own cleanup/revert edits as hard negatives.

We label the patroller's revision (not the reverted parent) as label=0.  These
edits often delete a lot of text, so they are exactly the cases a vandalism
model tends to over-flag.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from tools.build_dataset import Candidate, fetch_and_write
from tools.build_patroller_dataset import REVERT_COMMENT, iter_contribs
from vandalbot.config import load_config
from vandalbot.types import Edit
from vandalbot.wiki import MediaWikiClient

MAINT = re.compile(
    r"(?i)(WP:|Wikipedia:|方針|方针|G\d{1,2}|CSD|COPYVIO|侵權|侵权|"
    r"快速刪除|快速删除|重定向|redirect|RFD|AFD|存廢|存废|清空|blank)"
)
USERS = [
    "Shizhao", "Manchiu", "臺灣象象", "ATannedBurger",
    "Tigerzeng", "KirkLU", "WhitePhosphorus", "Bluedeck",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-user", type=int, default=300)
    ap.add_argument("--users", nargs="+", default=USERS)
    ap.add_argument("--out", default="data/patroller_hard_rows.jsonl")
    args = ap.parse_args()
    cfg = load_config("config/config.toml")
    cl = MediaWikiClient(cfg.wiki, cfg.auth, allow_writes=False)
    rows: list[dict] = []
    for user in args.users:
        picked = 0
        for rc in iter_contribs(cl, user):
            if picked >= args.per_user:
                break
            comment = str(rc.get("comment") or "")
            tags = {str(t).casefold() for t in rc.get("tags", [])}
            sizediff = int(rc.get("sizediff", 0) or 0)
            if not (
                sizediff < 0
                or tags & {"mw-rollback", "mw-undo", "mw-manual-revert"}
                or REVERT_COMMENT.search(comment)
                or MAINT.search(comment)
            ):
                continue
            revid = int(rc.get("revid", 0) or 0)
            if not revid:
                continue
            old_size = max(0, int(rc.get("size", 0) or 0) - sizediff)
            edit = Edit(
                revid=revid, parentid=int(rc.get("parentid", 0) or 0),
                title=str(rc.get("title", "")), user=user,
                timestamp=str(rc.get("timestamp", "")), comment=comment,
                tags=tuple(rc.get("tags", []) or ()),
                old_size=old_size, new_size=int(rc.get("size", 0) or 0),
                ns=0, is_anon=False, source=f"hard_negative_patroller:{user}",
                label=0, weight=5.0,
            )
            rows.append({**edit.to_dict(), "label": 0, "weight": 5.0,
                         "source": f"hard_negative_patroller:{user}"})
            picked += 1
        print(f"{user}: {picked}", flush=True)
    out = Path(args.out)
    out.write_text("\n".join(__import__("json").dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
