"""Add the remaining VIP-reported IP-user diffs to the IP experiment sets."""

from __future__ import annotations

import ipaddress
import json
from pathlib import Path

from tools.build_dataset import (
    Candidate,
    _load_jsonl,
    _matches_user,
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
        if "/" in value:
            try:
                ipaddress.ip_network(value, strict=False)
                return True
            except ValueError:
                return False
    return False


def main() -> int:
    config = load_config("config/config.toml")
    client = MediaWikiClient(config.wiki, config.auth, allow_writes=False)
    base = _load_jsonl(Path("data/dataset.jsonl"))
    tempnew = _load_jsonl(Path("data/tempnew_extra.jsonl"))
    existing = {int(r["revid"]) for r in base + tempnew}
    reports = [
        r for r in _load_jsonl(Path("data/vip_reports.jsonl"))
        if r.get("accepted") and r.get("diff_ids") and _is_ip(r["username"])
    ]
    by_revid: dict[int, list[str]] = {}
    for report in reports:
        for revid in report["diff_ids"]:
            by_revid.setdefault(int(revid), []).append(report["username"])
    wanted = [rid for rid in by_revid if rid not in existing]
    print(f"IP VIP diffs: {len(by_revid)} unique, {len(wanted)} missing", flush=True)
    meta = client.get_revisions(wanted, content=False)
    candidates = []
    for revid, info in meta.items():
        users = by_revid.get(revid, [])
        if not any(_matches_user(u, str(info.get("user", ""))) for u in users):
            continue
        edit = Edit(
            revid=revid,
            parentid=int(info.get("parentid", 0) or 0),
            title=str(info.get("title", "")),
            user=str(info.get("user", "")),
            timestamp=str(info.get("timestamp", "")),
            comment=str(info.get("comment", "")),
            tags=tuple(info.get("tags", []) or ()),
            new_size=int(info.get("size", 0) or 0),
            ns=int(info.get("ns", 0) or 0),
            pageid=int(info.get("pageid", 0) or 0),
            is_new=int(info.get("parentid", 0) or 0) == 0,
            is_anon=True,
            source="vip_ip",
            label=1,
            weight=2.0,
        )
        candidates.append(
            Candidate(edit=edit, label=1, source="vip_ip", weight=2.0,
                      vip_users=tuple(users))
        )
    out = Path("data/ip_vip_extra.jsonl")
    if out.exists():
        out.unlink()
    counts = fetch_and_write(client, candidates, out_path=out, workers=3)
    ip_rows = _load_jsonl(out)
    print(f"ip VIP extra: {counts} -> {len(ip_rows)}", flush=True)

    def merge_write(path: str, *extras: list[dict]) -> int:
        merged = {int(r["revid"]): r for r in base}
        for rows in extras:
            for row in rows:
                merged.setdefault(int(row["revid"]), row)
        out_rows = sorted(merged.values(), key=lambda r: r["timestamp"])
        p = Path(path)
        with p.open("w", encoding="utf-8") as fh:
            for row in out_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return len(out_rows)

    n_all = merge_write("data/dataset_tempnew_ip.jsonl", tempnew, ip_rows)
    n_ip = merge_write("data/dataset_ip_only.jsonl", ip_rows)
    print(f"all={n_all}, ip_only={n_ip}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
