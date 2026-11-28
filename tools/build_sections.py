"""Build complete section-change records for the GBDT model."""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from vandalbot.config import load_config
from vandalbot.diff import extract_diff
from vandalbot.features import NUMERIC_FEATURES, build_feature_bundle
from vandalbot.sections import feature_names, maintenance_features, section_changes
from vandalbot.types import Edit
from vandalbot.wiki import MediaWikiClient


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--data", default="data/dataset.jsonl")
    parser.add_argument("--out", default="data/sections.jsonl")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    rows = read_jsonl(Path(args.data))
    if args.limit:
        rows = rows[: args.limit]
    out_path = Path(args.out)
    existing = {int(r["revid"]) for r in read_jsonl(out_path)} if args.resume else set()
    rows = [r for r in rows if int(r["revid"]) not in existing]
    print(f"rows to fetch: {len(rows)}", flush=True)

    local = threading.local()
    lock = threading.Lock()

    def client() -> MediaWikiClient:
        if not hasattr(local, "client"):
            local.client = MediaWikiClient(config.wiki, config.auth, allow_writes=False)
        return local.client

    def work(chunk: list[dict]) -> list[dict]:
        cl = client()
        ids = list(dict.fromkeys(
            [int(r["revid"]) for r in chunk]
            + [int(r.get("parentid", 0)) for r in chunk if int(r.get("parentid", 0) or 0)]
        ))
        revs = cl.get_revisions(ids, content=True)
        out: list[dict] = []
        for row in chunk:
            cur = revs.get(int(row["revid"]))
            if not cur or cur.get("content") is None:
                continue
            pid = int(row.get("parentid", 0) or 0)
            parent = revs.get(pid) if pid else None
            if pid and (not parent or parent.get("content") is None):
                continue
            old_text = str(parent["content"]) if parent else ""
            new_text = str(cur["content"])
            edit = Edit.from_dict(row)
            diff = extract_diff(old_text, new_text, max_chars=2000)
            bundle = build_feature_bundle(edit, diff)
            changes, section_feat = section_changes(old_text, new_text)
            maintenance = maintenance_features(edit, old_text, new_text, section_feat.values)
            section_feat.values.update(maintenance)
            out.append({
                **row,
                "section_changes": [c.to_dict() for c in changes],
                "section_features": section_feat.values,
                "section_titles": list(section_feat.changed_titles),
                "numeric_features": {
                    name: float(bundle.numeric[i]) for i, name in enumerate(NUMERIC_FEATURES)
                },
                "full_added_chars": diff.added_chars,
                "full_removed_chars": diff.removed_chars,
            })
        return out

    chunks = [rows[i:i + 24] for i in range(0, len(rows), 24)]
    written = 0
    mode = "a" if existing else "w"
    with out_path.open(mode, encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(work, chunk): chunk for chunk in chunks}
        for future in as_completed(futures):
            got = future.result()
            for row in got:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            written += len(got)
            with lock:
                print(f"  written={written}/{len(rows)}", flush=True)

    meta = {
        "section_feature_names": feature_names(),
        "numeric_feature_names": list(NUMERIC_FEATURES),
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/section_feature_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"done: {written} rows -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
