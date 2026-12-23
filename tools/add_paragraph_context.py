"""Add annotated changed-paragraph context to existing dataset rows.

This preserves the dataset's split/membership and only adds a new
``paragraph_context`` field.  The field contains the complete changed
paragraph(s), with removed/added spans wrapped in ``<DEL>`` / ``<INS>``.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from vandalbot.config import AuthConfig, load_config
from vandalbot.features import paragraph_context
from vandalbot.wiki import MediaWikiClient

_WORKER_CLIENT: MediaWikiClient | None = None


def _init_worker(config_path: str) -> None:
    global _WORKER_CLIENT
    config = load_config(config_path)
    _WORKER_CLIENT = MediaWikiClient(
        config.wiki, AuthConfig(mode="none"), allow_writes=False
    )


def _load(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _enrich_batch(batch: list[dict], max_chars: int) -> list[dict]:
    if _WORKER_CLIENT is None:
        raise RuntimeError("enrichment worker was not initialised")
    ids = sorted(
        {
            int(value)
            for row in batch
            for value in (row.get("revid"), row.get("parentid"))
            if value
        }
    )
    revisions = _WORKER_CLIENT.get_revisions(ids, content=True) if ids else {}
    enriched: list[dict] = []
    for row in batch:
        revid = int(row["revid"])
        parentid = int(row.get("parentid", 0) or 0)
        current = revisions.get(revid)
        parent = revisions.get(parentid) if parentid else None
        new_text = (
            str(current.get("content"))
            if current and current.get("content") is not None
            else None
        )
        old_text = (
            str(parent.get("content"))
            if parent and parent.get("content") is not None
            else ("" if not parentid else None)
        )
        result = dict(row)
        if new_text is not None and old_text is not None:
            result["paragraph_context"] = paragraph_context(
                old_text, new_text, max_chars=max_chars
            )
        else:
            result["paragraph_context"] = ""
        enriched.append(result)
    return enriched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--max-chars", type=int, default=8000)
    args = parser.parse_args(argv)

    rows = _load(Path(args.input))
    batches = [
        rows[start : start + args.batch_size]
        for start in range(0, len(rows), args.batch_size)
    ]
    out_rows: list[dict | None] = [None] * len(rows)
    done = 0
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers),
        initializer=_init_worker,
        initargs=(args.config,),
    ) as executor:
        futures = {
            executor.submit(_enrich_batch, batch, args.max_chars): index
            for index, batch in enumerate(batches)
        }
        for future in as_completed(futures):
            index = futures[future]
            start = index * args.batch_size
            out_rows[start : start + args.batch_size] = future.result()
            done += len(out_rows[start : start + args.batch_size])
            print(f"context {done}/{len(rows)}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out)
    missing = sum(
        1 for row in out_rows if row is not None and not row.get("paragraph_context")
    )
    lengths = [len(row.get("paragraph_context", "")) for row in out_rows if row]
    print(
        f"wrote {len(out_rows)} rows to {out}; "
        f"empty_context={missing} max_context_chars={max(lengths, default=0)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
