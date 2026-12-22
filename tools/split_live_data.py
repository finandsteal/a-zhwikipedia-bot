"""Merge base data with the live candidate dataset and make chronological splits.

Base data (older labels) goes to training.  The live candidate stream is split
by time into train / validation / test so that validation and test measure the
same production-like distribution.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from vandalbot.types import parse_timestamp


def _load(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("label") in (0, 1):
            rows.append(row)
    return rows


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda r: parse_timestamp(r["timestamp"])):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="data/dataset.jsonl")
    parser.add_argument("--live", default="data/dataset_live.jsonl")
    parser.add_argument("--out-dir", default="data/splits")
    parser.add_argument("--train-before", default="2026-12-20T03:08:00Z")
    parser.add_argument("--val-before", default="2026-12-21T03:08:00Z")
    args = parser.parse_args(argv)

    base = _load(Path(args.base))
    live = _load(Path(args.live))
    train_before = parse_timestamp(args.train_before)
    val_before = parse_timestamp(args.val_before)
    train = list(base)
    val: list[dict] = []
    test: list[dict] = []
    for row in live:
        stamp = parse_timestamp(row["timestamp"])
        if stamp < train_before:
            train.append(row)
        elif stamp < val_before:
            val.append(row)
        else:
            test.append(row)

    out_dir = Path(args.out_dir)
    _write(out_dir / "train.jsonl", train)
    _write(out_dir / "val_live.jsonl", val)
    _write(out_dir / "test_live.jsonl", test)
    for name, rows in (("train", train), ("val_live", val), ("test_live", test)):
        pos = sum(int(r["label"]) for r in rows)
        sources = Counter(str(r.get("source", "?")) for r in rows)
        temp = sum(1 for r in rows if r.get("is_temp"))
        print(
            f"{name}: n={len(rows)} pos={pos} temp={temp} "
            f"({temp / max(1, len(rows)):.1%}) sources={dict(sources)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
