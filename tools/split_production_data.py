"""Combine base + live + historical-production data into train/val/test files."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from vandalbot.types import parse_timestamp


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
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
    parser.add_argument("--production", default="data/dataset_production.jsonl")
    parser.add_argument("--out-dir", default="data/splits_prod")
    parser.add_argument("--live-train-before", default="2026-12-20T03:08:00Z")
    parser.add_argument("--live-val-before", default="2026-12-21T03:08:00Z")
    parser.add_argument("--prod-train-before", default="2026-12-13T00:00:00Z")
    parser.add_argument("--prod-val-before", default="2026-12-17T00:00:00Z")
    args = parser.parse_args(argv)

    base = _load(Path(args.base))
    live = _load(Path(args.live))
    production = _load(Path(args.production))
    live_train_before = parse_timestamp(args.live_train_before)
    live_val_before = parse_timestamp(args.live_val_before)
    prod_train_before = parse_timestamp(args.prod_train_before)
    prod_val_before = parse_timestamp(args.prod_val_before)

    train_hist = list(base)
    live_train: list[dict] = []
    live_val: list[dict] = []
    live_test: list[dict] = []
    for row in live:
        stamp = parse_timestamp(row["timestamp"])
        if stamp < live_train_before:
            live_train.append(row)
        elif stamp < live_val_before:
            live_val.append(row)
        else:
            live_test.append(row)

    prod_train: list[dict] = []
    prod_val: list[dict] = []
    prod_test: list[dict] = []
    for row in production:
        stamp = parse_timestamp(row["timestamp"])
        if stamp < prod_train_before:
            prod_train.append(row)
        elif stamp < prod_val_before:
            prod_val.append(row)
        else:
            prod_test.append(row)

    out = Path(args.out_dir)
    _write(out / "train_hist.jsonl", train_hist + prod_train)
    _write(out / "train.jsonl", train_hist + prod_train + live_train)
    _write(out / "live_train.jsonl", live_train)
    _write(out / "val_prod.jsonl", prod_val)
    _write(out / "val_live.jsonl", live_val)
    _write(out / "test_live.jsonl", live_test)
    _write(out / "val_combined.jsonl", prod_val + live_val)
    _write(out / "test_prod.jsonl", prod_test)
    for name, rows in (
        ("train_hist", train_hist + prod_train),
        ("train", train_hist + prod_train + live_train),
        ("val_prod", prod_val),
        ("test_prod", prod_test),
        ("val_live", live_val),
        ("test_live", live_test),
    ):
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
