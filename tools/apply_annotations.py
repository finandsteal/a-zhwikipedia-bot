"""Apply human labels to a dataset for retraining.

Usage:
    python -m tools.annotate --export data/human_labels.jsonl
    python -m tools.apply_annotations --data data/dataset.jsonl \
      --labels data/human_labels.jsonl --out data/dataset_human.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").split("\n"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/dataset.jsonl")
    parser.add_argument("--labels", default="data/human_labels.jsonl")
    parser.add_argument("--out", default="data/dataset_human.jsonl")
    parser.add_argument("--weight", type=float, default=3.0,
                        help="weight for human-labelled rows")
    parser.add_argument("--drop-skip", action="store_true", default=True)
    args = parser.parse_args()

    labels = {int(r["revid"]): r for r in load_jsonl(Path(args.labels))}
    rows = load_jsonl(Path(args.data))
    out = []
    counts = Counter()
    for row in rows:
        rid = int(row["revid"])
        human = labels.get(rid)
        if human:
            label = str(human["label"])
            if label == "skip":
                counts["skip_dropped"] += 1
                continue
            row = dict(row)
            row["label"] = 1 if label == "bad" else 0
            row["weight"] = args.weight
            row["source"] = f"human:{label}"
            counts[label] += 1
        else:
            counts["unlabeled_kept"] += 1
        out.append(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} rows -> {out_path}; {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
