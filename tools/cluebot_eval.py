"""Evaluate a ClueBot NG-style Bayesian + neural stack on the baseline split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.train import load_rows, row_to_bundle
from vandalbot.cluebot import LogisticStack, NaiveBayesModel, threshold_at_fpr
from vandalbot.config import load_config
from vandalbot.metrics import summary
from vandalbot.model import DANModel
from vandalbot.thresholds import Thresholds
from vandalbot.types import parse_timestamp


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--data", default="data/dataset.jsonl")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--out", default="artifacts/cluebot_metrics.json")
    args = parser.parse_args()

    config = load_config(args.config)
    model = DANModel.load(
        config.resolve(f"{args.artifacts}/model.npz"),
        config.resolve(f"{args.artifacts}/vocab.json"),
        config.resolve(f"{args.artifacts}/feature_meta.json"),
    )
    thresholds = Thresholds.load(config.resolve(f"{args.artifacts}/thresholds.json"))
    rows = load_rows(Path(args.data))
    for row in rows:
        row["_ts"] = parse_timestamp(str(row["timestamp"]))
    # Same split as tools/train.py, including the VIP holdout.
    holdout = [
        r for r in rows
        if r.get("source") == "vip" and int(r.get("revid", 0)) % 5 == 0
    ]
    holdout_ids = {int(r["revid"]) for r in holdout}
    base = [r for r in rows if int(r["revid"]) not in holdout_ids]
    cutoff = parse_timestamp("2026-11-05T00:00:00Z")
    test = [r for r in base if r["_ts"] >= cutoff]
    pool = sorted([r for r in base if r["_ts"] < cutoff], key=lambda r: r["_ts"])
    n_val = max(5, int(len(pool) * 0.15))
    train, val = pool[:-n_val], pool[-n_val:]

    print(f"train={len(train)} val={len(val)} test={len(test)}")
    nb = NaiveBayesModel(min_count=3, max_vocab=60000).fit(train)
    print(f"NB vocab={len(nb.vocab)}")

    def dan_logits(rows_):
        bundles = [row_to_bundle(r) for r in rows_]
        return model.predict_logits(bundles)

    def nb_scores(rows_):
        return np.asarray([nb.score(str(r.get("added", "")), str(r.get("removed", ""))) for r in rows_])

    def labels(rows_):
        return np.asarray([int(r["label"]) for r in rows_], dtype=np.float64)

    y_val, y_test = labels(val), labels(test)
    dan_val, dan_test = dan_logits(val), dan_logits(test)
    nb_val, nb_test = nb_scores(val), nb_scores(test)
    x_val = np.column_stack([dan_val, nb_val / 3.0])
    x_test = np.column_stack([dan_test, nb_test / 3.0])
    stack = LogisticStack.fit(x_val, y_val)
    p_stack_val, p_stack_test = stack.predict(x_val), stack.predict(x_test)
    p_nb_val = 1.0 / (1.0 + np.exp(-nb_val))
    p_nb_test = 1.0 / (1.0 + np.exp(-nb_test))
    p_dan_val = thresholds.calibration.predict(dan_val)
    p_dan_test = thresholds.calibration.predict(dan_test)

    result = {
        "split": {"train": len(train), "val": len(val), "test": len(test)},
        "nb_vocab": len(nb.vocab),
        "stack": stack.to_dict(),
        "dan_auto": float(thresholds.effective_auto(config)),
        "fpr_targets": {},
    }
    for target in (0.001, 0.0025):
        entry = {}
        for name, pv, pt in (
            ("dan", p_dan_val, p_dan_test),
            ("nb", p_nb_val, p_nb_test),
            ("stack", p_stack_val, p_stack_test),
        ):
            chosen = threshold_at_fpr(y_val, pv, target)
            cm = summary(y_test, pt, chosen["threshold"])
            entry[name] = {
                "threshold": chosen["threshold"],
                "val_precision": chosen["precision"],
                "val_recall": chosen["recall"],
                "test": cm,
            }
        result["fpr_targets"][str(target)] = entry

    nb_path = Path(args.artifacts) / "cluebot_nb.json"
    nb.save(nb_path)
    out = Path(args.out)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"NB -> {nb_path}; metrics -> {out}")
    for target, entry in result["fpr_targets"].items():
        print(f"\nFPR<={target}")
        for name, item in entry.items():
            cm = item["test"]
            print(
                f"  {name:5s} thr={item['threshold']:.4f} "
                f"test P={cm['precision']:.4f} R={cm['recall']:.4f} "
                f"FP={cm['fp']:.0f} AP={cm['average_precision']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
