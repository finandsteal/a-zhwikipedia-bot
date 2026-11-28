"""Compare the baseline and three temp/new-account training variants."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.compare_models import _load_model, _score
from tools.train import load_rows, row_to_bundle
from vandalbot.config import load_config
from vandalbot.metrics import confusion, summary

VARIANTS = {
    "baseline": "artifacts",
    "all_tempnew_w0.8": "artifacts_tempnew",
    "temp_only_w0.8": "artifacts_temp_only",
    "all_tempnew_w0.3": "artifacts_tempnew_low",
    "strong_flags_w0.8": "artifacts_tempnew_filtered",
}


def main() -> int:
    cfg = load_config("config/config.toml")
    rows = [
        r for r in load_rows(Path("data/dataset_tempnew.jsonl"))
        if r["timestamp"] >= "2026-11-05"
    ]
    bundles = [row_to_bundle(r) for r in rows]
    y = np.asarray([int(r["label"]) for r in rows], dtype=np.float64)
    out = {}
    print(f"common test rows={len(rows)} positives={int(y.sum())}")
    print(f"{'variant':22s} {'auto':>7s} {'P@auto':>8s} {'R@auto':>8s} {'AP':>8s} "
          f"{'P@.95':>8s} {'R@.95':>8s} {'P@.99':>8s} {'R@.99':>8s}")
    for name, path in VARIANTS.items():
        model, th = _load_model(cfg, path)
        p = _score(model, th, bundles)
        auto = th.effective_auto(cfg)
        cm = confusion(y, p, auto)
        ap = summary(y, p, auto)["average_precision"]
        p95 = confusion(y, p, 0.95)
        p99 = confusion(y, p, 0.99)
        out[name] = {
            "path": path,
            "auto": auto,
            "precision_at_auto": cm["precision"],
            "recall_at_auto": cm["recall"],
            "average_precision": ap,
            "precision_at_0.95": p95["precision"],
            "recall_at_0.95": p95["recall"],
            "precision_at_0.99": p99["precision"],
            "recall_at_0.99": p99["recall"],
            "ready": th.ready,
        }
        print(
            f"{name:22s} {auto:7.4f} {cm['precision']:8.4f} {cm['recall']:8.4f} "
            f"{ap:8.4f} {p95['precision']:8.4f} {p95['recall']:8.4f} "
            f"{p99['precision']:8.4f} {p99['recall']:8.4f}"
        )
    Path("artifacts/compare_variants.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote artifacts/compare_variants.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
