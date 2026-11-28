"""Offline stability checks: multiple cutoffs, bootstrap CIs, threshold sweep.

This does not retrain.  It answers a narrower, useful question: given the
shipped model, how stable is its operating point across later time slices?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.train import load_rows, row_to_bundle
from vandalbot.config import load_config
from vandalbot.metrics import (
    average_precision,
    brier,
    confusion,
    expected_calibration_error,
    roc_auc,
)
from vandalbot.model import DANModel
from vandalbot.thresholds import Thresholds


def _scores(rows, model, calibrator):
    bundles = [row_to_bundle(r) for r in rows]
    logits = model.predict_logits(bundles)
    return calibrator.predict(logits) if calibrator.fitted else 1 / (1 + np.exp(-logits))


def _slice(rows, scores, cutoff: str):
    mask = np.asarray([r["timestamp"] >= cutoff for r in rows], dtype=bool)
    y = np.asarray([int(r["label"]) for r in rows], dtype=np.float64)[mask]
    s = scores[mask]
    meta = [r for r, keep in zip(rows, mask) if keep]
    return y, s, meta


def _bootstrap(y, s, threshold, n=2000, seed=7):
    rng = np.random.default_rng(seed)
    p_vals, r_vals, ap_vals = [], [], []
    n_rows = len(y)
    for _ in range(n):
        idx = rng.integers(0, n_rows, n_rows)
        yy, ss = y[idx], s[idx]
        cm = confusion(yy, ss, threshold)
        p_vals.append(cm["precision"])
        r_vals.append(cm["recall"])
        ap_vals.append(average_precision(yy, ss))
    def interval(values):
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
    return {
        "precision_95ci": interval(p_vals),
        "recall_95ci": interval(r_vals),
        "ap_95ci": interval(ap_vals),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--data", default="data/dataset.jsonl")
    parser.add_argument("--out", default="artifacts/stability.json")
    parser.add_argument("--bootstrap", type=int, default=1500)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    model = DANModel.load(
        config.resolve(config.model.path),
        config.resolve(config.model.vocab_path),
        config.resolve(config.model.meta_path),
    )
    thresholds = Thresholds.load(config.resolve(config.model.thresholds_path))
    auto = thresholds.effective_auto(config)
    rows = load_rows(Path(args.data))
    for row in rows:
        row["_ts"] = row["timestamp"]

    scores = _scores(rows, model, thresholds.calibration)
    cutoffs = [
        "2026-11-05T00:00:00Z",
        "2026-11-07T00:00:00Z",
        "2026-11-09T00:00:00Z",
        "2026-11-10T00:00:00Z",
    ]
    results = {}
    print(f"model auto={auto:.6f}")
    print("cutoff                 n   pos  neg   P@auto   R@auto   FPR      AP      AUC")
    for cutoff in cutoffs:
        y, s, meta = _slice(rows, scores, cutoff)
        if len(y) == 0 or y.sum() == 0:
            continue
        cm = confusion(y, s, auto)
        ap = average_precision(y, s)
        auc = roc_auc(y, s)
        results[cutoff] = {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "negatives": int((y <= 0).sum()),
            "precision": cm["precision"],
            "recall": cm["recall"],
            "false_positive_rate": cm["false_positive_rate"],
            "average_precision": ap,
            "roc_auc": auc,
            "brier": brier(y, s),
            "ece": expected_calibration_error(y, s),
        }
        print(
            f"{cutoff[:10]}  {len(y):5d} {int(y.sum()):5d} {int((y<=0).sum()):5d}  "
            f"{cm['precision']:.4f}  {cm['recall']:.4f}  "
            f"{cm['false_positive_rate']:.6f}  {ap:.4f}  {auc:.4f}"
        )

    # Bootstrap the main test slice (post-training cutoff).
    y, s, meta = _slice(rows, scores, "2026-11-05T00:00:00Z")
    ci = _bootstrap(y, s, auto, n=args.bootstrap)
    print(
        f"bootstrap ({args.bootstrap}): "
        f"P 95%CI={ci['precision_95ci']}, R 95%CI={ci['recall_95ci']}, "
        f"AP 95%CI={ci['ap_95ci']}"
    )

    sweep = []
    for threshold in (0.50, 0.60, 0.70, 0.80, 0.85, 0.88, auto, 0.92, 0.95, 0.98, 0.99):
        cm = confusion(y, s, threshold)
        sweep.append({"threshold": float(threshold), **cm})
    print("\nthreshold sweep (post-2026-11-05):")
    for item in sweep:
        print(
            f"  {item['threshold']:.4f}  P={item['precision']:.4f} "
            f"R={item['recall']:.4f} FP={item['fp']:.0f} FN={item['fn']:.0f}"
        )

    # Source mix in the main test slice.
    src = {}
    for name in ("vip", "reverted", "random"):
        idx = np.asarray([r.get("source") == name for r in meta], dtype=bool)
        if idx.any() and (y[idx] > 0).any():
            src[name] = {
                "n": int(idx.sum()),
                "positives": int((y[idx] > 0).sum()),
                "median_score": float(np.median(s[idx])),
            }

    payload = {
        "auto": float(auto),
        "cutoffs": results,
        "bootstrap_main": ci,
        "threshold_sweep": sweep,
        "source_mix": src,
        "n": int(len(rows)),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
