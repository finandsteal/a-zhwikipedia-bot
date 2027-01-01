"""Build a probability-averaged DAN ensemble from existing artifact dirs.

The threshold is chosen on the validation split, then tightened if needed so
the VIP holdout also clears the configured precision target.  The test split
is used only for the final report and readiness check.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tools.train import load_rows, row_to_bundle, split_rows
from vandalbot.ensemble import EnsembleModel
from vandalbot.metrics import (
    brier,
    choose_threshold,
    confusion,
    expected_calibration_error,
    summary,
)
from vandalbot.model import DANModel, PlattCalibrator
from vandalbot.thresholds import Thresholds


def _load_member(base: Path) -> tuple[DANModel, PlattCalibrator]:
    model = DANModel.load(
        base / "model.npz",
        base / "vocab.json",
        base / "feature_meta.json",
    )
    thresholds = Thresholds.load(base / "thresholds.json")
    return model, thresholds.calibration


def _choose_with_vip(
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_vip: np.ndarray,
    p_vip: np.ndarray,
    target_precision: float,
    min_recall: float,
) -> dict:
    chosen = choose_threshold(y_val, p_val, target_precision, min_recall)
    if not chosen.get("ready"):
        return chosen
    best = None
    for threshold in np.unique(p_val):
        cm = confusion(y_val, p_val, float(threshold))
        if cm["precision"] < target_precision or cm["recall"] < min_recall:
            continue
        vip_cm = confusion(y_vip, p_vip, float(threshold))
        if vip_cm["precision"] < target_precision:
            continue
        if best is None or cm["recall"] > best["recall"]:
            best = cm
    if best is None:
        return {**chosen, "ready": False}
    return {**best, "ready": True}


def _summary_block(y: np.ndarray, p: np.ndarray, threshold: float, mask=None) -> dict:
    if mask is None:
        mask = np.ones_like(y, dtype=bool)
    if not mask.any() or (y[mask] > 0).sum() == 0:
        return {}
    return summary(y[mask], p[mask], threshold)


def _fixed_threshold_chosen(
    y_val: np.ndarray,
    p_val: np.ndarray,
    auto: float,
    target_precision: float,
    min_recall: float,
) -> dict:
    chosen = summary(y_val, p_val, auto)
    chosen["ready"] = bool(
        chosen["precision"] >= target_precision
        and chosen["recall"] >= min_recall
    )
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/dataset.jsonl")
    parser.add_argument("--train-data", default="")
    parser.add_argument("--val-data", default="")
    parser.add_argument("--test-data", default="")
    parser.add_argument("--out", default="artifacts_ensemble")
    parser.add_argument(
        "--members",
        nargs="+",
        default=["artifacts", "artifacts_seed1", "artifacts_seed2"],
    )
    parser.add_argument("--test-after", default="2026-11-05T00:00:00Z")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--target-precision", type=float, default=0.99)
    parser.add_argument("--min-recall", type=float, default=0.10)
    parser.add_argument("--auto-threshold", type=float, default=None)
    args = parser.parse_args(argv)
    if args.auto_threshold is not None and not 0.0 <= args.auto_threshold <= 1.0:
        raise SystemExit("--auto-threshold must be between 0 and 1")

    custom = (args.train_data, args.val_data, args.test_data)
    if any(custom) and not all(custom):
        raise SystemExit("--train-data, --val-data and --test-data must be given together")
    if all(custom):
        train_rows = load_rows(Path(args.train_data))
        val_rows = load_rows(Path(args.val_data))
        test_rows = load_rows(Path(args.test_data))
        rows = train_rows + val_rows + test_rows
        vip_holdout_rows: list[dict] = []
        data_label = f"{args.train_data} + {args.val_data} + {args.test_data}"
        test_after_label = "custom"
    else:
        rows = load_rows(Path(args.data))
        if not rows:
            raise SystemExit(f"no usable rows in {args.data}")
        train_rows, val_rows, test_rows, vip_holdout_rows = split_rows(
            rows, args.test_after, args.val_fraction
        )
        data_label = args.data
        test_after_label = args.test_after
    print(
        f"split train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} "
        f"(cutoff {test_after_label})"
    )

    members = []
    member_dirs = []
    for raw in args.members:
        base = Path(raw)
        model, calibrator = _load_member(base)
        members.append((model, calibrator))
        member_dirs.append(base)
    ensemble = EnsembleModel(members)

    val_bundles = [row_to_bundle(r) for r in val_rows]
    test_bundles = [row_to_bundle(r) for r in test_rows]
    y_val = np.asarray([int(r["label"]) for r in val_rows], dtype=np.float64)
    y_test = np.asarray([int(r["label"]) for r in test_rows], dtype=np.float64)
    p_val = ensemble.predict_proba(val_bundles)
    p_test = ensemble.predict_proba(test_bundles)

    # Use validation negatives for threshold tuning; test negatives are never
    # part of threshold selection.  The VIP holdout supplies positives without
    # reusing the validation positives.
    vip_eval_rows = (
        vip_holdout_rows + [r for r in val_rows if int(r.get("label", 0)) == 0]
        if vip_holdout_rows
        else []
    )
    y_vip = np.asarray([int(r["label"]) for r in vip_eval_rows], dtype=np.float64)
    p_vip = (
        ensemble.predict_proba([row_to_bundle(r) for r in vip_eval_rows])
        if vip_eval_rows
        else np.asarray([], dtype=np.float64)
    )

    review_chosen = choose_threshold(y_val, p_val, 0.90, 0.20)
    if args.auto_threshold is not None:
        auto = float(args.auto_threshold)
        chosen = _fixed_threshold_chosen(
            y_val,
            p_val,
            auto,
            args.target_precision,
            args.min_recall,
        )
    elif vip_eval_rows:
        chosen = _choose_with_vip(
            y_val, p_val, y_vip, p_vip,
            args.target_precision, args.min_recall,
        )
        auto = float(chosen["threshold"]) if chosen.get("ready") else 0.995
    else:
        chosen = choose_threshold(
            y_val, p_val, args.target_precision, args.min_recall
        )
        auto = float(chosen["threshold"]) if chosen.get("ready") else 0.995
    review = float(review_chosen["threshold"]) if review_chosen.get("ready") else 0.50
    review = min(review, auto)

    test_cm = confusion(y_test, p_test, auto)
    test_pos = int((y_test > 0).sum())
    vip_cm = confusion(y_vip, p_vip, auto) if vip_eval_rows else None
    vip_ready = (
        vip_cm["precision"] >= args.target_precision
        if vip_cm is not None
        else True
    )
    ready = bool(
        chosen.get("ready")
        and test_pos >= 20
        and test_cm["precision"] >= args.target_precision
        and test_cm["recall"] >= args.min_recall
        and vip_ready
    )

    vip_mask = np.asarray(
        [r.get("source") in {"vip", "random"} for r in test_rows], dtype=bool
    )
    rev_mask = np.asarray(
        [r.get("source") in {"reverted", "random"} for r in test_rows], dtype=bool
    )
    test_summary = summary(y_test, p_test, auto)
    metrics = {
        "dataset": {
            "path": data_label,
            "rows": len(rows),
            "positives": int(sum(int(r["label"]) for r in rows)),
            "sources": dict(Counter(r.get("source", "?") for r in rows)),
        },
        "split": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
            "test_after": test_after_label,
        },
        "members": [
            {"path": str(path), "weight": 1.0}
            for path in member_dirs
        ],
        "val": summary(y_val, p_val, auto),
        "test": test_summary,
        "test_vip": _summary_block(y_test, p_test, auto, vip_mask),
        "test_reverted": _summary_block(y_test, p_test, auto, rev_mask),
        "vip_holdout": (
            {
                **summary(y_vip, p_vip, auto),
                "rows": len(vip_eval_rows),
                "positives": len(vip_holdout_rows),
            }
            if vip_eval_rows
            else {}
        ),
        "chosen_on_val": chosen,
        "review_chosen_on_val": review_chosen,
        "auto": auto,
        "review": review,
        "ready": ready,
        "average_precision": test_summary["average_precision"],
        "roc_auc": test_summary["roc_auc"],
        "brier_test": brier(y_test, p_test),
        "ece_test": expected_calibration_error(y_test, p_test),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "averaging": "probability",
                "members": [
                    {"path": str(path), "weight": 1.0}
                    for path in member_dirs
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "thresholds.json").write_text(
        json.dumps(
            {
                "auto": auto,
                "review": review,
                "ready": ready,
                "target_precision": args.target_precision,
                "min_recall": args.min_recall,
                "val_precision": chosen.get("precision", 0.0),
                "val_recall": chosen.get("recall", 0.0),
                "test_precision": test_cm["precision"],
                "test_recall": test_cm["recall"],
                "calibration": {"a": 1.0, "b": 0.0, "fitted": False},
                "trained_at": metrics["trained_at"],
                "test_after": test_after_label,
                "model_version": 1,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"ensemble: AP={test_summary['average_precision']:.4f} "
        f"P@auto={test_cm['precision']:.4f} R@auto={test_cm['recall']:.4f} "
        f"auto={auto:.5f} ready={ready}"
    )
    print(f"wrote {out}/manifest.json, thresholds.json, metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
