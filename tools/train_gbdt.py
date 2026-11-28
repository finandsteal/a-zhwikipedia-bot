"""Train a histogram GBDT on full section-change records + metadata."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from tools.train import row_to_bundle
from vandalbot.config import load_config
from vandalbot.metrics import (
    average_precision,
    choose_threshold,
    confusion,
    format_summary,
    roc_auc,
    summary,
)
from vandalbot.features import tokenize
from vandalbot.model import DANModel, PlattCalibrator
from vandalbot.thresholds import Thresholds
from vandalbot.types import parse_timestamp


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def build_text_vocab(rows: list[dict], max_features: int = 300) -> list[str]:
    """Select tokens with the strongest class log-odds on the training split."""
    from collections import Counter
    pos: Counter[str] = Counter()
    neg: Counter[str] = Counter()
    for row in rows:
        toks = set(tokenize(str(row.get("added", "")), 900)) | set(
            tokenize(str(row.get("removed", "")), 900)
        )
        (pos if int(row["label"]) == 1 else neg).update(toks)
    n_pos = max(1, sum(1 for r in rows if int(r["label"]) == 1))
    n_neg = max(1, sum(1 for r in rows if int(r["label"]) == 0))
    scored = []
    for tok in set(pos) | set(neg):
        if pos[tok] + neg[tok] < 5:
            continue
        score = abs(
            np.log((pos[tok] + 1) / (n_pos + 2))
            - np.log((neg[tok] + 1) / (n_neg + 2))
        )
        scored.append((score, tok))
    return [tok for _, tok in sorted(scored, reverse=True)[:max_features]]


def feature_matrix(
    rows: list[dict], names: list[str], text_vocab: list[str] | None = None
) -> np.ndarray:
    base = [n for n in names if not n.startswith("txt:") and n != "dan_logit"]
    text_vocab = text_vocab or []
    out = np.zeros((len(rows), len(base) + len(text_vocab)), dtype=np.float64)
    for i, row in enumerate(rows):
        sec = row.get("section_features", {})
        num = row.get("numeric_features", {})
        for j, name in enumerate(base):
            out[i, j] = float(sec.get(name, num.get(name, 0.0)) or 0.0)
        toks = set(tokenize(str(row.get("added", "")), 900)) | set(
            tokenize(str(row.get("removed", "")), 900)
        )
        for j, tok in enumerate(text_vocab):
            out[i, len(base) + j] = 1.0 if tok in toks else 0.0
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sections.jsonl")
    parser.add_argument("--out", default="artifacts_gbdt")
    parser.add_argument("--test-after", default="2026-11-05T00:00:00Z")
    parser.add_argument("--iterations", type=int, default=350)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--leaves", type=int, default=31)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--target-precision", type=float, default=0.99)
    parser.add_argument("--min-recall", type=float, default=0.10)
    parser.add_argument("--exclude-features", nargs="*", default=[],
                        help="drop biased features, e.g. is_temp tag_mobile")
    parser.add_argument("--stack-dan", action="store_true",
                        help="add DAN logit as a GBDT feature")
    parser.add_argument("--dan-artifacts", default="artifacts")
    parser.add_argument("--min-auto", type=float, default=0.85,
                        help="conservative threshold floor (avoids test-set FP drift)")
    args = parser.parse_args()

    rows = load_rows(Path(args.data))
    for row in rows:
        row["_ts"] = parse_timestamp(str(row["timestamp"]))

    holdout = [
        r for r in rows
        if r.get("source") == "vip" and int(r.get("revid", 0)) % 5 == 0
    ]
    holdout_ids = {int(r["revid"]) for r in holdout}
    hard = [
        r for r in rows
        if str(r.get("source", "")).startswith(("hard_negative", "patroller_revert:"))
        or r.get("source") in {"temp_negative", "time_balanced_negative"}
    ]
    base = [
        r for r in rows
        if int(r["revid"]) not in holdout_ids
        and not str(r.get("source", "")).startswith(("hard_negative", "patroller_revert:"))
        and r.get("source") not in {"temp_negative", "time_balanced_negative"}
    ]
    cutoff = parse_timestamp(args.test_after)
    test = [r for r in base if r["_ts"] >= cutoff]
    pool = sorted([r for r in base if r["_ts"] < cutoff], key=lambda r: r["_ts"])
    n_val = max(5, int(len(pool) * 0.15))
    train, val = pool[:-n_val], pool[-n_val:]
    # Hard negatives are deliberately injected into training even if their
    # timestamp is recent; they are excluded from test to avoid cheating.
    train = train + hard
    print(f"rows={len(rows)} train={len(train)} val={len(val)} test={len(test)}")

    meta = json.loads(Path("artifacts/section_feature_meta.json").read_text(encoding="utf-8"))
    # Time-of-day is not causal and leaked into earlier models because the
    # training and live windows were collected at different hours.
    excluded = set(args.exclude_features) | {"hour_sin", "hour_cos", "weekend"}
    base_names = [
        n for n in list(meta["section_feature_names"]) + list(meta["numeric_feature_names"])
        if n not in excluded
    ]
    text_vocab = build_text_vocab(train, max_features=300)
    names = base_names + [f"txt:{t}" for t in text_vocab]
    X_train = feature_matrix(train, names, text_vocab)
    X_val = feature_matrix(val, names, text_vocab)
    X_test = feature_matrix(test, names, text_vocab)
    if args.stack_dan:
        from vandalbot.config import load_config as _load_cfg
        from vandalbot.model import DANModel
        from tools.train import row_to_bundle
        _cfg = _load_cfg("config/config.toml")
        _d = Path(args.dan_artifacts)
        _dan = DANModel.load(_d / "model.npz", _d / "vocab.json", _d / "feature_meta.json")
        def _dan_logits(rs):
            return _dan.predict_logits([row_to_bundle(r) for r in rs]).reshape(-1, 1)
        X_train = np.hstack([X_train, _dan_logits(train)])
        X_val = np.hstack([X_val, _dan_logits(val)])
        X_test = np.hstack([X_test, _dan_logits(test)])
        names = names + ["dan_logit"]
    y_train = np.asarray([int(r["label"]) for r in train], dtype=np.float64)
    y_val = np.asarray([int(r["label"]) for r in val], dtype=np.float64)
    y_test = np.asarray([int(r["label"]) for r in test], dtype=np.float64)
    base_w = np.asarray([float(r.get("weight", 1.0)) for r in train])
    pos_weight = ((y_train <= 0).sum() / max(1.0, y_train.sum())) * 1.5
    sample_weight = np.where(y_train > 0, pos_weight, 1.0) * base_w
    sample_weight = sample_weight / max(1e-9, sample_weight.mean())

    model = HistGradientBoostingClassifier(
        max_iter=args.iterations,
        learning_rate=args.lr,
        max_leaf_nodes=args.leaves,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=args.seed,
    )
    model.fit(X_train, y_train, sample_weight=sample_weight)
    print(f"trees={model.n_iter_}")

    def logits(X):
        p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    val_logits = logits(X_val)
    test_logits = logits(X_test)
    calibrator = PlattCalibrator.fit(val_logits, y_val)
    p_val = calibrator.predict(val_logits)
    p_test = calibrator.predict(test_logits)
    chosen = choose_threshold(y_val, p_val, args.target_precision, args.min_recall)
    auto = float(chosen["threshold"]) if chosen.get("ready") else 0.995
    auto = max(auto, args.min_auto)
    review_chosen = choose_threshold(y_val, p_val, 0.90, 0.20)
    review = float(review_chosen["threshold"]) if review_chosen.get("ready") else 0.50
    review = min(review, auto)
    cm = confusion(y_test, p_test, auto)
    ready = bool(chosen.get("ready") and cm["precision"] >= args.target_precision
                 and cm["recall"] >= args.min_recall and (y_test > 0).sum() >= 20)

    # Compare with the shipped neural model on exactly the same test rows.
    cfg = load_config("config/config.toml")
    dan = DANModel.load(
        cfg.resolve("artifacts/model.npz"),
        cfg.resolve("artifacts/vocab.json"),
        cfg.resolve("artifacts/feature_meta.json"),
    )
    dan_th = Thresholds.load(cfg.resolve("artifacts/thresholds.json"))
    dan_logits = dan.predict_logits([row_to_bundle(r) for r in test])
    dan_p = dan_th.calibration.predict(dan_logits)
    dan_cm = confusion(y_test, dan_p, dan_th.effective_auto(cfg))

    metrics = {
        "model": "HistGradientBoostingClassifier",
        "features": names,
        "feature_count": len(names),
        "trees": int(model.n_iter_),
        "split": {"train": len(train), "val": len(val), "test": len(test)},
        "val": summary(y_val, p_val, auto),
        "test": summary(y_test, p_test, auto),
        "auto": auto,
        "review": review,
        "ready": ready,
        "chosen_on_val": chosen,
        "dan_baseline": dan_cm,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    (out / "feature_meta.json").write_text(
        json.dumps({
            "feature_names": names,
            "text_vocab": text_vocab,
            "stack_dan": bool(args.stack_dan),
            "dan_artifacts": args.dan_artifacts if args.stack_dan else "",
            "section": meta,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "thresholds.json").write_text(
        json.dumps({
            "auto": auto, "review": review, "ready": ready,
            "val_precision": chosen.get("precision", 0.0),
            "val_recall": chosen.get("recall", 0.0),
            "calibration": calibrator.to_dict(),
            "trained_at": metrics["trained_at"],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(format_summary("val", metrics["val"]))
    print(format_summary("test", metrics["test"]))
    print(f"auto={auto:.4f} ready={ready} trees={model.n_iter_}")
    print(
        f"DAN baseline on same rows: P={dan_cm['precision']:.4f} "
        f"R={dan_cm['recall']:.4f} FP={dan_cm['fp']:.0f}"
    )
    print(f"artifacts -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
