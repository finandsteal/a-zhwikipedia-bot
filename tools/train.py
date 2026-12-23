"""Train the neural vandalism scorer and write deployable artifacts.

The split is chronological: the newest 15% of the pre-cutoff data is validation,
and everything at/after ``--test-after`` is an untouched test set.  This is the
closest affordable approximation to "would this have helped on future edits?".
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from vandalbot.diff import DiffText
from vandalbot.features import NUMERIC_FEATURES, FeatureBundle, build_feature_bundle
from vandalbot.metrics import (
    average_precision,
    brier,
    choose_threshold,
    confusion,
    expected_calibration_error,
    format_summary,
    roc_auc,
    summary,
)
from vandalbot.model import (
    SPECIAL_TOKENS,
    Adam,
    DANModel,
    ModelMeta,
    PlattCalibrator,
)
from vandalbot.types import Edit, parse_timestamp


def load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("label") not in (0, 1):
                continue
            if not (row.get("added") or row.get("removed")):
                continue
            rows.append(row)
    return rows


def row_to_bundle(row: dict) -> FeatureBundle:
    edit = Edit.from_dict(row)
    added = str(row.get("added", ""))
    removed = str(row.get("removed", ""))
    diff = DiffText(
        added=added,
        removed=removed,
        added_chars=int(row.get("added_chars", len(added)) or 0),
        removed_chars=int(row.get("removed_chars", len(removed)) or 0),
        added_lines=added.count("\n") + 1 if added else 0,
        removed_lines=removed.count("\n") + 1 if removed else 0,
        old_chars=int(row.get("old_chars", edit.old_size) or 0),
        new_chars=int(row.get("new_chars", edit.new_size) or 0),
    )
    context = str(row.get("paragraph_context", "") or "")
    if not context:
        context = " ".join(
            filter(
                None,
                (
                    str(row.get("context_new", "")),
                    str(row.get("context_old", "")),
                ),
            )
        )
    return build_feature_bundle(edit, diff, context=context)


def split_rows(
    rows: list[dict],
    test_after: str,
    val_fraction: float = 0.15,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Chronological split shared by training and ensemble evaluation."""
    for row in rows:
        row["_ts"] = parse_timestamp(str(row.get("timestamp", "")))
    # A small, deterministic VIP holdout gives a high-precision sanity check
    # even when the newest time window contains almost no VIP reports.
    vip_holdout_rows = [
        r for r in rows
        if r.get("source") == "vip" and int(r.get("revid", 0)) % 5 == 0
    ]
    holdout_ids = {int(r["revid"]) for r in vip_holdout_rows}
    base_rows = [r for r in rows if int(r["revid"]) not in holdout_ids]
    cutoff = parse_timestamp(test_after)
    # Human corrections are scarce and recent: always put them in training,
    # never in the test set.
    human_rows = [r for r in base_rows if str(r.get("source", "")).startswith("human:")]
    test_rows = [
        r for r in base_rows
        if r["_ts"] >= cutoff and not str(r.get("source", "")).startswith("human:")
    ]
    pool = [
        r for r in base_rows
        if r["_ts"] < cutoff and not str(r.get("source", "")).startswith("human:")
    ]
    if len(test_rows) < 20 or len(pool) < 50:
        # Fallback for small/early datasets: chronological 80/10/10.
        ordered = sorted(rows, key=lambda r: r["_ts"])
        n = len(ordered)
        n_test = max(5, int(n * 0.10))
        n_val = max(5, int(n * 0.10))
        test_rows = ordered[-n_test:]
        val_rows = ordered[-(n_test + n_val):-n_test]
        train_rows = ordered[:-(n_test + n_val)]
        print("warning: using fallback 80/10/10 chronological split")
    else:
        pool.sort(key=lambda r: r["_ts"])
        n_val = max(5, int(len(pool) * val_fraction))
        train_rows, val_rows = pool[:-n_val], pool[-n_val:]
    train_rows = train_rows + human_rows
    return train_rows, val_rows, test_rows, vip_holdout_rows


def build_vocab(bundles: list[FeatureBundle], min_count: int, max_vocab: int) -> list[str]:
    counter: Counter[str] = Counter()
    for bundle in bundles:
        counter.update(bundle.added_tokens)
        counter.update(bundle.removed_tokens)
        counter.update(bundle.meta_tokens)
        counter.update(bundle.context_tokens)
    vocab = list(SPECIAL_TOKENS)
    for token, count in counter.most_common(max_vocab - len(vocab)):
        if count < min_count:
            break
        vocab.append(token)
    return vocab


def oov_rate(bundles: list[FeatureBundle], stoi: dict[str, int]) -> float:
    total = 0
    missing = 0
    for bundle in bundles:
        for token in (
            *bundle.added_tokens,
            *bundle.removed_tokens,
            *bundle.meta_tokens,
            *bundle.context_tokens,
        ):
            total += 1
            if token not in stoi:
                missing += 1
    return missing / max(1, total)


def make_batch(
    model: DANModel,
    bundles: list[FeatureBundle],
    indices: np.ndarray,
) -> dict[str, np.ndarray]:
    return model.encode_batch([bundles[i] for i in indices])


def evaluate_logits(
    model: DANModel, bundles: list[FeatureBundle], batch_size: int = 256
) -> np.ndarray:
    return model.predict_logits(bundles, batch_size=batch_size)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/dataset.jsonl")
    parser.add_argument("--train-data", default="")
    parser.add_argument("--val-data", default="")
    parser.add_argument("--test-data", default="")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--test-after", default="2026-11-01T00:00:00Z")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--l2", type=float, default=1e-5)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--hidden-num", type=int, default=32)
    parser.add_argument("--hidden1", type=int, default=128)
    parser.add_argument("--hidden2", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--max-vocab", type=int, default=60_000)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--target-precision", type=float, default=0.99)
    parser.add_argument("--min-recall", type=float, default=0.10)
    parser.add_argument("--pos-boost", type=float, default=1.5)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    custom = (args.train_data, args.val_data, args.test_data)
    if any(custom) and not all(custom):
        raise SystemExit("--train-data, --val-data and --test-data must be given together")
    if all(custom):
        data_path = Path(args.train_data)
        train_rows = load_rows(Path(args.train_data))
        val_rows = load_rows(Path(args.val_data))
        test_rows = load_rows(Path(args.test_data))
        rows = train_rows + val_rows + test_rows
        vip_holdout_rows: list[dict] = []
        test_after_label = "custom"
        print(f"loaded custom splits train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")
    else:
        data_path = Path(args.data)
        rows = load_rows(data_path)
        if not rows:
            raise SystemExit(f"no usable rows in {data_path}")
        print(f"loaded {len(rows)} rows from {data_path}")
        train_rows, val_rows, test_rows, vip_holdout_rows = split_rows(
            rows, args.test_after, args.val_fraction
        )
        test_after_label = args.test_after

    if not train_rows or not val_rows or not test_rows:
        raise SystemExit("split produced an empty partition")

    print(
        f"split train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} "
        f"(cutoff {test_after_label})"
    )
    for name, part in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        pos = sum(1 for r in part if int(r["label"]) == 1)
        sources = Counter(r.get("source", "?") for r in part)
        print(f"  {name}: pos={pos} neg={len(part) - pos} sources={dict(sources)}")
    if sum(1 for r in test_rows if int(r["label"]) == 1) < 5:
        print("warning: fewer than 5 positives in test; metrics are very noisy")

    print("building features...")
    train_bundles = [row_to_bundle(r) for r in train_rows]
    val_bundles = [row_to_bundle(r) for r in val_rows]
    test_bundles = [row_to_bundle(r) for r in test_rows]
    y_train = np.asarray([int(r["label"]) for r in train_rows], dtype=np.float64)
    y_val = np.asarray([int(r["label"]) for r in val_rows], dtype=np.float64)
    y_test = np.asarray([int(r["label"]) for r in test_rows], dtype=np.float64)
    base_train = np.asarray([float(r.get("weight", 1.0)) for r in train_rows])
    base_val = np.asarray([float(r.get("weight", 1.0)) for r in val_rows])
    base_test = np.asarray([float(r.get("weight", 1.0)) for r in test_rows])

    print("building vocabulary...")
    vocab = build_vocab(train_bundles, args.min_count, args.max_vocab)
    stoi = {token: i for i, token in enumerate(vocab)}
    print(f"vocab={len(vocab)} train_oov={oov_rate(train_bundles, stoi):.4f} "
          f"val_oov={oov_rate(val_bundles, stoi):.4f} "
          f"test_oov={oov_rate(test_bundles, stoi):.4f}")
    if len(vocab) < 50:
        raise SystemExit("vocabulary is too small; check the dataset")

    numeric_matrix = np.stack([b.numeric for b in train_bundles])
    mean = numeric_matrix.mean(axis=0)
    std = numeric_matrix.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    meta = ModelMeta(
        feature_names=list(NUMERIC_FEATURES),
        mean=mean.tolist(),
        std=std.tolist(),
        use_context_bag=any(
            bool(r.get("paragraph_context") or r.get("context_new") or r.get("context_old"))
            for r in train_rows
        ),
        embed_dim=args.embed_dim,
        hidden_num=args.hidden_num,
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        vocab_size=len(vocab),
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        version=1,
    )
    model = DANModel.create(meta, vocab, seed=args.seed)

    n_pos = float(y_train.sum())
    n_neg = float((y_train <= 0).sum())
    pos_weight = (n_neg / max(1.0, n_pos)) * args.pos_boost
    weights_train = np.where(y_train > 0, pos_weight, 1.0) * base_train
    weights_train = weights_train / max(1e-9, weights_train.mean())
    weights_val = np.where(y_val > 0, pos_weight, 1.0) * base_val
    weights_val = weights_val / max(1e-9, weights_val.mean())

    optimizer = Adam(model.params, lr=args.lr)
    best_ap = -1.0
    best_params: dict[str, np.ndarray] | None = None
    best_epoch = -1
    stale = 0
    history: list[dict] = []

    print("training...")
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(train_rows))
        total_loss = 0.0
        batches = 0
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            batch = make_batch(model, train_bundles, idx)
            loss, grads = model.loss_and_grads(
                batch,
                y_train[idx],
                weights_train[idx],
                dropout=args.dropout,
                rng=rng,
                l2=args.l2,
            )
            optimizer.step(grads)
            total_loss += loss
            batches += 1
        val_logits = evaluate_logits(model, val_bundles)
        val_ap = average_precision(y_val, val_logits, weights_val)
        val_auc = roc_auc(y_val, val_logits, weights_val)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, batches),
            "val_ap": val_ap,
            "val_auc": val_auc,
        }
        history.append(row)
        if not args.quiet:
            print(
                f"  epoch {epoch:02d} loss={row['train_loss']:.4f} "
                f"val_AP={val_ap:.4f} val_AUC={val_auc:.4f}"
            )
        if val_ap > best_ap + 1e-5:
            best_ap = val_ap
            best_epoch = epoch
            best_params = {k: v.copy() for k, v in model.params.items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                if not args.quiet:
                    print(f"  early stop at epoch {epoch} (best {best_epoch})")
                break

    if best_params is None:
        raise SystemExit("training did not produce a checkpoint")
    model.params = best_params
    val_logits = evaluate_logits(model, val_bundles)
    test_logits = evaluate_logits(model, test_bundles)
    calibrator = PlattCalibrator.fit(val_logits, y_val, weights_val)
    p_val = calibrator.predict(val_logits)
    p_test = calibrator.predict(test_logits)

    vip_eval_rows = vip_holdout_rows + [
        r for r in test_rows if int(r.get("label", 0)) == 0
    ]
    vip_eval = {}
    if len(vip_holdout_rows) >= 10 and len(vip_eval_rows) > len(vip_holdout_rows):
        vip_bundles = [row_to_bundle(r) for r in vip_eval_rows]
        vip_logits = evaluate_logits(model, vip_bundles)
        vip_p = calibrator.predict(vip_logits)
        vip_y = np.asarray([int(r["label"]) for r in vip_eval_rows], dtype=np.float64)
        vip_eval = summary(vip_y, vip_p, 0.5)
        vip_eval["rows"] = len(vip_eval_rows)
        vip_eval["positives"] = len(vip_holdout_rows)

    chosen = choose_threshold(
        y_val, p_val, args.target_precision, args.min_recall
    )
    review_chosen = choose_threshold(y_val, p_val, 0.90, 0.20)
    auto = float(chosen["threshold"]) if chosen.get("ready") else 0.995
    review = float(review_chosen["threshold"]) if review_chosen.get("ready") else 0.50
    review = min(review, auto)
    test_cm = confusion(y_test, p_test, auto)
    test_pos = int((y_test > 0).sum())
    vip_ready = True
    if vip_eval and vip_eval.get("positives", 0) >= 20:
        vip_cm = confusion(
            np.asarray([int(r["label"]) for r in vip_eval_rows], dtype=np.float64),
            vip_p,
            auto,
        )
        vip_eval["precision_at_auto"] = vip_cm["precision"]
        vip_eval["recall_at_auto"] = vip_cm["recall"]
        vip_ready = vip_cm["precision"] >= args.target_precision
    ready = bool(
        chosen.get("ready")
        and test_pos >= 20
        and test_cm["precision"] >= args.target_precision
        and test_cm["recall"] >= args.min_recall
        and vip_ready
    )

    train_summary = summary(y_train, model.predict_logits(train_bundles), auto)
    val_summary = summary(y_val, p_val, auto, weights_val)
    test_summary = summary(y_test, p_test, auto, base_test)
    vip_mask = np.asarray(
        [r.get("source") in {"vip", "random"} for r in test_rows], dtype=bool
    )
    rev_mask = np.asarray(
        [r.get("source") in {"reverted", "random"} for r in test_rows], dtype=bool
    )
    test_vip = (
        summary(y_test[vip_mask], p_test[vip_mask], auto)
        if vip_mask.any() and (y_test[vip_mask] > 0).any()
        else {}
    )
    test_rev = (
        summary(y_test[rev_mask], p_test[rev_mask], auto)
        if rev_mask.any() and (y_test[rev_mask] > 0).any()
        else {}
    )

    thresholds = [0.5, 0.9, 0.95, 0.99, 0.995, auto]
    threshold_table = {}
    for threshold in sorted(set(round(t, 6) for t in thresholds)):
        threshold_table[str(threshold)] = confusion(y_test, p_test, threshold)

    metrics = {
        "dataset": {
            "path": str(data_path),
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
        "train": train_summary,
        "val": val_summary,
        "test": test_summary,
        "test_vip": test_vip,
        "test_reverted": test_rev,
        "vip_holdout": vip_eval,
        "threshold_table": threshold_table,
        "chosen_on_val": chosen,
        "review_chosen_on_val": review_chosen,
        "ready": ready,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "vocab_size": len(vocab),
        "oov": {
            "train": oov_rate(train_bundles, stoi),
            "val": oov_rate(val_bundles, stoi),
            "test": oov_rate(test_bundles, stoi),
        },
        "calibration": calibrator.to_dict(),
        "brier_test": brier(y_test, p_test),
        "ece_test": expected_calibration_error(y_test, p_test),
        "history": history,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.npz", out / "vocab.json", out / "feature_meta.json")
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
                "calibration": calibrator.to_dict(),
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
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "training_log.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nresults")
    print(format_summary("train", train_summary))
    print(format_summary("val  ", val_summary))
    print(format_summary("test ", test_summary))
    if test_vip:
        print(format_summary("test VIP", test_vip))
    if test_rev:
        print(format_summary("test reverted", test_rev))
    if vip_eval:
        print(
            f"VIP holdout: n={vip_eval['rows']} pos={vip_eval['positives']} "
            f"P@auto={vip_eval.get('precision_at_auto', 0):.4f} "
            f"R@auto={vip_eval.get('recall_at_auto', 0):.4f}"
        )
    print(
        f"auto={auto:.5f} review={review:.4f} ready={ready} "
        f"best_epoch={best_epoch} calib(a={calibrator.a:.3f},b={calibrator.b:.3f})"
    )
    print(f"artifacts -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
