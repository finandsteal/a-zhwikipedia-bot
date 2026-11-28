"""Evaluation metrics implemented with numpy only (no sklearn dependency)."""

from __future__ import annotations

import numpy as np


def _as_arrays(y, score, weights=None):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    if y.shape != score.shape:
        raise ValueError("y and score must have the same shape")
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape != y.shape:
        raise ValueError("weights must have the same shape as y")
    return y, score, w


def average_precision(y, score, weights=None) -> float:
    y, score, w = _as_arrays(y, score, weights)
    positives = w[y > 0].sum()
    if positives <= 0:
        return 0.0
    order = np.argsort(-score, kind="mergesort")
    y, score, w = y[order], score[order], w[order]
    # Group tied scores so the PR curve is well-defined.
    tp = np.cumsum(w * (y > 0))
    fp = np.cumsum(w * (y <= 0))
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / positives
    ap = 0.0
    prev_recall = 0.0
    for i in range(len(score)):
        if i + 1 < len(score) and score[i] == score[i + 1]:
            continue
        ap += (recall[i] - prev_recall) * precision[i]
        prev_recall = recall[i]
    return float(max(0.0, ap))


def roc_auc(y, score, weights=None) -> float:
    """Weighted ROC-AUC with proper tie handling.

    The rank-sum shortcut only works for unit weights, so this implementation
    sorts once and accumulates negative weight below each positive group.
    """
    y, score, w = _as_arrays(y, score, weights)
    pos = w[y > 0].sum()
    neg = w[y <= 0].sum()
    if pos <= 0 or neg <= 0:
        return 0.5
    order = np.argsort(score, kind="mergesort")
    score, y, w = score[order], y[order], w[order]
    total = 0.0
    neg_before = 0.0
    i = 0
    while i < len(score):
        j = i + 1
        while j < len(score) and score[j] == score[i]:
            j += 1
        group_y = y[i:j]
        group_w = w[i:j]
        neg_in_group = float(group_w[group_y <= 0].sum())
        pos_in_group = float(group_w[group_y > 0].sum())
        total += pos_in_group * (neg_before + 0.5 * neg_in_group)
        neg_before += neg_in_group
        i = j
    return float(total / (pos * neg))

def confusion(y, score, threshold: float, weights=None) -> dict[str, float]:
    y, score, w = _as_arrays(y, score, weights)
    pred = score >= threshold
    tp = float(w[(pred) & (y > 0)].sum())
    fp = float(w[(pred) & (y <= 0)].sum())
    fn = float(w[(~pred) & (y > 0)].sum())
    tn = float(w[(~pred) & (y <= 0)].sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "false_positive_rate": fpr,
        "threshold": float(threshold),
    }


def choose_threshold(
    y,
    score,
    target_precision: float = 0.99,
    min_recall: float = 0.10,
) -> dict:
    """Pick the lowest threshold meeting the precision target (max recall)."""
    y, score, _ = _as_arrays(y, score)
    if len(np.unique(y)) < 2:
        return {"threshold": 1.0, "ready": False, "precision": 0.0, "recall": 0.0}
    candidates = np.unique(score)
    best = None
    for threshold in candidates:
        cm = confusion(y, score, float(threshold))
        if cm["precision"] >= target_precision and cm["recall"] >= min_recall:
            # Candidates ascend; keep the lowest threshold that still meets the
            # precision target, i.e. the one with the highest recall.
            if best is None or cm["recall"] > best["recall"]:
                best = cm
    if best is None:
        # Report the best precision-recall trade-off for diagnostics.
        fallback = max(
            (confusion(y, score, float(t)) for t in candidates),
            key=lambda c: (c["precision"], c["recall"]),
        )
        return {**fallback, "ready": False}
    return {**best, "ready": True}


def expected_calibration_error(y, prob, bins: int = 10) -> float:
    y, prob, _ = _as_arrays(y, prob)
    if len(y) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (prob >= lo) & (prob < hi if hi < 1.0 else prob <= 1.0)
        if not mask.any():
            continue
        acc = y[mask].mean()
        conf = prob[mask].mean()
        total += (mask.sum() / len(y)) * abs(acc - conf)
    return float(total)


def brier(y, prob) -> float:
    y, prob, _ = _as_arrays(y, prob)
    return float(np.mean((prob - y) ** 2)) if len(y) else 0.0


def summary(y, score, threshold: float, weights=None) -> dict:
    y_arr, score_arr, w = _as_arrays(y, score, weights)
    cm = confusion(y_arr, score_arr, threshold, w)
    return {
        **cm,
        "average_precision": average_precision(y_arr, score_arr, w),
        "roc_auc": roc_auc(y_arr, score_arr, w),
        "brier": brier(y_arr, np.clip(score_arr, 0, 1)),
        "ece": expected_calibration_error(y_arr, np.clip(score_arr, 0, 1)),
        "n": int(len(y_arr)),
        "positives": float(w[y_arr > 0].sum()),
        "negatives": float(w[y_arr <= 0].sum()),
    }


def format_summary(name: str, s: dict) -> str:
    return (
        f"{name}: n={s['n']} pos={s['positives']:.0f} neg={s['negatives']:.0f} "
        f"AP={s['average_precision']:.4f} AUC={s['roc_auc']:.4f} "
        f"P={s['precision']:.4f} R={s['recall']:.4f} F1={s['f1']:.4f} "
        f"FPR={s['false_positive_rate']:.6f} ECE={s['ece']:.4f}"
    )
