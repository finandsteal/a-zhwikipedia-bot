"""Helpers for the live shadow A/B run and candidate-upgrade gate."""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .metrics import summary


def _epoch(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def load_shadow_records(
    path: str | Path,
    *,
    label: str,
    since: str | None = None,
) -> list[dict]:
    source = Path(path)
    if not source.is_file():
        return []
    since_epoch = _epoch(since)
    by_revid: dict[int, dict] = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("ab_label") != label:
            continue
        if since_epoch is not None:
            stamp = _epoch(record.get("ts"))
            if stamp is None or stamp < since_epoch:
                continue
        try:
            revid = int(record["revid"])
        except (KeyError, TypeError, ValueError):
            continue
        previous = by_revid.get(revid)
        if previous is None or str(record.get("ts", "")) >= str(
            previous.get("ts", "")
        ):
            by_revid[revid] = record
    return [by_revid[revid] for revid in sorted(by_revid)]


def label_records(
    records: list[dict],
    revisions: Mapping[int, dict],
    *,
    min_age_days: float,
    now: float | None = None,
) -> list[dict]:
    """Attach live labels (mw-reverted tag) to records with mature revisions."""
    current = datetime.now(timezone.utc).timestamp() if now is None else now
    labeled: list[dict] = []
    for record in records:
        revid = int(record["revid"])
        info = revisions.get(revid)
        if not info or int(info.get("ns", 0) or 0) != 0:
            continue
        edit_epoch = _epoch(record.get("edit_timestamp")) or _epoch(
            info.get("timestamp")
        )
        if edit_epoch is None:
            continue
        if current - edit_epoch < min_age_days * 86_400:
            continue
        tags = {str(tag) for tag in (info.get("tags") or [])}
        labeled.append({**record, "label": 1 if "mw-reverted" in tags else 0})
    return labeled


def _model_metrics(
    y: np.ndarray, scores: np.ndarray, threshold: float
) -> dict:
    if len(y) == 0:
        return {}
    block = summary(y, scores, threshold)
    return {
        "average_precision": block["average_precision"],
        "roc_auc": block["roc_auc"],
        "threshold": threshold,
        "precision": block["precision"],
        "recall": block["recall"],
        "tp": block["tp"],
        "fp": block["fp"],
        "fn": block["fn"],
        "tn": block["tn"],
        "n": block["n"],
        "positives": block["positives"],
    }


def evaluate_live_ab(labeled: list[dict]) -> dict:
    if not labeled:
        return {
            "rows": 0,
            "positives": 0,
            "negatives": 0,
            "label": "mw_reverted_tag",
            "current": {},
            "candidate": {},
        }
    y = np.asarray([int(record["label"]) for record in labeled], dtype=np.float64)
    current = np.asarray(
        [float(record.get("primary_score", 0.0)) for record in labeled],
        dtype=np.float64,
    )
    candidate = np.asarray(
        [float(record.get("ab_score", 0.0)) for record in labeled],
        dtype=np.float64,
    )
    current_thresholds = [
        float(record["primary_auto"])
        for record in labeled
        if record.get("primary_auto") is not None
    ]
    candidate_thresholds = [
        float(record["ab_threshold"])
        for record in labeled
        if record.get("ab_threshold") is not None
    ]
    current_threshold = (
        statistics.median(current_thresholds) if current_thresholds else 0.5
    )
    candidate_threshold = (
        statistics.median(candidate_thresholds) if candidate_thresholds else 0.5
    )
    return {
        "rows": len(labeled),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "label": "mw_reverted_tag",
        "current": _model_metrics(y, current, current_threshold),
        "candidate": _model_metrics(y, candidate, candidate_threshold),
    }


def compare_live_ab(
    report: Mapping[str, Any],
    *,
    min_rows: int,
    min_positives: int,
    min_improvement: float,
    auc_tolerance: float,
) -> tuple[bool, str]:
    if int(report.get("rows", 0)) < min_rows or int(
        report.get("positives", 0)
    ) < min_positives:
        return False, "insufficient_live_labels"
    current = report.get("current") or {}
    candidate = report.get("candidate") or {}
    current_ap = float(current.get("average_precision", 0.0))
    candidate_ap = float(candidate.get("average_precision", 0.0))
    if candidate_ap < current_ap + min_improvement:
        return False, "live_average_precision_not_better"
    current_auc = float(current.get("roc_auc", 0.0))
    candidate_auc = float(candidate.get("roc_auc", 0.0))
    if candidate_auc + auc_tolerance < current_auc:
        return False, "live_auc_regressed"
    return True, "candidate_better_live"
