"""Guard against promoting a retrained model that is not actually better."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UpdateDecision:
    promote: bool
    reason: str


def _metric(metrics: dict, *path: str, default: float = 0.0) -> float:
    value = metrics
    for key in path:
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def compare_models(
    candidate: dict,
    current: dict,
    *,
    target_precision: float,
    tolerance: float,
    min_improvement: float,
) -> UpdateDecision:
    """Decide whether ``candidate`` is a safe and genuine improvement.

    The trigger is a strict validation-AP improvement of at least
    ``min_improvement``.  Test precision must clear ``target_precision`` and
    test precision/AP/recall may not regress by more than ``tolerance``.
    """
    if not candidate.get("ready"):
        return UpdateDecision(False, "candidate_not_ready")
    candidate_precision = _metric(candidate, "test", "precision")
    if candidate_precision < target_precision:
        return UpdateDecision(False, "candidate_test_precision_below_target")
    if not current:
        return UpdateDecision(True, "no_current_model")
    candidate_test_size = int(_metric(candidate, "split", "test", default=0.0))
    current_test_size = int(_metric(current, "split", "test", default=0.0))
    if (
        candidate_test_size
        and current_test_size
        and candidate_test_size != current_test_size
    ):
        return UpdateDecision(False, "test_split_mismatch")

    candidate_val_ap = _metric(candidate, "val", "average_precision")
    current_val_ap = _metric(current, "val", "average_precision")
    if candidate_val_ap < current_val_ap + min_improvement:
        return UpdateDecision(False, "validation_average_precision_not_better")

    checks = (
        ("test_average_precision_regressed", "test", "average_precision"),
        ("test_recall_regressed", "test", "recall"),
        ("test_precision_regressed", "test", "precision"),
    )
    for reason, section, metric in checks:
        if _metric(candidate, section, metric) + tolerance < _metric(
            current, section, metric
        ):
            return UpdateDecision(False, reason)
    return UpdateDecision(True, "better_validation_average_precision")
