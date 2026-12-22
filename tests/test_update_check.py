from __future__ import annotations

import unittest

from vandalbot.update_check import compare_models


def _metrics(
    *,
    ready: bool = True,
    val_ap: float = 0.95,
    test_ap: float = 0.95,
    test_recall: float = 0.70,
    test_precision: float = 1.0,
    test_size: int | None = None,
) -> dict:
    metrics = {
        "ready": ready,
        "val": {"average_precision": val_ap},
        "test": {
            "average_precision": test_ap,
            "recall": test_recall,
            "precision": test_precision,
        },
    }
    if test_size is not None:
        metrics["split"] = {"test": test_size}
    return metrics


def _decide(candidate: dict, current: dict):
    return compare_models(
        candidate,
        current,
        target_precision=0.995,
        tolerance=0.002,
        min_improvement=0.001,
    )


class UpdateCheckTests(unittest.TestCase):
    def test_rejects_unready_candidate(self) -> None:
        decision = _decide(_metrics(ready=False), _metrics())
        self.assertFalse(decision.promote)
        self.assertEqual(decision.reason, "candidate_not_ready")

    def test_rejects_precision_below_target(self) -> None:
        decision = _decide(_metrics(test_precision=0.99), _metrics())
        self.assertFalse(decision.promote)
        self.assertEqual(decision.reason, "candidate_test_precision_below_target")

    def test_requires_strict_validation_improvement(self) -> None:
        decision = _decide(_metrics(val_ap=0.9505), _metrics(val_ap=0.95))
        self.assertFalse(decision.promote)
        self.assertEqual(
            decision.reason, "validation_average_precision_not_better"
        )

    def test_rejects_test_precision_regression(self) -> None:
        decision = _decide(
            _metrics(val_ap=0.96, test_precision=0.996),
            _metrics(val_ap=0.95, test_precision=1.0),
        )
        self.assertFalse(decision.promote)
        self.assertEqual(decision.reason, "test_precision_regressed")

    def test_promotes_when_validation_improves_and_test_holds(self) -> None:
        decision = _decide(_metrics(val_ap=0.952), _metrics(val_ap=0.95))
        self.assertTrue(decision.promote)
        self.assertEqual(
            decision.reason, "better_validation_average_precision"
        )

    def test_allows_small_test_noise_within_tolerance(self) -> None:
        decision = _decide(
            _metrics(val_ap=0.952, test_ap=0.949),
            _metrics(val_ap=0.95, test_ap=0.95),
        )
        self.assertTrue(decision.promote)

    def test_first_model_is_promoted(self) -> None:
        decision = _decide(_metrics(), {})
        self.assertTrue(decision.promote)
        self.assertEqual(decision.reason, "no_current_model")

    def test_rejects_metrics_from_different_test_splits(self) -> None:
        decision = _decide(
            _metrics(val_ap=0.97, test_size=1125),
            _metrics(val_ap=0.95, test_size=958),
        )
        self.assertFalse(decision.promote)
        self.assertEqual(decision.reason, "test_split_mismatch")


if __name__ == "__main__":
    unittest.main()
