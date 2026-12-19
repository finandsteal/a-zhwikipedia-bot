from __future__ import annotations

import unittest

from tools.monthly_retrain import (
    group_labels_by_month,
    rows_for_months,
    select_months,
)


class MonthSelectionTests(unittest.TestCase):
    def test_groups_labels_by_month(self) -> None:
        labels = [
            {"revid": 1, "tagged_at": "2026-10-03T00:00:00Z"},
            {"revid": 2, "tagged_at": "2026-10-04T00:00:00Z"},
            {"revid": 3, "tagged_at": "2026-11-01T00:00:00Z"},
            {"revid": 4, "tagged_at": "not-a-date"},
        ]
        groups = group_labels_by_month(labels)
        self.assertEqual(sorted(groups), ["2026-10", "2026-11"])
        self.assertEqual(len(groups["2026-10"]), 2)

    def test_accepts_only_months_that_improve_probe(self) -> None:
        scores = {
            (): 0.90,
            ("2026-10",): 0.905,
            ("2026-10", "2026-11"): 0.901,
        }

        def probe(selected: set[str]) -> float:
            return scores[tuple(sorted(selected))]

        accepted, results, baseline = select_months(
            ["2026-10", "2026-11"], probe, 0.0005
        )
        self.assertEqual(accepted, ["2026-10"])
        self.assertEqual(baseline, 0.90)
        self.assertTrue(results["2026-10"]["accepted"])
        self.assertFalse(results["2026-11"]["accepted"])

    def test_rejected_month_does_not_affect_later_months(self) -> None:
        scores = {
            (): 0.90,
            ("2026-09",): 0.899,
            ("2026-10",): 0.902,
        }

        def probe(selected: set[str]) -> float:
            return scores[tuple(sorted(selected))]

        accepted, _results, _baseline = select_months(
            ["2026-09", "2026-10"], probe, 0.0005
        )
        self.assertEqual(accepted, ["2026-10"])

    def test_rows_for_months_overrides_and_appends(self) -> None:
        base_rows = [
            {"revid": 1, "label": 1, "source": "reverted"},
            {"revid": 2, "label": 0, "source": "random"},
        ]
        resolved = {
            1: {"revid": 1, "label": 0, "source": "human:feedback_good"},
            3: {"revid": 3, "label": 1, "source": "human:feedback_bad"},
        }
        months = {1: "2026-10", 3: "2026-11"}
        rows = rows_for_months(base_rows, resolved, months, {"2026-10"})
        self.assertEqual([row["revid"] for row in rows], [1, 2])
        self.assertEqual(rows[0]["source"], "human:feedback_good")
        self.assertEqual(rows[1]["source"], "random")

        rows = rows_for_months(base_rows, resolved, months, {"2026-11"})
        self.assertEqual([row["revid"] for row in rows], [1, 2, 3])
        self.assertEqual(rows[2]["label"], 1)


if __name__ == "__main__":
    unittest.main()
