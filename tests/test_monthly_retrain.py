from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.monthly_retrain import (
    _current_auto_threshold,
    _label_source,
    _label_weight,
    _train_members,
    group_labels_by_month,
    resolve_feedback,
    rows_for_months,
    select_months,
)
from vandalbot.config import FeedbackConfig


class MonthSelectionTests(unittest.TestCase):
    def test_resolve_feedback_excludes_validation_and_test_targets(self) -> None:
        class FakeClient:
            def get_revisions(self, ids, content=False):
                return {
                    int(revid): {
                        "revid": int(revid),
                        "ns": 0,
                        "user": "editor",
                        "parentid": 0,
                        "title": "T",
                        "timestamp": "2026-10-01T00:00:00Z",
                    }
                    for revid in ids
                }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, revids in (
                ("train", [1]),
                ("val", [2]),
                ("test", [3]),
            ):
                path = root / "data" / f"{name}.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    "\n".join(
                        json.dumps(
                            {
                                "revid": revid,
                                "label": 0,
                                "source": "random",
                                "weight": 1.0,
                            }
                        )
                        for revid in revids
                    )
                    + "\n",
                    encoding="utf-8",
                )
            feedback = FeedbackConfig(
                retrain_train_dataset="data/train.jsonl",
                retrain_val_dataset="data/val.jsonl",
                retrain_test_dataset="data/test.jsonl",
            )
            config = SimpleNamespace(
                feedback=feedback,
                resolve=lambda value: root / Path(value),
            )
            labels = [
                {
                    "revid": 1,
                    "label": "bad",
                    "tagged_at": "2026-10-01T00:00:00Z",
                    "source": "auto_live",
                    "weight": 0.4,
                },
                {"revid": 2, "label": "good", "tagged_at": "2026-10-01T00:00:00Z"},
                {"revid": 3, "label": "good", "tagged_at": "2026-10-01T00:00:00Z"},
            ]
            base_rows, rows_by_target, month_by_target, stats = resolve_feedback(
                config, labels, FakeClient()
            )
        self.assertEqual(len(base_rows), 1)
        self.assertEqual(set(rows_by_target), {1})
        self.assertEqual(rows_by_target[1]["label"], 1)
        self.assertEqual(rows_by_target[1]["source"], "auto_live:feedback_bad")
        self.assertEqual(rows_by_target[1]["weight"], 0.4)
        self.assertEqual(stats["holdout_targets"], 2)
        self.assertEqual(month_by_target[1], "2026-10")

    def test_label_source_and_weight(self) -> None:
        self.assertEqual(
            _label_source({"source": "talk_feedback"}, "good"),
            "human:feedback_good",
        )
        self.assertEqual(
            _label_source({"source": "auto_live"}, "bad"),
            "auto_live:feedback_bad",
        )
        self.assertEqual(_label_weight({"weight": 0.25}, 1.0), 0.25)
        self.assertEqual(_label_weight({}, 1.0), 1.0)
        self.assertEqual(_label_weight({"weight": "bad"}, 1.0), 1.0)
        self.assertEqual(_label_weight({"weight": 0}, 1.0), 1.0)

    def test_train_members_uses_explicit_splits(self) -> None:
        with patch("tools.monthly_retrain.subprocess.run") as run:
            _train_members(
                Path("/tmp/proj"),
                Path("/tmp/stage"),
                Path("/tmp/train.jsonl"),
                Path("/tmp/val.jsonl"),
                Path("/tmp/test.jsonl"),
            )
        self.assertEqual(run.call_count, 6)
        command = run.call_args_list[0].args[0]
        for flag, value in (
            ("--train-data", "/tmp/train.jsonl"),
            ("--val-data", "/tmp/val.jsonl"),
            ("--test-data", "/tmp/test.jsonl"),
        ):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertNotIn("--data", command)
        self.assertNotIn("--test-after", command)

    def test_current_auto_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            final = Path(tmp)
            self.assertIsNone(_current_auto_threshold(final))
            (final / "thresholds.json").write_text(
                json.dumps({"auto": 0.95}), encoding="utf-8"
            )
            self.assertEqual(_current_auto_threshold(final), 0.95)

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
