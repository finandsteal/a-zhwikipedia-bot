from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from tools.monthly_retrain import (
    _load_pending_candidate,
    _resolve_pending_candidate,
    _stage_candidate,
)
from vandalbot.config import AbTestConfig
from vandalbot.live_ab import (
    compare_live_ab,
    evaluate_live_ab,
    label_records,
    load_shadow_records,
)


class LiveABTests(unittest.TestCase):
    def test_load_records_filters_label_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ab.jsonl"
            rows = [
                {
                    "revid": 1,
                    "ab_label": "candidate",
                    "ts": "2027-01-01T00:00:00Z",
                    "primary_score": 0.2,
                    "ab_score": 0.3,
                },
                {
                    "revid": 1,
                    "ab_label": "candidate",
                    "ts": "2027-01-02T00:00:00Z",
                    "primary_score": 0.4,
                    "ab_score": 0.5,
                },
                {
                    "revid": 2,
                    "ab_label": "old_prod",
                    "ts": "2027-01-02T00:00:00Z",
                    "primary_score": 0.1,
                    "ab_score": 0.1,
                },
            ]
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            records = load_shadow_records(
                path, label="candidate", since="2027-01-01T12:00:00Z"
            )
        self.assertEqual([record["revid"] for record in records], [1])
        self.assertEqual(records[0]["ab_score"], 0.5)

    def test_label_records_uses_tag_and_age(self) -> None:
        records = [
            {
                "revid": 1,
                "edit_timestamp": "2027-01-01T00:00:00Z",
                "primary_score": 0.5,
                "ab_score": 0.7,
                "primary_auto": 0.5,
                "ab_threshold": 0.5,
            },
            {
                "revid": 2,
                "edit_timestamp": "2027-01-01T00:00:00Z",
                "primary_score": 0.5,
                "ab_score": 0.1,
                "primary_auto": 0.5,
                "ab_threshold": 0.5,
            },
        ]
        revisions = {
            1: {"ns": 0, "tags": ["mw-reverted"]},
            2: {"ns": 0, "tags": ["wikieditor"]},
        }
        now = datetime(2027, 1, 5, tzinfo=timezone.utc).timestamp()
        labeled = label_records(records, revisions, min_age_days=2, now=now)
        self.assertEqual([row["label"] for row in labeled], [1, 0])
        report = evaluate_live_ab(labeled)
        self.assertEqual(report["rows"], 2)
        self.assertEqual(report["positives"], 1)
        promote, reason = compare_live_ab(
            report,
            min_rows=2,
            min_positives=1,
            min_improvement=0.0,
            auc_tolerance=0.0,
        )
        self.assertTrue(promote, reason)

    def test_compare_live_requires_enough_labels_and_ap(self) -> None:
        report = {
            "rows": 10,
            "positives": 1,
            "current": {"average_precision": 0.5, "roc_auc": 0.5},
            "candidate": {"average_precision": 0.6, "roc_auc": 0.6},
        }
        promote, reason = compare_live_ab(
            report,
            min_rows=10,
            min_positives=1,
            min_improvement=0.0,
            auc_tolerance=0.0,
        )
        self.assertTrue(promote)
        promote, reason = compare_live_ab(
            report,
            min_rows=10,
            min_positives=2,
            min_improvement=0.0,
            auc_tolerance=0.0,
        )
        self.assertFalse(promote)
        self.assertEqual(reason, "insufficient_live_labels")


class CandidateLifecycleTests(unittest.TestCase):
    def test_stage_and_promote_candidate_after_live_ab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "artifacts").mkdir()
            staging = root / "artifacts" / ".ensemble_staging"
            staging.mkdir()
            (staging / "manifest.json").write_text(
                json.dumps(
                    {
                        "members": [
                            {
                                "path": "artifacts/.ensemble_staging/base",
                                "weight": 1.0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (staging / "metrics.json").write_text("{}", encoding="utf-8")
            candidate_dir = root / "artifacts" / ".ensemble_candidate"
            _stage_candidate(
                staging,
                candidate_dir,
                root,
                {"created_at": "2027-01-01T00:00:00Z", "label": "candidate"},
            )
            self.assertEqual(
                _load_pending_candidate(
                    SimpleNamespace(
                        ab_test=AbTestConfig(
                            candidate_dir="artifacts/.ensemble_candidate"
                        ),
                        resolve=lambda value: root / Path(value),
                    )
                )["metadata"]["label"],
                "candidate",
            )
            (candidate_dir / "pending.json").write_text(
                json.dumps(
                    {
                        "created_at": "2027-01-01T00:00:00Z",
                        "label": "candidate",
                    }
                ),
                encoding="utf-8",
            )
            final = root / "artifacts" / "ensemble"
            final.mkdir()
            (final / "old.txt").write_text("old", encoding="utf-8")
            log = root / "reports" / "ab_shadow.jsonl"
            log.parent.mkdir()
            rows = [
                {
                    "revid": 1,
                    "ab_label": "candidate",
                    "ts": "2027-01-05T00:00:00Z",
                    "edit_timestamp": "2027-01-04T00:00:00Z",
                    "primary_score": 0.3,
                    "ab_score": 0.9,
                    "primary_auto": 0.5,
                    "ab_threshold": 0.5,
                },
                {
                    "revid": 2,
                    "ab_label": "candidate",
                    "ts": "2027-01-05T00:00:00Z",
                    "edit_timestamp": "2027-01-04T00:00:00Z",
                    "primary_score": 0.4,
                    "ab_score": 0.1,
                    "primary_auto": 0.5,
                    "ab_threshold": 0.5,
                },
            ]
            log.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

            class FakeClient:
                def get_revisions(self, ids, content=False):
                    return {
                        1: {"ns": 0, "tags": ["mw-reverted"]},
                        2: {"ns": 0, "tags": []},
                    }

            config = SimpleNamespace(
                ab_test=AbTestConfig(
                    candidate_dir="artifacts/.ensemble_candidate",
                    candidate_min_observation_days=0,
                    candidate_max_observation_days=60,
                    candidate_min_label_age_days=0,
                    candidate_min_rows=2,
                    candidate_min_positives=1,
                    candidate_min_improvement=0.0,
                    candidate_auc_tolerance=0.0,
                    log_file="reports/ab_shadow.jsonl",
                ),
                model=SimpleNamespace(ensemble_dir="artifacts/ensemble"),
                project_root=root,
                resolve=lambda value: root / Path(value),
            )
            report = _resolve_pending_candidate(
                config,
                FakeClient(),
                root / "reports",
                now=datetime(2027, 1, 10, tzinfo=timezone.utc),
            )
            self.assertEqual(report["action"], "promoted")
            self.assertFalse((final / "pending.json").exists())
            self.assertEqual(
                json.loads((final / "manifest.json").read_text(encoding="utf-8"))[
                    "members"
                ][0]["path"],
                "artifacts/ensemble/base",
            )
            self.assertTrue((root / "artifacts" / ".ensemble_previous").is_dir())
            self.assertTrue((root / "reports" / "candidate_live_ab.json").is_file())


if __name__ == "__main__":
    unittest.main()
