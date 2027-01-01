from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from vandalbot.config import AbTestConfig
from vandalbot.daemon import VandalBotDaemon


class AbShadowTests(unittest.TestCase):
    def test_as_model_config(self) -> None:
        config = AbTestConfig(
            kind="ensemble",
            ensemble_dir="artifacts/ensemble_previous",
            path="artifacts/model.npz",
            vocab_path="artifacts/vocab.json",
            meta_path="artifacts/feature_meta.json",
            thresholds_path="artifacts/thresholds.json",
        )
        model = config.as_model_config()
        self.assertEqual(model.kind, "ensemble")
        self.assertEqual(model.ensemble_dir, "artifacts/ensemble_previous")
        self.assertEqual(model.path, "artifacts/model.npz")

    def test_log_ab_writes_paired_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "ab_shadow.jsonl"
            daemon = VandalBotDaemon.__new__(VandalBotDaemon)
            daemon.config = SimpleNamespace(
                ab_test=SimpleNamespace(label="old_prod")
            )
            daemon.thresholds = SimpleNamespace(
                effective_auto=lambda _config: 0.95
            )
            daemon.ab_model = object()
            daemon.ab_thresholds = SimpleNamespace(ready=True)
            daemon.ab_auto = 0.9
            daemon.ab_log_path = log_path
            edit = SimpleNamespace(
                revid=42,
                parentid=41,
                title="Test",
                user="~2027-1",
                timestamp="2027-01-01T00:00:00Z",
            )
            decision = SimpleNamespace(
                action="review",
                threshold=0.95,
                reasons=["trial_mode_not_canary"],
            )
            daemon._log_ab(edit, decision, 0.97, 3.2, 0.91, 2.4)
            record = json.loads(log_path.read_text(encoding="utf-8"))
        self.assertEqual(record["revid"], 42)
        self.assertEqual(record["primary_score"], 0.97)
        self.assertEqual(record["ab_score"], 0.91)
        self.assertEqual(record["ab_label"], "old_prod")
        self.assertEqual(record["ab_threshold"], 0.9)
        self.assertTrue(record["ab_above_threshold"])
        self.assertEqual(record["primary_auto"], 0.95)

    def test_shadow_signature_switches_to_candidate_and_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = root / "artifacts" / ".ensemble_candidate"
            candidate.mkdir(parents=True)
            daemon = VandalBotDaemon.__new__(VandalBotDaemon)
            daemon.config = SimpleNamespace(
                ab_test=AbTestConfig(
                    enabled=True,
                    label="old_prod",
                    candidate_dir="artifacts/.ensemble_candidate",
                ),
                resolve=lambda value: root / Path(value),
            )
            self.assertEqual(daemon._shadow_signature(), ("baseline", "old_prod"))
            (candidate / "manifest.json").write_text("{}", encoding="utf-8")
            (candidate / "pending.json").write_text("{}", encoding="utf-8")
            self.assertEqual(daemon._shadow_signature()[0], "candidate")
            (candidate / "pending.json").unlink()
            self.assertEqual(daemon._shadow_signature(), ("baseline", "old_prod"))


if __name__ == "__main__":
    unittest.main()
