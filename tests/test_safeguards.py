from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from vandalbot.config import (
    AuthConfig,
    Config,
    LtaConfig,
    ModelConfig,
    PolicyConfig,
    ReportConfig,
    WikiConfig,
)
from vandalbot.diff import DiffText
from vandalbot.lta import LtaMatcher
from vandalbot.safeguards import DecisionEngine
from vandalbot.store import Store
from vandalbot.thresholds import Thresholds
from vandalbot.types import Edit


def _config(**policy_overrides) -> Config:
    defaults = {"dry_run": True, "trial_mode": False, "namespaces": [0]}
    defaults.update(policy_overrides)
    policy = PolicyConfig(**defaults)
    return Config(
        wiki=WikiConfig(),
        auth=AuthConfig(),
        model=ModelConfig(),
        policy=policy,
        lta=LtaConfig(),
        report=ReportConfig(),
        source_path=Path("config/config.toml"),
    )


def _edit(**overrides) -> Edit:
    base = dict(
        revid=123,
        parentid=122,
        title="Example article",
        user="~2026-12345-1",
        timestamp="2026-11-14T03:00:00Z",
        comment="",
        tags=(),
        old_size=1000,
        new_size=900,
        ns=0,
        is_anon=True,
        is_temp=True,
        groups=("user",),
        groups_known=True,
    )
    base.update(overrides)
    return Edit(**base)


def _diff(added: str = "vandalism", removed: str = "") -> DiffText:
    return DiffText(
        added=added,
        removed=removed,
        added_chars=len(added),
        removed_chars=len(removed),
        added_lines=1 if added else 0,
        removed_lines=1 if removed else 0,
        old_chars=1000,
        new_chars=900,
    )


class SafeguardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "state.sqlite3")
        self.thresholds = Thresholds(auto=0.9, review=0.5, ready=True)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _engine(self, config: Config | None = None) -> DecisionEngine:
        return DecisionEngine(
            config or _config(), self.thresholds, self.store, "TestBot"
        )

    def test_dry_run_revert(self) -> None:
        decision = self._engine().decide(_edit(), _diff("x" * 30), 0.95)
        self.assertEqual(decision.action, "revert")
        self.assertIn("dry_run", decision.reasons)

    def test_review_and_skip(self) -> None:
        engine = self._engine()
        self.assertEqual(engine.decide(_edit(), _diff(), 0.70).action, "review")
        self.assertEqual(engine.decide(_edit(), _diff(), 0.20).action, "skip")

    def test_whitelist_and_tags(self) -> None:
        engine = self._engine(
            _config(whitelist_pages=["Example*"], whitelist_users=["Trusted"])
        )
        self.assertEqual(engine.decide(_edit(), _diff("x" * 30), 0.99).action, "skip")
        engine = self._engine()
        edit = _edit(tags=("mw-undo",))
        self.assertEqual(engine.decide(edit, _diff("x" * 30), 0.99).action, "skip")

    def test_trusted_groups(self) -> None:
        decision = self._engine().decide(
            _edit(groups=("extendedconfirmed", "user"), groups_known=True),
            _diff("x" * 30),
            0.99,
        )
        self.assertEqual(decision.action, "skip")
        self.assertIn("trusted_group:extendedconfirmed", decision.reasons)

        decision = self._engine().decide(
            _edit(groups=("bot",), groups_known=True), _diff("x" * 30), 0.99
        )
        self.assertEqual(decision.action, "skip")

        decision = self._engine().decide(
            _edit(groups=("autoconfirmed", "user"), groups_known=True),
            _diff("x" * 30),
            0.99,
        )
        self.assertEqual(decision.action, "skip")
        self.assertIn("trusted_group:autoconfirmed", decision.reasons)

        decision = self._engine().decide(
            _edit(groups=(), groups_known=False), _diff("x" * 30), 0.99
        )
        self.assertEqual(decision.action, "review")
        self.assertIn("user_groups_unknown", decision.reasons)

    def test_revert_summary(self) -> None:
        edit = _edit(comment="回退破坏")
        self.assertEqual(
            self._engine().decide(edit, _diff("x" * 30), 0.99).action, "skip"
        )

    def test_threat_alert(self) -> None:
        decision = self._engine().decide(
            _edit(), _diff("我要杀死你"), 0.99, rule_flags=("threat",)
        )
        self.assertEqual(decision.action, "alert")
        self.assertIn("human_review_required", decision.reasons)

    def test_maintenance_gates(self) -> None:
        self.assertEqual(
            self._engine().decide(
                _edit(), _diff("x" * 30), 0.99, page_content="#REDIRECT [[Other]]"
            ).action,
            "skip",
        )
        self.assertEqual(
            self._engine().decide(_edit(), _diff("x" * 30), 0.99,
                                  page_content="normal").action,
            "revert",
        )
        decision = self._engine().decide(
            _edit(comment="WP:G11 明顯廣告"), _diff("x" * 30), 0.99
        )
        self.assertEqual(decision.action, "review")
        self.assertIn("maintenance_comment", decision.reasons)

        short = _edit(old_size=1500, new_size=1200)
        decision = self._engine().decide(short, _diff("", "x" * 80), 0.99)
        self.assertEqual(decision.action, "review")
        self.assertIn("short_page_maintenance", decision.reasons)

    def test_new_page_is_reviewed(self) -> None:
        decision = self._engine().decide(_edit(is_new=True), _diff("x" * 30), 0.99)
        self.assertEqual(decision.action, "review")
        self.assertIn("new_page_unsupported", decision.reasons)

    def test_nobots(self) -> None:
        decision = self._engine().decide(
            _edit(), _diff("x" * 30), 0.99, page_content="{{nobots}}"
        )
        self.assertEqual(decision.action, "skip")

    def test_unready_model(self) -> None:
        self.thresholds.ready = False
        decision = self._engine().decide(_edit(), _diff("x" * 30), 0.95)
        self.assertEqual(decision.action, "review")
        self.assertIn("model_not_ready", decision.reasons)

    def test_rate_limit(self) -> None:
        engine = self._engine(_config(max_reverts_per_minute=1))
        self.store.record_action(
            revid=1, title="Other", user="Other", score=0.99,
            action="revert", dry_run=False,
        )
        decision = engine.decide(_edit(), _diff("x" * 30), 0.99)
        self.assertEqual(decision.action, "review")
        self.assertIn("rate_limit_minute", decision.reasons)

    def test_user_page_revert_limit(self) -> None:
        engine = self._engine(
            _config(
                dry_run=False,
                per_user_cooldown_seconds=0,
                per_page_cooldown_seconds=0,
                max_reverts_per_user_page=1,
            )
        )
        self.store.record_action(
            revid=1, title="Example article", user="~2026-12345-1", score=0.99,
            action="revert", dry_run=False,
        )
        decision = engine.decide(_edit(), _diff("x" * 30), 0.99)
        self.assertEqual(decision.action, "review")
        self.assertIn("user_page_revert_limit", decision.reasons)

    def test_user_page_limit_is_configurable_and_ignores_dry_run(self) -> None:
        engine = self._engine(
            _config(
                dry_run=False,
                per_user_cooldown_seconds=0,
                per_page_cooldown_seconds=0,
                max_reverts_per_user_page=2,
            )
        )
        # Dry-run records must not consume the real-revert allowance.
        self.store.record_action(
            revid=1, title="Example article", user="~2026-12345-1", score=0.99,
            action="revert", dry_run=True,
        )
        self.assertEqual(engine.decide(_edit(), _diff("x" * 30), 0.99).action, "revert")
        self.store.record_action(
            revid=2, title="Example article", user="~2026-12345-1", score=0.99,
            action="revert", dry_run=False,
        )
        self.assertEqual(engine.decide(_edit(), _diff("x" * 30), 0.99).action, "revert")
        self.store.record_action(
            revid=3, title="Example article", user="~2026-12345-1", score=0.99,
            action="revert", dry_run=False,
        )
        decision = engine.decide(_edit(), _diff("x" * 30), 0.99)
        self.assertEqual(decision.action, "review")
        self.assertIn("user_page_revert_limit", decision.reasons)

    def test_edit_count_filter(self) -> None:
        engine = self._engine(
            _config(
                edit_count_filter=True,
                edit_count_threshold=50,
                warning_ratio_threshold=0.1,
            )
        )
        low_ratio = engine.decide(
            _edit(user_edit_count=51), _diff("x" * 30), 0.99
        )
        self.assertEqual(low_ratio.action, "review")
        self.assertIn("edit_count_filter", low_ratio.reasons)

        for i in range(6):
            self.store.record_warning(
                user="~2026-12345-1", revid=1000 + i, detail="warning"
            )
        high_ratio = engine.decide(
            _edit(user_edit_count=51), _diff("x" * 30), 0.99
        )
        self.assertEqual(high_ratio.action, "revert")

        below_threshold = engine.decide(
            _edit(user_edit_count=50), _diff("x" * 30), 0.99
        )
        self.assertEqual(below_threshold.action, "revert")

    def test_trial_mode(self) -> None:
        engine = self._engine(_config(trial_mode=True, canary_pages=[]))
        decision = engine.decide(_edit(), _diff("x" * 30), 0.99)
        self.assertEqual(decision.action, "review")
        self.assertIn("trial_mode_no_canary", decision.reasons)

        engine = self._engine(
            _config(trial_mode=True, canary_pages=["Example article"])
        )
        decision = engine.decide(_edit(), _diff("x" * 30), 0.99)
        self.assertEqual(decision.action, "revert")


class LtaTests(unittest.TestCase):
    def test_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.toml"
            path.write_text(
                "[[rule]]\n"
                'id = "test"\n'
                'username_regex = "(?i)baduser"\n'
                'title_regex = "Example"\n'
                'ip_cidrs = ["192.0.2.0/24"]\n'
                "weight = 0.7\n",
                encoding="utf-8",
            )
            matcher = LtaMatcher.from_path(path)
        match = matcher.match(_edit(user="BadUser123"))
        self.assertTrue(match.matched)
        self.assertAlmostEqual(match.score, 0.7)
        self.assertTrue(match.target_hit)
        self.assertTrue(matcher.match(_edit(user="192.0.2.5")).matched)
        self.assertFalse(matcher.match(_edit(user="GoodUser")).matched)


if __name__ == "__main__":
    unittest.main()
