from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vandalbot.daemon import VandalBotDaemon
from vandalbot.store import Store


class FalsePositiveAutoUndoTests(unittest.TestCase):
    def test_auto_undoes_bot_revert_from_yes_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "state.sqlite3")
            try:
                store.record_action(
                    revid=123,
                    title="Test page",
                    user="Editor",
                    score=0.99,
                    action="revert",
                    dry_run=False,
                    revert_revid=456,
                )
                daemon = VandalBotDaemon.__new__(VandalBotDaemon)
                daemon.config = SimpleNamespace(
                    policy=SimpleNamespace(dry_run=False, namespaces=(0,)),
                    feedback=SimpleNamespace(enabled=True, auto_undo=True),
                )
                daemon.client = Mock()
                daemon.client.allow_writes = True
                daemon.client.get_page.return_value = {
                    "title": "Test page",
                    "ns": 0,
                    "lastrevid": 456,
                    "content": "reverted text",
                    "protection": [],
                }
                daemon.client.get_revisions.return_value = {
                    123: {"content": "original text"}
                }
                daemon.client.edit.return_value = {"edit": {"newrevid": 789}}
                daemon.store = store
                daemon.bot_name = "TestBot"
                daemon.write_paused = False

                records = [
                    {
                        "revid": 123,
                        "template": "yes",
                        "tagged_by": "TrustedUser",
                        "page": "User talk:TestBot",
                    }
                ]
                with patch(
                    "tools.collect_feedback.collect_feedback",
                    return_value=records,
                ):
                    self.assertEqual(daemon._maybe_fix_false_positives(), 1)

                daemon.client.edit.assert_called_once()
                kwargs = daemon.client.edit.call_args.kwargs
                self.assertEqual(kwargs["title"], "Test page")
                self.assertEqual(kwargs["text"], "original text")
                self.assertEqual(kwargs["baserevid"], 456)
                self.assertIsNotNone(
                    store.find_action(123, "false_positive_undo")
                )
                self.assertEqual(
                    store.find_action(123, "false_positive_undo")["revert_revid"],
                    789,
                )
            finally:
                store.close()

    def test_skips_when_page_changed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "state.sqlite3")
            try:
                store.record_action(
                    revid=123,
                    title="Test page",
                    user="Editor",
                    score=0.99,
                    action="revert",
                    dry_run=False,
                    revert_revid=456,
                )
                daemon = VandalBotDaemon.__new__(VandalBotDaemon)
                daemon.config = SimpleNamespace(
                    policy=SimpleNamespace(dry_run=False, namespaces=(0,)),
                    feedback=SimpleNamespace(enabled=True, auto_undo=True),
                )
                daemon.client = Mock()
                daemon.client.allow_writes = True
                daemon.client.get_page.return_value = {
                    "title": "Test page",
                    "ns": 0,
                    "lastrevid": 999,
                    "content": "newer text",
                    "protection": [],
                }
                daemon.store = store
                daemon.bot_name = "TestBot"
                daemon.write_paused = False
                records = [{"revid": 123, "template": "yes"}]
                with patch(
                    "tools.collect_feedback.collect_feedback",
                    return_value=records,
                ):
                    self.assertEqual(daemon._maybe_fix_false_positives(), 0)
                daemon.client.edit.assert_not_called()
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
