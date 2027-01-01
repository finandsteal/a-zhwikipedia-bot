from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from vandalbot.daemon import VandalBotDaemon
from vandalbot.lta import LtaMatch


class NewPagePollTests(unittest.TestCase):
    def test_new_page_without_parent_does_not_crash(self) -> None:
        daemon = VandalBotDaemon.__new__(VandalBotDaemon)
        daemon.config = SimpleNamespace(
            policy=SimpleNamespace(
                namespaces=(0,),
                ignore_tags=[],
                trusted_groups=[],
            )
        )
        daemon._group_cache = {}
        daemon._edit_count_cache = {}
        daemon.client = Mock()
        daemon.client.recent_changes.return_value = [
            {
                "type": "new",
                "revid": 123,
                "old_revid": 0,
                "title": "Test page",
                "user": "~2026-00000-00",
                "timestamp": "2026-12-22T00:00:00Z",
                "comment": "",
                "tags": [],
                "oldlen": 0,
                "newlen": 11,
                "ns": 0,
                "pageid": 9,
            }
        ]
        daemon.client.get_user_info.return_value = {}
        daemon.client.get_revisions.return_value = {
            123: {
                "content": "hello world",
                "size": 11,
                "parentid": 0,
                "title": "Test page",
            }
        }
        daemon.store = Mock()
        daemon.store.is_seen.return_value = False
        daemon.lta = Mock()
        daemon.lta.match.return_value = LtaMatch()
        daemon.cascade = Mock()
        daemon.cascade.check.return_value = "test_skip"

        stats = daemon.poll_once("2026-12-22T00:00:20Z", "2026-12-22T00:00:00Z")

        self.assertEqual(stats.candidates, 1)
        self.assertEqual(stats.skipped, 1)
        self.assertTrue(daemon.store.mark_seen.called)


if __name__ == "__main__":
    unittest.main()
