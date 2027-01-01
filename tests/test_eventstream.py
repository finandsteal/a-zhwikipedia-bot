from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace

from vandalbot.eventstream import RecentChangeWatcher, event_matches


class EventStreamTests(unittest.TestCase):
    def test_matches_zhwiki_mainspace_edits(self) -> None:
        self.assertTrue(
            event_matches(
                {"wiki": "zhwiki", "namespace": 0, "type": "edit", "bot": False},
                {0},
            )
        )
        self.assertFalse(
            event_matches(
                {"wiki": "enwiki", "namespace": 0, "type": "edit", "bot": False},
                {0},
            )
        )
        self.assertFalse(
            event_matches(
                {"wiki": "zhwiki", "namespace": 0, "type": "edit", "bot": True},
                {0},
            )
        )
        self.assertFalse(
            event_matches(
                {"wiki": "zhwiki", "namespace": 0, "type": "log", "bot": False},
                {0},
            )
        )

    def test_wakeup_is_throttled(self) -> None:
        config = SimpleNamespace(
            policy=SimpleNamespace(namespaces=[0]),
            feed=SimpleNamespace(wakeup_min_interval_seconds=100.0),
        )
        wakeup = threading.Event()
        watcher = RecentChangeWatcher(config, wakeup)
        watcher._trigger()
        self.assertTrue(wakeup.is_set())
        wakeup.clear()
        watcher._trigger()
        self.assertFalse(wakeup.is_set())


if __name__ == "__main__":
    unittest.main()
