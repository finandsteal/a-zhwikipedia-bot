from __future__ import annotations

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from vandalbot.talk_archive import (
    TalkArchiver,
    section_month,
    split_top_sections,
)


class FakeClient:
    def __init__(self, pages: dict[str, dict]):
        self.pages = pages
        self.edits: list[dict] = []
        self.allow_writes = True

    def get_page(self, title: str):
        return self.pages.get(title)

    def edit(self, **kwargs):
        self.edits.append(kwargs)
        return {"edit": {"newrevid": 100 + len(self.edits)}}


class TalkArchiveTests(unittest.TestCase):
    def test_splits_and_finds_latest_month(self) -> None:
        text = (
            "header\n\n"
            "== Old ==\nmessage 2026年12月31日 (四) 16:27 (UTC)\n\n"
            "== New ==\nmessage 2027年1月1日 (五) 00:10 (UTC)\n"
        )
        preamble, sections = split_top_sections(text)
        self.assertEqual(preamble.strip(), "header")
        self.assertEqual([section_month(s) for s in sections], [(2026, 12), (2027, 1)])

    def test_archives_previous_month_sections(self) -> None:
        source = (
            "{{User talk mini}}\n\n"
            "== Dec ==\nmessage 2026年12月31日 (四) 16:27 (UTC)\n\n"
            "== Jan ==\nmessage 2027年1月1日 (五) 00:10 (UTC)\n"
        )
        client = FakeClient(
            {
                "User talk:Test": {
                    "content": source,
                    "lastrevid": 10,
                    "protection": [],
                }
            }
        )
        config = SimpleNamespace(
            policy=SimpleNamespace(dry_run=False),
            talk_archive=SimpleNamespace(
                enabled=True,
                users=["Test"],
                archive_pattern="User talk:{user}/存檔/{year}/{month}月",
            ),
        )
        count = TalkArchiver(config, client, "TestBot").archive_user(
            "Test", datetime(2027, 1, 1, tzinfo=timezone.utc)
        )
        self.assertEqual(count, 1)
        target = "User talk:Test/存檔/2026/12月"
        edits = {edit["title"]: edit for edit in client.edits}
        self.assertIn(target, edits)
        self.assertIn("== Dec ==", edits[target]["text"])
        self.assertNotIn("== Jan ==", edits[target]["text"])
        self.assertIn("== Jan ==", edits["User talk:Test"]["text"])
        self.assertNotIn("== Dec ==", edits["User talk:Test"]["text"])
        self.assertIn("{{User talk mini}}", edits["User talk:Test"]["text"])

    def test_no_archive_when_only_current_month(self) -> None:
        client = FakeClient(
            {
                "User talk:Test": {
                    "content": "== Jan ==\nmessage 2027年1月1日 (五) 00:10 (UTC)\n",
                    "lastrevid": 10,
                    "protection": [],
                }
            }
        )
        config = SimpleNamespace(
            policy=SimpleNamespace(dry_run=False),
            talk_archive=SimpleNamespace(
                enabled=True,
                users=["Test"],
                archive_pattern="User talk:{user}/存檔/{year}/{month}月",
            ),
        )
        count = TalkArchiver(config, client, "TestBot").archive_user(
            "Test", datetime(2027, 1, 1, tzinfo=timezone.utc)
        )
        self.assertEqual(count, 0)
        self.assertEqual(client.edits, [])

    def test_per_user_archive_pattern(self) -> None:
        client = FakeClient(
            {
                "User talk:Test": {
                    "content": "== Dec ==\nmessage 2026年12月31日 (四) 16:27 (UTC)\n",
                    "lastrevid": 10,
                    "protection": [],
                }
            }
        )
        config = SimpleNamespace(
            policy=SimpleNamespace(dry_run=False),
            talk_archive=SimpleNamespace(
                enabled=True,
                users=["Test"],
                archive_pattern="User talk:{user}/存檔/{year}/{month}月",
                patterns={
                    "Test": "User talk:{user}/存檔/{year}年/{month}月"
                },
            ),
        )
        count = TalkArchiver(config, client, "TestBot").archive_user(
            "Test", datetime(2027, 1, 1, tzinfo=timezone.utc)
        )
        self.assertEqual(count, 1)
        self.assertIn("User talk:Test/存檔/2026年/12月", {
            edit["title"] for edit in client.edits
        })


if __name__ == "__main__":
    unittest.main()
