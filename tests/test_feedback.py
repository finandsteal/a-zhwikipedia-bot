from __future__ import annotations

import unittest
from pathlib import Path

from tools.collect_feedback import collect_feedback
from vandalbot.config import (
    AuthConfig,
    Config,
    FeedbackConfig,
    LtaConfig,
    ModelConfig,
    PolicyConfig,
    ReportConfig,
    WikiConfig,
)
from vandalbot.feedback import extract_revision_ids, parse_feedback_tags


def _config(**feedback_overrides) -> Config:
    feedback = FeedbackConfig(
        enabled=True,
        include_archives=False,
        allowed_groups=["extendedconfirmed"],
        **feedback_overrides,
    )
    return Config(
        wiki=WikiConfig(),
        auth=AuthConfig(),
        model=ModelConfig(),
        policy=PolicyConfig(),
        lta=LtaConfig(),
        report=ReportConfig(),
        source_path=Path("config/config.toml"),
        feedback=feedback,
    )


class FakeClient:
    def __init__(self, latest: str, history: list[dict], groups: dict[str, list[str]]):
        self.latest = latest
        self.history = history
        self.groups = groups

    def get_page(self, title: str):
        return {"title": title, "ns": 3, "content": self.latest}

    def _request(self, params):
        if params.get("list") == "allpages":
            return {"query": {"allpages": []}}
        if params.get("prop") == "revisions":
            title = params.get("titles", "")
            return {
                "query": {
                    "pages": [
                        {"title": title, "revisions": self.history}
                    ]
                }
            }
        raise AssertionError(f"unexpected request: {params}")

    def get_user_info(self, users):
        return {
            user: {"name": user, "groups": self.groups.get(user, [])}
            for user in users
        }


class FeedbackParserTests(unittest.TestCase):
    def test_parses_sections_and_diff_forms(self) -> None:
        wikitext = (
            "== Report one ==\n"
            "[[Special:Diff/12345]] "
            "{{User:BSROrMaybeBot/template:yes}}\n"
            "== Report two ==\n"
            "https://zh.wikipedia.org/w/index.php?diff=67890&oldid=1 "
            "{{subst:User:BSROrMaybeBot/template:no}}\n"
            "== Relative ==\n"
            "{{User:BSROrMaybeBot/template:yes}} "
            "[[Special:Diff/100/200]]\n"
        )
        tags = parse_feedback_tags(
            wikitext,
            yes_template="User:BSROrMaybeBot/template:yes",
            no_template="User:BSROrMaybeBot/template:no",
        )
        self.assertIn((12345, "yes"), {(t.revid, t.kind) for t in tags})
        self.assertIn((67890, "no"), {(t.revid, t.kind) for t in tags})
        self.assertIn((200, "yes"), {(t.revid, t.kind) for t in tags})

    def test_relative_template_alias(self) -> None:
        tags = parse_feedback_tags(
            "== R ==\n[[Special:Diff/42]] {{/template:no}}",
            yes_template="User:BSROrMaybeBot/template:yes",
            no_template="User:BSROrMaybeBot/template:no",
        )
        self.assertEqual([(t.revid, t.kind) for t in tags], [(42, "no")])

    def test_short_relative_aliases(self) -> None:
        tags = parse_feedback_tags(
            "== Yes ==\n[[Special:Diff/43]] {{/yes}}\n"
            "== No ==\n[[Special:Diff/44]] {{/no}}",
            yes_template="User:BSROrMaybeBot/template:yes",
            no_template="User:BSROrMaybeBot/template:no",
        )
        self.assertEqual(
            {(t.revid, t.kind) for t in tags},
            {(43, "yes"), (44, "no")},
        )

    def test_extract_revision_ids_dedupes(self) -> None:
        text = (
            "[[Special:Diff/123]] "
            "[[Special:Diff/123/124]] "
            "{{Diff|125|126}} diff=127"
        )
        self.assertEqual(set(extract_revision_ids(text)), {123, 124, 126, 127})


class FeedbackCollectorTests(unittest.TestCase):
    def test_attributes_tag_to_extendedconfirmed_editor(self) -> None:
        before = "== Report ==\n[[Special:Diff/999]]\n-- Reporter"
        after = (
            before
            + "\n{{User:BSROrMaybeBot/template:yes}}"
        )
        history = [
            {
                "revid": 2,
                "timestamp": "2026-12-18T10:00:00Z",
                "user": "Patroller",
                "slots": {"main": {"content": after}},
            },
            {
                "revid": 1,
                "timestamp": "2026-12-18T09:00:00Z",
                "user": "Reporter",
                "slots": {"main": {"content": before}},
            },
        ]
        client = FakeClient(after, history, {"Patroller": ["extendedconfirmed"]})
        records = collect_feedback(_config(), client=client)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["revid"], 999)
        self.assertEqual(records[0]["label"], "good")
        self.assertEqual(records[0]["tagged_by"], "Patroller")

    def test_ignores_tag_by_non_extendedconfirmed_editor(self) -> None:
        after = "== Report ==\n[[Special:Diff/999]]\n{{/template:no}}"
        history = [
            {
                "revid": 1,
                "timestamp": "2026-12-18T09:00:00Z",
                "user": "NewUser",
                "slots": {"main": {"content": after}},
            }
        ]
        client = FakeClient(after, history, {"NewUser": ["user"]})
        records = collect_feedback(_config(), client=client)
        self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()
