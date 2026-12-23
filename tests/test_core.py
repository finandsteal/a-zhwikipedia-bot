from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from vandalbot.diff import extract_diff, strip_wiki_markup, truncate_middle
from vandalbot.features import paragraph_context
from vandalbot.metrics import (
    average_precision,
    choose_threshold,
    confusion,
    roc_auc,
)
from vandalbot.wiki import bots_template_excluded, run_page_disabled


class DiffTests(unittest.TestCase):
    def test_replace_and_prefix_suffix(self) -> None:
        old = "Lead\n\nA stable paragraph.\nOld text here.\nTail"
        new = "Lead\n\nA stable paragraph.\nNew text here.\nTail"
        diff = extract_diff(old, new)
        self.assertIn("New", diff.added)
        self.assertIn("Old", diff.removed)
        self.assertEqual(diff.changed_chars, 6)

    def test_blanking(self) -> None:
        old = "A" * 300 + "\nB" * 300
        diff = extract_diff(old, "")
        self.assertTrue(diff.blanking)
        self.assertGreater(diff.removed_chars, 500)

    def test_new_page(self) -> None:
        diff = extract_diff("", "Hello world")
        self.assertEqual(diff.added, "Hello world")
        self.assertEqual(diff.removed, "")

    def test_truncate_middle(self) -> None:
        text = "a" * 100 + "b" * 100
        out = truncate_middle(text, 20)
        self.assertLessEqual(len(out), 20)
        self.assertTrue(out.startswith("a"))
        self.assertTrue(out.endswith("b"))

    def test_strip_markup(self) -> None:
        text = "[[Target|label]] {{cite web|url=x}} <ref>source</ref>"
        stripped = strip_wiki_markup(text, 100)
        self.assertIn("label", stripped)
        self.assertNotIn("<ref>", stripped)


class ParagraphContextTests(unittest.TestCase):
    def test_keeps_unchanged_paragraph_text_and_marks_change(self) -> None:
        old = "First.\n\nStable lead. Old word stays. Stable tail.\n\nLast."
        new = "First.\n\nStable lead. New word stays. Stable tail.\n\nLast."
        context = paragraph_context(old, new)
        self.assertIn("Stable lead.", context)
        self.assertIn("Stable tail.", context)
        self.assertIn("<DEL>Old</DEL>", context)
        self.assertIn("<INS>New</INS>", context)
        self.assertNotIn("First.", context)
        self.assertNotIn("Last.", context)

    def test_inserted_paragraph_is_marked(self) -> None:
        old = "Keep.\n\nExisting."
        new = "Keep.\n\nInserted paragraph.\n\nExisting."
        context = paragraph_context(old, new)
        self.assertIn("<INS>Inserted paragraph.</INS>", context)
        self.assertNotIn("Keep.", context)

    def test_deleted_paragraph_is_marked(self) -> None:
        old = "Keep.\n\nRemoved paragraph.\n\nExisting."
        new = "Keep.\n\nExisting."
        context = paragraph_context(old, new)
        self.assertIn("<DEL>Removed paragraph.</DEL>", context)

    def test_identical_text_has_no_context(self) -> None:
        self.assertEqual(paragraph_context("Same", "Same"), "")


class MetricTests(unittest.TestCase):
    def test_perfect(self) -> None:
        y = [0, 0, 1, 1]
        s = [0.1, 0.2, 0.8, 0.9]
        self.assertAlmostEqual(average_precision(y, s), 1.0)
        self.assertAlmostEqual(roc_auc(y, s), 1.0)
        cm = confusion(y, s, 0.5)
        self.assertEqual((cm["tp"], cm["fp"]), (2.0, 0.0))

    def test_choose_threshold(self) -> None:
        y = [0, 0, 1, 1]
        s = [0.1, 0.2, 0.8, 0.9]
        chosen = choose_threshold(y, s, 1.0, 0.5)
        self.assertTrue(chosen["ready"])
        self.assertAlmostEqual(chosen["precision"], 1.0)
        self.assertAlmostEqual(chosen["recall"], 1.0)

    def test_weighted_auc(self) -> None:
        y = [0, 0, 1, 1]
        s = [0.1, 0.4, 0.8, 0.9]
        w = [1, 2, 1, 3]
        self.assertAlmostEqual(roc_auc(y, s, w), 1.0)
        self.assertAlmostEqual(roc_auc([0, 1, 1], [0.5, 0.5, 0.9]), 0.75)

    def test_no_ready(self) -> None:
        y = [0, 1]
        s = [0.9, 0.8]
        chosen = choose_threshold(y, s, 0.99, 0.1)
        self.assertFalse(chosen["ready"])


class TemplateTests(unittest.TestCase):
    def test_nobots(self) -> None:
        self.assertTrue(bots_template_excluded("{{nobots}}", "Bot"))
        self.assertFalse(bots_template_excluded("{{bots|deny=Other}}", "Bot"))
        self.assertTrue(bots_template_excluded("{{bots|deny=Bot}}", "Bot"))
        self.assertTrue(bots_template_excluded("{{bots|allow=Other}}", "Bot"))
        self.assertFalse(bots_template_excluded("{{bots|allow=Bot}}", "Bot"))


class RunPageTests(unittest.TestCase):
    def test_shutoff_values(self) -> None:
        self.assertTrue(run_page_disabled("False"))
        self.assertTrue(run_page_disabled(" 0 "))
        self.assertTrue(run_page_disabled("{{#if:1|run=false}}"))
        self.assertFalse(run_page_disabled("True"))
        self.assertFalse(run_page_disabled(None))


class ConfigTests(unittest.TestCase):
    def test_shipped_config(self) -> None:
        from vandalbot.config import load_config

        config = load_config("config/config.toml")
        self.assertFalse(config.policy.dry_run)
        self.assertTrue(config.policy.trial_mode)
        self.assertIn(0, config.policy.namespaces)
        self.assertEqual(config.policy.max_reverts_per_user_page, 1)

    def test_unknown_key(self) -> None:
        from vandalbot.config import load_config
        from vandalbot.errors import ConfigError

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.toml"
            path.write_text("[policy]\nnot_a_key = 1\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
