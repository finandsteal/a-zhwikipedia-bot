from __future__ import annotations

import unittest

from vandalbot.sections import feature_names, section_changes, split_sections


class SectionTests(unittest.TestCase):
    def test_split(self) -> None:
        text = "Lead\n== A ==\nfoo\n=== B ===\nbar\n"
        sections = split_sections(text)
        self.assertEqual([s.heading for s in sections], ["", "A", "B"])
        self.assertEqual(sections[0].body, "Lead\n")

    def test_changes_and_blanking(self) -> None:
        old = "Lead\n== A ==\n" + "x" * 200 + "\n== B ==\nkeep\n"
        new = "Lead changed\n== A ==\n\n== B ==\nkeep\n"
        changes, features = section_changes(old, new)
        self.assertEqual(len(changes), 2)
        a = next(c for c in changes if c.heading == "A")
        self.assertTrue(a.blanked)
        self.assertGreater(a.removed_chars, 100)
        self.assertEqual(features.values["section_blanked_count"], 1.0)
        self.assertTrue(features.values["section_lead_changed"])

    def test_feature_names_stable(self) -> None:
        names = feature_names()
        self.assertIn("section_changed_ratio", names)
        self.assertIn("section_refs_removed", names)


if __name__ == "__main__":
    unittest.main()
