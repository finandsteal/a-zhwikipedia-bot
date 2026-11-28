import unittest

from vandalbot.cascade import Cascade, format_or_script_only
from vandalbot.types import Edit


class CascadeTests(unittest.TestCase):
    def test_script_only(self):
        self.assertTrue(format_or_script_only("臺灣的軟體與網路", "台湾的软体与网路"))

    def test_whitespace_and_punctuation_only(self):
        self.assertTrue(format_or_script_only("ABC  DEF，GHI。", "ABC DEF,GHI"))

    def test_real_content_change(self):
        self.assertFalse(format_or_script_only("臺灣人口是 2300 萬", "臺灣人口是 2400 萬"))

    def test_ref_url_change_is_not_skipped(self):
        self.assertFalse(
            format_or_script_only(
                '<ref name="a">https://example.com/a</ref>',
                '<ref name="a">https://example.com/b</ref>',
            )
        )

    def test_redirect(self):
        c = Cascade()
        self.assertEqual(
            c.check(Edit(revid=1, parentid=2, title="X", user="u", timestamp="2026-01-01T00:00:00Z"),
                    "old", "#REDIRECT [[Other]]"),
            "cascade_redirect",
        )


if __name__ == "__main__":
    unittest.main()
