from __future__ import annotations

import unittest

from tools.collect_vip import parse_entries


class VipParserTests(unittest.TestCase):
    def test_heading_and_diff(self) -> None:
        wikitext = """
{{存档页}}
== ExampleVandal ==
* '''<span id="x">[[User:ExampleVandal|ExampleVandal]]</span>'''
* 显而易见的纯破坏用户，见[[Special:Diff/12345]]。
* 发现人：[[User:Reporter|Reporter]] 2026年10月1日 (四) 00:44 (UTC)
* 处理：[[File:Less Icon C.svg]] '''不限期封禁'''。--~~~~
== Declined ==
* 提报理由
* 发现人：[[User:Reporter|Reporter]] 2026年10月1日 (四) 00:44 (UTC)
* 处理：封禁乃用以预防破坏而非惩罚。--~~~~
"""
        reports = parse_entries(wikitext, "test")
        self.assertEqual(len(reports), 2)
        first = reports[0]
        self.assertEqual(first.username, "ExampleVandal")
        self.assertEqual(first.diff_ids, [12345])
        self.assertTrue(first.accepted)
        self.assertEqual(first.report_date, "2026-10-01")
        self.assertFalse(reports[1].accepted)

    def test_oldid_not_new_revision(self) -> None:
        wikitext = """
== IP ==
* [[Special:Diff/111/222|diff]]
* 处理：封禁3个月。--~~~~
"""
        reports = parse_entries(wikitext, "test")
        self.assertEqual(reports[0].diff_ids, [222])


if __name__ == "__main__":
    unittest.main()
