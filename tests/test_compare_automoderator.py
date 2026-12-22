from __future__ import annotations

import unittest

import numpy as np

from tools.compare_automoderator import _language_from_url, _metrics


class CompareAutomoderatorTests(unittest.TestCase):
    def test_language_from_url(self) -> None:
        self.assertEqual(
            _language_from_url("https://zh.wikipedia.org/w/api.php"), "zh"
        )

    def test_metrics(self) -> None:
        labels = np.asarray([1, 1, 0, 0])
        scores = np.asarray([0.99, 0.2, 0.4, 0.1])
        result = _metrics(scores, labels, 0.9)
        self.assertEqual(result["tp"], 1.0)
        self.assertEqual(result["fp"], 0.0)
        self.assertEqual(result["fn"], 1.0)
        self.assertEqual(result["tn"], 2.0)
        self.assertAlmostEqual(result["precision"], 1.0)
        self.assertAlmostEqual(result["recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
