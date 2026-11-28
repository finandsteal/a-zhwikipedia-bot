from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from vandalbot.annotation import AnnotationStore, load_queue


class AnnotationTests(unittest.TestCase):
    def test_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "labels.sqlite3"
            store = AnnotationStore(db)
            store.upsert(1, "bad", note="vandalism")
            store.upsert(2, "good")
            store.upsert(3, "skip")
            labels = store.labels()
            self.assertEqual(labels[1]["label"], "bad")
            self.assertEqual(labels[1]["note"], "vandalism")
            stats = store.stats(10)
            self.assertEqual((stats["done"], stats["bad"], stats["good"], stats["skip"]), (3, 1, 1, 1))
            store.delete(2)
            self.assertNotIn(2, store.labels())
            out = Path(tmp) / "out.jsonl"
            self.assertEqual(store.export(out), 2)
            exported = [json.loads(line) for line in out.read_text(encoding="utf-8").split("\n") if line.strip()]
            self.assertEqual({row["revid"] for row in exported}, {1, 3})
            store.close()

    def test_load_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.jsonl"
            path.write_text(
                json.dumps({
                    "revid": 10,
                    "title": "Test",
                    "user": "u",
                    "timestamp": "2026-11-14T00:00:00Z",
                    "comment": "c",
                    "added": "hello [[link|world]]",
                    "removed": "bye",
                    "added_chars": 20,
                    "removed_chars": 3,
                    "parentid": 9,
                    "source": "test",
                }, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            items = load_queue(path)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["revid"], 10)
            self.assertIn("world", items[0]["added"])
            self.assertIn("diff=10", items[0]["url"])


if __name__ == "__main__":
    unittest.main()
