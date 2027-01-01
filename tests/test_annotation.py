from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from vandalbot.annotation import AnnotationStore, load_queue
from tools.annotate import AnnotationApp


class AnnotationTests(unittest.TestCase):
    def test_payload_script_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AnnotationStore(Path(tmp) / "labels.sqlite3")
            app = AnnotationApp(
                [
                    {
                        "revid": 1,
                        "title": "臺灣",
                        "added": "漢字",
                        "removed": "汉字",
                        "comment": "数据",
                        "source": "test",
                    }
                ],
                store,
            )
            traditional = app.payload(app.items[0], "traditional")
            simplified = app.payload(app.items[0], "simplified")
            original = app.payload(app.items[0], "original")
            self.assertEqual(traditional["title"], "臺灣")
            self.assertEqual(traditional["added"], "漢字")
            self.assertEqual(traditional["removed"], "漢字")
            self.assertEqual(traditional["comment"], "數據")
            self.assertEqual(simplified["title"], "台湾")
            self.assertEqual(simplified["added"], "汉字")
            self.assertEqual(simplified["removed"], "汉字")
            self.assertEqual(simplified["comment"], "数据")
            self.assertEqual(original["added"], "漢字")
            store.close()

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

    def test_missing_queue_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_queue(Path(tmp) / "missing.jsonl"), [])

    def test_annotator_reloads_new_review_items(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review_queue.jsonl"
            path.write_text(
                json.dumps({"revid": 1, "title": "One", "added": "a"}) + "\n",
                encoding="utf-8",
            )
            store = AnnotationStore(Path(tmp) / "labels.sqlite3")
            app = AnnotationApp(load_queue(path), store, source=path)
            self.assertEqual([item["revid"] for item in app.items], [1])
            with path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"revid": 2, "title": "Two", "added": "b"}) + "\n"
                )
            app.reload_if_changed()
            self.assertEqual([item["revid"] for item in app.items], [1, 2])
            store.close()


if __name__ == "__main__":
    unittest.main()
