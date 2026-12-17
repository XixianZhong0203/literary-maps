"""JSON and plain-text ingestion."""
import json
import tempfile
import unittest
from pathlib import Path

from atlas import ingest


class JsonIngestTests(unittest.TestCase):
    def _load(self, items, book="alice"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.json"
            path.write_text(json.dumps(items), encoding="utf-8")
            return ingest.load_json_paragraphs(str(path), book)

    def test_ids_are_prefixed_and_paragraphs_counted(self):
        records = self._load([
            {"chapter": "Chapter 1", "text": "Alice sat."},
            {"chapter": "Chapter 1", "text": "She yawned."},
        ])
        self.assertEqual([r["id"] for r in records], ["alice-0001", "alice-0002"])
        self.assertEqual([r["paragraph"] for r in records], [1, 2])

    def test_supplied_paragraph_number_is_kept(self):
        records = self._load([{"chapter": "Chapter 1", "paragraph": 7, "text": "Alice sat."}])
        self.assertEqual(records[0]["paragraph"], 7)

    def test_empty_records_are_dropped(self):
        records = self._load([{"chapter": "Chapter 1", "text": "   "}])
        self.assertEqual(records, [])


class OrwellIngestTests(unittest.TestCase):
    def _load(self, body):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.txt"
            path.write_text(body, encoding="utf-8")
            return ingest.load_orwell_txt(str(path))

    def test_parts_and_chapters_are_labelled(self):
        records = self._load(
            "PART ONE\n\nChapter 1\n\nWinston watched the telescreen.\n\n"
            "Julia hurried away.\n"
        )
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["chapter"], "PART ONE · Chapter 1")
        self.assertEqual(records[0]["part"], "PART ONE")

    def test_text_before_the_first_chapter_is_dropped(self):
        records = self._load("Front matter here.\n\nChapter 1\n\nBody text.\n")
        self.assertEqual([r["text"] for r in records], ["Body text."])

    def test_appendix_stops_the_parse(self):
        records = self._load(
            "Chapter 1\n\nBody text.\n\nThe Principles of Newspeak\n\nAppendix text.\n"
        )
        self.assertEqual([r["text"] for r in records], ["Body text."])


if __name__ == "__main__":
    unittest.main()
