"""Tests for the IndicQA -> rageval adapter (no network access)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rageval.indicqa import convert_payload, write_dataset  # noqa: E402
from rageval.retrieval import load_qrels  # noqa: E402

PAYLOAD = {
    "version": 1.0,
    "data": [
        {
            "title": "भारतीय रेलवे",
            "paragraphs": [
                {
                    "context": "भारतीय रेलवे एशिया का सबसे बड़ा रेल नेटवर्क है।",
                    "qas": [
                        {
                            "id": "q1",
                            "question": "एशिया का सबसे बड़ा रेल नेटवर्क कौन सा है?",
                            "answers": [{"text": "भारतीय रेलवे", "answer_start": 0}],
                            "is_impossible": False,
                        },
                        {
                            "id": "q2",
                            "question": "रेलवे का मुख्यालय कहाँ है?",
                            "answers": [],
                            "is_impossible": True,
                        },
                    ],
                },
                {
                    # identical text: must be collapsed, not duplicated
                    "context": "भारतीय रेलवे एशिया का सबसे बड़ा रेल नेटवर्क है।",
                    "qas": [
                        {
                            "id": "q3",
                            "question": "भारत में रेल कब शुरू हुई?",
                            "answers": [{"text": "1853", "answer_start": 0}],
                            "is_impossible": False,
                        }
                    ],
                },
            ],
        }
    ],
}

MR_PAYLOAD = {
    "version": 1.0,
    "data": [
        {
            "title": "मराठी",
            "paragraphs": [
                {
                    "context": "मराठी ही महाराष्ट्राची अधिकृत भाषा आहे.",
                    "qas": [
                        {
                            "id": "q4",
                            "question": "महाराष्ट्राची अधिकृत भाषा कोणती?",
                            "answers": [{"text": "मराठी", "answer_start": 0}],
                            "is_impossible": False,
                        },
                        {
                            # answer is not a span of this context -> dropped
                            "id": "q5",
                            "question": "राजधानी कोणती?",
                            "answers": [{"text": "मुंबई", "answer_start": 0}],
                            "is_impossible": False,
                        },
                    ],
                }
            ],
        }
    ],
}


class ConvertTests(unittest.TestCase):
    def test_documents_are_deduplicated_and_numbered(self) -> None:
        documents, _ = convert_payload(PAYLOAD, "hi")
        # the second paragraph repeats the first verbatim, so it is collapsed
        self.assertEqual([d["id"] for d in documents], ["indicqa-hi-000"])
        self.assertEqual(documents[0]["lang"], "hi")
        self.assertEqual(documents[0]["title"], "भारतीय रेलवे")

    def test_unanswerable_and_off_span_questions_are_dropped(self) -> None:
        _, qrels = convert_payload(PAYLOAD, "hi")
        ids = [row["id"] for row in qrels]
        self.assertEqual(ids, ["indicqa-hi-q000"])
        self.assertEqual(qrels[0]["relevant_doc_ids"], ["indicqa-hi-000"])
        self.assertEqual(qrels[0]["answer"], "भारतीय रेलवे")

    def test_limit_caps_questions_per_language(self) -> None:
        _, qrels = convert_payload(PAYLOAD, "hi", limit=1)
        self.assertEqual(len(qrels), 1)

    def test_limit_zero_is_treated_as_no_limit(self) -> None:
        # the CLI maps --limit 0 to None before calling convert_payload
        _, qrels = convert_payload(PAYLOAD, "hi", limit=None)
        self.assertEqual(len(qrels), 1)

    def test_empty_payload_returns_nothing(self) -> None:
        self.assertEqual(convert_payload({"data": []}, "mr"), ([], []))

    def test_marathi_payload_uses_its_own_language_tag(self) -> None:
        documents, qrels = convert_payload(MR_PAYLOAD, "mr")
        self.assertEqual(documents[0]["lang"], "mr")
        self.assertEqual([row["id"] for row in qrels], ["indicqa-mr-q000"])
        self.assertEqual(qrels[0]["answer"], "मराठी")


class WriteTests(unittest.TestCase):
    def test_written_corpus_round_trips_through_loaders(self) -> None:
        documents, qrels = convert_payload(PAYLOAD, "hi")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "indicqa"
            write_dataset(out, documents, qrels)

            files = sorted(p.name for p in (out / "documents").glob("*.txt"))
            self.assertEqual(files, ["indicqa-hi-000.txt"])
            header = (out / "documents" / "indicqa-hi-000.txt").read_text(encoding="utf-8")
            self.assertTrue(header.startswith("---\nid: indicqa-hi-000\n"))

            loaded = load_qrels(str(out / "qa.jsonl"))
            self.assertEqual([q.query_id for q in loaded], ["indicqa-hi-q000"])
            self.assertEqual(loaded[0].relevant_doc_ids, ("indicqa-hi-000",))

            source = (out / "SOURCE.md").read_text(encoding="utf-8")
            self.assertIn("CC BY 4.0", source)
            self.assertIn("ai4bharat/IndicQA", source)

    def test_qrels_file_is_one_json_object_per_line(self) -> None:
        documents, qrels = convert_payload(PAYLOAD, "hi")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "indicqa"
            write_dataset(out, documents, qrels)
            lines = (out / "qa.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), len(qrels))
            for line in lines:
                self.assertIsInstance(json.loads(line), dict)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
