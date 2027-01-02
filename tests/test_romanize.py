"""Tests for the rule-based Devanagari to Latin conversion."""

from __future__ import annotations

import sys
import unicodedata
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rageval.romanize import romanize  # noqa: E402


class RomanizeTests(unittest.TestCase):
    def test_final_and_medial_a_are_dropped(self) -> None:
        self.assertEqual(romanize("भारत"), "bhaarat")
        self.assertEqual(romanize("समझना"), "samajhnaa")
        self.assertEqual(romanize("करता"), "kartaa")

    def test_single_consonant_word_keeps_its_vowel(self) -> None:
        self.assertEqual(romanize("न"), "na")

    def test_conjuncts(self) -> None:
        self.assertEqual(romanize("क्या"), "kyaa")
        self.assertEqual(romanize("प्रसिद्ध"), "prasiddh")

    def test_nukta_in_either_unicode_form(self) -> None:
        for form in ("NFC", "NFD"):
            self.assertEqual(romanize(unicodedata.normalize(form, "ज़मीन")), "zameen")
        self.assertEqual(romanize("लड़का"), "larkaa")

    def test_nasal_marks(self) -> None:
        self.assertEqual(romanize("हिंदी में"), "hindee men")

    def test_digits_punctuation_and_latin_text(self) -> None:
        self.assertEqual(romanize("UPI १९४७ में।"), "UPI 1947 men.")

    def test_no_devanagari_letters_survive_the_indicqa_questions(self) -> None:
        path = SRC.parent / "data" / "indicqa" / "qa.jsonl"
        import json

        with path.open(encoding="utf-8") as handle:
            for line in handle:
                converted = romanize(json.loads(line)["question"])
                left = [c for c in converted if "\u0900" <= c <= "\u097f"]
                self.assertEqual(left, [], converted)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
