"""Rule-based Devanagari to Latin conversion, for a script-mismatch stress test.

Many people type Hindi and Marathi in Latin letters ("UPI kaise kaam karta
hai").  IndicQA has no such questions, so this module converts its Devanagari
questions with fixed rules to measure what each retriever loses.

The output is synthetic.  It follows common informal spelling (no diacritics,
unpronounced ``a`` dropped) but real users spell the same word many ways, so
treat scores on it as a stress test, not as Hinglish accuracy.
"""

from __future__ import annotations

import unicodedata

__all__ = ["romanize"]

_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e", "ऎ": "e", "ऒ": "o",
}
_SIGNS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri", "े": "e",
    "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e", "ॆ": "e", "ॊ": "o",
}
_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh",
    "ज": "j", "झ": "jh", "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh",
    "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p",
    "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l",
    "ळ": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
# Consonants whose sound changes with a nukta (U+093C).
_NUKTA = {"क": "q", "ज": "z", "फ": "f", "ड": "r", "ढ": "rh"}
_MARKS = {"ं": "n", "ँ": "n", "ः": "h"}
_VIRAMA = "्"
_NUKTA_SIGN = "़"


def _word(units: list[tuple[str, str | None]]) -> str:
    """Join ``(consonant, vowel)`` units; ``None`` is an unwritten ``a``."""
    vowels = [vowel for _, vowel in units]
    last = len(units) - 1
    for i in range(last, 0, -1):
        if vowels[i] is not None or not units[i][0]:
            continue
        # Dropped at the end of a word, and between two voiced syllables.
        next_has_vowel = i < last and vowels[i + 1] != ""
        if i == last or (vowels[i - 1] != "" and next_has_vowel):
            vowels[i] = ""
    return "".join(
        consonant + ("a" if vowel is None else vowel)
        for (consonant, _), vowel in zip(units, vowels)
    )


def romanize(text: str) -> str:
    """Convert the Devanagari in *text*; everything else passes through.

    >>> romanize("भारत की राजधानी क्या है?")
    'bhaarat kee raajadhaanee kyaa hai?'
    """
    # NFD splits precomposed nukta letters into a base letter and the sign.
    chars = unicodedata.normalize("NFD", text)
    out: list[str] = []
    units: list[tuple[str, str | None]] = []

    def flush() -> None:
        if units:
            out.append(_word(units))
            units.clear()

    for char in chars:
        if char in _CONSONANTS:
            units.append((_CONSONANTS[char], None))
            previous = char
        elif char == _NUKTA_SIGN and units:
            units[-1] = (_NUKTA.get(previous, units[-1][0]), units[-1][1])
        elif char in _SIGNS and units:
            units[-1] = (units[-1][0], _SIGNS[char])
        elif char == _VIRAMA and units:
            units[-1] = (units[-1][0], "")
        elif char in _MARKS and units:
            consonant, vowel = units[-1]
            units[-1] = (consonant, ("a" if vowel is None else vowel) + _MARKS[char])
        elif char in _VOWELS:
            units.append(("", _VOWELS[char]))
        else:
            flush()
            if "०" <= char <= "९":
                out.append(str(ord(char) - ord("०")))
            elif char in "।॥":
                out.append(".")
            elif char not in "\u200c\u200d":
                out.append(char)
    flush()
    return "".join(out)
