"""Dense strategies, tested with a fake encoder so no model is downloaded."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rageval.chunking import Document  # noqa: E402
from rageval.retrieval import (  # noqa: E402
    MissingDependencyError,
    Retriever,
    Strategy,
    prompt_prefixes,
)

DOCS = [
    Document("rain", "rain", "hi", "मानसून की बारिश जून में आती है।"),
    Document("pay", "pay", "hi", "यूपीआई से भुगतान तुरंत होता है।"),
]


class _Rows(list):
    """Just enough of a matrix for ``rows @ vector``."""

    def __matmul__(self, vector):
        return [sum(a * b for a, b in zip(row, vector)) for row in self]


class FakeEncoder:
    """Maps text to a (rain, payment) direction, across scripts."""

    def __init__(self) -> None:
        self.passages = 0

    @staticmethod
    def _vector(text: str) -> list[float]:
        return [
            float(any(w in text for w in ("बारिश", "barish"))),
            float(any(w in text for w in ("भुगतान", "bhugtan"))),
        ]

    def encode_passages(self, texts):
        self.passages += len(texts)
        return _Rows(self._vector(t) for t in texts)

    def encode_queries(self, texts):
        return _Rows(self._vector(t) for t in texts)


class DenseStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.encoder = FakeEncoder()
        self.retriever = Retriever(DOCS, dense_encoder=self.encoder)

    def _top(self, query: str, strategy: str) -> list[str]:
        return [h.doc_id for h in self.retriever.search(query, strategy=strategy)]

    def test_dense_finds_what_lexical_search_cannot(self) -> None:
        self.assertEqual(self._top("barish kab", "char-gram"), [])
        self.assertEqual(self._top("barish kab", "dense"), ["rain"])

    def test_fused_strategies_keep_the_dense_hit(self) -> None:
        for strategy in ("char-gram+dense", "hybrid+dense"):
            self.assertEqual(self._top("bhugtan kaise", strategy), ["pay"])

    def test_corpus_is_embedded_once_across_strategies(self) -> None:
        for strategy in Strategy:
            self._top("barish", strategy.value)
        self.assertEqual(self.encoder.passages, len(self.retriever.chunks))

    def test_component_lists(self) -> None:
        self.assertEqual(Strategy.parse("dense").components, ("dense",))
        self.assertEqual(
            Strategy.parse("char-gram+dense").components, ("char-gram", "dense")
        )
        self.assertFalse(Strategy.HYBRID.uses_dense)
        self.assertTrue(Strategy.HYBRID_DENSE.uses_dense)

    def test_dense_without_an_encoder_explains_itself(self) -> None:
        with self.assertRaises(MissingDependencyError):
            Retriever(DOCS).search("x", strategy="dense")


class SharedIndexTests(unittest.TestCase):
    def test_switching_strategy_matches_a_dedicated_retriever(self) -> None:
        shared = Retriever(DOCS)
        for query in ("मानसून कब", "भुगतान कैसे", "मानसून कब"):
            for strategy in ("bm25", "char-gram", "hybrid"):
                own = Retriever(DOCS, strategy=strategy).search(query)
                self.assertEqual(shared.search(query, strategy=strategy), own)


class PromptPrefixTests(unittest.TestCase):
    def test_e5_models_get_their_prefixes(self) -> None:
        self.assertEqual(
            prompt_prefixes("intfloat/multilingual-e5-small"), ("query: ", "passage: ")
        )

    def test_other_models_do_not(self) -> None:
        for name in ("BAAI/bge-m3", "intfloat/e5-mistral-7b-instruct"):
            self.assertEqual(prompt_prefixes(name), ("", ""))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
