"""Tests for retrieval metrics (Recall@k, MRR) and answer metrics (F1, EM)."""

from __future__ import annotations

import sys
import unicodedata
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rageval.metrics import (  # noqa: E402
    contains_answer,
    dcg_at_k,
    exact_match,
    evaluate_rankings,
    mean,
    mrr,
    ndcg_at_k,
    normalize,
    recall_at_k,
    reciprocal_rank,
    token_f1,
)


class ContainsAnswerTests(unittest.TestCase):
    def test_short_span_inside_a_sentence(self) -> None:
        self.assertEqual(contains_answer("रेल 1853 में शुरू हुई।", "1853"), 1.0)

    def test_partial_words_do_not_count(self) -> None:
        self.assertEqual(contains_answer("सन 18530 में", "1853"), 0.0)
        self.assertEqual(contains_answer("रामपुर में", "राम"), 0.0)

    def test_empty_answer_or_prediction(self) -> None:
        self.assertEqual(contains_answer("कुछ", "।"), 0.0)
        self.assertEqual(contains_answer("", "राम"), 0.0)


class NormalizationTests(unittest.TestCase):
    def test_danda_and_punctuation_are_dropped(self) -> None:
        self.assertEqual(normalize("क्यूआर कोड स्कैन करके भुगतान।"), "क्यूआर कोड स्कैन करके भुगतान")

    def test_case_and_whitespace_collapse(self) -> None:
        self.assertEqual(normalize("  UPI\tvia\nQR  code "), "upi via qr code")

    def test_devanagari_matras_survive(self) -> None:
        self.assertEqual(normalize("मराठी भाषा"), "मराठी भाषा")

    def test_commas_inside_numbers_become_spaces(self) -> None:
        self.assertEqual(normalize("10,372 करोड़ रुपये"), "10 372 करोड़ रुपये")

    def test_empty_string_stays_empty(self) -> None:
        self.assertEqual(normalize("।।।   !!!"), "")


class TokenF1Tests(unittest.TestCase):
    def test_identical_text_scores_one(self) -> None:
        text = "सोलापूर चादरी के लिए प्रसिद्ध आहे।"
        self.assertEqual(token_f1(text, text), 1.0)

    def test_punctuation_and_case_differences_still_score_one(self) -> None:
        self.assertEqual(token_f1("यूपीआई कैसे काम करता है?", "यूपीआई कैसे काम करता है।"), 1.0)
        self.assertEqual(token_f1("UPI भुगतान", "upi भुगतान"), 1.0)

    def test_partial_overlap_f1_is_hand_computed(self) -> None:
        # 2 shared tokens out of 5 predicted and 5 gold -> P = R = 0.4 -> F1
        score = token_f1("मानसून जून में आता है", "मानसून सितंबर तक चलता है")
        self.assertAlmostEqual(score, 0.4)

    def test_disjoint_texts_score_zero(self) -> None:
        self.assertEqual(token_f1("सोलापूर जिल्हा", "भारत में मानसून"), 0.0)

    def test_empty_side_scores_zero(self) -> None:
        self.assertEqual(token_f1("", "कुछ भी नहीं"), 0.0)
        self.assertEqual(token_f1("कुछ भी नहीं", ""), 0.0)


class ExactMatchTests(unittest.TestCase):
    def test_match_after_normalisation(self) -> None:
        self.assertEqual(exact_match("  उत्तर:  मराठी. ", "उत्तर मराठी"), 1.0)
        # decomposed (NFD) input must still match its composed gold form --
        # the same NFC folding the retrieval tokenizer applies
        composed = chr(0x0958) + "मल"  # क़मल, क़ has a canonical decomposition
        decomposed = unicodedata.normalize("NFD", composed)
        self.assertNotEqual(decomposed, composed)
        self.assertEqual(exact_match(decomposed, composed), 1.0)

    def test_mismatch(self) -> None:
        self.assertEqual(exact_match("देवनागरी", "लैटिन"), 0.0)

    def test_extra_token_breaks_match(self) -> None:
        self.assertEqual(exact_match("जून से सितंबर", "जून"), 0.0)


class RecallTests(unittest.TestCase):
    def test_relevant_document_at_rank_one(self) -> None:
        self.assertEqual(recall_at_k(["a", "b", "c"], ["a"], 1), 1.0)
        self.assertEqual(recall_at_k(["b", "c", "a"], ["a"], 1), 0.0)
        self.assertEqual(recall_at_k(["b", "c", "a"], ["a"], 3), 1.0)

    def test_two_relevant_documents_half_found(self) -> None:
        self.assertEqual(recall_at_k(["a", "x", "y"], ["a", "b"], 3), 0.5)
        self.assertEqual(recall_at_k(["a", "b", "y"], ["a", "b"], 3), 1.0)

    def test_ranking_shorter_than_k(self) -> None:
        self.assertEqual(recall_at_k(["b"], ["a"], 5), 0.0)

    def test_duplicate_relevant_ids_are_counted_once(self) -> None:
        self.assertEqual(recall_at_k(["a"], ["a", "a"], 1), 1.0)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            recall_at_k(["a"], [], 1)
        with self.assertRaises(ValueError):
            recall_at_k(["a"], ["a"], 0)


class ReciprocalRankTests(unittest.TestCase):
    def test_first_position(self) -> None:
        self.assertEqual(reciprocal_rank(["a", "b"], ["a"]), 1.0)

    def test_second_position(self) -> None:
        self.assertEqual(reciprocal_rank(["b", "a", "c"], ["a"]), 0.5)

    def test_absent_document_is_zero(self) -> None:
        self.assertEqual(reciprocal_rank(["b", "c"], ["a"]), 0.0)

    def test_uses_first_relevant_hit(self) -> None:
        self.assertEqual(reciprocal_rank(["a", "b"], ["a", "b"]), 1.0)

    def test_mrr_averages_over_queries(self) -> None:
        value = mrr([["a", "b"], ["x", "y", "z"], ["b", "a"]], [["b"], ["z"], ["a"]])
        # hits land at rank 2, rank 3 and rank 2 respectively
        self.assertAlmostEqual(value, (0.5 + 1 / 3 + 0.5) / 3)

    def test_mrr_rejects_mismatched_batches(self) -> None:
        with self.assertRaises(ValueError):
            mrr([["a"]], [["a"], ["b"]])


class AggregationTests(unittest.TestCase):
    def test_mean_of_empty_is_zero(self) -> None:
        self.assertEqual(mean([]), 0.0)

    def test_evaluate_rankings_without_predictions(self) -> None:
        result = evaluate_rankings(
            "bm25",
            [["a", "b"], ["x", "a"]],
            [["a"], ["a"]],
            query_ids=["q1", "q2"],
        )
        self.assertEqual(result.n_queries, 2)
        self.assertEqual(result.recall[1], 0.5)
        self.assertEqual(result.recall[5], 1.0)
        self.assertAlmostEqual(result.mrr, 0.75)
        self.assertIsNone(result.token_f1)
        self.assertIsNone(result.exact_match)
        row = result.row((1, 3, 5))
        self.assertEqual(row["strategy"], "bm25")
        self.assertEqual(row["token_f1"], "")
        self.assertEqual(row["n_queries"], 2)

    def test_evaluate_rankings_with_predictions(self) -> None:
        result = evaluate_rankings(
            "hybrid",
            [["a"]],
            [["a"]],
            predictions=["मानसून जून में"],
            gold_answers=["मानसून जून में आता है"],
            query_ids=["q1"],
        )
        self.assertIsNotNone(result.token_f1)
        # 3 predicted tokens all inside 5 gold tokens -> P=1, R=0.6, F1=0.75
        self.assertAlmostEqual(result.token_f1, 0.75)
        self.assertEqual(result.exact_match, 0.0)
        self.assertEqual(result.per_query[0].query_id, "q1")
        self.assertEqual(result.per_query[0].ranked_doc_ids, ("a",))

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_rankings("bm25", [["a"]], [["a"], ["b"]])
        # a misaligned query_ids list would otherwise be zipped away silently
        with self.assertRaises(ValueError):
            evaluate_rankings("bm25", [["a"]], [["a"]], query_ids=["q1", "q2"])

    def test_prediction_alignment_is_checked(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_rankings(
                "bm25",
                [["a"]],
                [["a"]],
                predictions=[],
                gold_answers=["x"],
            )
        # one side only: the answer metrics would be dropped without a word
        with self.assertRaises(ValueError):
            evaluate_rankings("bm25", [["a"]], [["a"]], predictions=["x"])


class NdcgTests(unittest.TestCase):
    def test_hit_at_rank_one_scores_one(self) -> None:
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], ["a"], 5), 1.0)

    def test_hit_at_rank_two_is_discounted(self) -> None:
        # DCG = 1/log2(3); ideal DCG = 1 -> ratio = 1/log2(3)
        self.assertAlmostEqual(ndcg_at_k(["b", "a"], ["a"], 5), 1 / 1.584962500721156)

    def test_two_gold_documents_use_two_position_ideal(self) -> None:
        value = ndcg_at_k(["a", "x", "b"], ["a", "b"], 3)
        ideal = 1.0 + 1 / 1.584962500721156
        self.assertAlmostEqual(value, (1.0 + 1 / 2.0) / ideal)

    def test_absent_document_is_zero(self) -> None:
        self.assertEqual(ndcg_at_k(["b", "c"], ["a"], 5), 0.0)

    def test_k_truncates_the_ranking(self) -> None:
        self.assertEqual(ndcg_at_k(["x", "a"], ["a"], 1), 0.0)

    def test_empty_relevance_raises(self) -> None:
        with self.assertRaises(ValueError):
            ndcg_at_k(["a"], [], 5)

    def test_non_positive_k_raises(self) -> None:
        with self.assertRaises(ValueError):
            ndcg_at_k(["a"], ["a"], 0)

    def test_dcg_matches_manual_sum(self) -> None:
        expected = 1.0 + 1 / 1.584962500721156
        self.assertAlmostEqual(dcg_at_k(["a", "b"], ["a", "b"], 2), expected)

    def test_aggregate_row_includes_ndcg(self) -> None:
        result = evaluate_rankings("bm25", [["a", "b"], ["x", "a"]], [["a"], ["a"]])
        self.assertAlmostEqual(result.ndcg[1], 0.5)
        self.assertIn("ndcg@5", result.row((1, 3, 5)))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
