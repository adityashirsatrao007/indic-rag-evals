"""The published IndicQA scores must match what the code produces."""

from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rageval.chunking import load_documents  # noqa: E402
from rageval.metrics import evaluate_rankings  # noqa: E402
from rageval.retrieval import Retriever, load_qrels  # noqa: E402

LEXICAL = ("bm25", "char-gram", "hybrid")


class PublishedResultsTests(unittest.TestCase):
    def test_lexical_scores_on_all_of_indicqa(self) -> None:
        documents = load_documents(str(REPO / "data" / "indicqa" / "documents"))
        queries = load_qrels(str(REPO / "data" / "indicqa" / "qa.jsonl"))
        retriever = Retriever(documents)
        rankings = {name: [] for name in LEXICAL}
        for query in queries:
            for name in LEXICAL:
                hits = retriever.search(query.question, strategy=name)
                rankings[name].append([hit.doc_id for hit in hits])

        reports = sorted((REPO / "reports").glob("*/metrics.csv"))
        self.assertTrue(reports)
        for report in reports:
            with report.open(encoding="utf-8", newline="") as handle:
                published = {row["strategy"]: row for row in csv.DictReader(handle)}
            for name in LEXICAL:
                row = evaluate_rankings(
                    name, rankings[name], [q.relevant_doc_ids for q in queries]
                ).row()
                for column in ("recall@1", "recall@5", "ndcg@5", "mrr", "n_queries"):
                    self.assertEqual(
                        float(published[name][column]), float(row[column]),
                        f"{report.parent.name} {name} {column}",
                    )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
