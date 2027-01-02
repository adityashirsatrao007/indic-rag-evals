"""The browser demo must rank exactly like the Python retriever."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rageval.chunking import iter_chunks, load_documents  # noqa: E402
from rageval.retrieval import Retriever, load_qrels  # noqa: E402

DATA = REPO / "docs" / "data.json"
STRATEGIES = ("bm25", "char-gram")
SCRIPT = """
const { Searcher } = require(process.argv[1]);
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
const data = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8"));
const searcher = new Searcher(data);
console.log(JSON.stringify(input.queries.map((q) => input.strategies.map(
  (s) => searcher.search(s, q).map((hit) => data.docs[hit.doc].id)))));
"""


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.documents = load_documents(str(REPO / "data" / "indicqa" / "documents"))
        cls.queries = load_qrels(str(REPO / "data" / "indicqa" / "qa.jsonl"))
        cls.data = json.loads(DATA.read_text(encoding="utf-8"))

    def test_demo_data_matches_the_committed_corpus(self) -> None:
        ids = [doc.doc_id for doc in self.documents]
        self.assertEqual([doc["id"] for doc in self.data["docs"]], ids)
        self.assertEqual(
            [[ids[doc], text] for doc, text in self.data["chunks"]],
            [[chunk.doc_id, chunk.text] for chunk in iter_chunks(self.documents)],
        )
        self.assertEqual(
            [[q[0], ids[q[2]]] for q in self.data["questions"]],
            [[q.question, q.relevant_doc_ids[0]] for q in self.queries],
        )

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_javascript_ranks_like_python(self) -> None:
        # every 10th question, from both languages
        queries = [query.question for query in self.queries[::10]]
        proc = subprocess.run(
            ["node", "-e", SCRIPT, str(REPO / "docs" / "search.js"), str(DATA)],
            input=json.dumps({"queries": queries, "strategies": STRATEGIES}),
            capture_output=True,
            encoding="utf-8",
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        retriever = Retriever(self.documents)
        expected = [
            [
                [hit.doc_id for hit in retriever.search(query, strategy=strategy)]
                for strategy in STRATEGIES
            ]
            for query in queries
        ]
        self.assertEqual(json.loads(proc.stdout), expected)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
