"""Build ``docs/data.json`` for the browser demo from an evaluation run.

    PYTHONPATH=src python3 scripts/build_demo.py --rankings results/full/rankings.jsonl

The page computes word and character search live. Embedding results cannot run
in the page, so they are copied from the recorded rankings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rageval.chunking import iter_chunks, load_documents
from rageval.retrieval import load_qrels

ROOT = Path(__file__).resolve().parents[1]
RECORDED = ("dense", "char-gram+dense")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", default=ROOT / "data" / "indicqa" / "documents")
    parser.add_argument("--qrels", default=ROOT / "data" / "indicqa" / "qa.jsonl")
    parser.add_argument("--rankings", required=True, help="rankings.jsonl of a run")
    parser.add_argument("--out", default=ROOT / "docs" / "data.json")
    args = parser.parse_args()

    documents = load_documents(str(args.docs))
    number = {doc.doc_id: i for i, doc in enumerate(documents)}
    with open(args.rankings, encoding="utf-8") as handle:
        runs = {row["id"]: row["rankings"] for row in map(json.loads, handle)}

    questions = []
    for query in load_qrels(str(args.qrels)):
        recorded = {
            name: [number[doc_id] for doc_id in runs[query.query_id][name]]
            for name in RECORDED
        }
        gold = number[query.relevant_doc_ids[0]]
        questions.append([query.question, query.answer, gold, recorded])

    data = {
        "docs": [{"id": doc.doc_id, "lang": doc.lang} for doc in documents],
        "chunks": [[number[c.doc_id], c.text] for c in iter_chunks(documents)],
        "questions": questions,
    }
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(text.encode('utf-8')) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
