"""Command line interface: ``evaluate`` and ``search`` subcommands.

Run as ``python3 -m rageval ...`` from the repository root (or anywhere, with
``PYTHONPATH=src``).  Everything is offline; the metrics a run reports are
deterministic (only the report's "generated" timestamp varies between runs).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from .chunking import Document, load_documents
from .generation import GENERATORS, generate_answer
from .indicqa import LANGUAGES, fetch_indicqa
from .metrics import StrategyMetrics, evaluate_rankings
from .retrieval import (
    DenseEncoder,
    MissingDependencyError,
    Retriever,
    Strategy,
    iter_document_languages,
    load_qrels,
)
from .romanize import romanize
from .stats import cluster_bootstrap, paired_difference

__all__ = ["main"]

DEFAULT_STRATEGIES = (Strategy.BM25, Strategy.CHAR_GRAM, Strategy.HYBRID)
DEFAULT_K_VALUES = (1, 3, 5)
CSV_FIELDS = (
    "strategy",
    "recall@1",
    "recall@3",
    "recall@5",
    "ndcg@1",
    "ndcg@3",
    "ndcg@5",
    "mrr",
    "token_f1",
    "exact_match",
    "answer_contained",
    "n_queries",
)
COMPARISON_FIELDS = (
    "language",
    "n_queries",
    "strategy",
    "metric",
    "mean",
    "ci_low",
    "ci_high",
    "baseline",
    "difference",
    "difference_low",
    "difference_high",
)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Render a GitHub-flavoured markdown table with aligned cells."""
    widths = [len(h) for h in headers]
    body: list[list[str]] = []
    for row in rows:
        cells = ["" if cell is None else str(cell) for cell in row]
        body.append(cells)
        for i, cell in enumerate(cells):
            widths[i] = max(widths[i], len(cell))
    def fmt(cells: Sequence[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"
    lines = [fmt(list(headers)), "| " + " | ".join("-" * w for w in widths) + " |"]
    lines.extend(fmt(row) for row in body)
    return "\n".join(lines)


def _parse_strategies(values: Sequence[str] | None) -> list[Strategy]:
    if not values:
        return list(DEFAULT_STRATEGIES)
    parsed: list[Strategy] = []
    for raw in values:
        for item in str(raw).split(","):
            if item.strip():
                parsed.append(Strategy.parse(item))
    if not parsed:
        raise ValueError(
            "no strategy given (choose from "
            + ", ".join(s.value for s in Strategy)
            + ")"
        )
    return list(dict.fromkeys(parsed))  # de-duplicate, keep order


def _summaries(results: Sequence[StrategyMetrics]) -> tuple[list[str], list[list[object]]]:
    headers = [
        "strategy",
        "recall@1",
        "recall@3",
        "recall@5",
        "ndcg@1",
        "ndcg@3",
        "ndcg@5",
        "mrr",
        "token_f1",
        "exact_match",
        "answer_contained",
    ]
    rows: list[list[object]] = []
    for result in results:
        row = result.row(DEFAULT_K_VALUES)
        rows.append([row.get(header, "") for header in headers])
    return headers, rows


def _comparisons(
    results: Sequence[StrategyMetrics], documents: Sequence[Document]
) -> list[dict[str, object]]:
    """Recall@1 and MRR with 95% intervals, overall and per language.

    Every strategy is also compared with the first one.  Languages come from
    the gold document, so a mixed corpus needs no extra labels.
    """
    lang_of = {doc.doc_id: doc.lang for doc in documents}
    baseline = results[0]
    # Questions sharing a gold document are resampled together (see stats.py).
    clusters = [item.relevant_doc_ids for item in baseline.per_query]
    langs = [lang_of.get(ids[0], "") for ids in clusters]
    groups = [("all", list(range(len(langs))))]
    if len(set(langs)) > 1:
        groups += [
            (lang or "unknown", [i for i, value in enumerate(langs) if value == lang])
            for lang in sorted(set(langs))
        ]

    metrics = {
        "recall@1": lambda item: item.recall[1],
        "mrr": lambda item: item.rr,
    }
    rows: list[dict[str, object]] = []
    for lang, positions in groups:
        group_clusters = [clusters[i] for i in positions]
        for metric, read in metrics.items():
            reference = [read(baseline.per_query[i]) for i in positions]
            for result in results:
                values = [read(result.per_query[i]) for i in positions]
                own = cluster_bootstrap(values, group_clusters)
                row: dict[str, object] = {
                    "language": lang,
                    "n_queries": len(positions),
                    "strategy": result.strategy,
                    "metric": metric,
                    "mean": round(own.mean, 4),
                    "ci_low": round(own.low, 4),
                    "ci_high": round(own.high, 4),
                }
                if result is not baseline:
                    gap = paired_difference(values, reference, group_clusters)
                    row.update(
                        baseline=baseline.strategy,
                        difference=round(gap.mean, 4),
                        difference_low=round(gap.low, 4),
                        difference_high=round(gap.high, 4),
                    )
                rows.append(row)
    return rows


def _comparison_table(rows: Sequence[dict[str, object]], metric: str = "recall@1") -> str:
    """Markdown view of :func:`_comparisons` for one metric."""
    baseline = next((row["baseline"] for row in rows if "baseline" in row), None)
    headers = ["language", "strategy", metric, "95% CI"]
    if baseline:
        headers.append(f"vs {baseline} (95% CI)")
    body = []
    for row in rows:
        if row["metric"] != metric:
            continue
        cells = [
            f"{row['language']} (n={row['n_queries']})",
            row["strategy"],
            f"{row['mean']:.3f}",
            f"{row['ci_low']:.3f} to {row['ci_high']:.3f}",
        ]
        if baseline:
            cells.append(
                f"{row['difference']:+.3f} ({row['difference_low']:+.3f} to "
                f"{row['difference_high']:+.3f})"
                if "difference" in row
                else "-"
            )
        body.append(cells)
    return _markdown_table(headers, body)


# --------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------
def cmd_evaluate(args: argparse.Namespace) -> int:
    documents = load_documents(args.docs)
    queries = load_qrels(args.qrels)
    if args.romanize_queries:
        queries = [replace(q, question=romanize(q.question)) for q in queries]
    strategies = _parse_strategies(args.strategies)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    needs_dense = any(strategy.uses_dense for strategy in strategies)
    encoder = DenseEncoder(args.dense_model) if needs_dense else None
    if encoder is not None:
        # One batch is far faster than one model call per question.
        encoder.encode_queries([query.question for query in queries])

    k_values = DEFAULT_K_VALUES
    # Recall@k needs k retrieved documents even when --top-k asks for fewer,
    # so the per-query depth is the largest k we report on.
    depth = max(args.top_k, max(k_values))
    results: list[StrategyMetrics] = []
    retriever = Retriever(
        documents,
        fusion=args.fusion,
        max_chars=args.max_chars,
        overlap_chars=args.overlap,
        dense_encoder=encoder,
    )
    all_rankings: dict[Strategy, list[list[str]]] = {s: [] for s in strategies}
    all_predictions: dict[Strategy, list[str]] = {s: [] for s in strategies}
    for query in queries:
        for strategy in strategies:
            hits = retriever.search(query.question, top_k=depth, strategy=strategy)
            all_rankings[strategy].append([hit.doc_id for hit in hits])
            all_predictions[strategy].append(
                generate_answer(
                    args.generator,
                    query.question,
                    documents,
                    hits,
                    index=retriever.word_index,
                    max_sentences=args.sentences,
                )
            )

    with_answers = args.generator != "none"
    for strategy in strategies:
        predictions = all_predictions[strategy]
        results.append(
            evaluate_rankings(
                strategy.value,
                all_rankings[strategy],
                [query.relevant_doc_ids for query in queries],
                predictions=predictions if with_answers else None,
                gold_answers=[query.answer for query in queries] if with_answers else None,
                query_ids=[query.query_id for query in queries],
                k_values=k_values,
            )
        )

    headers, rows = _summaries(results)
    table = _markdown_table(headers, rows)
    comparisons = _comparisons(results, documents)
    comparison_table = _comparison_table(comparisons)

    _write_csv(out_dir / "metrics.csv", results)
    _write_comparisons(out_dir / "comparisons.csv", comparisons)
    _write_rankings(out_dir / "rankings.jsonl", results)
    _write_report(
        out_dir / "report.md",
        results,
        documents=documents,
        n_queries=len(queries),
        fusion=args.fusion,
        generator=args.generator,
        depth=depth,
        max_chars=args.max_chars,
        overlap=args.overlap,
        table=table,
        comparison_table=comparison_table,
        dense_model=encoder.model_name if encoder else None,
        romanized=args.romanize_queries,
    )

    print(f"corpus: {len(documents)} documents, {len(queries)} queries")
    print(f"out:    {out_dir / 'metrics.csv'}, {out_dir / 'report.md'}")
    print()
    print(table)
    print()
    print(comparison_table)
    return 0


def cmd_fetch_indicqa(args: argparse.Namespace) -> int:
    langs = [lang.strip() for lang in args.langs.split(",") if lang.strip()]
    unknown = [lang for lang in langs if lang not in LANGUAGES]
    if unknown:
        raise ValueError(
            f"unknown language(s) {', '.join(unknown)}; choose from {', '.join(LANGUAGES)}"
        )
    out_dir = Path(args.out)
    limit = None if args.limit <= 0 else args.limit
    documents, questions = fetch_indicqa(
        out_dir, langs=langs, limit=limit, timeout=args.timeout
    )
    print(f"wrote {documents} documents, {questions} questions to {out_dir}")
    print(
        "next:  python -m rageval evaluate "
        f"--docs {out_dir / 'documents'} --qrels {out_dir / 'qa.jsonl'} "
        f"--out results/indicqa"
    )
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    documents = load_documents(args.docs)
    strategy = Strategy.parse(args.strategy)
    encoder = DenseEncoder(args.dense_model) if strategy.uses_dense else None
    retriever = Retriever(
        documents,
        strategy=strategy,
        fusion=args.fusion,
        max_chars=args.max_chars,
        overlap_chars=args.overlap,
        dense_encoder=encoder,
    )
    hits = retriever.search(args.query, top_k=args.top_k)

    print(
        f"strategy: {strategy.value}   fusion: {args.fusion}   "
        f"corpus: {len(documents)} docs / {len(retriever.chunks)} chunks"
    )
    if not hits:
        print("no results (no indexed term matched the query)")
        return 0
    print(_markdown_table(("rank", "score", "doc_id", "title"),
                          [(h.rank, f"{h.score:.4f}", h.doc_id, h.title) for h in hits]))
    if args.show_chunk:
        for hit in hits:
            snippet = retriever.chunk_text(hit.chunk_id)
            print(f"\n[{hit.rank}] {hit.doc_id} ({hit.chunk_id}, score {hit.score:.4f})")
            print(f"    {snippet}")
    if args.explain:
        print("\nper-component scores:")
        for name, values in retriever.explain(args.query).items():
            rendered = ", ".join(f"{doc}={score:.4f}" for doc, score in values) or "-"
            print(f"  {name}: {rendered}")
    return 0


# --------------------------------------------------------------------------
# writers
# --------------------------------------------------------------------------
def _write_csv(path: Path, results: Sequence[StrategyMetrics]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for result in results:
            writer.writerow(result.row(DEFAULT_K_VALUES))


def _write_comparisons(path: Path, rows: Sequence[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COMPARISON_FIELDS), restval="")
        writer.writeheader()
        writer.writerows(rows)


def _write_rankings(path: Path, results: Sequence[StrategyMetrics]) -> None:
    """One JSON line per question with every strategy's ranked documents."""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for items in zip(*(result.per_query for result in results)):
            row = {
                "id": items[0].query_id,
                "relevant_doc_ids": items[0].relevant_doc_ids,
                "rankings": {
                    result.strategy: item.ranked_doc_ids
                    for result, item in zip(results, items)
                },
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_report(
    path: Path,
    results: Sequence[StrategyMetrics],
    *,
    documents: Sequence[Document],
    n_queries: int,
    fusion: str,
    generator: str,
    depth: int,
    max_chars: int,
    overlap: int,
    table: str,
    comparison_table: str,
    dense_model: str | None,
    romanized: bool,
) -> None:
    languages = ", ".join(iter_document_languages(documents)) or "n/a"
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# indic-rag-evals — evaluation report",
        "",
        f"- generated: {generated}",
        f"- corpus: {len(documents)} documents, languages: {languages}",
        f"- queries: {n_queries} labelled items",
        f"- retrieval depth: {depth} (Recall@k for k = 1, 3, 5; MRR)",
        f"- fusion: {fusion}, generator: {generator}, "
        f"chunking: max_chars={max_chars}, overlap={overlap}",
        f"- strategies: {', '.join(r.strategy for r in results)}",
        *([f"- dense model: {dense_model}"] if dense_model else []),
        *(["- questions converted to Latin script (synthetic)"] if romanized else []),
        "",
        "## Summary",
        "",
        table,
        "",
        "## Recall@1 with 95% confidence intervals",
        "",
        comparison_table,
        "",
        "## Per-strategy detail",
        "",
    ]

    detail_headers = [
        "query_id",
        "relevant",
        "top-1",
        "recall@1",
        "recall@3",
        "recall@5",
        "ndcg@5",
        "mrr",
        "token_f1",
        "em",
    ]
    for result in results:
        lines.append(f"### {result.strategy}")
        lines.append("")
        detail_rows: list[list[object]] = []
        for item in result.per_query:
            detail_rows.append(
                [
                    item.query_id,
                    ", ".join(item.relevant_doc_ids),
                    item.ranked_doc_ids[0] if item.ranked_doc_ids else "-",
                    f"{item.recall[1]:.4f}",
                    f"{item.recall[3]:.4f}",
                    f"{item.recall[5]:.4f}",
                    f"{item.ndcg[5]:.4f}",
                    f"{item.rr:.4f}",
                    "" if result.token_f1 is None else f"{item.token_f1:.4f}",
                    "" if result.exact_match is None else f"{item.exact:.4f}",
                ]
            )
        lines.append(_markdown_table(detail_headers, detail_rows))
        lines.append("")

    lines.extend(
        [
            "## How to read this",
            "",
            "- `recall@k` = share of gold documents found in the top *k* hits,",
            "  averaged over all queries; `mrr` = mean of 1/rank of the first hit.",
            "- `ndcg@k` = DCG@k divided by the best achievable DCG@k with binary",
            "  relevance, so it rewards finding gold documents *early* as well as",
            "  finding them at all (Recall@k is flat once a document is in range).",
            "- `token_f1` / `exact_match` compare the generated answer with the",
            "  reference answer after normalising case, whitespace and Devanagari",
            "  punctuation (danda). They are `\"\"` when `--generator none`.",
            "- `answer_contained` = the selected sentence holds the reference answer",
            "  as whole words; the useful number when answers are short spans.",
            "- Intervals are paired bootstraps over gold documents, so several",
            "  questions about one document do not count as independent evidence.",
            "- Caveats: the corpus and eval set above are small, so Recall@5",
            "  saturates easily and the numbers are a regression baseline,",
            "  not a benchmark.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------
# parser / entry point
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rageval",
        description="Offline RAG retrieval evaluation for Hindi/Marathi corpora.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    evaluate = sub.add_parser(
        "evaluate", help="run the full harness and write metrics.csv + report.md"
    )
    evaluate.add_argument("--docs", required=True, help="corpus directory or file")
    evaluate.add_argument("--qrels", required=True, help="labelled qa.jsonl file")
    evaluate.add_argument("--out", required=True, help="output directory")
    evaluate.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="results retrieved per query (floored at 5 so Recall@5 is computable)",
    )
    evaluate.add_argument(
        "--strategies",
        action="append",
        default=None,
        help="strategy name(s), comma separated (default: bm25,char-gram,hybrid)",
    )
    evaluate.add_argument(
        "--fusion", choices=("rrf", "weighted"), default="rrf", help="hybrid fusion method"
    )
    evaluate.add_argument(
        "--generator", choices=GENERATORS, default="extractive", help="answer generator"
    )
    evaluate.add_argument(
        "--sentences", type=int, default=1, help="sentences per extractive answer"
    )
    evaluate.add_argument(
        "--dense-model", default=None, help="sentence-transformers model for dense strategies"
    )
    evaluate.add_argument(
        "--romanize-queries",
        action="store_true",
        help="convert questions to Latin script first (synthetic stress test)",
    )
    evaluate.add_argument("--max-chars", type=int, default=480, help="chunk size budget")
    evaluate.add_argument("--overlap", type=int, default=120, help="chunk overlap budget")
    evaluate.set_defaults(func=cmd_evaluate)

    search = sub.add_parser("search", help="rank the corpus for a single query")
    search.add_argument("--query", required=True, help="natural language query")
    search.add_argument("--docs", required=True, help="corpus directory or file")
    search.add_argument("--top-k", type=int, default=5, help="number of hits to show")
    search.add_argument(
        "--strategy",
        default=Strategy.BM25.value,
        help=" | ".join(strategy.value for strategy in Strategy),
    )
    search.add_argument(
        "--dense-model", default=None, help="sentence-transformers model for dense strategies"
    )
    search.add_argument("--fusion", choices=("rrf", "weighted"), default="rrf")
    search.add_argument("--max-chars", type=int, default=480)
    search.add_argument("--overlap", type=int, default=120)
    search.add_argument("--show-chunk", action="store_true", help="print the best chunk text")
    search.add_argument("--explain", action="store_true", help="print per-component scores")
    search.set_defaults(func=cmd_search)

    fetch = sub.add_parser(
        "fetch-indicqa",
        help="download and convert CC BY 4.0 IndicQA (needs network, once)",
    )
    fetch.add_argument("--out", default="data/indicqa", help="output directory")
    fetch.add_argument("--langs", default="hi,mr", help="comma-separated language codes")
    fetch.add_argument(
        "--limit",
        type=int,
        default=0,
        help="questions per language (default 0 = every answerable question)",
    )
    fetch.add_argument("--timeout", type=float, default=60.0, help="per-file timeout (s)")
    fetch.set_defaults(func=cmd_fetch_indicqa)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns a process exit code (0 = success)."""
    # Windows consoles default to a legacy code page that cannot encode
    # Devanagari, so printing search results raised UnicodeEncodeError there.
    # Reconfiguring keeps the CLI usable outside a UTF-8 terminal.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except MissingDependencyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
