# Error analysis on 12 hand-written questions

A small hand-labelled set (`data/eval/qa.jsonl`) that is easy to read query by
query.

I wrote these questions, documents and answers myself, so they are kinder to the
retrievers than real traffic. The scores below are for reading failures, not for
ranking methods. The main results are in the [README](../README.md).

```bash
PYTHONPATH=src python3 -m rageval evaluate --docs data/documents --qrels data/eval/qa.jsonl --out results/
```


```
corpus: 6 documents, 12 queries
out:    results/metrics.csv, results/report.md

| strategy  | recall@1 | recall@3 | recall@5 | ndcg@1 | ndcg@3 | ndcg@5 | mrr    | token_f1 | exact_match |
| --------- | -------- | -------- | -------- | ------ | ------ | ------ | ------ | -------- | ----------- |
| bm25      | 0.8333   | 1.0      | 1.0      | 0.9167 | 0.9583 | 0.9583 | 0.9444 | 0.7965   | 0.75        |
| char-gram | 0.9167   | 1.0      | 1.0      | 1.0    | 1.0    | 1.0    | 1.0    | 0.7746   | 0.75        |
| hybrid    | 0.8333   | 1.0      | 1.0      | 0.9167 | 0.9692 | 0.9692 | 0.9583 | 0.7965   | 0.75        |
```

### `rageval search --explain`

```
strategy: bm25   fusion: rrf   corpus: 6 docs / 12 chunks
| rank | score  | doc_id     | title                           |
| ---- | ------ | ---------- | ------------------------------- |
| 1    | 2.3103 | hi-upi     | यूपीआई (UPI) कैसे काम करता है   |
| 2    | 2.2270 | mr-railway | भारतीय रेल्वेत तिकीट आणि प्रवास |

per-component scores:
  bm25: hi-upi=2.3103, mr-railway=2.2270
```

## Per-query breakdown

Per-query detail for the `hybrid` strategy (the same table is written for every
strategy in `results/report.md`):

| query_id | relevant                | top-1       | recall@1 | recall@3 | recall@5 | ndcg@5 | mrr    | token_f1 | em     |
| -------- | ----------------------- | ----------- | -------- | -------- | -------- | ------ | ------ | -------- | ------ |
| q01      | hi-upi                  | hi-india-ai | 0.0000   | 1.0000   | 1.0000   | 0.6309 | 0.5000 | 0.1569   | 0.0000 |
| q02      | hi-monsoon              | hi-monsoon  | 1.0000   | 1.0000   | 1.0000   | 1.0000 | 1.0000 | 1.0000   | 1.0000 |
| q03      | hi-upi                  | hi-upi      | 1.0000   | 1.0000   | 1.0000   | 1.0000 | 1.0000 | 1.0000   | 1.0000 |
| q04      | hi-india-ai             | hi-india-ai | 1.0000   | 1.0000   | 1.0000   | 1.0000 | 1.0000 | 1.0000   | 1.0000 |
| q05      | hi-india-ai             | hi-india-ai | 1.0000   | 1.0000   | 1.0000   | 1.0000 | 1.0000 | 1.0000   | 1.0000 |
| q06      | hi-monsoon              | hi-monsoon  | 1.0000   | 1.0000   | 1.0000   | 1.0000 | 1.0000 | 0.2222   | 0.0000 |
| q07      | mr-solapur              | mr-solapur  | 1.0000   | 1.0000   | 1.0000   | 1.0000 | 1.0000 | 1.0000   | 1.0000 |
| q08      | mr-solapur              | mr-solapur  | 1.0000   | 1.0000   | 1.0000   | 1.0000 | 1.0000 | 1.0000   | 1.0000 |
| q09      | mr-marathi              | mr-marathi  | 1.0000   | 1.0000   | 1.0000   | 1.0000 | 1.0000 | 1.0000   | 1.0000 |
| q10      | hi-india-ai, mr-marathi | hi-india-ai | 0.5000   | 1.0000   | 1.0000   | 1.0000 | 1.0000 | 1.0000   | 1.0000 |
| q11      | mr-railway              | mr-railway  | 1.0000   | 1.0000   | 1.0000   | 1.0000 | 1.0000 | 1.0000   | 1.0000 |
| q12      | hi-upi, mr-railway      | hi-upi      | 0.5000   | 1.0000   | 1.0000   | 1.0000 | 1.0000 | 0.1786   | 0.0000 |

What actually went wrong — this is the analysis, not a cleaned-up story:

1. **`q01` — paraphrase beats lexical matching.** The question asks
   "यूपीआई की शुरुआत कब हुई और किसने की?"; the gold sentence says "…2016 में…ने
   शुरू किया". Word-BM25 puts `hi-india-ai` at rank 1 (shared function words and
   "शुरू" also occur there), so the extractive answer comes from the wrong
   document entirely (F1 0.16). char-gram gets the document right but still
   selects the wrong sentence (F1 0.07): no query token overlaps the gold
   sentence. **Takeaway: rank-1 errors and sentence-selection errors are
   different failures and this harness reports them separately.**
2. **`q06` — the code-mixed/script-mismatch case.** The query is fully
   transliterated Latin Hinglish ("Monsoon kamzor padne par kisano par kya asar
   hota hai?") against a Devanagari document. Retrieval survives on the single
   Latin token `monsoon`; the sentence scorer then picks the sentence that
   contains the English gloss "south-west monsoon" instead of the answer about
   crops (F1 0.22, EM 0).
3. **`q12` — cross-document query.** Two gold documents; only one can be rank 1,
   so `recall@1` is capped at 0.5 by construction (same for `q10`). BM25 picks
   `hi-upi` but selects sentence 1 instead of the railway-payment sentence;
   char-gram picks `mr-railway` and gets F1 0 against a `hi-upi` reference.
4. **Fusion is not free.** `hybrid` (RRF) *kept* the bm25 miss on `q01` even
   though char-gram had the right document first — averaging two rankings can
   preserve an error rather than cancel it. `hybrid` therefore does not dominate
   the single indexes on every metric; it lands between them (MRR 0.9583).
5. **`exact_match = 0.75` is exactly 9/12**: the three misses are `q01`,
   `q06`, `q12` above. EM is high because reference answers are annotated as
   *verbatim spans* from the gold document (SQuAD-style), which is the only way
   an extractive baseline can be graded by EM at all.
