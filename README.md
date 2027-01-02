# indic-rag-evals

**What should a Hindi or Marathi RAG system search with? I tested word search,
character search and three embedding models on 2,145 questions.**

- **Matching 3-character pieces beats matching words by 11 points** at Recall@1
  (0.782 against 0.671). It needs no model and no GPU.
- **It also beats the best embedding model I tried, bge-m3, used alone**
  (0.782 against 0.749). The gap comes from Marathi; in Hindi the two are level.
- **Combining the two rankings is best overall** (0.802). The gain is in Hindi.
  In Marathi, character search alone does just as well.

| Retriever | Recall@1 | 95% interval | Recall@5 | nDCG@5 | MRR@5 |
| --- | ---: | :---: | ---: | ---: | ---: |
| Words (BM25) | 0.671 | 0.648 to 0.694 | 0.844 | 0.766 | 0.740 |
| Words + characters | 0.730 | 0.708 to 0.749 | 0.895 | 0.822 | 0.797 |
| MiniLM-L12 embeddings | 0.296 | 0.272 to 0.318 | 0.515 | 0.409 | 0.375 |
| e5-small embeddings | 0.734 | 0.711 to 0.756 | 0.921 | 0.837 | 0.809 |
| bge-m3 embeddings | 0.749 | 0.727 to 0.770 | 0.920 | 0.845 | 0.819 |
| Characters (BM25) | 0.782 | 0.762 to 0.801 | 0.933 | 0.867 | 0.844 |
| Characters + e5-small | 0.795 | 0.775 to 0.814 | 0.956 | 0.885 | 0.861 |
| **Characters + bge-m3** | **0.802** | 0.783 to 0.820 | **0.960** | **0.891** | **0.867** |

![Recall@1 for seven retrievers in Hindi and Marathi. Characters with bge-m3 leads in Hindi at 0.81; character search alone leads in Marathi at 0.80.](figures/recall-by-language.png)

The questions are every answerable Hindi and Marathi question in AI4Bharat's
[IndicQA](https://huggingface.co/datasets/ai4bharat/IndicQA) (CC BY 4.0), searched
over all 511 paragraphs. Every method uses its default settings; nothing was tuned
on these questions.

## Try it

The demo runs word and character search in the browser and shows all four
rankings side by side, including the questions each method gets wrong.

```bash
git clone https://github.com/adityashirsatrao007/indic-rag-evals && cd indic-rag-evals
python3 -m http.server -d docs    # then open http://localhost:8000
```

![The demo comparing four methods on one Hindi question. Word search misses the correct paragraph; the other three rank it first.](figures/demo.png)

## Reproduce the results

The word and character rows need Python 3.10 or newer and nothing else. The
corpus is in the repo, and the run takes about 20 seconds:

```bash
PYTHONPATH=src python3 -m rageval evaluate \
  --docs data/indicqa/documents --qrels data/indicqa/qa.jsonl --out results/indicqa
```

The embedding rows download a model. On four CPU cores, e5-small takes a few
minutes and bge-m3 about 20:

```bash
pip install ".[dense]"
rageval evaluate --docs data/indicqa/documents --qrels data/indicqa/qa.jsonl \
  --out results/bge-m3 --generator none --dense-model BAAI/bge-m3 \
  --strategies bm25,char-gram,hybrid,dense,char-gram+dense,hybrid+dense
```

Each run writes the scores, the confidence intervals, a per-question report and
every ranking. The runs behind this page are in [`reports/`](reports), and a test
fails if the code stops producing the published word and character scores.

## What I learned

**Word endings explain much of the gap, most of all in Marathi.** Marathi attaches
case endings to nouns, so a question says `बंगालला` where the paragraph says
`बंगालमध्ये`. Those are different words with mostly the same 3-character pieces.
For 17% of longer Marathi question words, the correct paragraph has only a word
with the same first four characters, not the word itself. In Hindi it is 6%. Switching from words to characters gains
15 points in Marathi and 7 in Hindi.

**Short questions gain most.** With five words or fewer, characters score 0.587
and words 0.393. Above twelve words the gap is under 5 points.

**Fusion helps only when both rankings are good.** Adding word search to
character search costs 5 points. Adding MiniLM costs 26. Adding bge-m3 gains 2
(95% interval +0.4 to +3.6).

**The default embedding model can be a bad one.** This repo used to default to
MiniLM, a common choice for multilingual demos. It finds the right paragraph first for
30% of questions. The default is now e5-small.

**Nothing here handles Hindi typed in Latin letters.** I converted the questions
to Latin script with fixed rules and searched the same paragraphs. Word and
character search fell below 1% Recall@1, e5-small to 2% and bge-m3 to 9%.
The spelling is synthetic, so this is a stress test rather than a Hinglish
benchmark, but it shows that script needs handling before search.

## Limits

- **These are not real search queries.** Annotators wrote each question about a
  paragraph they had just read, in English translation. They were
  [asked to avoid its phrasing](https://arxiv.org/abs/2212.05409), but names and
  dates still carry over, and that favours matching text. Embeddings may do better
  on queries from real users.
- **Some questions cannot be answered alone.** "He wrote a book, what is it called?"
  names nobody. All six strategies in the bge-m3 run miss 173 of the 2,145 questions.
- **Each question has one correct paragraph.** A second paragraph that also
  answers it counts as wrong.
- **511 paragraphs is small.** A larger collection has more near-duplicates and
  would lower every score.
- **Answers are a baseline.** The built-in generator returns the best-matching
  sentence. After character search, that sentence contains the reference answer
  for 59% of questions. I have no LLM results to report.
- **bge-m3 is used for dense vectors only,** not its sparse or multi-vector modes.

## How it works

```
documents -> chunking.py    sentence-aware chunks of about 480 characters
          -> bm25.py        one BM25 index on words, one on 3-character pieces
          -> retrieval.py   best chunk per document, optional embeddings, rank fusion
          -> generation.py  best sentence, or an LLM through an OpenAI-style API
          -> metrics.py     Recall@k, nDCG@k, MRR, token F1, exact match
          -> stats.py       paired bootstrap confidence intervals
```

Three details matter for these scores:

- **Vowel signs.** Python's `\w` does not match Devanagari vowel signs, so a plain
  regex splits `मराठी` into `मर` and `ठ`. The tokenizer here keeps the word whole.
- **Independent evidence.** About four questions share each paragraph. The
  intervals resample paragraphs, not questions, so they are not falsely narrow.
- **Model prefixes.** E5 models expect `query:` and `passage:` before each text.
  The harness adds them.

To use your own data, pass a folder of `.txt` files and a `qa.jsonl` with `id`,
`question`, `relevant_doc_ids` and `answer` on each line. `rageval search` runs a
single query, and `--help` lists the options. LLM settings are in
[`.env.example`](.env.example).

I also wrote 12 questions by hand, including mixed Hindi and English, and went
through [every failure on them](docs/error-analysis.md).

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

144 tests, standard library only. They use a stand-in for the embedding model, so
nothing is downloaded. One checks that the demo's JavaScript ranks exactly like the
Python code (it needs Node). CI runs them on Linux and Windows.

## Related

I built three more evaluation tools for Indian-language AI:
[speech recognition](https://github.com/adityashirsatrao007/sarvam-asr-benchmark),
[voice agents](https://github.com/adityashirsatrao007/voice-agent-regression) and
[document extraction](https://github.com/adityashirsatrao007/sarvam-vision-doc-extract).

Code is MIT licensed. The IndicQA text in `data/indicqa` and `docs/data.json` is
CC BY 4.0, by AI4Bharat.
