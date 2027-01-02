"""Build a reproducible IndicQA corpus for ``rageval`` (standard library only).

IndicQA (AI4Bharat) is a SQuAD-format extractive QA dataset in eleven Indic
languages, released under CC BY 4.0. This module turns a language file into the
two artifacts the harness already understands:

* one ``.txt`` document per paragraph (front matter ``id``/``title``/``lang``),
* one ``qa.jsonl`` row per answerable question, with the paragraph's document id
  as its only gold id and the first reference answer as the gold answer.

Nothing here is specific to IndicQA's content: the SQuAD layout is parsed
directly, so a newer dump of the same dataset can be swapped in without code
changes. Questions are kept in file order, so ``--limit`` takes the first questions of
each language and document ids stay stable across runs.

Attribution and the source file hashes are written to ``SOURCE.md`` next to the
corpus, because CC BY 4.0 requires attribution when the derived text is
redistributed.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Iterable, Sequence

__all__ = [
    "BASE_URL",
    "LANGUAGES",
    "convert_payload",
    "download",
    "fetch_indicqa",
    "write_dataset",
]

BASE_URL = "https://huggingface.co/datasets/ai4bharat/IndicQA/resolve/main/data"
LANGUAGES = ("as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te")
USER_AGENT = "indic-rag-evals/1.0 (+https://github.com/adityashirsatrao007/indic-rag-evals)"

_WHITESPACE = re.compile(r"\s+")


def _squash(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def _answer_in_context(answer: str, context: str) -> bool:
    """IndicQA answers are spans of the paragraph; drop rows that drifted."""
    return _squash(answer).casefold() in _squash(context).casefold()


def convert_payload(
    payload: dict, lang: str, limit: int | None = None
) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    """Convert one SQuAD-format payload into ``(documents, qrels)``.

    ``documents`` are ``{"id", "title", "lang", "text"}`` records; ``qrels`` are
    the JSONL rows ``load_qrels`` expects. Paragraphs with identical text are
    collapsed to the first occurrence so a gold id never matches two documents.
    """
    documents: list[dict[str, str]] = []
    qrels: list[dict[str, object]] = []
    seen_text: set[str] = set()
    paragraph_index = 0
    question_index = 0

    for article in payload.get("data", []):
        article_title = str(article.get("title") or "").strip()
        for paragraph in article.get("paragraphs", []):
            context = str(paragraph.get("context") or "").strip()
            if not context:
                continue
            fingerprint = hashlib.sha1(_squash(context).encode("utf-8")).hexdigest()
            if fingerprint in seen_text:
                continue
            seen_text.add(fingerprint)

            doc_id = f"indicqa-{lang}-{paragraph_index:03d}"
            paragraph_index += 1
            title = article_title or _squash(context)[:60]
            documents.append(
                {"id": doc_id, "title": title, "lang": lang, "text": context}
            )

            for qa in paragraph.get("qas", []):
                if limit is not None and len(qrels) >= limit:
                    return documents, qrels
                if qa.get("is_impossible"):
                    continue
                question = str(qa.get("question") or "").strip()
                answers = qa.get("answers") or []
                if not question or not answers:
                    continue
                answer = str(answers[0].get("text") or "").strip()
                if not answer or not _answer_in_context(answer, context):
                    continue
                qrels.append(
                    {
                        "id": f"indicqa-{lang}-q{question_index:03d}",
                        "question": question,
                        "relevant_doc_ids": [doc_id],
                        "answer": answer,
                    }
                )
                question_index += 1

    return documents, qrels


def download(lang: str, *, timeout: float = 60.0, base_url: str = BASE_URL) -> bytes:
    """Fetch one language file and return its raw bytes."""
    if lang not in LANGUAGES:
        raise ValueError(f"unknown IndicQA language {lang!r}; choose from {', '.join(LANGUAGES)}")
    url = f"{base_url}/indicqa.{lang}.json"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return response.read()


def _document_text(record: dict[str, str]) -> str:
    return (
        "---\n"
        f"id: {record['id']}\n"
        f"title: {record['title']}\n"
        f"lang: {record['lang']}\n"
        "---\n"
        f"{record['text']}\n"
    )


def write_dataset(
    out_dir: Path,
    documents: Sequence[dict[str, str]],
    qrels: Sequence[dict[str, object]],
    *,
    sources: Iterable[tuple[str, str, int]] = (),
) -> None:
    """Write ``documents/``, ``qa.jsonl`` and ``SOURCE.md`` under *out_dir*."""
    docs_dir = out_dir / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    for record in documents:
        (docs_dir / f"{record['id']}.txt").write_text(
            _document_text(record), encoding="utf-8"
        )

    with (out_dir / "qa.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in qrels:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    lines = [
        "# IndicQA corpus",
        "",
        "Derived from [IndicQA](https://huggingface.co/datasets/ai4bharat/IndicQA)",
        "by AI4Bharat, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).",
        "Each paragraph became one document; each answerable question became one",
        "qrels row. Regenerate with `python -m rageval fetch-indicqa`.",
        "",
        f"- documents: {len(documents)}",
        f"- questions: {len(qrels)}",
        "",
    ]
    if sources:
        lines.extend(["## Source files", "", "| file | bytes | sha256 |", "| --- | --- | --- |"])
        for name, digest, size in sources:
            lines.append(f"| `{name}` | {size} | `{digest}` |")
        lines.append("")
    (out_dir / "SOURCE.md").write_text("\n".join(lines), encoding="utf-8")


def fetch_indicqa(
    out_dir: str | Path,
    *,
    langs: Sequence[str] = ("hi", "mr"),
    limit: int | None = None,
    timeout: float = 60.0,
    base_url: str = BASE_URL,
) -> tuple[int, int]:
    """Download, convert and write the subset; returns ``(documents, questions)``."""
    target = Path(out_dir)
    all_documents: list[dict[str, str]] = []
    all_qrels: list[dict[str, object]] = []
    sources: list[tuple[str, str, int]] = []

    for lang in langs:
        raw = download(lang, timeout=timeout, base_url=base_url)
        payload = json.loads(raw.decode("utf-8"))
        documents, qrels = convert_payload(payload, lang, limit=limit)
        if not qrels:
            raise ValueError(f"IndicQA {lang}: no answerable questions found")
        all_documents.extend(documents)
        all_qrels.extend(qrels)
        sources.append(
            (f"indicqa.{lang}.json", hashlib.sha256(raw).hexdigest(), len(raw))
        )

    write_dataset(target, all_documents, all_qrels, sources=sources)
    return len(all_documents), len(all_qrels)
