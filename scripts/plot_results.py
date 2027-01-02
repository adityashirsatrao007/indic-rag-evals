"""Draw figures/recall-by-language.png from reports/ (needs matplotlib).

    python3 scripts/plot_results.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E5, BGE = "multilingual-e5-small", "bge-m3"
MINILM = "paraphrase-multilingual-MiniLM-L12-v2"
ROWS = [
    ("Words (BM25)", E5, "bm25"),
    ("Characters (BM25)", E5, "char-gram"),
    ("MiniLM embeddings", MINILM, "dense"),
    ("e5-small embeddings", E5, "dense"),
    ("bge-m3 embeddings", BGE, "dense"),
    ("Characters + e5-small", E5, "char-gram+dense"),
    ("Characters + bge-m3", BGE, "char-gram+dense"),
]
INK, MUTED, GRID, DOT = "#191919", "#666666", "#e4e4e4", "#257de0"


def load(model: str) -> dict[tuple[str, str], dict[str, str]]:
    with open(ROOT / "reports" / model / "comparisons.csv", encoding="utf-8") as handle:
        return {
            (row["language"], row["strategy"]): row
            for row in csv.DictReader(handle)
            if row["metric"] == "recall@1"
        }


def main() -> None:
    runs = {model: load(model) for model in (E5, BGE, MINILM)}
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 12, "text.color": INK})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for axis, (lang, title) in zip(axes, (("hi", "Hindi"), ("mr", "Marathi"))):
        for y, (_, model, strategy) in enumerate(ROWS):
            row = runs[model][(lang, strategy)]
            mean, low, high = (float(row[k]) for k in ("mean", "ci_low", "ci_high"))
            axis.plot([low, high], [y, y], color=DOT, linewidth=2, alpha=0.45)
            axis.plot(mean, y, "o", color=DOT, markersize=9)
            axis.text(mean, y - 0.28, f"{mean:.2f}", ha="center", color=INK, fontsize=11)
        axis.set_title(f"{title}, {row['n_queries']} questions", loc="left", fontsize=13)
        axis.set_xlim(0.2, 1.0)
        axis.set_xlabel("Recall@1 with 95% interval", color=MUTED)
        axis.grid(axis="x", color=GRID)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, labelcolor=MUTED)
        for side in axis.spines.values():
            side.set_visible(False)
    axes[0].set_yticks(range(len(ROWS)), [label for label, _, _ in ROWS])
    axes[0].tick_params(axis="y", labelcolor=INK)
    axes[0].set_ylim(len(ROWS) - 0.5, -0.6)
    figure.tight_layout(w_pad=3)
    figure.savefig(ROOT / "figures" / "recall-by-language.png", dpi=180)


if __name__ == "__main__":
    main()
