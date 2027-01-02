// Browser port of src/rageval/bm25.py and the ranking step of retrieval.py.
// tests/test_demo.py checks that it ranks exactly like the Python version.
const WORD = /[\p{L}\p{N}\p{M}]+/gu;
const K1 = 1.5;
const B = 0.75;

const words = (text) => text.normalize("NFC").toLowerCase().match(WORD) || [];

const grams = (text) =>
  words(text).flatMap((word) => {
    const chars = ["#", ...word, "#"];
    return chars.slice(2).map((_, i) => chars.slice(i, i + 3).join(""));
  });

const TOKENIZERS = { bm25: words, "char-gram": grams };

class Index {
  constructor(texts, tokenizer) {
    this.tokenizer = tokenizer;
    this.postings = new Map();
    this.lengths = texts.map((text, id) => {
      const tokens = tokenizer(text);
      for (const token of tokens) {
        if (!this.postings.has(token)) this.postings.set(token, new Map());
        const counts = this.postings.get(token);
        counts.set(id, (counts.get(id) || 0) + 1);
      }
      return tokens.length;
    });
    this.average = this.lengths.reduce((a, b) => a + b, 0) / texts.length;
  }

  score(query) {
    const scores = new Map();
    for (const token of this.tokenizer(query)) {
      const counts = this.postings.get(token);
      if (!counts) continue;
      const n = this.lengths.length;
      const idf = Math.log(1 + (n - counts.size + 0.5) / (counts.size + 0.5));
      for (const [id, tf] of counts) {
        const norm = K1 * (1 - B + (B * this.lengths[id]) / this.average);
        scores.set(id, (scores.get(id) || 0) + (idf * tf * (K1 + 1)) / (tf + norm));
      }
    }
    return scores;
  }
}

// data.chunks is [[document number, text], ...]; data.docs is [{id, ...}, ...]
class Searcher {
  constructor(data) {
    this.data = data;
    const texts = data.chunks.map((chunk) => chunk[1]);
    this.indexes = Object.fromEntries(
      Object.entries(TOKENIZERS).map(([name, fn]) => [name, new Index(texts, fn)])
    );
  }

  // A document scores as its best chunk; ties go to the lower document id.
  search(name, query, topK = 5) {
    const best = new Map();
    for (const [chunk, score] of this.indexes[name].score(query)) {
      const doc = this.data.chunks[chunk][0];
      if (!best.has(doc) || score > best.get(doc).score) best.set(doc, { doc, chunk, score });
    }
    const id = (hit) => this.data.docs[hit.doc].id;
    return [...best.values()]
      .sort((a, b) => b.score - a.score || (id(a) < id(b) ? -1 : 1))
      .slice(0, topK);
  }
}

if (typeof module !== "undefined") module.exports = { Searcher, words, grams };
