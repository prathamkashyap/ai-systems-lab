"""Hybrid Search: combines inverted-index BM25 lexical ranking and dense vector
search using either Reciprocal Rank Fusion (RRF) or calibrated min-max convex
combination fusion.

Addresses the limitation of pure embedding or pure lexical search:
- Lexical search (BM25) excels at exact keywords, code tokens, IDs, and acronyms.
- Vector search excels at semantic concepts and paraphrases.
- RRF combines ranked lists without score normalization, whereas min-max convex
  fusion (alpha * dense + (1 - alpha) * bm25) prevents rank dilution when one
  retriever trails the other substantially.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from data.embeddings import tokenize
from data.vector_store import SearchResult


@dataclass
class BM25Index:
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        self.corpus_size = 0
        self.avg_doc_len = 0.0
        self.doc_lens: list[int] = []
        self.doc_freqs: dict[str, int] = defaultdict(int)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.idf: dict[str, float] = {}
        self.texts: list[str] = []
        self.metadata: list[dict] = []

    def index(self, texts: list[str], metadata: list[dict] | None = None) -> None:
        self.texts = list(texts)
        self.metadata = metadata or [{} for _ in texts]
        self.corpus_size = len(texts)
        self.doc_lens = []
        self.doc_freqs.clear()
        self.postings.clear()
        self.idf.clear()

        total_len = 0
        for doc_idx, text in enumerate(texts):
            tokens = tokenize(text)
            n_tokens = len(tokens)
            self.doc_lens.append(n_tokens)
            total_len += n_tokens

            tf = Counter(tokens)
            for term, freq in tf.items():
                self.postings[term].append((doc_idx, freq))
                self.doc_freqs[term] += 1

        self.avg_doc_len = total_len / self.corpus_size if self.corpus_size else 0.0
        # Standard Lucene/BM25 IDF precomputed once at index time
        for term, df in self.doc_freqs.items():
            self.idf[term] = math.log(1.0 + (self.corpus_size - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not self.corpus_size or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        scores: dict[int, float] = defaultdict(float)
        avgdl = self.avg_doc_len or 1.0

        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[term]:
                doc_len = self.doc_lens[doc_idx]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                scores[doc_idx] += idf * (numerator / denominator)

        if not scores:
            return []

        scored_indices = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [
            SearchResult(text=self.texts[i], score=score, metadata=self.metadata[i])
            for i, score in scored_indices[:top_k]
            if score > 0
        ]


def _doc_key(result: SearchResult) -> str:
    """Return a stable document identity key for fusion deduplication.

    Prefers explicit metadata identifiers (``doc_id``, ``id``,
    ``(source_id, chunk_id)``, or ``(source_id, start_word)``) so distinct
    documents or chunks with identical text do not collapse during rank fusion
    or score normalization. Falls back to raw text when no metadata identifier
    is present.
    """
    meta = result.metadata or {}
    if "doc_id" in meta and meta["doc_id"] is not None:
        return f"doc_id:{meta['doc_id']}"
    if "id" in meta and meta["id"] is not None:
        return f"id:{meta['id']}"
    if "source_id" in meta and meta["source_id"] is not None:
        if "chunk_id" in meta and meta["chunk_id"] is not None:
            return f"source:{meta['source_id']}#chunk:{meta['chunk_id']}"
        if "start_word" in meta and meta["start_word"] is not None:
            return f"source:{meta['source_id']}#word:{meta['start_word']}"
    return f"text:{result.text}"


def reciprocal_rank_fusion(
    ranked_lists: list[list[SearchResult]],
    k: int = 60,
    top_k: int = 5,
) -> list[SearchResult]:
    """Combines multiple ranked lists into a single fused ranking via RRF.

    score(d) = sum_{m in rankings} 1 / (k + rank_m(d))
    """
    if top_k <= 0:
        return []

    fused_scores: dict[str, float] = defaultdict(float)
    doc_registry: dict[str, SearchResult] = {}

    for ranked in ranked_lists:
        for rank, result in enumerate(ranked, start=1):
            key = _doc_key(result)
            doc_registry[key] = result
            fused_scores[key] += 1.0 / (k + rank)

    sorted_docs = sorted(fused_scores.items(), key=lambda item: (-item[1], item[0]))
    results: list[SearchResult] = []
    for key, score in sorted_docs[:top_k]:
        orig = doc_registry[key]
        fused_meta = {**orig.metadata, "rrf_score": score}
        results.append(SearchResult(text=orig.text, score=score, metadata=fused_meta))

    return results


def _minmax_normalize(results: list[SearchResult]) -> dict[str, float]:
    if not results:
        return {}
    scores = [r.score for r in results]
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-12:
        return {_doc_key(r): 1.0 for r in results}
    return {_doc_key(r): (r.score - lo) / (hi - lo) for r in results}


def convex_combination_fusion(
    dense_results: list[SearchResult],
    bm25_results: list[SearchResult],
    alpha: float = 0.7,
    top_k: int = 5,
) -> list[SearchResult]:
    """Combine dense and BM25 rankings using min-max calibrated convex fusion.

    score(d) = alpha * norm(dense(d)) + (1 - alpha) * norm(bm25(d))
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha!r}")
    if top_k <= 0 or (not dense_results and not bm25_results):
        return []

    doc_registry: dict[str, SearchResult] = {}
    for result in bm25_results:
        doc_registry[_doc_key(result)] = result
    for result in dense_results:
        doc_registry[_doc_key(result)] = result

    dense_norm = _minmax_normalize(dense_results)
    bm25_norm = _minmax_normalize(bm25_results)

    fused_scores: list[tuple[str, float]] = [
        (key, alpha * dense_norm.get(key, 0.0) + (1.0 - alpha) * bm25_norm.get(key, 0.0))
        for key in doc_registry
    ]
    fused_scores.sort(key=lambda item: (-item[1], item[0]))

    results: list[SearchResult] = []
    for key, score in fused_scores[:top_k]:
        orig = doc_registry[key]
        fused_meta = {**orig.metadata, "convex_score": score, "convex_alpha": alpha}
        results.append(SearchResult(text=orig.text, score=score, metadata=fused_meta))
    return results
