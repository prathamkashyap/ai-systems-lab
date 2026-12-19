# ADR 0005: Hybrid retrieval with RRF and calibrated convex fusion

## Status
Accepted (updated in `v1.2.0`)

## Context
Pure vector search (dense embeddings) excels at semantic understanding but struggles with exact keyword
matches, domain acronyms, variable names, and error codes. Conversely, pure BM25 lexical search misses
paraphrases and semantic synonyms. Combining raw similarity scores from different algorithms is fragile
due to disparate score scales, while unweighted rank fusion can dilute a strong primary retriever when
a secondary ranker trails substantially.

## Decision
Implement inverted-index `BM25Index`, `reciprocal_rank_fusion`, and `convex_combination_fusion` in `data/hybrid.py`:
- Compute dense top-K results via cosine similarity on the vector index.
- Compute sparse top-K results via inverted-index Okapi BM25 ($k_1 = 1.5$, $b = 0.75$).
- Key fusion deduplication by explicit metadata identifiers (`doc_id`, `id`, `(source_id, chunk_id)`, or `(source_id, start_word)` via `_doc_key()`) rather than raw text, so distinct records with identical text do not collapse.
- Support both fusion strategies:
  - **RRF (`mode="hybrid"`):** $\text{RRF\_Score}(d) = \sum_{m \in \{\text{vector}, \text{bm25}\}} \frac{1}{k + \text{rank}_m(d)}$ with $k = 60$.
  - **Min–max calibrated convex fusion (`mode="convex"`, default `alpha=0.7`):** $\text{score}(d) = \alpha \cdot \text{norm}(\text{dense}(d)) + (1 - \alpha) \cdot \text{norm}(\text{bm25}(d))$.
- Unified `RetrievalPipeline.query(text, mode="hybrid" | "convex" | "vector" | "bm25", alpha=0.7)` interface.

## Consequences
- **Positive:** Strong recall and precision across both keyword queries and natural-language questions, with calibrated convex fusion preventing rank dilution on imbalanced domains.
- **Positive:** Zero external dependencies (no Elasticsearch / Java / external search engine required).
- **Positive:** Stable metadata keying preserves distinct documents and chunks that share boilerplate text.
