"""Ties chunking, embedding, BM25 indexing, and vector search into one
unified retrieval pipeline supporting dense, lexical, hybrid (RRF), and
calibrated convex fusion search.

    pipeline = RetrievalPipeline()
    pipeline.ingest(documents)                      # chunk -> embed -> index (vector + bm25)
    results = pipeline.query("...", mode="convex")  # min-max convex fusion (default alpha=0.7)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Literal

from data.chunking import Chunk, chunk_by_sentences
from data.embeddings import HashedTfidfEmbedder
from data.hybrid import BM25Index, convex_combination_fusion, reciprocal_rank_fusion
from data.vector_store import SearchResult, VectorStore


@dataclass
class Document:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


class RetrievalPipeline:
    def __init__(self, dim: int = 512, chunk_size: int = 200) -> None:
        self.dim = dim
        self.embedder = HashedTfidfEmbedder(dim=dim)
        self.store = VectorStore(dim=dim)
        self.bm25 = BM25Index()
        self.chunk_size = chunk_size
        self._chunks: list[Chunk] = []
        self._metadata: list[dict] = []

    def ingest(self, documents: list[Document]) -> int:
        """Chunk every document, fit the embedder's IDF weights on the full
        accumulated chunk corpus, and rebuild VectorStore and BM25 index so
        repeated ingestion stays consistent across all search modes.

        Builds candidate state before swapping active attributes so a failed
        ingestion leaves the existing corpus intact. Rebuilding the full
        corpus trades O(N) re-indexing cost per batch for exact IDF/BM25 parity.
        Returns the number of chunks newly indexed.
        """
        new_chunks: list[Chunk] = []
        for doc in documents:
            new_chunks.extend(
                chunk_by_sentences(doc.text, max_words=self.chunk_size, source_id=doc.id)
            )
        if not new_chunks:
            return 0

        doc_meta_by_id = {d.id: d.metadata for d in documents}
        new_metadata = [
            {
                "source_id": c.source_id,
                "start_word": c.start_word,
                **doc_meta_by_id.get(c.source_id, {}),
            }
            for c in new_chunks
        ]

        candidate_chunks = [*self._chunks, *new_chunks]
        candidate_metadata = [*self._metadata, *new_metadata]
        all_texts = [c.text for c in candidate_chunks]

        candidate_embedder = copy.deepcopy(self.embedder)
        candidate_embedder.fit(all_texts)
        vectors = candidate_embedder.embed(all_texts)

        candidate_store = VectorStore(dim=self.dim)
        candidate_store.add(vectors, all_texts, list(candidate_metadata))

        candidate_bm25 = BM25Index(k1=self.bm25.k1, b=self.bm25.b)
        candidate_bm25.index(all_texts, list(candidate_metadata))

        self._chunks = candidate_chunks
        self._metadata = candidate_metadata
        self.embedder = candidate_embedder
        self.store = candidate_store
        self.bm25 = candidate_bm25
        return len(new_chunks)

    def query(
        self,
        text: str,
        top_k: int = 5,
        mode: Literal["vector", "bm25", "hybrid", "convex"] = "vector",
        alpha: float = 0.7,
    ) -> list[SearchResult]:
        if not self._chunks or top_k <= 0:
            return []

        if mode == "bm25":
            return self.bm25.search(text, top_k=top_k)
        if mode == "vector":
            query_vector = self.embedder.embed([text])[0]
            return self.store.search(query_vector, top_k=top_k)
        if mode == "hybrid":
            query_vector = self.embedder.embed([text])[0]
            vector_results = self.store.search(query_vector, top_k=top_k * 2)
            bm25_results = self.bm25.search(text, top_k=top_k * 2)
            return reciprocal_rank_fusion([vector_results, bm25_results], top_k=top_k)
        if mode == "convex":
            query_vector = self.embedder.embed([text])[0]
            vector_results = self.store.search(query_vector, top_k=top_k * 2)
            bm25_results = self.bm25.search(text, top_k=top_k * 2)
            return convex_combination_fusion(vector_results, bm25_results, alpha=alpha, top_k=top_k)

        raise ValueError(f"Unknown query mode: {mode!r}")

    def __len__(self) -> int:
        return len(self.store)
