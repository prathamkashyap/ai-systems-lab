import pytest

from data.embeddings import HashedTfidfEmbedder
from data.pipeline import Document, RetrievalPipeline
from data.vector_store import VectorStore


def test_vector_store_search_returns_best_match_first():
    embedder = HashedTfidfEmbedder(dim=64)
    texts = [
        "The cat sat on the mat.",
        "Quantum computers use qubits for computation.",
        "Dogs are loyal animals that bark.",
    ]
    embedder.fit(texts)
    vectors = embedder.embed(texts)

    store = VectorStore(dim=64)
    store.add(vectors, texts)

    query_vec = embedder.embed(["Tell me about qubits and quantum computation"])[0]
    results = store.search(query_vec, top_k=2)

    assert len(results) == 2
    assert "Quantum" in results[0].text


def test_vector_store_len():
    embedder = HashedTfidfEmbedder(dim=32)
    texts = ["a b c", "d e f"]
    embedder.fit(texts)
    store = VectorStore(dim=32)
    store.add(embedder.embed(texts), texts)
    assert len(store) == 2


def test_retrieval_pipeline_end_to_end():
    docs = [
        Document(id="doc1", text="Python is a dynamically typed programming language. " * 5),
        Document(id="doc2", text="The Eiffel Tower is located in Paris, France. " * 5),
    ]
    pipeline = RetrievalPipeline(dim=128, chunk_size=50)
    n_chunks = pipeline.ingest(docs)
    assert n_chunks > 0
    assert len(pipeline) == n_chunks

    results = pipeline.query("Where is the Eiffel Tower?", top_k=1)
    assert len(results) == 1
    assert results[0].metadata["source_id"] == "doc2"


def test_retrieval_pipeline_empty_ingest():
    pipeline = RetrievalPipeline()
    assert pipeline.ingest([]) == 0
    assert pipeline.query("anything") == []


def test_retrieval_pipeline_incremental_ingest_consistency():
    pipeline = RetrievalPipeline(dim=128, chunk_size=50)
    n1 = pipeline.ingest([
        Document(
            id="batch1-postgres",
            text="PostgreSQL provides ACID transactions and MVCC concurrency control.",
            metadata={"batch": 1},
        )
    ])
    n2 = pipeline.ingest([
        Document(
            id="batch2-redis",
            text="Redis stores in-memory key-value structures for low-latency caching.",
            metadata={"batch": 2},
        )
    ])

    assert n1 > 0
    assert n2 > 0
    assert len(pipeline) == n1 + n2
    assert pipeline.bm25.corpus_size == n1 + n2

    for mode in ("vector", "bm25", "hybrid"):
        first_batch_hits = pipeline.query("PostgreSQL ACID transactions", top_k=2, mode=mode)
        second_batch_hits = pipeline.query("Redis key-value caching", top_k=2, mode=mode)
        assert any(r.metadata.get("source_id") == "batch1-postgres" for r in first_batch_hits), mode
        assert any(r.metadata.get("source_id") == "batch2-redis" for r in second_batch_hits), mode
        assert first_batch_hits[0].metadata.get("batch") == 1, mode
        assert second_batch_hits[0].metadata.get("batch") == 2, mode


def test_retrieval_pipeline_empty_second_ingest_preserves_existing_corpus():
    pipeline = RetrievalPipeline(dim=64, chunk_size=50)
    n1 = pipeline.ingest([
        Document(id="doc1", text="Kubernetes orchestrates containers across nodes.")
    ])
    assert pipeline.ingest([]) == 0
    assert len(pipeline) == n1
    assert pipeline.bm25.corpus_size == n1
    assert pipeline.query("Kubernetes containers", mode="bm25", top_k=1)[0].metadata["source_id"] == "doc1"


def test_retrieval_pipeline_incremental_matches_single_batch_scores():
    doc1 = Document(id="d1", text="SingleFlight deduplicates concurrent cache misses in inference gateways.")
    doc2 = Document(id="d2", text="Circuit breakers open when provider errors exceed the failure threshold.")

    single_batch = RetrievalPipeline(dim=128, chunk_size=50)
    single_batch.ingest([doc1, doc2])

    incremental = RetrievalPipeline(dim=128, chunk_size=50)
    incremental.ingest([doc1])
    incremental.ingest([doc2])

    for query in ("SingleFlight cache misses", "Circuit breakers failure threshold"):
        for mode in ("vector", "bm25", "hybrid"):
            expected = single_batch.query(query, top_k=2, mode=mode)
            actual = incremental.query(query, top_k=2, mode=mode)
            assert [(r.text, round(r.score, 9), r.metadata) for r in actual] == [
                (r.text, round(r.score, 9), r.metadata) for r in expected
            ]


def test_retrieval_pipeline_failed_incremental_ingest_preserves_corpus(monkeypatch):
    pipeline = RetrievalPipeline(dim=128, chunk_size=50)
    n1 = pipeline.ingest([
        Document(
            id="doc1",
            text="PostgreSQL provides ACID transactions and MVCC concurrency control.",
            metadata={"batch": 1},
        )
    ])

    baseline = {
        mode: [
            (r.text, round(r.score, 9), r.metadata)
            for r in pipeline.query("PostgreSQL ACID transactions", top_k=2, mode=mode)
        ]
        for mode in ("vector", "bm25", "hybrid")
    }

    def boom_embed(self, texts):
        raise RuntimeError("embed failure")

    monkeypatch.setattr(HashedTfidfEmbedder, "embed", boom_embed)
    with pytest.raises(RuntimeError, match="embed failure"):
        pipeline.ingest([
            Document(id="doc2", text="Redis stores in-memory key-value structures.")
        ])

    monkeypatch.undo()
    assert len(pipeline) == n1
    assert pipeline.bm25.corpus_size == n1
    for mode in ("vector", "bm25", "hybrid"):
        actual = [
            (r.text, round(r.score, 9), r.metadata)
            for r in pipeline.query("PostgreSQL ACID transactions", top_k=2, mode=mode)
        ]
        assert actual == baseline[mode]
        assert all(
            r.metadata.get("source_id") == "doc1"
            for r in pipeline.query("Redis key-value", top_k=2, mode=mode)
        )

    def boom_bm25(self, texts, metadata=None):
        raise RuntimeError("bm25 failure")

    monkeypatch.setattr("data.pipeline.BM25Index.index", boom_bm25)
    with pytest.raises(RuntimeError, match="bm25 failure"):
        pipeline.ingest([
            Document(id="doc3", text="Kubernetes orchestrates containers across nodes.")
        ])

    monkeypatch.undo()
    assert len(pipeline) == n1
    assert pipeline.bm25.corpus_size == n1
    for mode in ("vector", "bm25", "hybrid"):
        actual = [
            (r.text, round(r.score, 9), r.metadata)
            for r in pipeline.query("PostgreSQL ACID transactions", top_k=2, mode=mode)
        ]
        assert actual == baseline[mode]
        assert all(
            r.metadata.get("source_id") == "doc1"
            for r in pipeline.query("Kubernetes containers", top_k=2, mode=mode)
        )


@pytest.mark.parametrize("top_k", [0, -1, -5])
def test_nonpositive_top_k_returns_empty(top_k):
    pipeline = RetrievalPipeline(dim=64, chunk_size=50)
    pipeline.ingest([Document(id="doc1", text="Vector databases store embeddings.")])
    query_vec = pipeline.embedder.embed(["embeddings"])[0]
    assert pipeline.store.search(query_vec, top_k=top_k) == []
    for mode in ("vector", "bm25", "hybrid"):
        assert pipeline.query("embeddings", top_k=top_k, mode=mode) == []
