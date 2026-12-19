import math

import pytest

from data.hybrid import BM25Index, convex_combination_fusion, reciprocal_rank_fusion
from data.pipeline import Document, RetrievalPipeline
from data.vector_store import SearchResult


def test_bm25_exact_keyword_matching():
    index = BM25Index()
    texts = [
        "Kubernetes orchestrates containerized services in production clusters.",
        "PostgreSQL is an ACID compliant relational database.",
        "PyTorch provides tensor computation and deep neural networks.",
    ]
    index.index(texts)

    results = index.search("PostgreSQL relational database", top_k=1)
    assert len(results) == 1
    assert "PostgreSQL" in results[0].text
    assert results[0].score > 0


def test_bm25_inverted_index_exact_formula_and_edge_cases():
    index = BM25Index(k1=1.5, b=0.75)
    assert index.search("anything", top_k=5) == []

    texts = [
        "alpha beta alpha",
        "beta gamma",
        "delta epsilon",
    ]
    index.index(texts)
    assert index.search("alpha", top_k=0) == []
    assert index.search("unknownword", top_k=3) == []

    res = index.search("alpha", top_k=3)
    assert len(res) == 1
    # Verify exact Okapi BM25 score for "alpha" in doc 0 (tf=2, df=1, N=3, dl=3, avgdl=7/3)
    idf = math.log(1.0 + (3 - 1 + 0.5) / (1 + 0.5))
    expected = idf * (2 * 2.5) / (2 + 1.5 * (1 - 0.75 + 0.75 * (3 / (7 / 3))))
    assert res[0].score == pytest.approx(expected, rel=1e-9)


def test_reciprocal_rank_fusion():
    list_a = [
        SearchResult(text="doc-1", score=0.9, metadata={"id": "1"}),
        SearchResult(text="doc-2", score=0.8, metadata={"id": "2"}),
    ]
    list_b = [
        SearchResult(text="doc-2", score=10.0, metadata={"id": "2"}),
        SearchResult(text="doc-3", score=5.0, metadata={"id": "3"}),
    ]

    fused = reciprocal_rank_fusion([list_a, list_b], k=60, top_k=3)
    assert len(fused) == 3
    # doc-2 appeared high in both list_a (rank 2) and list_b (rank 1), so it should rank first in fused RRF
    assert fused[0].text == "doc-2"
    assert "rrf_score" in fused[0].metadata
    assert reciprocal_rank_fusion([list_a, list_b], top_k=0) == []


def test_convex_combination_fusion_weights_and_validation():
    dense = [
        SearchResult(text="doc-dense", score=0.95, metadata={"id": "d"}),
        SearchResult(text="doc-mid", score=0.50, metadata={"id": "m"}),
        SearchResult(text="doc-low", score=0.10, metadata={"id": "l"}),
    ]
    bm25 = [
        SearchResult(text="doc-lex", score=12.0, metadata={"id": "x"}),
        SearchResult(text="doc-mid", score=6.0, metadata={"id": "m"}),
        SearchResult(text="doc-low", score=0.0, metadata={"id": "l"}),
    ]

    # alpha=0.7 favors dense top item over lexical-only top item
    fused = convex_combination_fusion(dense, bm25, alpha=0.7, top_k=4)
    assert fused[0].text == "doc-dense"
    assert fused[0].metadata["convex_alpha"] == 0.7
    assert "convex_score" in fused[0].metadata

    # alpha=0.0 matches lexical ranking strictly
    lex_only = convex_combination_fusion(dense, bm25, alpha=0.0, top_k=2)
    assert lex_only[0].text == "doc-lex"

    # alpha=1.0 matches dense ranking strictly
    dense_only = convex_combination_fusion(dense, bm25, alpha=1.0, top_k=2)
    assert dense_only[0].text == "doc-dense"

    # Edge cases & validation
    assert convex_combination_fusion([], [], top_k=5) == []
    assert convex_combination_fusion(dense, bm25, top_k=0) == []
    # Constant-score list normalizes safely to 1.0
    const_res = convex_combination_fusion(
        [SearchResult(text="solo", score=0.42, metadata={})], [], alpha=0.7, top_k=1
    )
    assert const_res[0].score == pytest.approx(0.7)

    with pytest.raises(ValueError):
        convex_combination_fusion(dense, bm25, alpha=1.2)
    with pytest.raises(ValueError):
        convex_combination_fusion(dense, bm25, alpha=-0.1)


def test_retrieval_pipeline_hybrid_and_convex_modes():
    docs = [
        Document(id="k8s", text="Kubernetes handles horizontal pod autoscaling and deployment rollouts."),
        Document(id="redis", text="Redis is an in-memory key-value cache and data structure store."),
    ]
    pipeline = RetrievalPipeline(dim=128, chunk_size=50)
    pipeline.ingest(docs)

    results_rrf = pipeline.query("in-memory key-value cache", mode="hybrid", top_k=1)
    assert len(results_rrf) == 1
    assert results_rrf[0].metadata["source_id"] == "redis"
    assert "rrf_score" in results_rrf[0].metadata

    results_cvx = pipeline.query("in-memory key-value cache", mode="convex", alpha=0.7, top_k=1)
    assert len(results_cvx) == 1
    assert results_cvx[0].metadata["source_id"] == "redis"
    assert "convex_score" in results_cvx[0].metadata


def test_fusion_preserves_distinct_ids_with_identical_text():
    duplicate_text = "Shared boilerplate text appearing in two distinct records."
    list_a = [
        SearchResult(text=duplicate_text, score=0.9, metadata={"doc_id": "doc-a"}),
        SearchResult(text=duplicate_text, score=0.7, metadata={"doc_id": "doc-b"}),
    ]
    list_b = [
        SearchResult(text=duplicate_text, score=10.0, metadata={"doc_id": "doc-a"}),
    ]

    rrf = reciprocal_rank_fusion([list_a, list_b], k=60, top_k=5)
    assert [r.metadata["doc_id"] for r in rrf] == ["doc-a", "doc-b"]

    cvx = convex_combination_fusion(list_a, list_b, alpha=0.7, top_k=5)
    assert [r.metadata["doc_id"] for r in cvx] == ["doc-a", "doc-b"]
    assert cvx[0].score == pytest.approx(1.0)
    assert cvx[1].score == pytest.approx(0.0)


def test_fusion_distinguishes_source_chunk_pairs_and_falls_back_to_text():
    shared = "Repeated paragraph across chunks."
    list_a = [
        SearchResult(text=shared, score=0.9, metadata={"source_id": "s1", "chunk_id": 0}),
        SearchResult(text=shared, score=0.8, metadata={"source_id": "s1", "chunk_id": 1}),
    ]
    rrf = reciprocal_rank_fusion([list_a], k=60, top_k=5)
    assert len(rrf) == 2
    assert {(r.metadata["source_id"], r.metadata["chunk_id"]) for r in rrf} == {
        ("s1", 0),
        ("s1", 1),
    }

    # Without any ID metadata, identical text still deduplicates as before.
    no_meta = [
        SearchResult(text=shared, score=0.9, metadata={}),
        SearchResult(text=shared, score=0.8, metadata={}),
    ]
    assert len(reciprocal_rank_fusion([no_meta], k=60, top_k=5)) == 1
    assert len(convex_combination_fusion(no_meta, [], alpha=0.7, top_k=5)) == 1


def test_fusion_distinguishes_source_start_word_pairs():
    shared = "Repeated paragraph across pipeline chunks."
    chunks = [
        SearchResult(text=shared, score=0.9, metadata={"source_id": "s1", "start_word": 0}),
        SearchResult(text=shared, score=0.8, metadata={"source_id": "s1", "start_word": 120}),
    ]
    assert len(reciprocal_rank_fusion([chunks], k=60, top_k=5)) == 2
    assert len(convex_combination_fusion(chunks, [], alpha=0.7, top_k=5)) == 2
