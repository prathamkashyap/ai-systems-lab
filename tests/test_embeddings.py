"""Offline unit tests for embedding backends, including OpenAICompatibleEmbedder."""

from __future__ import annotations

import numpy as np
import pytest

from data.embeddings import OpenAICompatibleEmbedder, cosine_similarity


def test_openai_compatible_embedder_normalizes_and_sorts() -> None:
    captured: dict = {}

    def fake_transport(url: str, payload: dict, headers: dict[str, str]) -> dict:
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = headers
        # Deliberately out of order to verify index sorting.
        return {
            "data": [
                {"index": 1, "embedding": [0.0, 4.0]},
                {"index": 0, "embedding": [3.0, 4.0]},
            ]
        }

    embedder = OpenAICompatibleEmbedder(
        model="nomic-embed-text",
        base_url="http://localhost:11434/v1/",
        api_key="test-key",
        transport=fake_transport,
    )
    embedder.fit(["ignored corpus"])
    vecs = embedder.embed(["first", "second"])

    assert captured["url"] == "http://localhost:11434/v1/embeddings"
    assert captured["payload"] == {"model": "nomic-embed-text", "input": ["first", "second"]}
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert embedder.dim == 2
    assert vecs.shape == (2, 2)
    np.testing.assert_allclose(vecs[0], [0.6, 0.8])
    np.testing.assert_allclose(vecs[1], [0.0, 1.0])
    assert cosine_similarity(vecs[1], vecs)[1] == pytest.approx(1.0)


def test_openai_compatible_embedder_empty_and_no_auth() -> None:
    def fail_transport(*_args) -> dict:
        raise AssertionError("transport should not be called for empty input")

    embedder = OpenAICompatibleEmbedder(api_key="", dim=3, transport=fail_transport)
    empty = embedder.embed([])
    assert empty.shape == (0, 3)


def test_openai_compatible_embedder_omits_auth_header_when_empty() -> None:
    seen_headers: dict[str, str] = {}

    def fake_transport(_url: str, _payload: dict, headers: dict[str, str]) -> dict:
        seen_headers.update(headers)
        return {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}

    embedder = OpenAICompatibleEmbedder(api_key="", transport=fake_transport)
    embedder.embed(["hello"])
    assert "Authorization" not in seen_headers


def test_openai_compatible_embedder_validates_dim_and_count() -> None:
    def wrong_dim(_url: str, _payload: dict, _headers: dict[str, str]) -> dict:
        return {"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]}

    with pytest.raises(ValueError, match="Expected embedding dim 2, got 3"):
        OpenAICompatibleEmbedder(dim=2, transport=wrong_dim).embed(["hi"])

    def wrong_count(_url: str, _payload: dict, _headers: dict[str, str]) -> dict:
        return {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}

    with pytest.raises(ValueError, match="Expected 2 embeddings, got 1"):
        OpenAICompatibleEmbedder(transport=wrong_count).embed(["a", "b"])
