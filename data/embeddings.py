"""A dependency-light embedding backend.

Rather than requiring a downloaded neural embedding model (heavy, and not
available in restricted/offline environments like CI), this implements
hashed TF-IDF: terms are hashed into a fixed-size vector space, weighted by
inverse document frequency fit on the corpus, and L2-normalized. It's a
well-understood, fast, zero-download baseline — good enough to demonstrate
(and unit test) a real chunk -> embed -> index -> search pipeline, and a
drop-in seam (`Embedder` protocol) for swapping in a real model later.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections import Counter
from collections.abc import Callable
from typing import Protocol

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")

EmbeddingTransport = Callable[[str, dict, dict[str, str]], dict]


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Embedder(Protocol):
    dim: int

    def fit(self, corpus: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashedTfidfEmbedder:
    def __init__(self, dim: int = 512, seed: int = 0) -> None:
        self.dim = dim
        self.seed = seed
        self._idf: np.ndarray | None = None

    def _hash(self, token: str) -> int:
        # Stable hash independent of PYTHONHASHSEED.
        h = 2166136261
        for ch in token:
            h ^= ord(ch)
            h = (h * 16777619) & 0xFFFFFFFF
        return (h ^ self.seed) % self.dim

    def _term_freq_vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        tokens = tokenize(text)
        if not tokens:
            return vec
        counts = Counter(tokens)
        for token, count in counts.items():
            vec[self._hash(token)] += count
        return vec

    def fit(self, corpus: list[str]) -> None:
        """Compute inverse-document-frequency weights from a reference corpus."""
        doc_freq = np.zeros(self.dim, dtype=np.float64)
        n_docs = max(1, len(corpus))
        for doc in corpus:
            tokens = set(tokenize(doc))
            for token in tokens:
                doc_freq[self._hash(token)] += 1
        self._idf = np.log((n_docs + 1) / (doc_freq + 1)) + 1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._idf is None:
            # Fall back to unweighted term frequency if fit() wasn't called.
            idf = np.ones(self.dim, dtype=np.float64)
        else:
            idf = self._idf

        vectors = np.vstack([self._term_freq_vector(t) for t in texts]) if texts else np.zeros((0, self.dim))
        vectors = vectors * idf
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


class OpenAICompatibleEmbedder:
    """Optional Embedder backed by any OpenAI-compatible ``/embeddings`` endpoint.

    Works with OpenAI, Ollama (``http://localhost:11434/v1``), vLLM, or any
    custom server implementing the standard ``POST /embeddings`` JSON schema.
    Uses only the Python standard library so zero extra dependencies are added.
    ``HashedTfidfEmbedder`` remains the default zero-network backend.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        dim: int = 0,
        timeout_s: float = 30.0,
        transport: EmbeddingTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.dim = dim
        self.timeout_s = timeout_s
        self._transport = transport

    def fit(self, corpus: list[str]) -> None:
        """No-op: neural embedding endpoints do not require corpus fitting."""
        return

    def _post(self, url: str, payload: dict, headers: dict[str, str]) -> dict:
        if self._transport is not None:
            return self._transport(url, payload, headers)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float64)

        url = f"{self.base_url}/embeddings"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {"model": self.model, "input": texts}
        response = self._post(url, payload, headers)
        items = sorted(response["data"], key=lambda row: row.get("index", 0))
        vectors = np.asarray([row["embedding"] for row in items], dtype=np.float64)

        if vectors.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {vectors.shape}")
        if vectors.shape[0] != len(texts):
            raise ValueError(f"Expected {len(texts)} embeddings, got {vectors.shape[0]}")

        if self.dim == 0:
            self.dim = int(vectors.shape[1])
        elif vectors.shape[1] != self.dim:
            raise ValueError(f"Expected embedding dim {self.dim}, got {vectors.shape[1]}")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """query: (dim,), matrix: (n, dim), both assumed L2-normalized -> (n,) scores."""
    if matrix.shape[0] == 0:
        return np.zeros(0)
    return matrix @ query
