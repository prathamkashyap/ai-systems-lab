"""Run an offline RAG evaluation comparison across vector, bm25, and hybrid modes.

    python -m ai.eval
"""

from __future__ import annotations

from ai.eval.rag_eval import _run_cli_demo

if __name__ == "__main__":
    _run_cli_demo()
