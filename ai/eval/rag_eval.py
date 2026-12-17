"""RAG (Retrieval-Augmented Generation) Evaluation Suite.

Provides standardized evaluation metrics for retrieval and generation quality:
- Context Precision: Measures if retrieved context ranks relevant documents first (Mean Reciprocal Rank).
- Context Recall: Measures what fraction of ground truth relevant documents were retrieved.
- Keyword Coverage: Checks whether the expected factual key terms are present in the generation.
- Faithfulness / Groundedness: Measures whether the generated answer claims are supported by
  the retrieved context (hallucination reduction).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from data.embeddings import tokenize

_TASKS_DIR = Path(__file__).parent / "tasks"
DEFAULT_CORPUS_PATH = _TASKS_DIR / "rag_corpus.jsonl"
DEFAULT_EVAL_PATH = _TASKS_DIR / "rag_eval.jsonl"


@dataclass
class RAGTask:
    id: str
    question: str
    ground_truth: str = ""
    relevant_source_ids: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    category: str = ""


@dataclass
class RAGResult:
    task_id: str
    question: str
    retrieved_source_ids: list[str]
    retrieved_contexts: list[str]
    generated_answer: str

    context_precision: float = 0.0
    context_recall: float = 0.0
    keyword_coverage: float = 0.0
    faithfulness: float = 0.0


@dataclass
class RAGEvalSummary:
    n_tasks: int
    mean_context_precision: float
    mean_context_recall: float
    mean_keyword_coverage: float
    mean_faithfulness: float
    results: list[RAGResult]

    def to_dict(self) -> dict:
        return {
            "n_tasks": self.n_tasks,
            "mean_context_precision": round(self.mean_context_precision, 4),
            "mean_context_recall": round(self.mean_context_recall, 4),
            "mean_keyword_coverage": round(self.mean_keyword_coverage, 4),
            "mean_faithfulness": round(self.mean_faithfulness, 4),
            "results": [r.__dict__ for r in self.results],
        }


def load_rag_corpus(path: str | Path = DEFAULT_CORPUS_PATH) -> list[dict]:
    """Load corpus rows ({id, text, metadata?}) from a JSONL file."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_rag_tasks(path: str | Path = DEFAULT_EVAL_PATH) -> list[RAGTask]:
    """Load RAGTask definitions from a JSONL file."""
    tasks = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tasks.append(
                RAGTask(
                    id=row["id"],
                    question=row["question"],
                    ground_truth=row.get("ground_truth", ""),
                    relevant_source_ids=row.get("relevant_source_ids", []),
                    keywords=row.get("keywords", []),
                    category=row.get("category", ""),
                )
            )
    return tasks


def compute_context_precision(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """Mean Reciprocal Rank (MRR) / Precision score for retrieved source IDs."""
    if not relevant_ids:
        return 1.0
    if not retrieved_ids:
        return 0.0

    target_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in target_set:
            return 1.0 / rank
    return 0.0


def compute_context_recall(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """Fraction of relevant sources retrieved."""
    if not relevant_ids:
        return 1.0
    if not retrieved_ids:
        return 0.0

    target_set = set(relevant_ids)
    retrieved_set = set(retrieved_ids)
    hits = sum(1 for rid in target_set if rid in retrieved_set)
    return hits / len(target_set)


def compute_keyword_coverage(answer: str, keywords: list[str]) -> float:
    """Fraction of expected keywords present in the generated answer."""
    if not keywords:
        return 1.0
    lowered = answer.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lowered)
    return hits / len(keywords)


def compute_faithfulness(answer: str, retrieved_contexts: list[str]) -> float:
    """Estimates lexical groundedness of the generated answer within the retrieved contexts.

    Computes token overlap between content tokens of the answer and the context text.
    """
    if not answer.strip():
        return 0.0
    if not retrieved_contexts:
        return 0.0

    context_tokens = set()
    for ctx in retrieved_contexts:
        context_tokens.update(tokenize(ctx))

    answer_tokens = tokenize(answer)
    if not answer_tokens:
        return 0.0

    # Filter trivial stop words for groundedness check
    stop_words = {
        "a", "an", "the", "in", "on", "at", "to", "for", "of", "and", "or", "is",
        "are", "was", "were", "it", "this", "that", "with", "by", "as", "from",
    }
    content_tokens = [t for t in answer_tokens if t not in stop_words and len(t) > 2]
    if not content_tokens:
        return 1.0

    hits = sum(1 for t in content_tokens if t in context_tokens)
    return hits / len(content_tokens)


class RAGEvaluator:
    """Evaluates RAG outputs against defined RAG benchmark tasks."""

    def __init__(self, tasks: list[RAGTask]) -> None:
        self.tasks = tasks

    def evaluate_result(self, task: RAGTask, retrieved_ids: list[str], contexts: list[str], answer: str) -> RAGResult:
        prec = compute_context_precision(retrieved_ids, task.relevant_source_ids)
        rec = compute_context_recall(retrieved_ids, task.relevant_source_ids)
        kw = compute_keyword_coverage(answer, task.keywords)
        faith = compute_faithfulness(answer, contexts)

        return RAGResult(
            task_id=task.id,
            question=task.question,
            retrieved_source_ids=retrieved_ids,
            retrieved_contexts=contexts,
            generated_answer=answer,
            context_precision=prec,
            context_recall=rec,
            keyword_coverage=kw,
            faithfulness=faith,
        )

    def evaluate_all(self, results: list[RAGResult]) -> RAGEvalSummary:
        if not results:
            return RAGEvalSummary(0, 0.0, 0.0, 0.0, 0.0, [])

        return RAGEvalSummary(
            n_tasks=len(results),
            mean_context_precision=sum(r.context_precision for r in results) / len(results),
            mean_context_recall=sum(r.context_recall for r in results) / len(results),
            mean_keyword_coverage=sum(r.keyword_coverage for r in results) / len(results),
            mean_faithfulness=sum(r.faithfulness for r in results) / len(results),
            results=results,
        )


def _run_cli_demo(top_k: int = 2) -> None:
    """Run an offline RAG evaluation comparison across vector, bm25, and hybrid modes."""
    from data.pipeline import Document, RetrievalPipeline

    corpus_rows = load_rag_corpus()
    tasks = load_rag_tasks()
    documents = [
        Document(id=row["id"], text=row["text"], metadata=row.get("metadata", {}))
        for row in corpus_rows
    ]

    pipeline = RetrievalPipeline(dim=256, chunk_size=80)
    pipeline.ingest(documents)
    evaluator = RAGEvaluator(tasks)

    print(f"RAG evaluation: {len(documents)} docs, {len(tasks)} queries, top_k={top_k}")
    print("mode   | n  | precision@MRR | recall | keyword_cov | faithfulness")
    print("-" * 65)

    per_mode_category: dict[str, dict[str, list[RAGResult]]] = {}
    for mode in ("vector", "bm25", "hybrid"):
        results: list[RAGResult] = []
        by_cat: dict[str, list[RAGResult]] = defaultdict(list)
        for task in tasks:
            hits = pipeline.query(task.question, top_k=top_k, mode=mode)
            ids = [h.metadata.get("source_id", "") for h in hits]
            contexts = [h.text for h in hits]
            answer = " ".join(contexts[:1])
            res = evaluator.evaluate_result(task, ids, contexts, answer)
            results.append(res)
            by_cat[task.category or "general"].append(res)
        per_mode_category[mode] = by_cat
        summary = evaluator.evaluate_all(results)
        print(
            f"{mode:<6} | {summary.n_tasks:<2} | "
            f"{summary.mean_context_precision:<13.4f} | "
            f"{summary.mean_context_recall:<6.4f} | "
            f"{summary.mean_keyword_coverage:<11.4f} | "
            f"{summary.mean_faithfulness:.4f}"
        )

    categories = sorted({t.category or "general" for t in tasks})
    print(f"\nPer-category recall (top_k={top_k}):")
    print("category      | vector | bm25   | hybrid")
    print("-" * 42)
    for cat in categories:
        vals = []
        for mode in ("vector", "bm25", "hybrid"):
            cat_results = per_mode_category[mode][cat]
            mean_rec = sum(r.context_recall for r in cat_results) / len(cat_results)
            vals.append(f"{mean_rec:.4f}")
        print(f"{cat:<13} | {vals[0]} | {vals[1]} | {vals[2]}")
