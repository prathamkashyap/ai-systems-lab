# Reproducing Benchmarks & Paper Results

Every result in this repository and the accompanying 13-page IEEE manuscript (`paper/ai_systems_lab_paper.pdf`) can be reproduced using free, local, or free-tier tools.

## 1. Local Offline Verification (No GPU, Zero API Keys)

```bash
pip install -e ".[dev]"
make verify          # ruff check ., pytest -q, examples.quickstart, ai.eval
make paper-verify    # python scripts/verify_paper_archive.py
```

`make paper-verify` validates required files in `paper/` and `colab/`, Python syntax across both Colab notebooks, the LaTeX source zip (including all 8 vector PDF figures and `55/55` BibTeX citation hygiene), the Phase 2 results JSON schema, and README freshness.

## 2. Deterministic Offline Gateway & RAG Sweeps

```bash
python -m benchmarks.latency_bench --runs 3 --concurrency 1,4,8
python -m benchmarks.latency_bench --n 200 --window-ms 50 --json results.json
python -m benchmarks.fault_bench
python -m benchmarks.paper_experiments
```

- `latency_bench` reproduces micro-batch concurrency scaling (`c=1,4,8` at `W=50ms`), `SingleFlight` coalescing, and TTL+LRU cache hits against `MockProvider(base_latency_ms=15.0, jitter_ms=5.0)`.
- `fault_bench` reproduces circuit-breaker fast-fail, exclusive `HALF_OPEN` probe admission (`1/16`), and `SingleFlight` cancellation isolation.
- `paper_experiments` writes `benchmarks/results/paper_experiments.json`.

## 3. Phase 1 — Live Tesla T4 GPU & Ollama (`qwen2.5:3b`)

Open [`colab/ai_systems_lab_experiments.ipynb`](colab/ai_systems_lab_experiments.ipynb) in Google Colab with a free **T4 GPU** runtime and run all cells top to bottom.

The notebook reproduces:
- BEIR SciFact retrieval (`BAAI/bge-small-en-v1.5`, BM25, 256-d hashed TF-IDF, 2-way and 3-way unweighted RRF at `k=60, P=50`) with 10,000-resample paired bootstrap CIs and Wilcoxon tests.
- Live Ollama `qwen2.5:3b` gateway benchmarks:
  - **B1:** `SingleFlight` duplicate-ratio sweep (`r=0.90`: `20 -> 3` calls, `6.41x` speedup).
  - **B2:** Streaming `TTFT` / `TPOT` and OLS total-latency fit (`R^2 = 0.9986`).
  - **B3:** Circuit-breaker failover under injected `50 ms` outage.

Archived outputs live in `colab/ai_systems_lab_colab_results.zip`.

## 4. Phase 2 — Multi-Domain BEIR, Convex Fusion & Reranking

Open [`colab/ai_systems_lab_phase2_rag.ipynb`](colab/ai_systems_lab_phase2_rag.ipynb) in Google Colab with a free **T4 GPU** runtime and run all cells top to bottom.

The notebook evaluates **SciFact**, **NFCorpus**, **FiQA**, and **ArguAna** (75,128 documents, 2,677 test queries):
- Enforces strict BEIR ArguAna self-document exclusion (`EXCLUDE_SELF_DOCS_FOR = {"arguana"}`, fetching `CANDIDATE_POOL + 1 = 51` candidates and removing `doc_id == qid` before fusion, reranking, and evaluation).
- Keeps `arguana_unexcluded` as a side-by-side control entry in `phase2_multibeir_rag_results.json`.
- Evaluates *a priori* calibrated convex fusion (`alpha = 0.70`) and cross-encoder reranking (`BAAI/bge-reranker-base`, FP16) over both RRF top-25 and Convex top-25 pools.

Archived outputs live in `colab/ai_systems_lab_phase2_results.zip`.

## 5. Building the LaTeX Paper Locally or on Overleaf

Upload `paper/ai_systems_lab_paper_source.zip` to Overleaf (`pdfLaTeX`), or build locally:

```bash
unzip paper/ai_systems_lab_paper_source.zip -d build_paper
cd build_paper
pdflatex ai_systems_lab_paper.tex
bibtex ai_systems_lab_paper
pdflatex ai_systems_lab_paper.tex
pdflatex ai_systems_lab_paper.tex
```
