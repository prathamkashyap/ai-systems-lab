# Research Paper & Reproducible Evaluation Archive

This directory archives the final compiled IEEE two-column manuscript and Overleaf-ready LaTeX source bundle for:

> **Coalescing, Bounded Concurrency, and Rank-Fusion Trade-offs in Self-Hosted LLM Inference Gateways and Hybrid RAG Pipelines**
> Pratham Kashyap (`pratham.23bai10455@vitbhopal.ac.in`), SCAI, VIT Bhopal University

## Files

- `ai_systems_lab_paper.pdf` — Final 13-page IEEE two-column manuscript (15 tables, 9 vector figures, 2 algorithms, 15 equations including the piecewise `SingleFlight` model in Eq. (11), 55 verified BibTeX references).
- `ai_systems_lab_paper_source.zip` — Complete Overleaf/LaTeX source bundle (`ai_systems_lab_paper.tex`, `references.bib`, and all 8 vector PDF figures).

## Evaluation Phases Conducted

1. **Controlled Offline Sweeps (`benchmarks/paper_experiments.py`)**
   - Environment: Python 3.14.6, Apple M1 (`arm64`), `MockProvider(base_latency_ms=15.0, jitter_ms=5.0)`, 3 runs per point (`n=200`).
   - Results: `benchmarks/results/paper_experiments.json`.
   - Key findings: micro-batch concurrency `c: 1 -> 8` at `W=50ms` scales `168.57 -> 1,264.60 req/s` (`7.50x`); `SingleFlight` call reduction follows the piecewise model `C_SF(N, r) = N` for `N_d = 0` and `1 + (N - N_d)` for `N_d >= 1` (`98.5%` cut at `r=0.99`, `eta(200, 0) = 0`); circuit-breaker fast-fail improves `28.584 -> 7.280 ms` (`3.93x`); exclusive `HALF_OPEN` probe admits `1/16` arrivals; cancellation isolation preserves `10/10` surviving callers with `1` execution.

2. **Phase 1 — Live Tesla T4 GPU Benchmarks (`colab/ai_systems_lab_experiments.ipynb`)**
   - Environment: NVIDIA Tesla T4 (`15,360 MiB`), Python 3.13.18, PyTorch 2.14.1.
   - Outputs archived in `colab/ai_systems_lab_colab_results.zip`:
     - `rag_scifact_results.json`: BEIR SciFact (5,183 docs, 300 test queries), `BAAI/bge-small-en-v1.5` vs `BM25` vs `HashedTfidf(256-d)` vs 2-way and 3-way unweighted RRF (`k=60, P=50`), 10,000-resample paired bootstrap 95% CIs, and two-sided Wilcoxon tests.
     - `llm_gateway_ollama_results.json`: Live Ollama `qwen2.5:3b` (100% GPU):
       - **B1 (`SingleFlight` sweep):** `r=0.90` reduces calls `20 -> 3`, wall time `10.44s -> 1.63s` (`6.41x` speedup, `12.27 req/s`).
       - **B2 (Streaming TTFT/TPOT):** `TTFT=52.86 ± 2.93 ms`, `TPOT=16.10 ± 0.12 ms/chunk`, OLS fit `T_total = 16.05 * L_out + 38.13 ms` (`R^2 = 0.9986`).
       - **B3 (Circuit-breaker failover):** Trips `OPEN` at request 2 (`theta_f=3`), saving `49.95 ms/req` of a `50 ms` injected outage.

3. **Phase 2 — Multi-Domain BEIR, Calibrated Convex Fusion & Reranking (`colab/ai_systems_lab_phase2_rag.ipynb`)**
   - Datasets: SciFact (5,183 docs, 300q), NFCorpus (3,633 docs, 323q), FiQA (57,638 docs, 648q), ArguAna (8,674 docs, 1,406q; strict self-document exclusion stripping `doc_id == qid` from a `51`-candidate pool down to `P=50`, alongside `arguana_unexcluded` control) — 75,128 docs and 2,677 test queries total.
   - Outputs archived in `colab/ai_systems_lab_phase2_results.zip` (`phase2_multibeir_rag_results.json`, `phase2_preview.png`).
   - Key findings (with Holm-Bonferroni correction across `m=24` primary comparisons, `alpha_FWER=0.05`, yielding **15/24** significant results; reranking tests in the primary table cover `Rerank (RRF top-25)` vs `BGE-small`, while `Rerank (Convex top-25)` is reported separately):
     - Three-way unweighted RRF degrades significantly on 4/4 domains (`p_adj <= 4.65e-5`).
     - Two-way unweighted RRF trails `BGE-small` on FiQA (`-0.0531`, `p_adj = 9.32e-8`) and strict ArguAna (`0.5691` vs `0.5973`, `-0.0282`, `p_adj = 2.84e-3`).
     - Fixed *a priori* min-max calibrated convex fusion (`alpha = 0.70`) beats `BGE-small` in point estimates on 4/4 domains, with Holm-significant gain on NFCorpus (`0.3605` vs `0.3450`, `p_adj = 8.16e-3`); on FiQA it beats two-way RRF (`0.4111` vs `0.3499`, `p_adj = 4.33e-16`), and on strict ArguAna it reaches `0.6050` (matching *The Fusion Tax* within `+0.0023` for both `BGE-small` and convex fusion).
     - Cross-encoder reranking (`BAAI/bge-reranker-base`, FP16, top-25) reaches `0.7306` on SciFact from RRF top-25 (`0.7327` from Convex top-25, `p=0.154`) and `0.3659` vs `0.3612` on FiQA (`p=0.144`), but collapses on counter-argument retrieval in strict ArguAna (`0.3402` from RRF top-25, `-0.2571`, `p_adj = 5.95e-88`; `0.3296` from Convex top-25).

## Verifying the Archive

Run the zero-dependency archive verifier from the repository root:

```bash
make paper-verify
# or directly:
python scripts/verify_paper_archive.py
```

See [`REPRODUCING.md`](../REPRODUCING.md) for step-by-step reproduction instructions across offline sweeps, Colab T4 notebooks, and live Ollama inference.

## Building the LaTeX Source Locally or on Overleaf

Upload `ai_systems_lab_paper_source.zip` directly to Overleaf (compiler: `pdfLaTeX`), or run locally:

```bash
unzip ai_systems_lab_paper_source.zip -d build_paper
cd build_paper
pdflatex ai_systems_lab_paper.tex
bibtex ai_systems_lab_paper
pdflatex ai_systems_lab_paper.tex
pdflatex ai_systems_lab_paper.tex
```
