#!/usr/bin/env python3
"""Zero-dependency verifier for the research paper and Colab archive."""

from __future__ import annotations

import ast
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "paper/README.md",
    "paper/ai_systems_lab_paper.pdf",
    "paper/ai_systems_lab_paper_source.zip",
    "colab/ai_systems_lab_experiments.ipynb",
    "colab/ai_systems_lab_colab_results.zip",
    "colab/ai_systems_lab_phase2_rag.ipynb",
    "colab/ai_systems_lab_phase2_results.zip",
]

REQUIRED_TEX_FIGS = [
    "fig_rag_scifact.pdf",
    "fig_rag_latency_tradeoff.pdf",
    "fig_singleflight_ollama.pdf",
    "fig_streaming_ttft.pdf",
    "fig_circuit_failover.pdf",
    "fig_offline_vs_live.pdf",
    "fig_multibeir_ndcg.pdf",
    "fig_convex_alpha_pareto.pdf",
]

EXPECTED_PHASE2_DATASETS = {
    "scifact",
    "nfcorpus",
    "fiqa",
    "arguana",
    "arguana_unexcluded",
}

EXPECTED_BIB_COUNT = 55

CITE_RE = re.compile(r"\\cite[a-zA-Z*]*\s*(?:\[[^\]]*\]\s*)*\{([^}]+)\}")
BIB_ENTRY_RE = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")
STALE_PATTERNS = [
    r"\b12-page\b",
    r"\b45 entries\b",
    r"\b45 verified BibTeX references\b",
]


def _check_required_files(errors: list[str]) -> None:
    for rel in REQUIRED_FILES:
        path = ROOT / rel
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty required file: {rel}")


def _check_notebook(rel: str, errors: list[str]) -> None:
    path = ROOT / rel
    if not path.is_file():
        return
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        errors.append(f"{rel}: invalid JSON ({exc})")
        return

    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        errors.append(f"{rel}: missing or empty 'cells' list")
        return

    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        # Replace IPython/shell magics with `pass` at the same indentation so
        # ast.parse validates standard Python code even inside `if`/loop blocks.
        cleaned_lines: list[str] = []
        for line in source.splitlines():
            stripped = line.lstrip()
            if stripped.startswith(("!", "%")):
                indent = line[: len(line) - len(stripped)]
                cleaned_lines.append(f"{indent}pass")
            else:
                cleaned_lines.append(line)
        try:
            ast.parse("\n".join(cleaned_lines), filename=f"{rel}#cell-{idx}")
        except SyntaxError as exc:
            errors.append(f"{rel} cell {idx}: Python syntax error ({exc.msg} at line {exc.lineno})")


def _check_paper_source_zip(errors: list[str]) -> None:
    path = ROOT / "paper/ai_systems_lab_paper_source.zip"
    if not path.is_file():
        return

    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        for required in ["ai_systems_lab_paper.tex", "references.bib", *REQUIRED_TEX_FIGS]:
            if required not in names:
                errors.append(f"paper/ai_systems_lab_paper_source.zip missing: {required}")

        if "ai_systems_lab_paper.tex" not in names or "references.bib" not in names:
            return

        tex = zf.read("ai_systems_lab_paper.tex").decode("utf-8")
        bib = zf.read("references.bib").decode("utf-8")

    # Strip LaTeX comments before extracting citations.
    tex_no_comments = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())
    cited: set[str] = set()
    for match in CITE_RE.finditer(tex_no_comments):
        for key in match.group(1).split(","):
            key = key.strip()
            if key:
                cited.add(key)

    bib_keys = set(BIB_ENTRY_RE.findall(bib))
    if len(bib_keys) != EXPECTED_BIB_COUNT:
        errors.append(
            f"references.bib has {len(bib_keys)} entries; expected {EXPECTED_BIB_COUNT}"
        )

    missing = sorted(cited - bib_keys)
    unused = sorted(bib_keys - cited)
    if missing:
        errors.append(f"Citations missing from references.bib: {', '.join(missing)}")
    if unused:
        errors.append(f"Unused entries in references.bib: {', '.join(unused)}")


def _check_phase2_results_zip(errors: list[str]) -> None:
    path = ROOT / "colab/ai_systems_lab_phase2_results.zip"
    if not path.is_file():
        return

    with zipfile.ZipFile(path) as zf:
        if "phase2_multibeir_rag_results.json" not in zf.namelist():
            errors.append(
                "colab/ai_systems_lab_phase2_results.zip missing phase2_multibeir_rag_results.json"
            )
            return
        data = json.loads(zf.read("phase2_multibeir_rag_results.json").decode("utf-8"))

    if not isinstance(data.get("meta"), dict):
        errors.append("phase2_multibeir_rag_results.json missing 'meta' dict")
    datasets = data.get("datasets")
    if not isinstance(datasets, dict):
        errors.append("phase2_multibeir_rag_results.json missing 'datasets' dict")
        return

    missing_ds = sorted(EXPECTED_PHASE2_DATASETS - set(datasets.keys()))
    if missing_ds:
        errors.append(f"phase2_multibeir_rag_results.json missing datasets: {', '.join(missing_ds)}")


def _check_readme_freshness(errors: list[str]) -> None:
    for rel in ["README.md", "paper/README.md"]:
        path = ROOT / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in STALE_PATTERNS:
            if re.search(pattern, text):
                errors.append(f"{rel} contains stale reference matching /{pattern}/")


def main() -> int:
    errors: list[str] = []
    _check_required_files(errors)
    _check_notebook("colab/ai_systems_lab_experiments.ipynb", errors)
    _check_notebook("colab/ai_systems_lab_phase2_rag.ipynb", errors)
    _check_paper_source_zip(errors)
    _check_phase2_results_zip(errors)
    _check_readme_freshness(errors)

    if errors:
        print("Paper archive verification FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"Paper archive verification PASSED "
        f"({len(REQUIRED_FILES)} files, {len(REQUIRED_TEX_FIGS)} vector figures, "
        f"{EXPECTED_BIB_COUNT}/{EXPECTED_BIB_COUNT} citations, "
        f"{len(EXPECTED_PHASE2_DATASETS)} Phase 2 dataset entries)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
