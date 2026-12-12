"""Offline retrieval sweep: which chunking / top-k / distance-gate settings put the answer in
front of the model? No LLM, no key, no quota.

    python -m eval.retrieval_sweep                      # default grid
    python -m eval.retrieval_sweep --out eval/reports/baseline/retrieval_sweep.json

For every config it indexes the three PDFs and, for each test case, looks at exactly the
chunks the app would hand to the LLM (top-k results that pass the distance gate):

- context_recall      answerable cases: share whose passed chunks contain ALL key facts.
                      If the facts aren't in the context, no model can answer: this is the
                      ceiling on correctness, and a false refusal is the expected result.
- gate_refusals       should-refuse cases: how many the distance gate refuses before any LLM
                      call (free, and impossible for the model to talk its way around).
- gate_false_refusals answerable cases the gate wrongly refuses.

Why this exists: the first real CI run had false refusals on q12 and q27. Tracing them showed
q27's answer chunk sat at distance 0.764, just past the 0.75 gate, and q12's chunk was never
in the top 4. That's a retrieval problem, and retrieval can be tuned offline in seconds before
spending free-tier LLM quota on full eval runs.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import tempfile
from pathlib import Path

from app.config import Settings
from app.rag import RagService
from app.text import normalize
from eval.run_eval import DEFAULT_CASES, DEFAULT_DOCS, load_cases
from eval.scorers import _fact_present

DEFAULT_GRID = {
    "chunk_size": [400, 600, 1000],
    "chunk_overlap": [0, 100],
    "top_k": [4, 6],
    "retrieval_max_distance": [0.75, 0.85, 2.0],
}


class _NoLLM:
    def generate(self, question, chunks):  # never called: the sweep only retrieves
        raise AssertionError("retrieval sweep must not call an LLM")


def evaluate_config(cfg: dict, cases: list[dict], docs_dir: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            llm_provider="extractive",
            chroma_dir=tmp,
            collection_name="sweep",
            chunk_size=cfg["chunk_size"],
            chunk_overlap=cfg["chunk_overlap"],
            top_k=cfg["top_k"],
            retrieval_max_distance=cfg["retrieval_max_distance"],
        )
        rag = RagService(settings, generator=_NoLLM())
        for pdf in sorted(docs_dir.glob("*.pdf")):
            rag.ingest_pdf(pdf.name, pdf.read_bytes())

        recall, gate_refusals, gate_false_refusals, misses = [], 0, 0, []
        for case in cases:
            passed = [c for c in rag.retrieve(case["question"]) if c["distance"] <= cfg["retrieval_max_distance"]]
            if case["should_refuse"]:
                gate_refusals += not passed
                continue
            gate_false_refusals += not passed
            context = normalize(" ".join(c["text"].replace("\n", " ") for c in passed))
            hit = all(_fact_present(f, context) for f in case["key_facts"])
            recall.append(hit)
            if not hit:
                misses.append(case["id"])
        n_refuse = sum(c["should_refuse"] for c in cases)
        return {
            **cfg,
            "chunks_indexed": rag.count_chunks(),
            "context_recall": round(sum(recall) / len(recall), 4),
            "gate_refusals": f"{gate_refusals}/{n_refuse}",
            "gate_false_refusals": gate_false_refusals,
            "missing_context": misses,
        }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

    cases, cases_hash = load_cases(DEFAULT_CASES)
    keys = list(DEFAULT_GRID)
    results = []
    for values in itertools.product(*(DEFAULT_GRID[k] for k in keys)):
        cfg = dict(zip(keys, values))
        if cfg["chunk_overlap"] >= cfg["chunk_size"]:
            continue
        results.append(evaluate_config(cfg, cases, DEFAULT_DOCS))

    results.sort(key=lambda r: (-r["context_recall"], r["gate_false_refusals"], -int(r["gate_refusals"].split("/")[0])))
    header = f"{'chunk':>6}{'overlap':>8}{'top_k':>6}{'gate':>6}{'chunks':>7}{'recall':>8}{'gate_ref':>9}{'gate_FR':>8}  missing"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['chunk_size']:>6}{r['chunk_overlap']:>8}{r['top_k']:>6}{r['retrieval_max_distance']:>6}"
            f"{r['chunks_indexed']:>7}{r['context_recall']:>8.3f}{r['gate_refusals']:>9}{r['gate_false_refusals']:>8}"
            f"  {','.join(r['missing_context'])}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"test_set_sha256_12": cases_hash, "results": results}, indent=2) + "\n")
        print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
