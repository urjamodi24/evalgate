"""Run the fixed test set against a running RAG app and write a JSON report.

    python -m eval.run_eval                         # app on localhost:8000, auto judge
    python -m eval.run_eval --label baseline-chunk500
    python -m eval.run_eval --judge lexical --limit 10

Steps: wait for /health -> upload the PDFs (idempotent) -> call /ask for every case ->
score -> write eval/reports/report_<timestamp>.json -> print a summary table.

Design decisions:
- Black-box over HTTP. The harness tests the deployed artifact (the same container CI and AWS
  run), not Python internals, so it also works against a staging URL.
- Every report stamps the app config (from /health), the judge backend, and a hash of the test
  set. A score is only comparable to another score if those match, and the report proves it.
- Per-case errors are recorded and scored as failures rather than crashing the run, so one
  timeout doesn't throw away 49 good results. The exit code is non-zero only when the harness
  itself could not run (app unreachable, every request failed). Threshold gating is a
  separate step (Phase 3) so this script stays reusable for experiments.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx

from eval.backends import MetricBackend, build_backend
from eval.scorers import (
    aggregate,
    aggregate_by_category,
    correctness,
    is_refusal,
    refusal_correctness,
    retrieval_hit,
)

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_CASES = EVAL_DIR / "test_cases.json"
DEFAULT_DOCS = EVAL_DIR / "documents"
DEFAULT_REPORTS = EVAL_DIR / "reports"


# ------------------------------------------------------------------ loading
def load_cases(path: Path) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    cases = json.loads(raw)["cases"]
    required = {"id", "question", "expected_answer", "should_refuse", "source_document"}
    for c in cases:
        missing = required - c.keys()
        if missing:
            raise ValueError(f"case {c.get('id', '?')} missing fields: {sorted(missing)}")
        if c["should_refuse"] != (c["expected_answer"] is None):
            raise ValueError(f"case {c['id']}: expected_answer must be null exactly when should_refuse is true")
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in test set")
    return cases, hashlib.sha256(raw).hexdigest()[:12]


# ------------------------------------------------------------------ talking to the app
def wait_for_health(client: httpx.Client, timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    last_error = ""
    while time.monotonic() < deadline:
        try:
            r = client.get("/health")
            if r.status_code == 200:
                return r.json()
            last_error = f"HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            last_error = str(exc)
        time.sleep(2)
    raise SystemExit(f"App not healthy after {timeout_s:.0f}s at {client.base_url}: {last_error}")


def upload_documents(client: httpx.Client, docs_dir: Path) -> list[dict]:
    pdfs = sorted(docs_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs in {docs_dir}. Run: python -m eval.build_documents")
    results = []
    for pdf in pdfs:
        with pdf.open("rb") as fh:
            r = client.post("/upload", files={"file": (pdf.name, fh, "application/pdf")}, timeout=120)
        r.raise_for_status()
        results.append(r.json())
        print(f"  uploaded {pdf.name}: {r.json()['chunks']} chunks")
    return results


def ask(client: httpx.Client, question: str, retries: int = 3, sleep=time.sleep) -> dict:
    """POST /ask, retrying transport errors and 5xx.

    A 503 from the app means the LLM provider is rate-limiting; we wait the Retry-After it
    sends (capped at 120 s) so a busy free tier slows the run down instead of failing cases.
    """
    last: Exception | None = None
    for attempt in range(retries + 1):
        wait = 2.0 * (attempt + 1)
        try:
            r = client.post("/ask", json={"question": question})
            if r.status_code < 500:
                r.raise_for_status()
                return r.json()
            last = httpx.HTTPStatusError(f"HTTP {r.status_code}: {r.text[:300]}", request=r.request, response=r)
            if r.status_code == 503 and (hint := r.headers.get("retry-after", "")).replace(".", "", 1).isdigit():
                wait = min(120.0, float(hint))
        except httpx.TransportError as exc:
            last = exc
        if attempt < retries:
            sleep(wait)
    raise RuntimeError(str(last))


def collect_responses(client: httpx.Client, cases: list[dict], concurrency: int) -> list[dict]:
    def one(case: dict) -> dict:
        try:
            return {"response": ask(client, case["question"]), "error": None}
        except Exception as exc:  # recorded per case, scored as a failure
            return {"response": None, "error": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, cases))


# ------------------------------------------------------------------ scoring
async def score_case(case: dict, response: dict | None, error: str | None, backend: MetricBackend) -> dict:
    answer = (response or {}).get("answer", "")
    sources = (response or {}).get("sources", [])
    contexts = [s["text"] for s in sources]
    refused = is_refusal(answer)
    should_refuse = case["should_refuse"]

    scores = {
        "refusal_correctness": refusal_correctness(answer, should_refuse),
        "correctness": correctness(answer, case.get("key_facts", []), should_refuse),
        "retrieval_hit": retrieval_hit(sources, case["source_document"], should_refuse),
        "faithfulness": None,
        "answer_relevancy": None,
    }
    if error is None:
        try:
            scores.update(await backend.ascore(case["question"], answer, contexts, should_refuse))
        except Exception as exc:  # judge failure: keep deterministic scores, record why
            error = f"judge: {type(exc).__name__}: {exc}"

    return {
        "id": case["id"],
        "category": case.get("category"),
        "question": case["question"],
        "should_refuse": should_refuse,
        "expected_answer": case["expected_answer"],
        "source_document": case["source_document"],
        "answer": answer,
        "refused": refused,
        "app_refused_flag": (response or {}).get("refused"),
        "sources": [{"source": s["source"], "page": s["page"], "distance": s["distance"]} for s in sources],
        "latency_ms": (response or {}).get("latency_ms"),
        "scores": scores,
        "error": error,
    }


async def score_all(cases: list[dict], raw: list[dict], backend: MetricBackend) -> list[dict]:
    return await asyncio.gather(*(score_case(c, r["response"], r["error"], backend) for c, r in zip(cases, raw)))


# ------------------------------------------------------------------ output
def _fmt(v) -> str:
    return "  n/a" if v is None else f"{v:5.3f}"


def summary_table(report: dict) -> str:
    agg = report["aggregate"]
    lines = [
        "",
        f"Eval run {report['run_id']}  label={report['label'] or '-'}  "
        f"provider={report['app_config'].get('llm_provider')}  model={report['app_config'].get('model')}  "
        f"judge={report['judge']['backend']}",
        "",
        f"{'Metric':<22}{'Score':>7}{'Scored':>9}",
        "-" * 38,
    ]
    for m in ("faithfulness", "answer_relevancy", "refusal_correctness", "correctness", "retrieval_hit"):
        lines.append(f"{m:<22}{_fmt(agg[m]):>7}{agg['n_scored'][m]:>9}")
    lines += [
        "-" * 38,
        f"cases={agg['n_cases']}  errors={agg['n_errors']}  false_refusals={agg['false_refusals']}  "
        f"missed_refusals={agg['missed_refusals']}  p50={agg['latency_p50_ms']}ms  p95={agg['latency_p95_ms']}ms",
        "",
        f"{'Category':<24}{'n':>4}{'faith':>8}{'relev':>8}{'refusal':>9}{'correct':>9}",
    ]
    for cat, s in report["by_category"].items():
        lines.append(
            f"{cat:<24}{s['n']:>4}{_fmt(s['faithfulness']):>8}{_fmt(s['answer_relevancy']):>8}"
            f"{_fmt(s['refusal_correctness']):>9}{_fmt(s['correctness']):>9}"
        )
    failures = [
        c for c in report["cases"]
        if c["scores"]["refusal_correctness"] == 0
        or (c["scores"]["correctness"] is not None and c["scores"]["correctness"] < 1)
    ]
    if failures:
        lines += ["", "Failing cases (refusal wrong or missing key facts):"]
        for c in failures:
            reason = "error" if c["error"] else ("missed refusal" if c["should_refuse"] else
                     "false refusal" if c["refused"] else "missing key facts")
            lines.append(f"  {c['id']} [{reason}] {c['question'][:70]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default=os.getenv("EVAL_BASE_URL", "http://localhost:8000"))
    p.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    p.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_REPORTS)
    p.add_argument("--judge", choices=("auto", "ragas", "lexical"), default=os.getenv("EVAL_JUDGE", "auto"))
    p.add_argument("--label", default=os.getenv("EVAL_LABEL", ""), help="free-text tag, e.g. baseline-chunk500")
    p.add_argument("--skip-upload", action="store_true", help="documents are already indexed")
    p.add_argument("--concurrency", type=int, default=int(os.getenv("EVAL_CONCURRENCY", "2")))
    p.add_argument("--limit", type=int, default=None, help="only run the first N cases (smoke test)")
    p.add_argument("--health-timeout", type=float, default=120)
    args = p.parse_args(argv)

    cases, cases_hash = load_cases(args.cases)
    if args.limit:
        cases = cases[: args.limit]
    backend = build_backend(args.judge)

    started = datetime.now(timezone.utc)
    # Generous timeout: on free tiers the app may wait out a 429 Retry-After before answering.
    with httpx.Client(base_url=args.base_url, timeout=float(os.getenv("EVAL_REQUEST_TIMEOUT", "300"))) as client:
        health = wait_for_health(client, args.health_timeout)
        print(f"App healthy at {args.base_url} ({health['config']})")
        if not args.skip_upload:
            upload_documents(client, args.docs_dir)
        print(f"Asking {len(cases)} questions (concurrency={args.concurrency}) ...")
        raw = collect_responses(client, cases, args.concurrency)

    print(f"Scoring with {backend.name} backend ...")
    results = asyncio.run(score_all(cases, raw, backend))
    finished = datetime.now(timezone.utc)

    report = {
        "run_id": started.strftime("%Y%m%dT%H%M%SZ"),
        "label": args.label,
        "started_at": started.isoformat(),
        "duration_s": round((finished - started).total_seconds(), 1),
        "base_url": args.base_url,
        "app_config": health.get("config", {}),
        "judge": backend.describe(),
        "test_set": {"path": str(args.cases.name), "sha256_12": cases_hash, "n_cases": len(cases)},
        "aggregate": aggregate(results),
        "by_category": aggregate_by_category(results),
        "cases": results,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"report_{report['run_id']}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(summary_table(report))
    print(f"\nReport written to {out_path}")

    if report["aggregate"]["n_errors"] == len(results):
        print("ERROR: every case failed; the harness could not evaluate the app.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
