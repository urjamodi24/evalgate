"""CI quality gate: read an eval report and fail if quality is below the thresholds.

    python -m eval.check_thresholds                      # newest report in eval/reports/
    python -m eval.check_thresholds path/to/report.json

Thresholds come from env vars so they can be tuned per repo (GitHub repository variables)
without a code change:
    EVAL_MIN_FAITHFULNESS          default 0.85
    EVAL_MIN_REFUSAL_CORRECTNESS   default 0.90
    EVAL_MIN_ANSWER_RELEVANCY      optional, unset = not gated
    EVAL_MIN_CORRECTNESS           optional, unset = not gated
    EVAL_MAX_ERRORS                default 0 (any failed /ask request fails the gate)

Why these defaults:
- refusal_correctness >= 0.90: with 50 cases that allows at most 5 wrong refusal decisions.
  Missed refusals are hallucinations users act on, so this is the strictest gate.
- faithfulness >= 0.85: judge LLMs are noisy by a few points run to run; 0.85 leaves room for
  that noise while still catching a real regression such as a prompt that stops grounding.

Design decisions:
- Fail closed. A missing metric (None), a missing report or failed requests all fail the gate.
  A gate that passes when it can't measure is worse than no gate.
- Separate from run_eval.py, so experiments can run the eval without being "failed", and the
  gate can be unit-tested on canned reports.
- Writes a Markdown table to $GITHUB_STEP_SUMMARY when it exists, so the PR's check page
  shows the scores without opening the artifact.

Exit codes: 0 pass, 1 below threshold, 2 report missing or unreadable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REPORTS = Path(__file__).resolve().parent / "reports"


@dataclass
class Check:
    metric: str
    threshold: float
    actual: float | None
    higher_is_better: bool = True

    @property
    def passed(self) -> bool:
        if self.actual is None:
            return False  # fail closed
        return self.actual >= self.threshold if self.higher_is_better else self.actual <= self.threshold


def _env_float(name: str, default: float | None) -> float | None:
    raw = os.getenv(name, "").strip()
    return default if raw == "" else float(raw)


def build_checks(aggregate: dict) -> list[Check]:
    checks = [
        Check("faithfulness", _env_float("EVAL_MIN_FAITHFULNESS", 0.85), aggregate.get("faithfulness")),
        Check(
            "refusal_correctness",
            _env_float("EVAL_MIN_REFUSAL_CORRECTNESS", 0.90),
            aggregate.get("refusal_correctness"),
        ),
    ]
    for metric, env in (("answer_relevancy", "EVAL_MIN_ANSWER_RELEVANCY"), ("correctness", "EVAL_MIN_CORRECTNESS")):
        threshold = _env_float(env, None)
        if threshold is not None:
            checks.append(Check(metric, threshold, aggregate.get(metric)))
    checks.append(Check("n_errors", _env_float("EVAL_MAX_ERRORS", 0), aggregate.get("n_errors"), higher_is_better=False))
    return checks


def latest_report(directory: Path) -> Path | None:
    reports = sorted(directory.glob("report_*.json"))
    return reports[-1] if reports else None


def render_markdown(report: dict, checks: list[Check]) -> str:
    ok = all(c.passed for c in checks)
    agg = report["aggregate"]
    cfg = report.get("app_config", {})
    lines = [
        f"## LLM eval gate: {'✅ PASSED' if ok else '❌ FAILED'}",
        "",
        f"Provider `{cfg.get('llm_provider')}` · model `{cfg.get('model')}` · judge `{report['judge'].get('backend')}`"
        f"{' (' + report['judge'].get('judge_model', '') + ')' if report['judge'].get('judge_model') else ''}"
        f" · chunk {cfg.get('chunk_size')}/{cfg.get('chunk_overlap')} · top-k {cfg.get('top_k')}"
        f" · test set `{report['test_set']['sha256_12']}` ({report['test_set']['n_cases']} cases)",
        "",
        "| Metric | Score | Threshold | Result |",
        "|---|---|---|---|",
    ]
    for c in checks:
        actual = "n/a" if c.actual is None else (f"{c.actual:.3f}" if isinstance(c.actual, float) else str(c.actual))
        op = "≥" if c.higher_is_better else "≤"
        lines.append(f"| {c.metric} | {actual} | {op} {c.threshold:g} | {'✅' if c.passed else '❌'} |")
    for metric in ("answer_relevancy", "correctness", "retrieval_hit"):
        if metric not in {c.metric for c in checks} and agg.get(metric) is not None:
            lines.append(f"| {metric} | {agg[metric]:.3f} | not gated | ℹ️ |")
    lines += [
        "",
        f"False refusals: **{agg['false_refusals']}** · missed refusals: **{agg['missed_refusals']}** · "
        f"p95 latency: {agg['latency_p95_ms']} ms",
    ]
    failing = [
        c for c in report["cases"]
        if c["scores"]["refusal_correctness"] == 0
        or (c["scores"]["faithfulness"] is not None and c["scores"]["faithfulness"] < 0.5)
    ]
    if failing:
        lines += ["", "<details><summary>Cases to look at</summary>", "", "| id | question | answer |", "|---|---|---|"]
        for c in failing[:25]:
            answer = (c["answer"] or c.get("error") or "").replace("|", "\\|").replace("\n", " ")[:140]
            lines.append(f"| {c['id']} | {c['question'].replace('|', '/')} | {answer} |")
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fail if eval scores are below thresholds.")
    p.add_argument("report", nargs="?", type=Path, help="report JSON (default: newest in eval/reports/)")
    args = p.parse_args(argv)

    path = args.report or latest_report(DEFAULT_REPORTS)
    if path is None or not path.exists():
        print(f"ERROR: no eval report found ({path or DEFAULT_REPORTS})", file=sys.stderr)
        return 2
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        checks = build_checks(report["aggregate"])
    except (json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"ERROR: could not read {path}: {exc}", file=sys.stderr)
        return 2

    markdown = render_markdown(report, checks)
    print(markdown)
    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write(markdown)

    failed = [c for c in checks if not c.passed]
    for c in failed:
        # GitHub Actions turns ::error lines into annotations on the PR.
        print(f"::error title=Eval gate::{c.metric} = {c.actual} (threshold {c.threshold:g})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
