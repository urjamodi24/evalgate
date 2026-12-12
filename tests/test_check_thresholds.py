"""The gate decides whether code can merge, so its pass/fail logic is tested directly."""
import json

import pytest

from eval.check_thresholds import main


def _report(tmp_path, **aggregate):
    agg = {
        "faithfulness": 0.95, "answer_relevancy": 0.9, "refusal_correctness": 0.96, "correctness": 0.9,
        "retrieval_hit": 1.0, "n_errors": 0, "false_refusals": 1, "missed_refusals": 1, "latency_p95_ms": 900,
    }
    agg.update(aggregate)
    report = {
        "aggregate": agg, "app_config": {"llm_provider": "anthropic", "model": "m"}, "judge": {"backend": "ragas"},
        "test_set": {"sha256_12": "abc", "n_cases": 50},
        "cases": [{"id": "q1", "question": "q?", "answer": "a", "error": None,
                   "scores": {"refusal_correctness": 0.0, "faithfulness": None}}],
    }
    path = tmp_path / "report_x.json"
    path.write_text(json.dumps(report))
    return path


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("EVAL_MIN_FAITHFULNESS", "EVAL_MIN_REFUSAL_CORRECTNESS", "EVAL_MIN_ANSWER_RELEVANCY",
                 "EVAL_MIN_CORRECTNESS", "EVAL_MAX_ERRORS", "GITHUB_STEP_SUMMARY"):
        monkeypatch.delenv(name, raising=False)


def test_passes_above_thresholds(tmp_path):
    assert main([str(_report(tmp_path))]) == 0


def test_fails_when_faithfulness_below_default(tmp_path):
    assert main([str(_report(tmp_path, faithfulness=0.84))]) == 1


def test_fails_when_refusal_below_default(tmp_path):
    assert main([str(_report(tmp_path, refusal_correctness=0.88))]) == 1


def test_threshold_is_inclusive(tmp_path):
    assert main([str(_report(tmp_path, faithfulness=0.85, refusal_correctness=0.90))]) == 0


def test_thresholds_configurable_by_env(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_MIN_FAITHFULNESS", "0.70")
    assert main([str(_report(tmp_path, faithfulness=0.75))]) == 0
    monkeypatch.setenv("EVAL_MIN_CORRECTNESS", "0.95")
    assert main([str(_report(tmp_path, faithfulness=0.75, correctness=0.9))]) == 1


def test_missing_metric_fails_closed(tmp_path):
    assert main([str(_report(tmp_path, faithfulness=None))]) == 1


def test_request_errors_fail_the_gate(tmp_path):
    assert main([str(_report(tmp_path, n_errors=2))]) == 1


def test_missing_report_exits_2(tmp_path):
    assert main([str(tmp_path / "nope.json")]) == 2


def test_writes_github_step_summary(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    main([str(_report(tmp_path, refusal_correctness=0.5))])
    text = summary.read_text(encoding="utf-8")
    assert "FAILED" in text and "refusal_correctness" in text
