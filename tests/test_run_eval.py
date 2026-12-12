"""Tests for the harness glue: per-case scoring, error handling, and the summary table."""
import asyncio

from app.prompts import REFUSAL_MESSAGE
from eval.run_eval import score_case, summary_table
from eval.scorers import aggregate, aggregate_by_category


class FakeBackend:
    name = "fake"

    def describe(self):
        return {"backend": "fake"}

    async def ascore(self, question, answer, contexts, should_refuse):
        return {"faithfulness": 0.9, "answer_relevancy": None if should_refuse else 0.8}


class BrokenBackend(FakeBackend):
    async def ascore(self, *a, **k):
        raise TimeoutError("judge timed out")


ANSWERABLE = {
    "id": "q01", "category": "handbook", "question": "How many PTO days?", "expected_answer": "22 days.",
    "should_refuse": False, "source_document": "handbook.pdf", "key_facts": ["22"],
}
REFUSE = {
    "id": "q40", "category": "refuse_absent", "question": "Parental leave?", "expected_answer": None,
    "should_refuse": True, "source_document": "handbook.pdf", "key_facts": [],
}


def _response(answer, source="handbook.pdf"):
    return {"answer": answer, "refused": answer == REFUSAL_MESSAGE, "latency_ms": 42,
            "sources": [{"source": source, "page": 1, "distance": 0.3, "text": "Employees get 22 days of PTO."}]}


def test_score_case_good_answer():
    r = asyncio.run(score_case(ANSWERABLE, _response("Employees get 22 days of PTO."), None, FakeBackend()))
    assert r["scores"]["correctness"] == 1.0
    assert r["scores"]["refusal_correctness"] == 1.0
    assert r["scores"]["retrieval_hit"] == 1.0
    assert r["scores"]["faithfulness"] == 0.9


def test_score_case_request_error_counts_as_failure():
    r = asyncio.run(score_case(ANSWERABLE, None, "RuntimeError: HTTP 500", FakeBackend()))
    assert r["error"]
    assert r["scores"]["correctness"] == 0.0
    assert r["scores"]["refusal_correctness"] == 0.0


def test_judge_failure_keeps_deterministic_scores():
    r = asyncio.run(score_case(REFUSE, _response(REFUSAL_MESSAGE), None, BrokenBackend()))
    assert r["scores"]["refusal_correctness"] == 1.0
    assert r["error"].startswith("judge:")


def test_summary_table_lists_failures():
    results = [
        asyncio.run(score_case(ANSWERABLE, _response(REFUSAL_MESSAGE), None, FakeBackend())),
        asyncio.run(score_case(REFUSE, _response("Employees get 16 weeks."), None, FakeBackend())),
    ]
    report = {
        "run_id": "t", "label": "", "app_config": {"llm_provider": "x", "model": "y"}, "judge": {"backend": "fake"},
        "aggregate": aggregate(results), "by_category": aggregate_by_category(results), "cases": results,
    }
    table = summary_table(report)
    assert "false refusal" in table
    assert "missed refusal" in table


def test_ask_honors_503_retry_after():
    import httpx

    from eval.run_eval import ask

    responses = iter([
        httpx.Response(503, headers={"retry-after": "7"}, text="rate limited"),
        httpx.Response(200, json={"answer": "22 days.", "refused": False, "sources": [], "latency_ms": 5}),
    ])
    client = httpx.Client(base_url="http://app", transport=httpx.MockTransport(lambda r: next(responses)))
    waits = []
    assert ask(client, "q?", sleep=waits.append)["answer"] == "22 days."
    assert waits == [7.0]
