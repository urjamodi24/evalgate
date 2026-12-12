"""Offline integration test for the free-provider path (groq / gemini / ollama).

All three are reached through an OpenAI-compatible endpoint, so a tiny fake server speaking
that protocol proves the plumbing end to end, with no key and no network: the app sends a real
chat-completions request, and RAGAS (via instructor's JSON mode) parses real judge responses.
What it can't prove is answer *quality*; that's what the real eval run is for.
"""
import asyncio
import json
import socket
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

calls: list[dict] = []
fake = FastAPI()
# How many upcoming requests get a 429 first, like a free tier with a full per-minute budget.
rate_limit = {"remaining": 0}


def _completion(content: str) -> dict:
    return {
        "id": "chatcmpl-fake", "object": "chat.completion", "created": int(time.time()), "model": "fake",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


@fake.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    if rate_limit["remaining"] > 0:
        rate_limit["remaining"] -= 1
        return JSONResponse(
            status_code=429,
            headers={"retry-after": "1"},
            content={"error": {"message": "Rate limit reached for model on tokens per minute (TPM). Please try again in 1s.",
                               "type": "tokens", "code": "rate_limit_exceeded"}},
        )
    calls.append(body)
    text = json.dumps(body["messages"])
    if "verdict" in text:  # RAGAS faithfulness step 2: judge each statement against the context
        content = {"statements": [{"statement": "Employees get 22 days of PTO.", "reason": "stated", "verdict": 1}]}
    elif "noncommittal" in text:  # RAGAS answer relevancy: generate the question back
        content = {"question": "How many PTO days do employees get?", "noncommittal": 0}
    elif "statements" in text:  # RAGAS faithfulness step 1: split the answer into statements
        content = {"statements": ["Employees get 22 days of PTO."]}
    else:  # the RAG app's answer call
        return _completion("Full-time employees get 22 days of paid time off per year.")
    return _completion(json.dumps(content))


@pytest.fixture(scope="module")
def fake_server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(fake, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/v1"
    server.should_exit = True
    thread.join(timeout=5)


def test_app_answers_through_openai_compatible_provider(fake_server, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", fake_server)
    monkeypatch.setenv("OLLAMA_MODEL", "fake-model")
    from app.config import Settings
    from app.llm import build_generator

    calls.clear()
    answer = build_generator(Settings()).generate(
        "How many PTO days?", [{"source": "h.pdf", "page": 1, "text": "Employees get 22 days of PTO."}]
    )
    assert "22" in answer
    assert calls[0]["model"] == "fake-model"
    system = calls[0]["messages"][0]["content"]
    assert "Answer ONLY using facts" in system  # our grounding prompt was sent


def test_ragas_judge_through_openai_compatible_provider(fake_server, monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", fake_server)
    monkeypatch.setenv("JUDGE_PROVIDER", "ollama")
    monkeypatch.setenv("JUDGE_MODEL", "fake-judge")
    from eval.backends import RagasBackend, build_backend

    calls.clear()
    backend = build_backend("auto")
    assert isinstance(backend, RagasBackend)
    scores = asyncio.run(
        backend.ascore(
            "How many PTO days do employees get?",
            "Employees get 22 days of PTO.",
            ["Full-time employees receive 22 days of paid time off per year."],
            should_refuse=False,
        )
    )
    assert scores["faithfulness"] == 1.0
    assert 0.5 < scores["answer_relevancy"] <= 1.0
    assert {c["model"] for c in calls} == {"fake-judge"}
    assert len(calls) == 3  # 2 faithfulness calls + 1 relevancy call (strictness=1)


def test_app_waits_out_rate_limits_instead_of_failing(fake_server, monkeypatch):
    """Regression test for the first real CI run: 429s must slow the app down, not fail it."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", fake_server)
    from app.config import Settings
    from app.llm import build_generator

    calls.clear()
    rate_limit["remaining"] = 3  # more than the SDK's own retry (max_retries=1) can absorb
    answer = build_generator(Settings()).generate(
        "How many PTO days?", [{"source": "h.pdf", "page": 1, "text": "Employees get 22 days of PTO."}]
    )
    assert "22" in answer
    assert rate_limit["remaining"] == 0


def test_judge_waits_out_rate_limits(fake_server, monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", fake_server)
    monkeypatch.setenv("JUDGE_PROVIDER", "ollama")
    from eval.backends import build_backend

    rate_limit["remaining"] = 3
    scores = asyncio.run(
        build_backend("auto").ascore(
            "How many PTO days do employees get?", "Employees get 22 days of PTO.",
            ["Full-time employees receive 22 days of paid time off per year."], should_refuse=False,
        )
    )
    assert scores["faithfulness"] == 1.0
    assert rate_limit["remaining"] == 0
