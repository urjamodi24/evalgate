"""Metric backends for faithfulness and answer_relevancy.

Two backends behind one interface:

- RagasBackend (primary). RAGAS faithfulness splits the answer into claims and asks a judge LLM
  whether each claim is supported by the retrieved context; answer_relevancy has the judge
  generate questions the answer would answer and compares them to the real question by
  embedding similarity. These are the standard, citable RAG metrics, which is why we use RAGAS
  instead of writing our own judge prompts.
- LexicalBackend (fallback, no API key). Lexical grounding for faithfulness and
  question/answer embedding similarity for relevancy. Cheap and deterministic, useful for
  local runs and fork PRs; less accurate on paraphrase. Reports always record which backend ran.

Applicability rules, shared by both backends so numbers stay comparable:
- Refusals make no claims, so faithfulness is None for them.
- answer_relevancy is None on should-refuse cases; a refusal on an answerable case scores 0.
"""
from __future__ import annotations

import asyncio
import math
import os

# RAGAS sends anonymous usage telemetry by default; eval runs (and CI) shouldn't phone home.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
from typing import Protocol

from app.config import COMPAT_PRESETS, compat_api_key, compat_base_url
from app.embeddings import LocalMiniLMEmbeddings
from app.retry import acall_with_retry
from eval.scorers import is_refusal, lexical_faithfulness


class MetricBackend(Protocol):
    name: str

    def describe(self) -> dict: ...

    async def ascore(self, question: str, answer: str, contexts: list[str], should_refuse: bool) -> dict: ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _not_applicable(answer: str, should_refuse: bool) -> dict | None:
    """Shared applicability rules. Returns final scores, or None if the backend must score."""
    if is_refusal(answer):
        return {"faithfulness": None, "answer_relevancy": None if should_refuse else 0.0}
    return None


class LexicalBackend:
    name = "lexical"

    def __init__(self) -> None:
        self._emb = LocalMiniLMEmbeddings()

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "faithfulness": "lexical grounding (numbers must match context; >=60% content-word coverage per sentence)",
            "answer_relevancy": "cosine similarity of question and answer embeddings (all-MiniLM-L6-v2)",
        }

    async def ascore(self, question: str, answer: str, contexts: list[str], should_refuse: bool) -> dict:
        fixed = _not_applicable(answer, should_refuse)
        if fixed is not None:
            return fixed
        q_vec, a_vec = self._emb.embed_documents([question, answer])
        return {
            "faithfulness": lexical_faithfulness(answer, contexts),
            "answer_relevancy": None if should_refuse else round(max(0.0, _cosine(q_vec, a_vec)), 4),
        }


class RagasBackend:
    """RAGAS metrics with a configurable judge.

    JUDGE_PROVIDER = groq | gemini | ollama (free) or anthropic | openai | bedrock (paid),
    JUDGE_MODEL = model id. Use a judge at least as strong as the app's model: a weak judge
    under-counts hallucinations. On free tiers, use a *different model* from the app's so the two
    don't share one per-model rate limit (the Groq defaults do this: 20b answers, 120b judges).
    """

    name = "ragas"

    def __init__(self, provider: str, model: str, max_concurrency: int = 4) -> None:
        from ragas.embeddings import BaseRagasEmbedding
        from ragas.llms import llm_factory
        from ragas.metrics.collections import AnswerRelevancy, Faithfulness

        class _LocalEmb(BaseRagasEmbedding):
            def __init__(self) -> None:
                super().__init__()
                self._emb = LocalMiniLMEmbeddings()

            def embed_text(self, text: str, **kwargs) -> list[float]:
                return self._emb.embed_query(text)

            async def aembed_text(self, text: str, **kwargs) -> list[float]:
                return await asyncio.to_thread(self._emb.embed_query, text)

        self.provider, self.model = provider, model
        # max_tokens: judge outputs are small JSON. A large reservation counts against free-tier
        # tokens-per-minute budgets and throttles the run. Reasoning models (gpt-oss on Groq)
        # get low reasoning effort for the same reason.
        extra = {}
        if provider in COMPAT_PRESETS and COMPAT_PRESETS[provider].reasoning_effort:
            extra["reasoning_effort"] = os.getenv("JUDGE_REASONING_EFFORT", COMPAT_PRESETS[provider].reasoning_effort)
        llm = llm_factory(
            model,
            provider=_ragas_provider(provider),
            client=_judge_client(provider),
            max_tokens=int(os.getenv("JUDGE_MAX_TOKENS", "1536")),
            **extra,
        )
        self._faithfulness = Faithfulness(llm=llm)
        # strictness = how many questions the judge generates per answer (one call each by
        # default in RAGAS). 1 keeps a full run inside free-tier request budgets; raise it for
        # a less noisy score when quota isn't a concern.
        self.strictness = int(os.getenv("RAGAS_RELEVANCY_STRICTNESS", "1"))
        self._relevancy = AnswerRelevancy(llm=llm, embeddings=_LocalEmb(), strictness=self.strictness)
        self._sem = asyncio.Semaphore(max_concurrency)

    def describe(self) -> dict:
        import ragas

        return {
            "backend": self.name,
            "ragas_version": ragas.__version__,
            "judge_provider": self.provider,
            "judge_model": self.model,
            "faithfulness": "ragas Faithfulness (claim-level support by judge LLM)",
            "answer_relevancy": "ragas AnswerRelevancy (judge-generated questions vs. real question, MiniLM embeddings)",
            "relevancy_strictness": self.strictness,
        }

    async def ascore(self, question: str, answer: str, contexts: list[str], should_refuse: bool) -> dict:
        fixed = _not_applicable(answer, should_refuse)
        if fixed is not None:
            return fixed
        async with self._sem:
            # Each judge call waits out free-tier rate limits (app/retry.py) instead of failing.
            faith = await acall_with_retry(
                lambda: self._faithfulness.ascore(user_input=question, response=answer, retrieved_contexts=contexts),
                what="judge-faithfulness",
            )
            rel = None
            if not should_refuse:
                rel = (
                    await acall_with_retry(
                        lambda: self._relevancy.ascore(user_input=question, response=answer), what="judge-relevancy"
                    )
                ).value
        return {"faithfulness": _clean(faith.value), "answer_relevancy": _clean(rel)}


def _clean(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else round(value, 4)


def _ragas_provider(provider: str) -> str:
    # Free presets speak the OpenAI protocol; the Bedrock client speaks the Anthropic one.
    if provider in COMPAT_PRESETS:
        return "openai"
    return {"bedrock": "anthropic"}.get(provider, provider)


def _judge_client(provider: str):
    """Async clients: RAGAS' ascore() needs them. Credentials come from the standard env vars."""
    if provider in COMPAT_PRESETS:
        from openai import AsyncOpenAI

        # Long rate-limit waits are handled by acall_with_retry; the SDK only retries quick blips.
        return AsyncOpenAI(base_url=compat_base_url(provider), api_key=compat_api_key(provider), max_retries=1)
    if provider == "anthropic":
        from anthropic import AsyncAnthropic  # ANTHROPIC_API_KEY

        return AsyncAnthropic()
    if provider == "openai":
        from openai import AsyncOpenAI  # OPENAI_API_KEY

        return AsyncOpenAI()
    if provider == "bedrock":
        from anthropic import AsyncAnthropicBedrock  # AWS credential chain

        return AsyncAnthropicBedrock(aws_region=os.getenv("AWS_REGION", "us-east-1"))
    raise ValueError(f"Unsupported JUDGE_PROVIDER {provider!r}; use groq, gemini, ollama, anthropic, openai or bedrock")


DEFAULT_JUDGE_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-3.1-flash-lite",
    "ollama": "llama3.1:8b",
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4o",
    "bedrock": "anthropic.claude-sonnet-5-5",
}


def build_backend(choice: str = "auto") -> MetricBackend:
    """choice: 'ragas', 'lexical', or 'auto' (RAGAS if JUDGE_PROVIDER is set, else lexical)."""
    provider = os.getenv("JUDGE_PROVIDER", "").lower().strip()
    if choice == "lexical" or (choice == "auto" and not provider):
        return LexicalBackend()
    if not provider:
        raise SystemExit("--judge ragas requires JUDGE_PROVIDER (groq, gemini, ollama, anthropic, openai or bedrock)")
    model = os.getenv("JUDGE_MODEL") or DEFAULT_JUDGE_MODELS.get(provider, "")
    return RagasBackend(provider, model, max_concurrency=int(os.getenv("JUDGE_CONCURRENCY", "2")))
