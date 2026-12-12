"""LLM provider selection.

Design decision: one small `AnswerGenerator` interface, picked by LLM_PROVIDER. Every LLM
provider goes through a LangChain chat model, so the calling code is identical. The free ones
(groq, gemini, ollama) are reached through their OpenAI-compatible endpoints (presets in
app/config.py); anthropic, openai and bedrock are optional paid alternatives.

`extractive` is a no-LLM baseline that returns the best-matching context sentence. It exists so
tests and local demos run end to end with no key and no network. It is a baseline, not a stand-in for real model quality: reports record which
provider produced them.
"""
from __future__ import annotations

import os
from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import COMPAT_PRESETS, Settings, compat_api_key, compat_base_url
from app.prompts import REFUSAL_MESSAGE, SYSTEM_PROMPT, USER_TEMPLATE, format_context
from app.retry import call_with_retry
from app.text import content_tokens, split_sentences


class AnswerGenerator(Protocol):
    def generate(self, question: str, chunks: list[dict]) -> str: ...


class LangChainGenerator:
    def __init__(self, chat_model) -> None:
        self._chat = chat_model

    def generate(self, question: str, chunks: list[dict]) -> str:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=USER_TEMPLATE.format(context=format_context(chunks), question=question)),
        ]
        result = call_with_retry(lambda: self._chat.invoke(messages), what="answer")
        content = result.content
        if isinstance(content, list):  # some providers return content blocks
            content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        return content.strip()


class ExtractiveGenerator:
    """Returns the context sentence with the highest content-word overlap with the question.

    Refuses when no sentence covers at least `min_overlap` of the question's content words.
    """

    def __init__(self, min_overlap: float = 0.5) -> None:
        self.min_overlap = min_overlap

    def generate(self, question: str, chunks: list[dict]) -> str:
        q = set(content_tokens(question))
        if not q:
            return REFUSAL_MESSAGE
        best_score, best_sentence = 0.0, ""
        for chunk in chunks:
            for sentence in split_sentences(chunk["text"]):
                overlap = len(q & set(content_tokens(sentence))) / len(q)
                if overlap > best_score:
                    best_score, best_sentence = overlap, sentence
        return best_sentence if best_score >= self.min_overlap else REFUSAL_MESSAGE


def build_generator(settings: Settings) -> AnswerGenerator:
    provider = settings.llm_provider
    if provider == "extractive":
        return ExtractiveGenerator()
    if provider in COMPAT_PRESETS:
        from langchain_openai import ChatOpenAI

        preset = COMPAT_PRESETS[provider]
        effort = os.getenv("LLM_REASONING_EFFORT", preset.reasoning_effort or "") or None
        return LangChainGenerator(
            ChatOpenAI(
                model=settings.compat_model,
                base_url=compat_base_url(provider),
                api_key=compat_api_key(provider),
                max_tokens=settings.max_answer_tokens,
                temperature=0,
                reasoning_effort=effort,
                # Rate-limit waits are handled by app/retry.py (time budget, honors Retry-After);
                # the SDK's own retries only cover quick blips.
                max_retries=1,
                timeout=120,
            )
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # reads ANTHROPIC_API_KEY

        return LangChainGenerator(ChatAnthropic(model=settings.anthropic_model, max_tokens=settings.max_answer_tokens))
    if provider == "openai":
        from langchain_openai import ChatOpenAI  # reads OPENAI_API_KEY

        return LangChainGenerator(
            ChatOpenAI(model=settings.openai_model, max_tokens=settings.max_answer_tokens, temperature=0)
        )
    if provider == "bedrock":
        from langchain_aws import ChatBedrockConverse  # standard AWS credential chain / IAM role

        return LangChainGenerator(
            ChatBedrockConverse(
                model=settings.bedrock_model_id,
                region_name=settings.aws_region,
                max_tokens=settings.max_answer_tokens,
            )
        )
    raise ValueError(f"Unknown LLM_PROVIDER {provider!r}")
