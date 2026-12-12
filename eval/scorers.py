"""Deterministic scorers and aggregation. No network, no LLM: these are unit-tested directly.

Metric definitions (all in [0, 1], higher is better; None means "not applicable to this case"
and is excluded from the mean instead of being counted as 0 or 1):

- refusal_correctness  every case. 1 if the app refused exactly when it should have.
- correctness          answerable cases. Fraction of the case's key facts present in the answer.
                       A refusal on an answerable case scores 0.
- faithfulness         cases where the app gave a substantive answer. Produced by the metric
                       backend (RAGAS judge, or the lexical fallback below).
- answer_relevancy     answerable cases. Backend-produced; a refusal on an answerable case is 0.
- retrieval_hit        answerable cases. 1 if any retrieved chunk came from the expected PDF.
                       Separates "retrieval missed" from "generator got it wrong".

Why key-fact recall instead of exact match or an LLM grader for correctness: expected answers
here are short facts (a number, a name). Checking that "22" appears is transparent,
reproducible and free; a reviewer can read the test case and know exactly why it passed.
"""
from __future__ import annotations

import math
import re
import statistics
from typing import Iterable

from app.prompts import REFUSAL_MESSAGE
from app.text import content_tokens, normalize, split_sentences, tokens

# Phrases that signal "I can't answer from the documents". The app is told to emit
# REFUSAL_MESSAGE verbatim; the variants catch models that paraphrase it.
REFUSAL_PATTERNS = [
    re.escape(normalize(REFUSAL_MESSAGE).rstrip(".")),
    r"\bi (?:do not|don't) know\b",
    r"\bi'?m not sure\b",
    r"\b(?:i )?(?:cannot|can't|could not|couldn't|am unable to|was unable to) (?:find|answer|determine|locate)\b",
    r"\b(?:not|isn't|is not) (?:mentioned|specified|stated|covered|included|provided|available) in\b",
    r"\b(?:no|does not contain|doesn't contain|don't have|do not have)(?: any)? (?:information|details|mention)\b",
    r"\bthe (?:provided )?(?:documents|context) (?:do|does) not\b",
]
_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS))
_MAX_REFUSAL_WORDS = 40


def is_refusal(answer: str | None) -> bool:
    """True if the answer declines to answer.

    Only the first sentence is checked, and long answers never count as refusals. That stops a
    hedge-then-hallucinate answer ("I don't know the exact date, but it was 2019 and ...") from
    being scored as a correct refusal.
    """
    if not answer or not answer.strip():
        return True  # an empty answer gave the user nothing; treat it as a refusal
    text = normalize(answer)
    if len(text.split()) > _MAX_REFUSAL_WORDS:
        return False
    sentences = split_sentences(text)
    first = sentences[0] if sentences else text
    return bool(_REFUSAL_RE.search(first))


def refusal_correctness(answer: str | None, should_refuse: bool) -> float:
    return 1.0 if is_refusal(answer) == should_refuse else 0.0


def _fact_present(fact: str, answer_norm: str) -> bool:
    for variant in fact.split("|"):
        v = normalize(variant)
        if v and re.search(rf"(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])", answer_norm):
            return True
    return False


def correctness(answer: str | None, key_facts: list[str], should_refuse: bool) -> float | None:
    if should_refuse:
        return None  # covered by refusal_correctness
    if is_refusal(answer):
        return 0.0
    if not key_facts:
        return None
    answer_norm = normalize(answer or "")
    return sum(_fact_present(f, answer_norm) for f in key_facts) / len(key_facts)


def lexical_faithfulness(answer: str | None, contexts: list[str], support_threshold: float = 0.6) -> float | None:
    """Deterministic stand-in for RAGAS faithfulness when no judge LLM is configured.

    An answer sentence counts as supported when (a) every number in it appears in the retrieved
    context and (b) at least `support_threshold` of its content words appear there. Numbers get
    the strict rule because a changed number is the most common and most damaging RAG
    hallucination. Score = supported sentences / all sentences. None for refusals (no claims).

    It is stricter than a judge on paraphrases and blind to negation, which is why RAGAS is the
    primary backend and this one is labeled as a fallback in every report.
    """
    if is_refusal(answer):
        return None
    context_tokens = set(tokens(" ".join(contexts)))
    sentences = split_sentences(answer or "")
    if not sentences:
        return None
    supported = 0
    for sentence in sentences:
        words = content_tokens(sentence)
        if not words:
            supported += 1
            continue
        numbers = [w for w in words if any(ch.isdigit() for ch in w)]
        numbers_ok = all(n in context_tokens for n in numbers)
        coverage = sum(w in context_tokens for w in words) / len(words)
        if numbers_ok and coverage >= support_threshold:
            supported += 1
    return supported / len(sentences)


def retrieval_hit(sources: list[dict], source_document: str | None, should_refuse: bool) -> float | None:
    if should_refuse or not source_document:
        return None
    return 1.0 if any(s.get("source") == source_document for s in sources) else 0.0


# ---------------------------------------------------------------- aggregation
METRICS = ("faithfulness", "answer_relevancy", "refusal_correctness", "correctness", "retrieval_hit")


def _mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(statistics.fmean(vals), 4) if vals else None


def _percentile(values: list[int], pct: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct / 100 * len(ordered)) - 1))
    return ordered[idx]


def aggregate(case_results: list[dict]) -> dict:
    """Aggregate per-case results into the numbers CI gates on."""
    agg: dict = {m: _mean(r["scores"].get(m) for r in case_results) for m in METRICS}
    agg["n_scored"] = {m: sum(r["scores"].get(m) is not None for r in case_results) for m in METRICS}
    latencies = [r["latency_ms"] for r in case_results if r.get("latency_ms") is not None]
    agg.update(
        n_cases=len(case_results),
        n_errors=sum(1 for r in case_results if r.get("error")),
        # The two ways refusal can go wrong are very different bugs, so count them separately.
        false_refusals=sum(1 for r in case_results if not r["should_refuse"] and r["refused"]),
        missed_refusals=sum(1 for r in case_results if r["should_refuse"] and not r["refused"]),
        latency_p50_ms=_percentile(latencies, 50),
        latency_p95_ms=_percentile(latencies, 95),
    )
    return agg


def aggregate_by_category(case_results: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in case_results:
        groups.setdefault(r.get("category", "uncategorized"), []).append(r)
    return {
        cat: {"n": len(rs), **{m: _mean(r["scores"].get(m) for r in rs) for m in METRICS}}
        for cat, rs in sorted(groups.items())
    }
