"""Waiting out rate limits on free LLM tiers, shared by the app and the eval judge.

The first real CI run on Groq's free tier failed 11 of 50 cases with HTTP 500. The provider
SDKs retry 429s, but the openai client caps a single wait at 60 s and gives up after its retry
count, which is shorter than a per-minute token window that is already full. So:

- We retry here, with a time budget instead of a retry count, honoring the provider's
  Retry-After when it gives one (exponential backoff otherwise).
- Waits longer than `max_single_wait` (a daily quota running out says "try again in 2h") are
  not waited out: we fail fast with LLMUnavailableError, which the API turns into a clear 503.
- Only transient failures are retried: 429, 5xx, timeouts and connection errors. A 400 or 401
  is a bug or a bad key, and retrying it would only hide that.
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import re
import time
from typing import Awaitable, Callable, TypeVar

logger = logging.getLogger("retry")
T = TypeVar("T")

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
RETRYABLE_NAMES = {"APIConnectionError", "APITimeoutError", "ConnectError", "ReadTimeout", "ConnectTimeout"}


class LLMUnavailableError(RuntimeError):
    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _chain(exc: BaseException):
    """The exception and its causes: wrappers (LangChain, instructor) hide the SDK error inside."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def _status(exc: BaseException) -> int | None:
    for e in _chain(exc):
        status = getattr(e, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def is_retryable(exc: BaseException) -> bool:
    status = _status(exc)
    if status is not None:
        return status in RETRYABLE_STATUS
    return any(type(e).__name__ in RETRYABLE_NAMES for e in _chain(exc))


_DURATION = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?")


def _parse_duration(text: str) -> float | None:
    """'7.66s', '2m59.5s', '1h2m' or plain seconds -> seconds."""
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        pass
    m = _DURATION.fullmatch(text)
    if not m or not any(m.groups()):
        return None
    h, mnt, s = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mnt * 60 + s


def retry_after_seconds(exc: BaseException) -> float | None:
    for e in _chain(exc):
        response = getattr(e, "response", None)
        headers = getattr(response, "headers", None)
        if headers:
            for name in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
                value = headers.get(name)
                if value and (seconds := _parse_duration(value)) is not None:
                    return seconds
        # Groq also says it in the message: "... Please try again in 7m12.5s."
        m = re.search(r"try again in ([\dhms.]+)", str(e))
        if m and (seconds := _parse_duration(m.group(1).rstrip("."))) is not None:
            return seconds
    return None


def _budget() -> tuple[float, float]:
    return float(os.getenv("LLM_RETRY_BUDGET_S", "240")), float(os.getenv("LLM_MAX_SINGLE_WAIT_S", "90"))


def _next_wait(exc: BaseException, attempt: int, max_single_wait: float) -> float:
    hinted = retry_after_seconds(exc)
    if hinted is not None and hinted > max_single_wait:
        raise LLMUnavailableError(f"LLM provider asks to wait {hinted:.0f}s (quota exhausted?): {exc}", hinted) from exc
    backoff = min(60.0, 2.0 * 2**attempt) * (0.75 + random.random() / 2)  # jitter: workers don't retry in lockstep
    return (hinted + 0.5) if hinted is not None else backoff


def call_with_retry(fn: Callable[[], T], what: str = "llm", sleep=time.sleep) -> T:
    budget, max_single = _budget()
    waited = 0.0  # budget counts time spent waiting, so it's deterministic and testable
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if not is_retryable(exc):
                raise
            wait = _next_wait(exc, attempt, max_single)
            if waited + wait > budget:
                raise LLMUnavailableError(f"{what}: still failing after {budget:.0f}s of retries: {exc}") from exc
            logger.warning("retry what=%s attempt=%d status=%s wait_s=%.1f", what, attempt + 1, _status(exc), wait)
            sleep(wait)
            waited += wait
            attempt += 1


async def acall_with_retry(fn: Callable[[], Awaitable[T]], what: str = "judge", sleep=asyncio.sleep) -> T:
    budget, max_single = _budget()
    waited = 0.0  # budget counts time spent waiting, so it's deterministic and testable
    attempt = 0
    while True:
        try:
            return await fn()
        except Exception as exc:
            if not is_retryable(exc):
                raise
            wait = _next_wait(exc, attempt, max_single)
            if waited + wait > budget:
                raise LLMUnavailableError(f"{what}: still failing after {budget:.0f}s of retries: {exc}") from exc
            logger.warning("retry what=%s attempt=%d status=%s wait_s=%.1f", what, attempt + 1, _status(exc), wait)
            await sleep(wait)
            waited += wait
            attempt += 1
