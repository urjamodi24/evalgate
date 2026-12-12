"""Rate-limit handling. The first real CI run on Groq's free tier failed 11/50 cases because
429s outlasted the SDK's retries; these tests pin down the behavior that fixed it."""
import asyncio

import httpx
import openai
import pytest

from app.retry import (
    LLMUnavailableError,
    acall_with_retry,
    call_with_retry,
    is_retryable,
    retry_after_seconds,
)


def _rate_limit(headers=None, message="Rate limit reached for model on tokens per minute (TPM)"):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, headers=headers or {}, request=request)
    return openai.RateLimitError(message, response=response, body=None)


def _bad_request():
    request = httpx.Request("POST", "https://x")
    return openai.BadRequestError("bad", response=httpx.Response(400, request=request), body=None)


@pytest.mark.parametrize(
    "headers,message,expected",
    [
        ({"retry-after": "7"}, "", 7.0),
        ({"x-ratelimit-reset-tokens": "7.66s"}, "", 7.66),
        ({"x-ratelimit-reset-requests": "2m59.5s"}, "", 179.5),
        ({}, "Please try again in 1m2.5s. Visit ...", 62.5),
        ({}, "no hint here", None),
    ],
)
def test_retry_after_parsing(headers, message, expected):
    assert retry_after_seconds(_rate_limit(headers, message)) == expected


def test_wrapped_errors_are_found_through_the_cause_chain():
    try:
        try:
            raise _rate_limit({"retry-after": "3"})
        except Exception as inner:
            raise RuntimeError("wrapper (LangChain / instructor)") from inner
    except RuntimeError as outer:
        assert is_retryable(outer)
        assert retry_after_seconds(outer) == 3.0


def test_waits_the_hinted_time_then_succeeds():
    calls, waits = [], []

    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise _rate_limit({"retry-after": "5"})
        return "ok"

    assert call_with_retry(fn, sleep=waits.append) == "ok"
    assert waits == [5.5, 5.5]


def test_long_waits_fail_fast_with_clear_error():
    def fn():
        raise _rate_limit({"retry-after": "3600"}, "tokens per day (TPD)")

    with pytest.raises(LLMUnavailableError) as info:
        call_with_retry(fn, sleep=lambda s: None)
    assert info.value.retry_after == 3600


def test_non_retryable_errors_are_raised_immediately():
    calls = []

    def fn():
        calls.append(1)
        raise _bad_request()

    with pytest.raises(openai.BadRequestError):
        call_with_retry(fn, sleep=lambda s: None)
    assert len(calls) == 1


def test_gives_up_when_budget_is_spent(monkeypatch):
    monkeypatch.setenv("LLM_RETRY_BUDGET_S", "10")

    def fn():
        raise _rate_limit({"retry-after": "8"})

    with pytest.raises(LLMUnavailableError, match="still failing"):
        call_with_retry(fn, sleep=lambda s: None)


def test_async_variant():
    attempts = []

    async def fn():
        attempts.append(1)
        if len(attempts) == 1:
            raise _rate_limit({"retry-after": "1"})
        return 42

    async def no_sleep(_):
        return None

    assert asyncio.run(acall_with_retry(fn, sleep=no_sleep)) == 42
    assert len(attempts) == 2
