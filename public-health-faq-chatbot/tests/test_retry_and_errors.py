"""Tests for retry with exponential backoff and friendly OpenAI error messages."""
import json
from dataclasses import replace
from types import SimpleNamespace as NS

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app import main, pipeline
from app.config import settings
from app.providers import OpenAIProvider, ProviderError, classify_openai_error, with_retry


def _http_response(status_code: int, body: dict | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://api.openai.com/v1/responses")
    return httpx.Response(status_code=status_code, json=body or {"error": {"message": "err"}}, request=req)


def _http_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.openai.com/v1/responses")


def test_retry_succeeds_after_transient_rate_limit_and_timeout():
    sleeps: list[float] = []
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise openai.RateLimitError("rate limit", response=_http_response(429), body={"error": {"code": "rate_limit_exceeded"}})
        if attempts["n"] == 2:
            raise openai.APITimeoutError(request=_http_request())
        return "ok"

    out = with_retry(flaky, max_tries=3, base_delay=0.5, sleep_fn=sleeps.append)
    assert out == "ok"
    assert attempts["n"] == 3
    assert sleeps == [0.5, 1.0]


def test_retry_stops_at_max_tries_for_5xx():
    sleeps: list[float] = []
    attempts = {"n": 0}

    def always_500():
        attempts["n"] += 1
        raise openai.InternalServerError("server error", response=_http_response(500), body=None)

    with pytest.raises(openai.InternalServerError):
        with_retry(always_500, max_tries=3, base_delay=0.5, sleep_fn=sleeps.append)

    assert attempts["n"] == 3
    assert sleeps == [0.5, 1.0]


def test_non_retryable_errors_fail_immediately():
    sleeps: list[float] = []
    attempts = {"n": 0}

    def bad_key():
        attempts["n"] += 1
        raise openai.AuthenticationError("invalid api key", response=_http_response(401), body=None)

    with pytest.raises(openai.AuthenticationError):
        with_retry(bad_key, max_tries=3, base_delay=0.5, sleep_fn=sleeps.append)
    assert attempts["n"] == 1 and sleeps == []

    attempts["n"] = 0

    def no_quota():
        attempts["n"] += 1
        raise openai.RateLimitError(
            "You exceeded your current quota, please check your plan and billing details.",
            response=_http_response(429),
            body={"error": {"code": "insufficient_quota", "message": "quota exceeded"}},
        )

    with pytest.raises(openai.RateLimitError):
        with_retry(no_quota, max_tries=3, base_delay=0.5, sleep_fn=sleeps.append)
    assert attempts["n"] == 1 and sleeps == []


@pytest.mark.parametrize(
    ("exc", "expected_status", "expected_code", "phrase"),
    [
        (
            openai.RateLimitError("slow down", response=_http_response(429), body={"error": {"code": "rate_limit"}}),
            429,
            "rate_limit",
            "rate limit",
        ),
        (
            openai.RateLimitError(
                "insufficient_quota",
                response=_http_response(429),
                body={"error": {"code": "insufficient_quota"}},
            ),
            503,
            "insufficient_quota",
            "credit or quota",
        ),
        (
            openai.AuthenticationError("bad key", response=_http_response(401), body=None),
            503,
            "invalid_key",
            "API key is invalid",
        ),
        (
            openai.APITimeoutError(request=_http_request()),
            504,
            "timeout",
            "too long",
        ),
        (
            openai.APIConnectionError(request=_http_request()),
            503,
            "network_down",
            "network appears down",
        ),
    ],
)
def test_friendly_error_messages_on_api_chat(monkeypatch, exc, expected_status, expected_code, phrase):
    class FailingCats:
        def model_dump(self):
            return {}

    def failing_moderations(**_):
        return NS(results=[NS(flagged=False, categories=FailingCats())])

    def failing_responses(**_):
        raise exc

    fake = NS(moderations=NS(create=failing_moderations), responses=NS(create=failing_responses))
    live_cfg = replace(settings, provider="openai", demo_mode=False, vector_store_id="vs_test")
    monkeypatch.setattr(pipeline, "settings", live_cfg)
    monkeypatch.setattr(pipeline, "_client", fake)
    monkeypatch.setattr(
        pipeline,
        "_active_provider",
        lambda provider=None: provider or OpenAIProvider(lambda: fake, lambda: live_cfg, sleep_fn=lambda _: None),
    )

    client = TestClient(main.app)
    res = client.post("/api/chat", json={"message": "What are the opening hours?"})
    assert res.status_code == expected_status
    body = res.json()
    assert body["code"] == expected_code
    assert phrase.lower() in body["detail"].lower()


def test_openai_provider_retries_answer_call():
    sleeps: list[float] = []
    calls = {"n": 0}

    def responses_create(**kw):
        if "text" in kw:
            return NS(output_text=json.dumps({"category": "general_info"}))
        calls["n"] += 1
        if calls["n"] == 1:
            raise openai.InternalServerError("oops", response=_http_response(502), body=None)
        ann = NS(type="file_citation", filename="vaccination_basics.md")
        msg = NS(type="message", content=[NS(annotations=[ann])])
        return NS(id="resp_1", output=[msg], output_text="Vaccines protect communities.")

    fake = NS(
        moderations=NS(create=lambda **_: NS(results=[NS(flagged=False, categories=NS(model_dump=lambda: {}))])),
        responses=NS(create=responses_create),
    )
    cfg = replace(settings, provider="openai", demo_mode=False, vector_store_id="vs_test", max_retries=3)
    provider = OpenAIProvider(lambda: fake, lambda: cfg, sleep_fn=sleeps.append)
    out = pipeline.handle_message("Tell me about vaccines", provider=provider)
    assert out["status"] == "answered"
    assert calls["n"] == 2
    assert sleeps == [0.5]
