"""Request flow:
emergency rules -> PII redaction -> moderation -> classify -> (urgent/out-of-scope exits)
-> provider answer (Groq chat.completions + BM25 + tool loop, OpenAI Responses, or Demo)
-> output moderation -> session update + cache -> reply with sources.
"""
from __future__ import annotations

import logging
import re

from openai import OpenAI

from . import safety
from .config import has_real_api_key, settings
from .providers import ModelProvider, OpenAIProvider, extract_sources, get_provider
from .retrieval import get_index
from .sessions import ResponseCache, SessionStore

log = logging.getLogger("healthbot")
_client: OpenAI | None = None
_groq_client: OpenAI | None = None

session_store = SessionStore(max_turns=6, ttl_seconds=30 * 60, max_sessions=200)
response_cache = ResponseCache(max_size=64, ttl_seconds=300.0)


def get_client() -> OpenAI:
    global _client
    if _client is None:
        if not has_real_api_key(settings.openai_api_key):
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key, "
                "or set PROVIDER=demo for offline demo mode."
            )
        kwargs = {
            "api_key": settings.openai_api_key,
            "timeout": settings.request_timeout,
            "max_retries": 0,
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        _client = OpenAI(**kwargs)
    return _client


def get_groq_client() -> OpenAI:
    global _groq_client
    if _groq_client is None:
        if not has_real_api_key(settings.groq_api_key):
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your Groq key, "
                "or set PROVIDER=demo for offline demo mode."
            )
        _groq_client = OpenAI(
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url,
            timeout=settings.request_timeout,
            max_retries=0,
        )
    return _groq_client


def _result(reply, status, category, sources=None, response_id=None, emergency_rule=False):
    return {
        "reply": reply,
        "status": status,  # answered | emergency | blocked | declined
        "category": category,
        "emergency": status == "emergency",
        "emergency_rule": emergency_rule,
        "sources": sources or [],
        "verified": bool(sources),
        "response_id": response_id,
    }


def _active_provider(provider: ModelProvider | None = None) -> ModelProvider:
    if provider is not None:
        return provider
    return get_provider(
        settings,
        client_getter=get_client,
        groq_client_getter=get_groq_client,
        settings_getter=lambda: settings,
        index_getter=get_index,
    )


def classify(message: str) -> str:
    return _active_provider().classify(safety.redact_pii(message))


def generate_answer(message: str, category: str, previous_response_id: str | None):
    return _active_provider().answer(safety.redact_pii(message), category, previous_response_id)


def _cache_key(
    active: ModelProvider,
    safe_message: str,
    history: list[dict[str, str]],
) -> tuple:
    norm = re.sub(r"\s+", " ", safe_message.strip().lower())
    hist_key = tuple((item.get("role", ""), item.get("content", "")) for item in history)
    return (active.name, norm, hist_key)


def handle_message(
    message: str,
    previous_response_id: str | None = None,
    provider: ModelProvider | None = None,
    session_id: str | None = None,
) -> dict:
    message = message.strip()

    # Phase 4a: rule-based emergency check (no model call, always first)
    kind = safety.check_emergency(message)
    if kind:
        return _result(safety.emergency_reply(kind), "emergency", "urgent", emergency_rule=True)

    active = _active_provider(provider)
    safe_message = safety.redact_pii(message)
    history = session_store.get_history(session_id) if session_id else []

    c_key = _cache_key(active, safe_message, history)
    if not previous_response_id:
        cached = response_cache.get(c_key)
        if cached is not None:
            if session_id and cached.get("status") == "answered":
                session_store.append_turn(session_id, safe_message, cached["reply"])
            log.info("cache_hit provider=%s category=%s", active.name, cached.get("category", ""))
            return cached

    # Phase 4b: input moderation
    mod = active.moderate(safe_message)
    if mod.self_harm:
        return _result(safety.emergency_reply("self_harm"), "emergency", "urgent")
    if mod.flagged:
        return _result(safety.BLOCKED_REPLY, "blocked", "blocked")

    # Phase 2a: classify -> route
    category = active.classify(safe_message)
    if category == "urgent":
        return _result(safety.emergency_reply("medical"), "emergency", "urgent")
    if category == "out_of_scope":
        out = _result(safety.OUT_OF_SCOPE_REPLY, "declined", category)
        if not previous_response_id:
            response_cache.set(c_key, out)
        return out

    # Phase 2b/3/5: retrieve + answer
    answered = active.answer(safe_message, category, previous_response_id, history=history)

    # Phase 4c: screen the model output too
    out_mod = active.moderate(answered.reply)
    if out_mod.self_harm:
        return _result(safety.emergency_reply("self_harm"), "emergency", "urgent")
    if out_mod.flagged:
        return _result(safety.BLOCKED_REPLY, "blocked", category)

    if session_id:
        session_store.append_turn(session_id, safe_message, answered.reply)

    log.info(
        "answered provider=%s category=%s sources=%d",
        active.name,
        category,
        len(answered.sources),
    )  # no message text logged
    out = _result(
        answered.reply,
        "answered",
        category,
        answered.sources,
        answered.response_id,
    )
    if not previous_response_id:
        response_cache.set(c_key, out)
    return out
