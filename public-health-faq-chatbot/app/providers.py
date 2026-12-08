"""Model provider interface with Groq, OpenAI, and offline Demo implementations."""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import openai

from . import safety, tools
from .config import Settings
from .prompts import (
    CATEGORIES,
    CLASSIFIER_FORMAT,
    CLASSIFIER_PROMPT,
    GROQ_CLASSIFIER_PROMPT,
    GROQ_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
)
from .retrieval import (
    DEFAULT_CONTENT_DIR,
    ApprovedContentIndex,
    SearchResult,
    get_index,
    pretty_title,
    tokenize_set,
)

log = logging.getLogger("healthbot.providers")

_HEALTH_TERMS = {
    "activ", "adult", "antenat", "appoint", "asha", "asthma", "baby", "blood", "bone",
    "book", "bp", "breastfeed", "cancer", "cardiac", "care", "center", "centr",
    "chatbot", "check", "child", "clinic", "cough", "counsel", "counsell", "dengu",
    "dental", "depart", "diabet", "diarrhoea", "diet", "diseas", "doctor", "ear",
    "eat", "emerg", "exercis", "eye", "faq", "fever", "flu", "food", "hand",
    "handwash", "health", "heart", "helplin", "hospit", "hour", "hygien", "ill",
    "immunis", "immuniz", "infect", "kidney", "liver", "lung", "malaria", "matern",
    "medic", "medicin", "mental", "monsoon", "mosquito", "mother", "newborn", "nutrit",
    "open", "ors", "outpati", "pain", "patient", "pediatr", "pregnan", "prescript",
    "prevent", "privaci", "report", "routin", "schedul", "screen", "season", "servic",
    "skin", "sleep", "slot", "soap", "stress", "stroke", "sugar", "surgeri", "symptom",
    "test", "therapi", "treatment", "typhoid", "vaccin", "walk", "wash", "water",
    "week", "wellb", "worker",
}

_NO_MATCH_PHRASES = (
    "couldn't find this in the approved",
    "could not find this in the approved",
    "couldn't find information about that in the approved",
    "could not find information about that in the approved",
    "not in the approved materials",
)


class ProviderError(RuntimeError):
    """Error raised when a model provider fails, carrying a user-friendly message."""

    def __init__(self, message: str, status_code: int = 502, code: str = "provider_error"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


@dataclass
class AnswerResult:
    reply: str
    sources: list[dict]
    response_id: str | None = None


class ModelProvider(Protocol):
    name: str

    def moderate(self, text: str) -> safety.ModResult: ...
    def classify(self, message: str) -> str: ...
    def answer(
        self,
        message: str,
        category: str,
        previous_response_id: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AnswerResult: ...


def extract_sources(response) -> list[dict]:
    found: dict[str, str] = {}
    for item in response.output:
        if item.type != "message":
            continue
        for part in item.content:
            for ann in getattr(part, "annotations", None) or []:
                if ann.type == "file_citation":
                    found[ann.filename] = pretty_title(ann.filename)
    return [{"file": f, "title": t} for f, t in found.items()]


def _is_quota_error(exc: Exception) -> bool:
    code = str(getattr(exc, "code", "") or "").lower()
    text = str(exc).lower()
    return "insufficient_quota" in code or "insufficient_quota" in text or "billing" in text or "quota" in text


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, openai.RateLimitError):
        return not _is_quota_error(exc)
    if isinstance(exc, openai.APIStatusError) and getattr(exc, "status_code", 0) == 429:
        return not _is_quota_error(exc)
    return False


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (openai.APITimeoutError, TimeoutError)):
        return True
    if _is_rate_limit_error(exc):
        return True
    if isinstance(exc, openai.InternalServerError):
        return True
    if isinstance(exc, openai.APIStatusError) and getattr(exc, "status_code", 0) >= 500:
        return True
    return False


def _extract_retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        seconds = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if seconds <= 0:
        return None
    return min(seconds, 30.0)


def with_retry(
    fn: Callable,
    *,
    max_tries: int = 3,
    base_delay: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
):
    """Run fn with exponential backoff and Retry-After support for transient errors."""
    tries = max(1, max_tries)
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:
            if attempt == tries - 1 or not _is_retryable(exc):
                raise
            delay = base_delay * (2 ** attempt)
            retry_after = _extract_retry_after(exc)
            if retry_after is not None:
                delay = retry_after
            log.warning(
                "Transient provider error (%s) on attempt %d/%d; retrying in %.2fs",
                type(exc).__name__,
                attempt + 1,
                tries,
                delay,
            )
            sleep_fn(delay)


def classify_provider_error(
    exc: Exception,
    provider_name: str = "openai",
    *,
    model_name: str | None = None,
) -> ProviderError:
    """Translate OpenAI/Groq SDK errors into clear, friendly UI messages."""
    is_groq = provider_name == "groq"
    label = "Groq" if is_groq else "OpenAI"
    key_var = "GROQ_API_KEY" if is_groq else "OPENAI_API_KEY"

    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
    log.warning("Provider error provider=%s type=%s status=%s", provider_name, type(exc).__name__, status)

    err_code = str(getattr(exc, "code", "") or "").lower()
    body = getattr(exc, "body", None)
    if not err_code and isinstance(body, dict):
        err_obj = body.get("error")
        if isinstance(err_obj, dict):
            err_code = str(err_obj.get("code", "") or "").lower()
    err_text = str(exc).lower()

    if (
        isinstance(exc, openai.NotFoundError)
        or status == 404
        or err_code in {"model_not_found", "model_decommissioned"}
        or "decommissioned" in err_text
        or "model does not exist" in err_text
        or ("does not exist" in err_text and "model" in err_text)
        or ("not found" in err_text and "model" in err_text)
    ):
        target = f"Model '{model_name}'" if model_name else "The configured model"
        return ProviderError(
            f"{target} is not available on this account. Update the model name in .env.",
            status_code=503,
            code="model_not_found",
        )

    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return ProviderError(
            f"The {label} API key is invalid or lacks permission. Check {key_var} in .env, or set PROVIDER=demo for offline demo mode.",
            status_code=503,
            code="invalid_key",
        )
    if isinstance(exc, openai.RateLimitError) or (
        isinstance(exc, openai.APIStatusError) and getattr(exc, "status_code", 0) == 429
    ):
        if _is_quota_error(exc):
            return ProviderError(
                f"The {label} account has no remaining credit or quota. Check your {label} account limits, or set PROVIDER=demo for offline demo mode.",
                status_code=503,
                code="insufficient_quota",
            )
        return ProviderError(
            f"The {label} AI service is busy right now (rate limit reached). Please wait a moment and try again.",
            status_code=429,
            code="rate_limit",
        )
    if isinstance(exc, (openai.APITimeoutError, TimeoutError)):
        return ProviderError(
            "The AI service took too long to respond. Please try again in a moment.",
            status_code=504,
            code="timeout",
        )
    if isinstance(exc, openai.APIConnectionError):
        return ProviderError(
            f"Could not reach the {label} service (network appears down). Check your internet connection, or set PROVIDER=demo for offline demo mode.",
            status_code=503,
            code="network_down",
        )
    if isinstance(exc, openai.InternalServerError) or (
        isinstance(exc, openai.APIStatusError) and getattr(exc, "status_code", 0) >= 500
    ):
        return ProviderError(
            f"The {label} service had a temporary server error. Please try again in a moment.",
            status_code=502,
            code="server_error",
        )
    return ProviderError(
        "The AI service could not complete the request. Please try again or call the helpline.",
        status_code=502,
        code="api_error",
    )


def classify_openai_error(exc: Exception) -> ProviderError:
    """Backwards-compatible alias for classify_provider_error(..., 'openai')."""
    return classify_provider_error(exc, provider_name="openai")


def classify_by_rules(message: str, index: ApprovedContentIndex | None = None) -> str:
    """Deterministic keyword-based fallback classifier across the six categories."""
    low = (message or "").lower()

    if re.search(r"\b(emergency|urgent|ambulance|severe pain)\b", low) and not re.search(
        r"^\s*(what|when|which|how)\b.*\b(sign|signs|symptom|symptoms|seek)\b", low
    ):
        return "urgent"

    if re.search(r"\b(appointment|appointments|slot|slots|book|booking|schedule|availability)\b", low):
        return "appointment"

    if re.search(
        r"\b(diagnos|dose|dosage|tablet|medicine|pill|prescription|interpret|test result|lab report|blood report|blood test|my report|what should i take)\b",
        low,
    ) or re.search(r"\b(i have|i've had|i am having|my child has|my pain|my fever|my rash)\b", low):
        return "personal_medical"

    if re.search(
        r"\b(open|opening|hour|hours|timing|timings|closed|service|services|department|departments|helpline|phone|address|location|bring|chatbot|faq)\b",
        low,
    ):
        return "service_directory"

    q_tokens = tokenize_set(message)
    has_match = bool(index.search(message, min_score=1.2)) if index is not None else False
    if has_match or (q_tokens & _HEALTH_TERMS):
        return "general_info"

    return "out_of_scope"


def _detect_department(message: str) -> str:
    low = message.lower()
    if any(k in low for k in ("dental", "tooth", "teeth", "dentist")):
        return "Dental"
    if any(k in low for k in ("pediatric", "paediatric", "child", "children", "baby", "newborn")):
        return "Pediatrics"
    if any(k in low for k in ("maternal", "pregnan", "antenatal", "postnatal", "mother")):
        return "Maternal Health"
    if any(k in low for k in ("vaccin", "immunis", "immuniz")):
        return "Vaccination"
    if any(k in low for k in ("counsel", "mental", "stress", "depress", "anxi")):
        return "Counselling"
    return "General Medicine"


def _no_match_reply(category: str, s: Settings) -> str:
    base = (
        "I couldn't find this in the approved materials. "
        f"Please call the helpline (**{s.contact_phone}**) or contact **{s.org_name}** for help."
    )
    if category == "personal_medical":
        return (
            "I cannot diagnose conditions, interpret symptoms or test results, or suggest medicines or doses. "
            + base
        )
    return base


class OpenAIProvider:
    """OpenAI provider using Responses API, File Search, Moderation and function calling."""

    name = "openai"

    def __init__(
        self,
        client_getter: Callable,
        settings_getter: Callable[[], Settings],
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self._get_client = client_getter
        self._get_settings = settings_getter
        self._sleep = sleep_fn

    def moderate(self, text: str) -> safety.ModResult:
        return safety.moderate(self._get_client(), text)

    def classify(self, message: str) -> str:
        s = self._get_settings()
        client = self._get_client()
        safe_message = safety.redact_pii(message)
        try:
            r = with_retry(
                lambda: client.responses.create(
                    model=s.classifier_model,
                    instructions=CLASSIFIER_PROMPT,
                    input=safe_message,
                    text={"format": CLASSIFIER_FORMAT},
                    store=False,
                    max_output_tokens=60,
                ),
                max_tries=s.max_retries,
                sleep_fn=self._sleep,
            )
            category = json.loads(r.output_text)["category"]
            return category if category in CATEGORIES else "general_info"
        except (openai.OpenAIError, TimeoutError) as exc:
            raise classify_provider_error(exc, "openai", model_name=s.classifier_model) from exc
        except Exception as exc:
            log.warning("classification parse failed (%s), falling back to rules", type(exc).__name__)
            return classify_by_rules(safe_message)

    def answer(
        self,
        message: str,
        category: str,
        previous_response_id: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AnswerResult:
        s = self._get_settings()
        if not s.vector_store_id:
            raise RuntimeError("VECTOR_STORE_ID is not set. Run `python scripts/ingest.py` first.")
        client = self._get_client()
        safe_message = safety.redact_pii(message)
        kwargs = dict(
            model=s.model,
            instructions=SYSTEM_PROMPT,
            tools=[
                {"type": "file_search", "vector_store_ids": [s.vector_store_id], "max_num_results": 4},
                tools.APPOINTMENT_TOOL,
            ],
            max_output_tokens=700,
        )
        try:
            response = with_retry(
                lambda: client.responses.create(
                    **kwargs,
                    input=[
                        {"role": "developer", "content": f"Request type: {category}."},
                        {"role": "user", "content": safe_message},
                    ],
                    previous_response_id=previous_response_id,
                ),
                max_tries=s.max_retries,
                sleep_fn=self._sleep,
            )
            for _ in range(3):  # function-calling loop
                calls = [i for i in response.output if i.type == "function_call"]
                if not calls:
                    break
                outputs = [
                    {
                        "type": "function_call_output",
                        "call_id": c.call_id,
                        "output": json.dumps(tools.run_tool(c.name, c.arguments)),
                    }
                    for c in calls
                ]
                response = with_retry(
                    lambda out=outputs, prev=response.id: client.responses.create(
                        **kwargs,
                        input=out,
                        previous_response_id=prev,
                    ),
                    max_tries=s.max_retries,
                    sleep_fn=self._sleep,
                )
        except (openai.OpenAIError, TimeoutError) as exc:
            raise classify_provider_error(exc, "openai", model_name=s.model) from exc

        reply = re.sub(r"【[^】]*】", "", response.output_text or "").strip()
        if not reply:
            reply = "I couldn't prepare an answer. Please try rephrasing or contact the health centre."
        return AnswerResult(reply=reply, sources=extract_sources(response), response_id=response.id)


# --- Groq Provider (Chat Completions + Local BM25 + Policy Moderation) ---

def configured_models_map(s: Settings) -> list[tuple[str, str]]:
    """Return ordered (ENV_VAR_NAME, model_id) pairs for configured provider models."""
    return [
        ("ANSWER_MODEL", s.model),
        ("CLASSIFIER_MODEL", s.classifier_model),
        ("FALLBACK_MODEL", s.fallback_model),
        ("MODERATION_MODEL", s.moderation_model),
    ]


def list_available_models(client) -> list[str]:
    """Call GET /models and return sorted available model IDs."""
    resp = client.models.list()
    data = getattr(resp, "data", None) or []
    return sorted({str(getattr(m, "id", "")).strip() for m in data if getattr(m, "id", None)})


def find_missing_models(
    available_models: list[str],
    models_to_check: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Compare configured models against GET /models output and return missing entries."""
    avail_set = set(available_models)
    return [(var_name, model_id) for var_name, model_id in models_to_check if model_id not in avail_set]


def validate_startup_models(client, active_settings: Settings) -> tuple[list[str], list[tuple[str, str]]]:
    """Validate configured models via GET /models on startup and print FAIL for missing ones."""
    available = list_available_models(client)
    missing = find_missing_models(available, configured_models_map(active_settings))
    avail_list = ", ".join(available) if available else "(none)"
    for var_name, model_id in missing:
        print(f"FAIL: {var_name}={model_id} is not available. Available models: {avail_list}")
        log.warning("Startup model check failed: %s=%s not in GET /models", var_name, model_id)
    return available, missing

def _build_context_block(chunks: list[SearchResult]) -> str:
    if not chunks:
        return "(No approved content chunks matched.)"
    blocks = []
    for idx, ch in enumerate(chunks, start=1):
        heading_part = f" | Section: {ch.heading}" if ch.heading else ""
        blocks.append(f"[S{idx}] Title: {ch.title}{heading_part}\n{ch.text}")
    return "\n\n".join(blocks)


def _select_used_sources(raw_reply: str, clean_reply: str, chunks: list[SearchResult]) -> list[dict]:
    low = clean_reply.lower()
    if any(phrase in low for phrase in _NO_MATCH_PHRASES):
        return []
    if not chunks:
        return []

    cited_indices: list[int] = []
    for m in re.finditer(r"\[S(\d+)\]", raw_reply, flags=re.I):
        idx = int(m.group(1))
        if 1 <= idx <= len(chunks) and idx not in cited_indices:
            cited_indices.append(idx)

    selected: list[SearchResult] = [chunks[i - 1] for i in cited_indices]

    if not selected:
        reply_tokens = tokenize_set(clean_reply)
        overlaps: list[tuple[int, SearchResult]] = []
        for ch in chunks:
            overlap = len(reply_tokens & tokenize_set(ch.text + " " + ch.title))
            if overlap > 0:
                overlaps.append((overlap, ch))
        overlaps.sort(key=lambda item: item[0], reverse=True)
        selected = [ch for _, ch in overlaps[:2]] if overlaps else [chunks[0]]

    seen_files: set[str] = set()
    sources: list[dict] = []
    for ch in selected:
        if ch.filename not in seen_files:
            seen_files.add(ch.filename)
            sources.append(ch.to_source_dict())
    return sources


def _serialize_tool_calls(tool_calls) -> list[dict]:
    serialized = []
    for idx, tc in enumerate(tool_calls):
        fn = getattr(tc, "function", None)
        tc_id = getattr(tc, "id", None) or f"call_{idx}"
        fn_name = getattr(fn, "name", "") if fn is not None else ""
        fn_args = getattr(fn, "arguments", "{}") if fn is not None else "{}"
        if not isinstance(fn_args, str):
            fn_args = json.dumps(fn_args) if fn_args is not None else "{}"
        serialized.append(
            {
                "id": str(tc_id),
                "type": "function",
                "function": {"name": str(fn_name), "arguments": fn_args},
            }
        )
    return serialized


class GroqProvider:
    """Groq provider using OpenAI SDK chat.completions, local BM25 retrieval, and policy moderation."""

    name = "groq"

    def __init__(
        self,
        client_getter: Callable,
        settings_getter: Callable[[], Settings],
        index_getter: Callable[[], ApprovedContentIndex] = get_index,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self._get_client = client_getter
        self._get_settings = settings_getter
        self._get_index = index_getter
        self._sleep = sleep_fn

    def moderate(self, text: str) -> safety.ModResult:
        s = self._get_settings()
        return safety.moderate_policy(self._get_client(), text, model=s.moderation_model)

    def classify(self, message: str) -> str:
        s = self._get_settings()
        client = self._get_client()
        safe_message = safety.redact_pii(message)
        base_kwargs: dict = {
            "model": s.classifier_model,
            "messages": [
                {"role": "system", "content": GROQ_CLASSIFIER_PROMPT},
                {"role": "user", "content": safe_message},
            ],
            "reasoning_effort": "low",
            "max_completion_tokens": 512,
            "temperature": 0,
        }
        try:
            try:
                res = with_retry(
                    lambda: client.chat.completions.create(
                        **base_kwargs,
                        response_format={"type": "json_object"},
                    ),
                    max_tries=s.max_retries,
                    sleep_fn=self._sleep,
                )
            except openai.BadRequestError as exc:
                err_low = str(exc).lower()
                if "decommissioned" in err_low or "model_not_found" in err_low or "model does not exist" in err_low:
                    raise
                log.warning("classifier rejected structured format/effort; retrying without response_format")
                retry_kwargs = dict(base_kwargs)
                if "reasoning_effort" in err_low:
                    retry_kwargs.pop("reasoning_effort", None)
                res = with_retry(
                    lambda: client.chat.completions.create(**retry_kwargs),
                    max_tries=s.max_retries,
                    sleep_fn=self._sleep,
                )

            raw = (res.choices[0].message.content or "") if getattr(res, "choices", None) else ""
            parsed = safety.extract_json_object(raw)
            category = parsed.get("category") if isinstance(parsed, dict) else None
            if isinstance(category, str) and category.strip() in CATEGORIES:
                return category.strip()
            log.warning("invalid classifier category; falling back to keyword rules")
            return classify_by_rules(safe_message, self._get_index())
        except (openai.OpenAIError, TimeoutError) as exc:
            raise classify_provider_error(exc, "groq", model_name=s.classifier_model) from exc
        except Exception as exc:
            log.warning("classification parse failed (%s); falling back to keyword rules", type(exc).__name__)
            return classify_by_rules(safe_message, self._get_index())

    def _chat_completion(self, s: Settings, messages: list[dict], *, use_tools: bool):
        client = self._get_client()

        def _invoke(model_name: str, with_tools: bool, *, include_reasoning_effort: bool = True):
            kwargs: dict = {
                "model": model_name,
                "messages": messages,
                "max_completion_tokens": 2048,
                "temperature": 0.2,
            }
            if include_reasoning_effort:
                kwargs["reasoning_effort"] = "medium"
            if with_tools:
                kwargs["tools"] = [tools.CHAT_APPOINTMENT_TOOL]
                kwargs["tool_choice"] = "auto"
            return with_retry(
                lambda: client.chat.completions.create(**kwargs),
                max_tries=s.max_retries,
                sleep_fn=self._sleep,
            )

        def _invoke_resilient(model_name: str, with_tools: bool):
            try:
                return _invoke(model_name, with_tools)
            except openai.BadRequestError as exc:
                err_low = str(exc).lower()
                if with_tools and "tool_use_failed" in err_low:
                    log.warning("tool_use_failed on call; retrying without tools")
                    return _invoke(model_name, False)
                if "reasoning_effort" in err_low:
                    log.warning("reasoning_effort unsupported; retrying without it")
                    return _invoke(model_name, with_tools, include_reasoning_effort=False)
                raise

        try:
            return _invoke_resilient(s.model, use_tools)
        except (openai.OpenAIError, TimeoutError) as exc:
            if _is_rate_limit_error(exc) and s.fallback_model and s.fallback_model != s.model:
                log.warning("primary model %s rate-limited; falling back to %s", s.model, s.fallback_model)
                try:
                    return _invoke_resilient(s.fallback_model, use_tools)
                except (openai.OpenAIError, TimeoutError) as fb_exc:
                    raise classify_provider_error(fb_exc, "groq", model_name=s.fallback_model) from fb_exc
            raise classify_provider_error(exc, "groq", model_name=s.model) from exc

    def answer(
        self,
        message: str,
        category: str,
        previous_response_id: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AnswerResult:
        s = self._get_settings()
        safe_message = safety.redact_pii(message)
        index = self._get_index()
        chunks = index.search(safe_message, category=category)

        if category != "appointment" and not chunks:
            return AnswerResult(reply=_no_match_reply(category, s), sources=[], response_id=None)

        context_block = _build_context_block(chunks)
        user_prompt = (
            f"Request type: {category}\n\n"
            f"<approved_context>\n{context_block}\n</approved_context>\n\n"
            f"User question: {safe_message}"
        )

        messages: list[dict] = [{"role": "system", "content": GROQ_SYSTEM_PROMPT}]
        if history:
            for item in history:
                role = item.get("role")
                content = item.get("content")
                if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                    messages.append({"role": role, "content": safety.redact_pii(content)})
        messages.append({"role": "user", "content": user_prompt})

        use_tools = category == "appointment"
        used_appointment_tool = False
        response = self._chat_completion(s, messages, use_tools=use_tools)

        for round_idx in range(3):
            msg = response.choices[0].message if getattr(response, "choices", None) else None
            tool_calls = getattr(msg, "tool_calls", None) or []
            if not tool_calls:
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": safety.strip_reasoning_text(getattr(msg, "content", None) or ""),
                    "tool_calls": _serialize_tool_calls(tool_calls),
                }
            )
            for idx, tc in enumerate(tool_calls):
                fn = getattr(tc, "function", None)
                tc_id = getattr(tc, "id", None) or f"call_{round_idx}_{idx}"
                fn_name = (getattr(fn, "name", "") or "").strip() if fn is not None else ""
                fn_args = getattr(fn, "arguments", "{}") if fn is not None else "{}"
                tool_result = tools.run_tool(fn_name, fn_args)
                if isinstance(tool_result, dict) and "available" in tool_result:
                    used_appointment_tool = True
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc_id),
                        "content": json.dumps(tool_result),
                    }
                )
            # After 3rd tool round, disallow further tools so the model produces a final reply.
            response = self._chat_completion(s, messages, use_tools=(round_idx < 2 and use_tools))

        msg = response.choices[0].message if getattr(response, "choices", None) else None
        raw_reply = safety.strip_reasoning_text(getattr(msg, "content", "") or "")
        clean_reply = re.sub(r"[ \t]*(\[S\d+\]|【[^】]*】)", "", raw_reply).strip()
        clean_reply = re.sub(r"[ \t]+\n", "\n", clean_reply)

        if not clean_reply:
            if used_appointment_tool:
                clean_reply = (
                    f"Please use the **Book an appointment** link ({s.appointment_url}) "
                    f"or call **{s.contact_phone}** to confirm an appointment slot."
                )
            else:
                clean_reply = "I couldn't prepare an answer. Please try rephrasing or contact the health centre."

        sources = _select_used_sources(raw_reply, clean_reply, chunks)
        if used_appointment_tool and not sources:
            dir_chunks = index.search("service directory outpatient hours departments", category="service_directory", top_k=1)
            if dir_chunks:
                sources = [dir_chunks[0].to_source_dict()]

        return AnswerResult(reply=clean_reply, sources=sources, response_id=None)


# --- Offline Demo Provider ---

@dataclass
class _Section:
    filename: str
    doc_title: str
    heading: str
    body: str
    title_tokens: set[str]
    heading_tokens: set[str]
    body_tokens: set[str]


def _load_sections(content_dir: Path) -> list[_Section]:
    sections: list[_Section] = []
    if not content_dir.exists():
        return sections
    for path in sorted(content_dir.iterdir()):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        raw = path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        doc_title = pretty_title(path.name)
        body_lines: list[str] = []
        for line in lines:
            if line.startswith("# "):
                doc_title = re.sub(r"\s*\(sample[^)]*\)", "", line[2:].strip(), flags=re.I)
            elif line.lower().startswith("note: sample"):
                continue
            else:
                body_lines.append(line)

        current_heading = ""
        current_buf: list[str] = []
        file_tokens = tokenize_set(path.stem.replace("_", " ") + " " + doc_title)

        def flush():
            text = "\n".join(l for l in current_buf).strip()
            if text:
                sections.append(
                    _Section(
                        filename=path.name,
                        doc_title=doc_title,
                        heading=current_heading,
                        body=text,
                        title_tokens=file_tokens,
                        heading_tokens=tokenize_set(current_heading),
                        body_tokens=tokenize_set(text),
                    )
                )

        for line in body_lines:
            if line.startswith("## "):
                flush()
                current_heading = line[3:].strip()
                current_buf = []
            else:
                current_buf.append(line)
        flush()
    return sections


def _section_snippet(body: str, max_chars: int = 220) -> str:
    cleaned = re.sub(r"\s+", " ", re.sub(r"(?m)^\s*[-*•]\s+", "", body)).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"


class DemoProvider:
    """Offline rule + keyword-overlap provider for development and backup demos."""

    name = "demo"

    def __init__(self, settings_getter: Callable[[], Settings], content_dir: Path = DEFAULT_CONTENT_DIR):
        self._get_settings = settings_getter
        self._content_dir = content_dir

    def moderate(self, text: str) -> safety.ModResult:
        # Emergency and self-harm rules already ran before moderate() in pipeline.handle_message.
        return safety.ModResult()

    def _search(self, message: str, category: str = "") -> list[tuple[int, _Section]]:
        q_tokens = tokenize_set(message)
        if not q_tokens:
            return []
        low = message.lower()
        scored: list[tuple[int, _Section]] = []
        for sec in _load_sections(self._content_dir):
            score = (
                3 * len(q_tokens & sec.title_tokens)
                + 2 * len(q_tokens & sec.heading_tokens)
                + len(q_tokens & sec.body_tokens)
            )
            if score > 0:
                if (
                    category == "service_directory"
                    and sec.filename == "service_directory.md"
                    and "chatbot" not in low
                    and "faq" not in low
                ):
                    score += 3
                scored.append((score, sec))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def classify(self, message: str) -> str:
        return classify_by_rules(message, index=ApprovedContentIndex(self._content_dir))

    def _format_appointments(self, message: str) -> AnswerResult:
        s = self._get_settings()
        department = _detect_department(message)
        data = tools.lookup_appointments(department)
        if "error" in data:
            return AnswerResult(reply=data["error"], sources=[], response_id=None)

        lines = [f"Here are the upcoming available **{department}** slots (read-only {data.get('source', 'schedule')}):"]
        for day in data.get("available", []):
            times = ", ".join(day.get("times", []))
            lines.append(f"- {day['date']}: {times}")
        lines.append("")
        lines.append(
            f"This chatbot does not book slots or collect personal details. "
            f"Please use the **Book an appointment** link ({s.appointment_url}) or call {s.contact_phone} to confirm."
        )
        sources = []
        sd_path = self._content_dir / "service_directory.md"
        if sd_path.exists():
            sources.append(
                {
                    "file": "service_directory.md",
                    "title": "Health centre service directory",
                    "snippet": "Appointments can be requested through the booking link shown in this chatbot or at the front desk.",
                }
            )
        return AnswerResult(reply="\n".join(lines), sources=sources, response_id=None)

    def answer(
        self,
        message: str,
        category: str,
        previous_response_id: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AnswerResult:
        if category == "appointment":
            return self._format_appointments(message)

        s = self._get_settings()
        matches = self._search(message, category=category)

        if category == "personal_medical":
            intro = (
                "I cannot diagnose conditions, interpret symptoms or test results, or suggest medicines or doses. "
                f"Please speak to a doctor or health worker at **{s.org_name}** or call **{s.contact_phone}**."
            )
            if not matches:
                return AnswerResult(reply=intro, sources=[], response_id=None)
            top = matches[0][1]
            reply = f"{intro}\n\nGeneral information from approved guidance (**{top.heading or top.doc_title}**):\n{top.body}"
            return AnswerResult(
                reply=reply,
                sources=[{"file": top.filename, "title": top.doc_title, "snippet": _section_snippet(top.body)}],
                response_id=None,
            )

        if not matches:
            return AnswerResult(
                reply=(
                    "I could not find information about that in the approved materials. "
                    f"Please call the helpline (**{s.contact_phone}**) or contact **{s.org_name}** for help."
                ),
                sources=[],
                response_id=None,
            )

        best_score, best_sec = matches[0]
        chosen = [best_sec]
        for score, sec in matches[1:]:
            if sec.filename == best_sec.filename and score >= max(1, best_score - 1) and len(chosen) < 2:
                chosen.append(sec)

        parts = []
        for sec in chosen:
            if sec.heading:
                parts.append(f"**{sec.heading}**\n{sec.body}")
            else:
                parts.append(sec.body)

        return AnswerResult(
            reply="\n\n".join(parts),
            sources=[{"file": best_sec.filename, "title": best_sec.doc_title, "snippet": _section_snippet(best_sec.body)}],
            response_id=None,
        )


def get_provider(
    active_settings: Settings,
    *,
    client_getter: Callable,
    groq_client_getter: Callable | None = None,
    settings_getter: Callable[[], Settings],
    index_getter: Callable[[], ApprovedContentIndex] = get_index,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ModelProvider:
    if active_settings.demo_mode or active_settings.provider == "demo":
        return DemoProvider(settings_getter=settings_getter)
    if active_settings.provider == "groq":
        return GroqProvider(
            client_getter=groq_client_getter or client_getter,
            settings_getter=settings_getter,
            index_getter=index_getter,
            sleep_fn=sleep_fn,
        )
    if active_settings.provider == "openai":
        return OpenAIProvider(client_getter=client_getter, settings_getter=settings_getter, sleep_fn=sleep_fn)
    raise ValueError(f"Unsupported PROVIDER '{active_settings.provider}'. Use 'groq', 'openai', or 'demo'.")
