import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_ANSWER_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_FALLBACK_MODEL = "openai/gpt-oss-20b"
DEFAULT_GROQ_CLASSIFIER_MODEL = "openai/gpt-oss-20b"
DEFAULT_GROQ_MODERATION_MODEL = "openai/gpt-oss-safeguard-20b"


def is_truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def has_real_api_key(key: str) -> bool:
    cleaned = (key or "").strip()
    if not cleaned:
        return False
    low = cleaned.lower()
    if low in {"sk-...", "gsk_...", "gsk-...", "sk-", "sk_", "gsk-", "gsk_", "none", "null"}:
        return False
    if low.endswith("...") or (low.startswith("<") and low.endswith(">")):
        return False
    placeholder_tokens = (
        "placeholder",
        "your",
        "replace",
        "changeme",
        "change_me",
        "change-me",
        "insert",
        "paste",
        "dummy",
        "sample",
        "todo",
        "xxx",
        "api_key",
        "apikey",
        "put_here",
        "example",
        "fake",
        "invalid",
        "disabled",
        "not_set",
        "not-set",
    )
    if any(tok in low for tok in placeholder_tokens):
        return False
    return True


def _parse_csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in (value or "").split(",") if item.strip())


def _resolve_provider() -> tuple[str, bool]:
    demo_flag = is_truthy(os.getenv("DEMO_MODE", ""))
    raw_provider = os.getenv("PROVIDER", "openai").strip().lower() or "openai"
    if demo_flag or raw_provider == "demo":
        return "demo", True
    return raw_provider, False


def _default_models(provider: str) -> tuple[str, str, str, str]:
    if provider == "groq":
        return (
            DEFAULT_GROQ_ANSWER_MODEL,
            DEFAULT_GROQ_FALLBACK_MODEL,
            DEFAULT_GROQ_CLASSIFIER_MODEL,
            DEFAULT_GROQ_MODERATION_MODEL,
        )
    return (
        "gpt-4.1-mini",
        "gpt-4.1-mini",
        "gpt-4.1-mini",
        "omni-moderation-latest",
    )


_PROVIDER, _DEMO_MODE = _resolve_provider()
_DEF_ANSWER, _DEF_FALLBACK, _DEF_CLASSIFIER, _DEF_MODERATION = _default_models(_PROVIDER)
_TIMEOUT_RAW = os.getenv("REQUEST_TIMEOUT") or os.getenv("OPENAI_TIMEOUT") or "20"


@dataclass(frozen=True)
class Settings:
    provider: str = _PROVIDER
    demo_mode: bool = _DEMO_MODE
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_base_url: str = os.getenv("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL).strip() or DEFAULT_GROQ_BASE_URL
    vector_store_id: str = os.getenv("VECTOR_STORE_ID", "")
    model: str = os.getenv("ANSWER_MODEL", "").strip() or _DEF_ANSWER
    fallback_model: str = os.getenv("FALLBACK_MODEL", "").strip() or _DEF_FALLBACK
    classifier_model: str = os.getenv("CLASSIFIER_MODEL", "").strip() or _DEF_CLASSIFIER
    moderation_model: str = os.getenv("MODERATION_MODEL", "").strip() or _DEF_MODERATION
    request_timeout: float = float(_TIMEOUT_RAW)
    max_retries: int = 3
    org_name: str = os.getenv("ORG_NAME", "Community Health Centre")
    contact_phone: str = os.getenv("CONTACT_PHONE", "104")
    appointment_url: str = os.getenv("APPOINTMENT_URL", "https://example.org/book-appointment")
    scheduling_api_url: str = os.getenv("SCHEDULING_API_URL", "")
    scheduling_api_key: str = os.getenv("SCHEDULING_API_KEY", "")
    max_message_chars: int = 1000
    host: str = os.getenv("HOST", "0.0.0.0").strip() or "0.0.0.0"
    port: int = int(os.getenv("PORT", "8000") or 8000)
    cors_origins: tuple[str, ...] = _parse_csv(os.getenv("CORS_ORIGINS", ""))
    allowed_hosts: tuple[str, ...] = _parse_csv(os.getenv("ALLOWED_HOSTS", ""))
    rate_limit_per_min: int = int(os.getenv("RATE_LIMIT_PER_MIN", "30") or 30)


settings = Settings()

# Service / category buttons shown in the UI. Each sends its prompt as a question.
TOPICS = [
    {"id": "vaccination", "label": "Vaccination", "prompt": "What should I know about routine vaccinations for children and adults?"},
    {"id": "seasonal", "label": "Monsoon and seasonal illness", "prompt": "How can I protect my family from dengue and other monsoon illnesses?"},
    {"id": "nutrition", "label": "Nutrition and activity", "prompt": "What does a healthy daily routine look like for food and physical activity?"},
    {"id": "maternal", "label": "Mother and child health", "prompt": "What antenatal and newborn care services are available?"},
    {"id": "mental", "label": "Mental wellbeing", "prompt": "What can I do to manage stress, and where can I get support?"},
    {"id": "services", "label": "Find a service", "prompt": "What services does the health centre offer and what are the opening hours?"},
    {"id": "appointment", "label": "Check appointment slots", "prompt": "Are there any General Medicine appointment slots available this week?"},
]
