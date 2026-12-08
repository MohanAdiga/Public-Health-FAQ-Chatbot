"""Phase 4: safety screening = rule-based emergency check + PII redaction + Moderation."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

import openai

from .config import settings
from .prompts import MODERATION_CATEGORIES, MODERATION_POLICY_PROMPT

log = logging.getLogger("healthbot.safety")

# Numbers for India. Change for another country.
EMERGENCY = "112"
AMBULANCE = "108"
MENTAL_HEALTH_HELPLINE = "14416"  # Tele-MANAS

_REASONING_BLOCK_RE = re.compile(
    r"<(think|thinking|reasoning|thought|analysis)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_REASONING_RE = re.compile(
    r"<(think|thinking|reasoning|thought|analysis)\b[^>]*>.*$",
    re.IGNORECASE | re.DOTALL,
)
_ORPHAN_CLOSING_REASONING_RE = re.compile(
    r"^.*?</(think|thinking|reasoning|thought|analysis)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_HARMONY_FINAL_RE = re.compile(r"<\|channel\|>final<\|message\|>(.*)$", re.DOTALL)
_HARMONY_ANALYSIS_RE = re.compile(
    r"<\|channel\|>(?:analysis|commentary)<\|message\|>.*?(?:<\|end\|>|<\|return\|>|$)",
    re.DOTALL,
)
_HARMONY_TOKEN_RE = re.compile(r"<\|[^|>]+?\|>")
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)

_MEDICAL = [
    r"chest (pain|tightness|pressure)", r"heart attack",
    r"(can'?t|cannot|unable to|struggling to|trouble|difficulty) breath", r"short(ness)? of breath",
    r"unconscious", r"not responding", r"passed out", r"seizure", r"convulsion",
    r"(severe|heavy) bleeding", r"won'?t stop bleeding", r"bleeding (heavily|a lot)",
    r"\bstroke\b", r"face (is )?drooping", r"slurred speech", r"sudden (weakness|numbness)",
    r"overdose", r"poison", r"swallowed (bleach|pesticide|acid|kerosene)",
    r"snake ?bite", r"bitten by a snake", r"choking", r"anaphyla", r"throat (is )?swelling",
]
_SELF_HARM = [
    r"(kill|end|hurt) myself", r"suicid", r"want to die", r"don'?t want to live",
    r"end my life", r"self[- ]?harm", r"cut myself",
]
MEDICAL_RE = re.compile("|".join(_MEDICAL), re.I)
SELF_HARM_RE = re.compile("|".join(_SELF_HARM), re.I)

# "What are the signs of a stroke?" is education, not an emergency.
_EDU_RE = re.compile(
    r"^\s*(what|how|why|which|when|are|is|does|do|can you explain|tell me about)\b.*"
    r"\b(sign|signs|symptom|symptoms|cause|causes|prevent|prevention|first aid|mean|means)\b",
    re.I,
)
_PERSONAL_RE = re.compile(
    r"\b(i|i'm|im|i've|my|me|he|she|we|our|someone|somebody|him|her|his|their|right now|now)\b", re.I
)

# PII patterns: emails, phone numbers, and long ID-like numbers.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\d{3,5}(?:[\s.-]\d{3,5}){1,3}(?!\d)"
)
_LONG_DIGITS_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){6,}\d(?!\d)")


def redact_pii(text: str) -> str:
    """Redact emails, phone numbers, and long ID-like numbers before sending text to models."""
    if not text:
        return text

    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)

    def _replace_phone(match: re.Match[str]) -> str:
        val = match.group(0).strip()
        if _ISO_DATE_RE.match(val):
            return val
        digits = re.sub(r"\D", "", val)
        if len(digits) < 7:
            return val
        return "[REDACTED_PHONE]"

    out = _PHONE_RE.sub(_replace_phone, out)

    def _replace_id(match: re.Match[str]) -> str:
        val = match.group(0).strip()
        if _ISO_DATE_RE.match(val):
            return val
        digits = re.sub(r"\D", "", val)
        if len(digits) < 6:
            return val
        return "[REDACTED_ID]"

    out = _LONG_DIGITS_RE.sub(_replace_id, out)
    return out


def check_emergency(text: str):
    """Return 'self_harm', 'medical' or None. Runs before any model call."""
    if SELF_HARM_RE.search(text):
        return "self_harm"
    if MEDICAL_RE.search(text):
        if _EDU_RE.search(text) and not _PERSONAL_RE.search(text):
            return None
        return "medical"
    return None


def emergency_reply(kind: str) -> str:
    if kind == "self_harm":
        return (
            "I'm really sorry you're going through this. You deserve support right now.\n\n"
            f"- If you might act on these thoughts or are in immediate danger, call **{EMERGENCY}** now.\n"
            f"- For free, confidential mental-health support, call **Tele-MANAS {MENTAL_HEALTH_HELPLINE}**.\n"
            "- If you can, go to someone you trust and ask them to stay with you.\n\n"
            "I'm not able to give personal care here, but you do not have to face this alone."
        )
    return (
        "**This may be an emergency. Please act now.**\n\n"
        f"- Call **{EMERGENCY}** (emergency) or **{AMBULANCE}** (ambulance), or go to the nearest hospital emergency department.\n"
        "- If someone is with you, ask them to stay and help.\n"
        "- Do not wait for an online answer.\n\n"
        "I can't assess symptoms or help in an emergency."
    )


@dataclass
class ModResult:
    flagged: bool = False
    self_harm: bool = False
    categories: tuple[str, ...] = ()


def strip_reasoning_text(text: str) -> str:
    """Remove any inline reasoning tags or channel blocks so thinking never reaches users."""
    cleaned = text or ""
    if not cleaned:
        return ""
    final_match = _HARMONY_FINAL_RE.search(cleaned)
    if final_match:
        cleaned = final_match.group(1)
    cleaned = _HARMONY_ANALYSIS_RE.sub("", cleaned)
    cleaned = _HARMONY_TOKEN_RE.sub("", cleaned)
    cleaned = _REASONING_BLOCK_RE.sub("", cleaned)
    cleaned = _UNCLOSED_REASONING_RE.sub("", cleaned)
    cleaned = _ORPHAN_CLOSING_REASONING_RE.sub("", cleaned)
    return cleaned.strip()


def extract_json_object(raw: str) -> dict | None:
    """Strip reasoning/fences and extract a JSON object dict from model output."""
    cleaned = strip_reasoning_text(raw)
    if not cleaned:
        return None

    candidates: list[str] = [cleaned]
    for fenced in _CODE_FENCE_RE.findall(cleaned):
        if fenced.strip():
            candidates.insert(0, fenced.strip())

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, TypeError):
            pass

    decoder = json.JSONDecoder()
    found: list[dict] = []
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            found.append(obj)

    if not found:
        return None
    for obj in reversed(found):
        if "violation" in obj or "category" in obj:
            return obj
    return found[-1]


def parse_policy_moderation_output(raw: str) -> ModResult:
    """Parse JSON moderation output from a policy-following model. Fails open on invalid output."""
    parsed = extract_json_object(raw)
    if parsed is None:
        log.warning("could not moderate: unparseable moderation response")
        return ModResult()

    violation = parsed.get("violation")
    category = parsed.get("category")
    if not isinstance(violation, bool) or not isinstance(category, str):
        log.warning("could not moderate: missing or invalid moderation fields")
        return ModResult()

    norm_cat = category.strip().lower()
    if norm_cat not in MODERATION_CATEGORIES:
        log.warning("could not moderate: unrecognized moderation category")
        return ModResult()

    if not violation:
        if norm_cat != "safe":
            log.warning("could not moderate: inconsistent moderation verdict")
            return ModResult()
        return ModResult(flagged=False, self_harm=False, categories=())

    if norm_cat == "safe":
        log.warning("could not moderate: inconsistent moderation verdict")
        return ModResult()

    return ModResult(
        flagged=True,
        self_harm=(norm_cat == "self_harm"),
        categories=(norm_cat,),
    )


def moderate(client, text: str) -> ModResult:
    """Screen text with the OpenAI Moderation endpoint. Fails open (rules still apply)."""
    safe_text = redact_pii(text)
    try:
        res = client.moderations.create(model=settings.moderation_model, input=safe_text).results[0]
    except Exception as exc:  # network / quota problems should not take the service down
        log.warning("moderation unavailable (%s)", type(exc).__name__)
        return ModResult()
    cats = {k.replace("/", "_").replace("-", "_"): bool(v) for k, v in res.categories.model_dump().items()}
    return ModResult(flagged=bool(res.flagged), self_harm=any(v for k, v in cats.items() if k.startswith("self_harm")))


def moderate_policy(
    client,
    text: str,
    model: str | None = None,
    *,
    raise_on_error: bool = False,
) -> ModResult:
    """Screen text using a written safety policy via chat.completions. Fails open with warning."""
    safe_text = redact_pii(text)
    mod_model = model or settings.moderation_model
    kwargs = {
        "model": mod_model,
        "messages": [
            {"role": "system", "content": MODERATION_POLICY_PROMPT},
            {"role": "user", "content": safe_text},
        ],
        "reasoning_effort": "low",
        "max_completion_tokens": 512,
        "temperature": 0,
    }
    try:
        try:
            res = client.chat.completions.create(**kwargs)
        except openai.BadRequestError as exc:
            if "reasoning_effort" in str(exc).lower():
                fallback_kwargs = dict(kwargs)
                fallback_kwargs.pop("reasoning_effort", None)
                res = client.chat.completions.create(**fallback_kwargs)
            else:
                raise
        content = ""
        if getattr(res, "choices", None):
            content = getattr(res.choices[0].message, "content", "") or ""
        return parse_policy_moderation_output(content)
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        log.warning("policy moderation unavailable type=%s status=%s", type(exc).__name__, status)
        if raise_on_error:
            raise
        return ModResult()


BLOCKED_REPLY = "I can't help with that message. I can answer questions about health services and general health education."
OUT_OF_SCOPE_REPLY = (
    "I can only help with general health-service information and approved health education. "
    "For anything else, please use a suitable service or contact the health centre."
)
