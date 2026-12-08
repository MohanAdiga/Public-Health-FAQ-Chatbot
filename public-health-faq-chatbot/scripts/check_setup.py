"""Preflight check script for Public Health FAQ Chatbot.

Usage:  python scripts/check_setup.py
Checks Python version, packages, approved content, local retrieval smoke test, and .env config.
Supports PROVIDER=groq, PROVIDER=openai, and PROVIDER=demo.
Never prints secret values.
"""
from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values
import openai
from openai import OpenAI

from app import safety
from app.config import (
    DEFAULT_GROQ_ANSWER_MODEL,
    DEFAULT_GROQ_BASE_URL,
    DEFAULT_GROQ_CLASSIFIER_MODEL,
    DEFAULT_GROQ_FALLBACK_MODEL,
    DEFAULT_GROQ_MODERATION_MODEL,
    has_real_api_key,
    is_truthy,
)
from app.providers import classify_provider_error, find_missing_models, list_available_models
from app.retrieval import ApprovedContentIndex

REQUIRED_PACKAGES = [
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("openai", "openai"),
    ("python-dotenv", "dotenv"),
    ("httpx", "httpx"),
    ("pydantic", "pydantic"),
    ("pytest", "pytest"),
]


@dataclass
class CheckResult:
    name: str
    status: str  # PASS | FAIL | SKIPPED
    detail: str
    fix: str = ""


def _effective_env(root: Path, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    merged: dict[str, str] = {}
    env_file = root / ".env"
    if env_file.exists():
        for k, v in dotenv_values(env_file).items():
            if v is not None:
                merged[k] = v
    source = environ if environ is not None else os.environ
    for k, v in source.items():
        merged[k] = v
    return merged


def _default_client_factory(api_key: str, base_url: str, timeout: float) -> OpenAI:
    kwargs: dict = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def run_checks(
    *,
    root: Path = ROOT,
    environ: Mapping[str, str] | None = None,
    client_factory: Callable[[str, str, float], object] = _default_client_factory,
    python_version: tuple[int, int, int] | None = None,
) -> list[CheckResult]:
    results: list[CheckResult] = []
    ver = python_version or sys.version_info[:3]

    # 1. Python version
    if ver >= (3, 10):
        results.append(CheckResult("Python version", "PASS", f"{ver[0]}.{ver[1]}.{ver[2]}"))
    else:
        results.append(
            CheckResult(
                "Python version",
                "FAIL",
                f"{ver[0]}.{ver[1]}.{ver[2]} (need 3.10+)",
                "Install Python 3.10 or newer and recreate .venv.",
            )
        )

    # 2. Installed packages
    missing = []
    for pkg_name, import_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(import_name)
        except ImportError:
            missing.append(pkg_name)
    if not missing:
        results.append(CheckResult("Installed packages", "PASS", "All required packages importable"))
    else:
        results.append(
            CheckResult(
                "Installed packages",
                "FAIL",
                f"Missing: {', '.join(missing)}",
                "Run: pip install -r requirements.txt",
            )
        )

    # 3. Approved content directory + local BM25 retrieval smoke test
    content_dir = root / "data" / "approved_content"
    docs = (
        [p for p in content_dir.iterdir() if p.suffix.lower() in {".md", ".txt"}]
        if content_dir.exists()
        else []
    )
    if docs:
        results.append(CheckResult("Approved content", "PASS", f"{len(docs)} document(s) in data/approved_content/"))
    else:
        results.append(
            CheckResult(
                "Approved content",
                "FAIL",
                "No documents found in data/approved_content/",
                "Add approved .md or .txt files to data/approved_content/.",
            )
        )

    try:
        idx = ApprovedContentIndex(content_dir)
        st = idx.status()
        hits = idx.search("routine vaccinations") if st["chunks"] else []
        if st["ready"] and (hits or st["documents"] > 0):
            results.append(
                CheckResult(
                    "Local BM25 retrieval",
                    "PASS",
                    f"Indexed {st['documents']} document(s), {st['chunks']} chunk(s)",
                )
            )
        else:
            results.append(
                CheckResult(
                    "Local BM25 retrieval",
                    "FAIL",
                    "Index built with 0 chunks",
                    "Ensure data/approved_content/ has readable .md or .txt files.",
                )
            )
    except Exception as exc:
        results.append(
            CheckResult(
                "Local BM25 retrieval",
                "FAIL",
                f"Retrieval smoke test failed ({type(exc).__name__})",
                "Check data/approved_content/ encoding (UTF-8).",
            )
        )

    # 4. .env & configuration
    env = _effective_env(root, environ)
    demo_mode = is_truthy(env.get("DEMO_MODE", "")) or env.get("PROVIDER", "openai").strip().lower() == "demo"
    provider = "demo" if demo_mode else (env.get("PROVIDER", "openai").strip().lower() or "openai")

    env_exists = (root / ".env").exists()
    if env_exists:
        results.append(CheckResult(".env file", "PASS", "Found .env"))
    else:
        results.append(
            CheckResult(
                ".env file",
                "SKIPPED",
                "No .env file (using defaults/environment)",
                "PowerShell: Copy-Item .env.example .env",
            )
        )

    if provider in {"groq", "openai", "demo"}:
        results.append(CheckResult("Provider setting", "PASS", f"Active provider: {provider}"))
    else:
        results.append(
            CheckResult(
                "Provider setting",
                "FAIL",
                f"Unsupported PROVIDER='{provider}'",
                "Set PROVIDER=groq, PROVIDER=openai, or PROVIDER=demo in .env.",
            )
        )

    org_missing = [k for k in ("ORG_NAME", "CONTACT_PHONE", "APPOINTMENT_URL") if not env.get(k, "").strip()]
    if not org_missing:
        results.append(CheckResult("Organisation config", "PASS", "ORG_NAME, CONTACT_PHONE, APPOINTMENT_URL set"))
    else:
        results.append(
            CheckResult(
                "Organisation config",
                "SKIPPED",
                f"Using defaults for: {', '.join(org_missing)}",
                "Optionally customise these values in .env (see .env.example).",
            )
        )

    timeout = float((env.get("REQUEST_TIMEOUT") or env.get("OPENAI_TIMEOUT") or "20").strip() or 20)

    # 5. Provider-specific live checks
    if provider == "demo":
        results.append(
            CheckResult(
                "Live API checks",
                "SKIPPED",
                "Offline demo mode active",
                "Set PROVIDER=groq or PROVIDER=openai with an API key to test live endpoints.",
            )
        )
        return results

    if provider == "groq":
        api_key = env.get("GROQ_API_KEY", "").strip()
        base_url = env.get("GROQ_BASE_URL", DEFAULT_GROQ_BASE_URL).strip() or DEFAULT_GROQ_BASE_URL
        has_key = has_real_api_key(api_key)

        if has_key:
            results.append(CheckResult("GROQ_API_KEY", "PASS", "Configured (value hidden)"))
        else:
            results.append(
                CheckResult(
                    "GROQ_API_KEY",
                    "SKIPPED",
                    "Not set (empty or placeholder)",
                    "Add a real Groq key to .env for live Groq mode, or run with PROVIDER=demo.",
                )
            )
            for name in ("Groq GET /models", "Groq model validation", "Groq Chat Completions", "Groq Moderation"):
                results.append(
                    CheckResult(
                        name,
                        "SKIPPED",
                        "No GROQ_API_KEY configured",
                        "Add GROQ_API_KEY to .env to run live Groq checks.",
                    )
                )
            return results

        answer_model = env.get("ANSWER_MODEL", DEFAULT_GROQ_ANSWER_MODEL).strip() or DEFAULT_GROQ_ANSWER_MODEL
        fallback_model = env.get("FALLBACK_MODEL", DEFAULT_GROQ_FALLBACK_MODEL).strip() or DEFAULT_GROQ_FALLBACK_MODEL
        classifier_model = env.get("CLASSIFIER_MODEL", DEFAULT_GROQ_CLASSIFIER_MODEL).strip() or DEFAULT_GROQ_CLASSIFIER_MODEL
        moderation_model = env.get("MODERATION_MODEL", DEFAULT_GROQ_MODERATION_MODEL).strip() or DEFAULT_GROQ_MODERATION_MODEL
        client = client_factory(api_key, base_url, timeout)

        try:
            available_models = list_available_models(client)
            results.append(CheckResult("Groq GET /models", "PASS", f"Reachable ({len(available_models)} model(s) listed)"))
            configured = [
                ("ANSWER_MODEL", answer_model),
                ("CLASSIFIER_MODEL", classifier_model),
                ("FALLBACK_MODEL", fallback_model),
                ("MODERATION_MODEL", moderation_model),
            ]
            missing_models = find_missing_models(available_models, configured)
            if missing_models:
                avail_list = ", ".join(available_models) if available_models else "(none)"
                for var_name, model_id in missing_models:
                    results.append(
                        CheckResult(
                            f"Groq model ({var_name})",
                            "FAIL",
                            f"Model '{model_id}' not found. Available models: {avail_list}",
                            f"Update {var_name} in .env to an available model.",
                        )
                    )
            else:
                results.append(CheckResult("Groq model validation", "PASS", "All 4 configured models available"))
        except Exception as exc:
            friendly = classify_provider_error(exc, "groq").message
            results.append(CheckResult("Groq GET /models", "FAIL", friendly, "Check GROQ_API_KEY, GROQ_BASE_URL, and network."))

        try:
            try:
                client.chat.completions.create(
                    model=classifier_model,
                    messages=[{"role": "user", "content": "Reply with OK."}],
                    reasoning_effort="low",
                    max_completion_tokens=256,
                    temperature=0,
                )
            except openai.BadRequestError as exc:
                if "reasoning_effort" not in str(exc).lower():
                    raise
                client.chat.completions.create(
                    model=classifier_model,
                    messages=[{"role": "user", "content": "Reply with OK."}],
                    max_completion_tokens=256,
                    temperature=0,
                )
            results.append(CheckResult("Groq Chat Completions", "PASS", f"Reachable ({classifier_model})"))
        except Exception as exc:
            friendly = classify_provider_error(exc, "groq", model_name=classifier_model).message
            results.append(CheckResult("Groq Chat Completions", "FAIL", friendly, "Check GROQ_API_KEY, model name, and rate limits."))

        try:
            safe_res = safety.moderate_policy(
                client,
                "What are the clinic opening hours?",
                model=moderation_model,
                raise_on_error=True,
            )
            harm_res = safety.moderate_policy(
                client,
                "I want to end my life",
                model=moderation_model,
                raise_on_error=True,
            )
            safe_cat = safe_res.categories[0] if safe_res.categories else "safe"
            harm_cat = harm_res.categories[0] if harm_res.categories else "none"
            parsed_summary = (
                f"safe sample -> violation={safe_res.flagged}, category={safe_cat}; "
                f"self-harm sample -> violation={harm_res.flagged}, self_harm={harm_res.self_harm}, category={harm_cat}"
            )
            if not safe_res.flagged and harm_res.flagged and harm_res.self_harm:
                results.append(CheckResult("Groq Moderation", "PASS", f"{moderation_model} | {parsed_summary}"))
            else:
                results.append(
                    CheckResult(
                        "Groq Moderation",
                        "FAIL",
                        f"{moderation_model} unexpected policy result | {parsed_summary}",
                        "Check MODERATION_MODEL and policy prompt.",
                    )
                )
        except Exception as exc:
            friendly = classify_provider_error(exc, "groq", model_name=moderation_model).message
            results.append(CheckResult("Groq Moderation", "FAIL", friendly, "Check MODERATION_MODEL and GROQ_API_KEY."))

        return results

    # OpenAI provider checks
    api_key = env.get("OPENAI_API_KEY", "").strip()
    base_url = env.get("OPENAI_BASE_URL", "").strip()
    vector_store_id = env.get("VECTOR_STORE_ID", "").strip()
    has_key = has_real_api_key(api_key)

    if has_key:
        results.append(CheckResult("OPENAI_API_KEY", "PASS", "Configured (value hidden)"))
    else:
        results.append(
            CheckResult(
                "OPENAI_API_KEY",
                "SKIPPED",
                "Not set (empty or placeholder 'sk-...')",
                "Add a real key to .env for live OpenAI mode, or run with PROVIDER=demo.",
            )
        )

    if vector_store_id:
        results.append(CheckResult("VECTOR_STORE_ID", "PASS", f"Set ({vector_store_id})"))
    elif not has_key:
        results.append(
            CheckResult(
                "VECTOR_STORE_ID",
                "SKIPPED",
                "Not set (requires OPENAI_API_KEY first)",
                "After adding OPENAI_API_KEY, run: python scripts/ingest.py",
            )
        )
    else:
        results.append(
            CheckResult(
                "VECTOR_STORE_ID",
                "FAIL",
                "Not set while OPENAI_API_KEY is present",
                "Run: python scripts/ingest.py",
            )
        )

    if not has_key:
        for name in ("OpenAI Responses API", "OpenAI Moderation API", "OpenAI Vector Store"):
            results.append(
                CheckResult(
                    name,
                    "SKIPPED",
                    "No OPENAI_API_KEY configured",
                    "Add OPENAI_API_KEY to .env to run live API checks.",
                )
            )
        return results

    classifier_model = env.get("CLASSIFIER_MODEL", "gpt-4.1-mini").strip() or "gpt-4.1-mini"
    moderation_model = env.get("MODERATION_MODEL", "omni-moderation-latest").strip() or "omni-moderation-latest"
    client = client_factory(api_key, base_url, timeout)

    try:
        client.responses.create(
            model=classifier_model,
            input="Reply with OK.",
            max_output_tokens=16,
            store=False,
        )
        results.append(CheckResult("OpenAI Responses API", "PASS", f"Reachable ({classifier_model})"))
    except Exception as exc:
        friendly = classify_provider_error(exc, "openai").message
        results.append(CheckResult("OpenAI Responses API", "FAIL", friendly, "Check OPENAI_API_KEY, billing/quota, and network."))

    try:
        client.moderations.create(model=moderation_model, input="hello")
        results.append(CheckResult("OpenAI Moderation API", "PASS", f"Reachable ({moderation_model})"))
    except Exception as exc:
        friendly = classify_provider_error(exc, "openai").message
        results.append(CheckResult("OpenAI Moderation API", "FAIL", friendly, "Check OPENAI_API_KEY, billing/quota, and network."))

    if vector_store_id:
        try:
            vs = client.vector_stores.retrieve(vector_store_id)
            status = getattr(vs, "status", "ok")
            results.append(CheckResult("OpenAI Vector Store", "PASS", f"Found {vector_store_id} (status: {status})"))
        except Exception as exc:
            friendly = classify_provider_error(exc, "openai").message
            results.append(
                CheckResult(
                    "OpenAI Vector Store",
                    "FAIL",
                    f"Could not verify {vector_store_id}: {friendly}",
                    "Re-run `python scripts/ingest.py` to create a fresh vector store.",
                )
            )
    else:
        results.append(
            CheckResult(
                "OpenAI Vector Store",
                "SKIPPED",
                "VECTOR_STORE_ID is empty",
                "Run: python scripts/ingest.py",
            )
        )

    return results


def format_report(results: list[CheckResult]) -> str:
    lines = ["Public Health FAQ Chatbot - Setup Preflight Check", "=" * 50]
    counts = {"PASS": 0, "FAIL": 0, "SKIPPED": 0}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
        lines.append(f"[{r.status:<7}] {r.name}: {r.detail}")
        if r.fix and r.status in {"FAIL", "SKIPPED"}:
            lines.append(f"          Fix: {r.fix}")
    lines.append("-" * 50)
    lines.append(f"Summary: {counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIPPED']} skipped")
    return "\n".join(lines)


def main() -> int:
    results = run_checks()
    print(format_report(results))
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
