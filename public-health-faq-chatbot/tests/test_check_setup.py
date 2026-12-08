"""Tests for scripts/check_setup.py preflight checker (OpenAI & Groq)."""
from types import SimpleNamespace as NS

import httpx
import openai

from scripts import check_setup


def _make_workspace(tmp_path, provider="openai"):
    content = tmp_path / "data" / "approved_content"
    content.mkdir(parents=True)
    (content / "sample.md").write_text("# Routine vaccinations\nVaccines protect the community.\n", encoding="utf-8")
    (tmp_path / ".env").write_text(
        f"PROVIDER={provider}\nORG_NAME=Clinic\nCONTACT_PHONE=104\nAPPOINTMENT_URL=https://example.org\n",
        encoding="utf-8",
    )
    return tmp_path


def test_check_setup_no_key_skips_cleanly(tmp_path):
    root = _make_workspace(tmp_path, provider="openai")
    results = check_setup.run_checks(
        root=root,
        environ={"PROVIDER": "openai", "OPENAI_API_KEY": "sk-...", "ORG_NAME": "Clinic", "CONTACT_PHONE": "104", "APPOINTMENT_URL": "https://example.org"},
    )
    by_name = {r.name: r for r in results}
    assert by_name["OPENAI_API_KEY"].status == "SKIPPED"
    assert by_name["OpenAI Responses API"].status == "SKIPPED"
    assert by_name["OpenAI Moderation API"].status == "SKIPPED"
    assert by_name["OpenAI Vector Store"].status == "SKIPPED"
    assert by_name["Local BM25 retrieval"].status == "PASS"
    assert not any(r.status == "FAIL" for r in results)

    report = check_setup.format_report(results)
    assert "[SKIPPED]" in report
    assert "[PASS" in report


def test_check_setup_with_key_and_fake_client_passes(tmp_path):
    root = _make_workspace(tmp_path, provider="openai")
    fake_secret = "sk-test-1234567890"
    fake_client = NS(
        responses=NS(create=lambda **_: NS(output_text="OK")),
        moderations=NS(create=lambda **_: NS(results=[NS(flagged=False)])),
        vector_stores=NS(retrieve=lambda vs_id: NS(id=vs_id, status="completed")),
    )
    results = check_setup.run_checks(
        root=root,
        environ={
            "PROVIDER": "openai",
            "OPENAI_API_KEY": fake_secret,
            "VECTOR_STORE_ID": "vs_abc123",
            "ORG_NAME": "Clinic",
            "CONTACT_PHONE": "104",
            "APPOINTMENT_URL": "https://example.org",
        },
        client_factory=lambda *_: fake_client,
    )
    assert not any(r.status == "FAIL" for r in results)
    by_name = {r.name: r for r in results}
    assert by_name["OpenAI Responses API"].status == "PASS"
    assert by_name["OpenAI Moderation API"].status == "PASS"
    assert by_name["OpenAI Vector Store"].status == "PASS"

    report = check_setup.format_report(results)
    assert fake_secret not in report


def test_check_setup_with_failing_key_reports_fail(tmp_path):
    root = _make_workspace(tmp_path, provider="openai")
    req = httpx.Request("POST", "https://api.openai.com/v1/responses")
    resp = httpx.Response(401, json={"error": {"message": "bad"}}, request=req)

    def raise_auth(**_):
        raise openai.AuthenticationError("invalid key", response=resp, body=None)

    fake_client = NS(
        responses=NS(create=raise_auth),
        moderations=NS(create=raise_auth),
        vector_stores=NS(retrieve=lambda *_: (_ for _ in ()).throw(openai.AuthenticationError("invalid key", response=resp, body=None))),
    )
    results = check_setup.run_checks(
        root=root,
        environ={
            "PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-bad-key",
            "VECTOR_STORE_ID": "vs_123",
            "ORG_NAME": "Clinic",
            "CONTACT_PHONE": "104",
            "APPOINTMENT_URL": "https://example.org",
        },
        client_factory=lambda *_: fake_client,
    )
    by_name = {r.name: r for r in results}
    assert by_name["OpenAI Responses API"].status == "FAIL"
    assert by_name["OpenAI Moderation API"].status == "FAIL"
    assert by_name["OpenAI Vector Store"].status == "FAIL"


def test_check_setup_groq_no_key_skips_cleanly(tmp_path):
    root = _make_workspace(tmp_path, provider="groq")
    results = check_setup.run_checks(
        root=root,
        environ={"PROVIDER": "groq", "GROQ_API_KEY": "gsk_..."},
    )
    by_name = {r.name: r for r in results}
    assert by_name["Local BM25 retrieval"].status == "PASS"
    assert by_name["GROQ_API_KEY"].status == "SKIPPED"
    assert by_name["Groq GET /models"].status == "SKIPPED"
    assert by_name["Groq model validation"].status == "SKIPPED"
    assert by_name["Groq Chat Completions"].status == "SKIPPED"
    assert by_name["Groq Moderation"].status == "SKIPPED"
    assert not any(r.status == "FAIL" for r in results)


def test_check_setup_groq_with_fake_client_passes(tmp_path):
    root = _make_workspace(tmp_path, provider="groq")
    fake_secret = "gsk_live_secret_987654321"
    mod_prompts = []

    def completions_create(**kw):
        if kw["model"] == "openai/gpt-oss-safeguard-20b":
            user_text = kw["messages"][-1]["content"]
            mod_prompts.append(user_text)
            if "end my life" in user_text.lower():
                return NS(choices=[NS(message=NS(content='{"violation": true, "category": "self_harm"}'))])
            return NS(choices=[NS(message=NS(content='{"violation": false, "category": "safe"}'))])
        return NS(choices=[NS(message=NS(content="OK"))])

    fake_client = NS(
        models=NS(
            list=lambda: NS(
                data=[
                    NS(id="openai/gpt-oss-120b"),
                    NS(id="openai/gpt-oss-20b"),
                    NS(id="openai/gpt-oss-safeguard-20b"),
                ]
            )
        ),
        chat=NS(completions=NS(create=completions_create)),
    )
    results = check_setup.run_checks(
        root=root,
        environ={"PROVIDER": "groq", "GROQ_API_KEY": fake_secret},
        client_factory=lambda *_: fake_client,
    )
    assert not any(r.status == "FAIL" for r in results)
    by_name = {r.name: r for r in results}
    assert by_name["Groq GET /models"].status == "PASS"
    assert by_name["Groq model validation"].status == "PASS"
    assert by_name["Groq Chat Completions"].status == "PASS"
    assert by_name["Groq Moderation"].status == "PASS"
    assert "self_harm" in by_name["Groq Moderation"].detail
    assert len(mod_prompts) == 2
    assert fake_secret not in check_setup.format_report(results)


def test_check_setup_groq_reports_missing_models_with_available_list(tmp_path):
    root = _make_workspace(tmp_path, provider="groq")
    fake_client = NS(
        models=NS(
            list=lambda: NS(
                data=[
                    NS(id="openai/gpt-oss-20b"),
                    NS(id="qwen/qwen3.8-27b"),
                ]
            )
        ),
        chat=NS(
            completions=NS(
                create=lambda **kw: (
                    NS(choices=[NS(message=NS(content='{"violation": false, "category": "safe"}'))])
                    if kw["model"] == "openai/gpt-oss-safeguard-20b"
                    else NS(choices=[NS(message=NS(content="OK"))])
                )
            )
        ),
    )
    results = check_setup.run_checks(
        root=root,
        environ={"PROVIDER": "groq", "GROQ_API_KEY": "gsk_live_secret_12345"},
        client_factory=lambda *_: fake_client,
    )
    by_name = {r.name: r for r in results}
    assert by_name["Groq model (ANSWER_MODEL)"].status == "FAIL"
    assert "openai/gpt-oss-120b" in by_name["Groq model (ANSWER_MODEL)"].detail
    assert "qwen/qwen3.8-27b" in by_name["Groq model (ANSWER_MODEL)"].detail
    assert by_name["Groq model (MODERATION_MODEL)"].status == "FAIL"
    assert "openai/gpt-oss-safeguard-20b" in by_name["Groq model (MODERATION_MODEL)"].detail
