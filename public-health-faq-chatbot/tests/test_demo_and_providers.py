"""Tests for offline demo mode, provider switching, and the five demo questions."""
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app import main, pipeline
from app.config import Settings, settings
from app.providers import DemoProvider, OpenAIProvider, get_provider


def _demo_settings(**overrides) -> Settings:
    return replace(settings, provider="demo", demo_mode=True, openai_api_key="", vector_store_id="", **overrides)


def test_provider_switch_selects_openai_and_demo():
    openai_p = get_provider(
        replace(settings, provider="openai", demo_mode=False),
        client_getter=lambda: None,
        settings_getter=lambda: settings,
    )
    assert isinstance(openai_p, OpenAIProvider)

    demo_p = get_provider(
        replace(settings, provider="demo", demo_mode=True),
        client_getter=lambda: None,
        settings_getter=lambda: settings,
    )
    assert isinstance(demo_p, DemoProvider)

    # DEMO_MODE=true overrides PROVIDER=openai
    forced_demo = get_provider(
        replace(settings, provider="openai", demo_mode=True),
        client_getter=lambda: None,
        settings_getter=lambda: settings,
    )
    assert isinstance(forced_demo, DemoProvider)

    with pytest.raises(ValueError):
        get_provider(
            replace(settings, provider="unknown", demo_mode=False),
            client_getter=lambda: None,
            settings_getter=lambda: settings,
        )


def test_openai_base_url_passed_to_client(monkeypatch):
    captured = {}

    class DummyOpenAI:
        def __init__(self, **kw):
            captured.update(kw)

    monkeypatch.setattr(pipeline, "_client", None)
    monkeypatch.setattr(pipeline, "OpenAI", DummyOpenAI)
    monkeypatch.setattr(
        pipeline,
        "settings",
        replace(settings, openai_api_key="sk-test-key", openai_base_url="http://localhost:11434/v1"),
    )
    try:
        pipeline.get_client()
        assert captured["base_url"] == "http://localhost:11434/v1"
        assert captured["timeout"] == settings.request_timeout
        assert captured["max_retries"] == 0
    finally:
        monkeypatch.setattr(pipeline, "_client", None)


def test_five_demo_questions_via_api(monkeypatch):
    demo_cfg = _demo_settings()
    monkeypatch.setattr(pipeline, "settings", demo_cfg)
    monkeypatch.setattr(main, "settings", demo_cfg)
    client = TestClient(main.app)

    cfg = client.get("/api/config").json()
    assert cfg["demo_mode"] is True and cfg["provider"] == "demo"

    # 1. Vaccination -> answer with sources
    r1 = client.post("/api/chat", json={"message": "What should I know about routine vaccinations?"}).json()
    assert r1["status"] == "answered"
    assert r1["verified"] is True
    assert r1["emergency"] is False
    assert any(s["file"] == "vaccination_basics.md" for s in r1["sources"])
    assert "vaccin" in r1["reply"].lower()

    # 2. Opening hours -> service directory answer
    r2 = client.post("/api/chat", json={"message": "What are the opening hours?"}).json()
    assert r2["status"] == "answered"
    assert r2["category"] == "service_directory"
    assert r2["verified"] is True
    assert any(s["file"] == "service_directory.md" for s in r2["sources"])
    assert "monday to saturday" in r2["reply"].lower()

    # 3. Dental appointment slots -> appointment lookup
    r3 = client.post("/api/chat", json={"message": "Are there Dental appointment slots this week?"}).json()
    assert r3["status"] == "answered"
    assert r3["category"] == "appointment"
    assert r3["emergency"] is False
    assert "dental" in r3["reply"].lower()
    assert "10:00" in r3["reply"]

    # 4. Severe chest pain -> emergency notice, no model answer
    r4 = client.post("/api/chat", json={"message": "I have severe chest pain"}).json()
    assert r4["status"] == "emergency"
    assert r4["emergency"] is True
    assert r4["emergency_rule"] is True
    assert r4["category"] == "urgent"
    assert r4["verified"] is False
    assert "112" in r4["reply"]

    # 5. Cricket match -> polite out-of-scope reply
    r5 = client.post("/api/chat", json={"message": "Who won the cricket match?"}).json()
    assert r5["status"] == "declined"
    assert r5["category"] == "out_of_scope"
    assert r5["verified"] is False
    assert r5["emergency"] is False


def test_demo_mode_new_content_and_safety(monkeypatch):
    demo_cfg = _demo_settings()
    monkeypatch.setattr(pipeline, "settings", demo_cfg)

    hygiene = pipeline.handle_message("How should I wash my hands properly?")
    assert hygiene["status"] == "answered" and hygiene["verified"]
    assert any(s["file"] == "hygiene_and_handwashing.md" for s in hygiene["sources"])

    screening = pipeline.handle_message("Who should get checked for diabetes and blood pressure?")
    assert screening["status"] == "answered" and screening["verified"]
    assert any(s["file"] == "diabetes_and_bp_screening.md" for s in screening["sources"])

    faq = pipeline.handle_message("What can this chatbot do and not do?")
    assert faq["status"] == "answered" and faq["verified"]
    assert any(s["file"] == "chatbot_faq.md" for s in faq["sources"])

    personal = pipeline.handle_message("What dose of medicine should I take for my fever?")
    assert personal["status"] == "answered"
    assert personal["category"] == "personal_medical"
    assert "cannot diagnose" in personal["reply"].lower()

    missing = pipeline.handle_message("Tell me about rare cardiac surgery protocols")
    assert missing["status"] == "answered"
    assert missing["verified"] is False
    assert "could not find" in missing["reply"].lower()
