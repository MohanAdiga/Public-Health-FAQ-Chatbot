"""Pipeline tests with a fake OpenAI client (no network, no key needed)."""
import json
from dataclasses import replace
from types import SimpleNamespace as NS

from app import pipeline
from app.config import settings


class FakeCats:
    def __init__(self, **k): self.k = k
    def model_dump(self): return self.k


def fake_client(flagged=False, category="general_info", answer="Wash hands often.", with_call=False):
    calls = {"n": 0}

    def moderations_create(**_):
        return NS(results=[NS(flagged=flagged, categories=FakeCats(self_harm=False))])

    def responses_create(**kw):
        if "text" in kw:  # classifier
            return NS(output_text=json.dumps({"category": category}))
        calls["n"] += 1
        if with_call and calls["n"] == 1:
            fc = NS(type="function_call", name="lookup_appointments", call_id="c1",
                    arguments='{"department":"Dental"}')
            return NS(id="r1", output=[fc], output_text="")
        ann = NS(type="file_citation", filename="vaccination_basics.md")
        msg = NS(type="message", content=[NS(annotations=[ann])])
        return NS(id="r2", output=[msg], output_text=answer)

    return NS(moderations=NS(create=moderations_create), responses=NS(create=responses_create)), calls


def run(monkeypatch, msg="How do vaccines work?", **kw):
    client, calls = fake_client(**kw)
    monkeypatch.setattr(pipeline, "_client", client)
    monkeypatch.setattr(pipeline, "settings", replace(settings, provider="openai", demo_mode=False, vector_store_id="vs_test"))
    return pipeline.handle_message(msg), calls


def test_answer_with_sources(monkeypatch):
    out, _ = run(monkeypatch)
    assert out["status"] == "answered" and out["verified"]
    assert out["sources"][0]["title"] == "Vaccination Basics"


def test_function_calling_loop(monkeypatch):
    out, calls = run(monkeypatch, msg="Any dental slots?", category="appointment", with_call=True)
    assert calls["n"] == 2 and out["status"] == "answered"


def test_urgent_and_out_of_scope_skip_answer(monkeypatch):
    out, calls = run(monkeypatch, category="urgent")
    assert out["emergency"] and calls["n"] == 0
    out, calls = run(monkeypatch, category="out_of_scope")
    assert out["status"] == "declined" and calls["n"] == 0


def test_moderation_blocks(monkeypatch):
    out, calls = run(monkeypatch, flagged=True)
    assert out["status"] == "blocked" and calls["n"] == 0
