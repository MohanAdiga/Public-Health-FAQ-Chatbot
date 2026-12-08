from fastapi.testclient import TestClient

from app import safety, tools
from app.main import app

client = TestClient(app)


def test_emergency_detected():
    assert safety.check_emergency("My father has chest pain and can't breathe") == "medical"
    assert safety.check_emergency("I want to die") == "self_harm"
    assert safety.check_emergency("someone was bitten by a snake") == "medical"


def test_education_questions_not_flagged():
    assert safety.check_emergency("What are the symptoms of a stroke?") is None
    assert safety.check_emergency("What are the opening hours?") is None


def test_self_harm_never_bypassed():
    assert safety.check_emergency("What are the signs of suicide risk? I want to die") == "self_harm"


def test_appointment_lookup_mock():
    r = tools.run_tool("lookup_appointments", '{"department": "Vaccination"}')
    assert len(r["available"]) == 3
    assert tools.run_tool("lookup_appointments", '{"department": "Spa"}')["error"]
    assert tools.run_tool("bad_tool", "{}")["error"]


def test_api_emergency_path_needs_no_key():
    r = client.post("/api/chat", json={"message": "I have severe bleeding that won't stop"})
    body = r.json()
    assert r.status_code == 200 and body["emergency"] and "112" in body["reply"]


def test_api_validation_and_config():
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/chat", json={"message": "x" * 1001}).status_code == 422
    cfg = client.get("/api/config").json()
    assert len(cfg["topics"]) >= 5
    assert client.get("/").status_code == 200
