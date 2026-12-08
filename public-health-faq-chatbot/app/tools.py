"""Phase 5: optional appointment lookup via function calling.

The model may call `lookup_appointments`. It only reads availability; it never books and never
receives personal data. Booking happens on the organisation's own page (APPOINTMENT_URL).
"""
import json
from datetime import date, datetime, timedelta

import httpx

from .config import settings

DEPARTMENTS = ["General Medicine", "Pediatrics", "Maternal Health", "Vaccination", "Dental", "Counselling"]

_PARAMETERS_SCHEMA = {
    "type": "object",
    "properties": {
        "department": {"type": "string", "enum": DEPARTMENTS},
        "date": {"type": "string", "description": "Optional start date, YYYY-MM-DD. Defaults to today."},
    },
    "required": ["department"],
    "additionalProperties": False,
}

# Responses API tool schema (used by OpenAIProvider)
APPOINTMENT_TOOL = {
    "type": "function",
    "name": "lookup_appointments",
    "description": (
        "Look up available appointment slots for a department at the health centre. "
        "Read-only. Use only when the user asks about appointment availability."
    ),
    "parameters": _PARAMETERS_SCHEMA,
    "strict": False,
}

# Chat Completions tool schema (used by GroqProvider)
CHAT_APPOINTMENT_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_appointments",
        "description": (
            "Look up available appointment slots for a department at the health centre. "
            "Read-only. Use only when the user asks about appointment availability."
        ),
        "parameters": _PARAMETERS_SCHEMA,
    },
}

# Mock slots used when SCHEDULING_API_URL is not configured.
_MOCK_SLOTS = {
    "General Medicine": ["09:00", "10:30", "14:00", "16:00"],
    "Pediatrics": ["09:30", "11:00", "15:00"],
    "Maternal Health": ["10:00", "12:00", "14:30"],
    "Vaccination": ["09:00", "09:30", "10:00", "11:30", "15:30"],
    "Dental": ["10:00", "13:00", "16:30"],
    "Counselling": ["11:00", "15:00"],
}


def _mock_lookup(department: str, start: date) -> dict:
    slots = []
    day = start
    while len(slots) < 3:
        if day.weekday() != 6:  # centre closed on Sundays
            slots.append({"date": day.isoformat(), "times": _MOCK_SLOTS[department]})
        day += timedelta(days=1)
    return {"department": department, "source": "demo data", "available": slots}


def lookup_appointments(department: str, date_str: str | None = None) -> dict:
    if not isinstance(department, str) or department not in DEPARTMENTS:
        return {"error": f"Unknown department. Choose one of: {', '.join(DEPARTMENTS)}"}

    if date_str is not None and date_str != "":
        if not isinstance(date_str, str):
            return {"error": "Invalid date format. Use YYYY-MM-DD."}
        try:
            start = datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            return {"error": "Invalid date format. Use YYYY-MM-DD."}
    else:
        start = date.today()
    start = max(start, date.today())

    if not settings.scheduling_api_url:
        return _mock_lookup(department, start)

    try:  # authorised scheduling API
        r = httpx.get(
            settings.scheduling_api_url,
            params={"department": department, "from": start.isoformat()},
            headers={"Authorization": f"Bearer {settings.scheduling_api_key}"},
            timeout=8,
        )
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError:
        return {"error": "The scheduling service is not reachable right now. Please use the booking link."}


def run_tool(name: str, arguments: str | dict | None) -> dict:
    """Execute a model-requested function call safely without raising on malformed inputs."""
    if name != "lookup_appointments":
        return {"error": f"Unknown tool {name}"}
    if isinstance(arguments, dict):
        args = arguments
    else:
        try:
            args = json.loads(arguments or "{}")
        except (json.JSONDecodeError, TypeError):
            return {"error": "Invalid arguments"}
    if not isinstance(args, dict):
        return {"error": "Invalid arguments: expected a JSON object"}
    return lookup_appointments(args.get("department", ""), args.get("date"))
