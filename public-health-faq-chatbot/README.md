# Public Health FAQ Chatbot

A conversational assistant that gives general health-service information and approved educational
guidance. It retrieves from approved documents before answering, screens for safety, and routes
urgent or personal-care issues to qualified professionals.

**Problem:** searching many sources for reliable health-service information is slow and confusing.  
**Approach:** classify request -> retrieve approved content / service directory -> cautious general
information -> escalate urgent or personal-care issues.

> [!NOTE]
> This chatbot is **not** a doctor. It never diagnoses, interprets symptoms or test results, or
> suggests medicines or doses.

## Phase-to-tool mapping (OpenAI vs. Groq)

| Phase | What happens | OpenAI (`PROVIDER=openai`) | Groq (`PROVIDER=groq`) | File(s) |
|---|---|---|---|---|
| 1. UI | Chat screen, topic buttons, question box, Verified/Not verified panel with snippet, provider badge, Clear chat, emergency notice, helpline & booking link | Web page (`static/`) | Web page (`static/`) | `static/` |
| 2. Intent & response | Classify into 6 categories, then write a short plain-language answer (with multi-turn memory) | Responses API (`responses.create` + `json_schema` + `previous_response_id`) | `chat.completions.create` (`response_format: json_object` + rule fallback + in-memory `SessionStore`) | `app/providers.py`, `app/prompts.py`, `app/sessions.py` |
| 3. Approved content retrieval | Answers only from approved documents; shows sources & matching snippet | OpenAI File Search (hosted vector store) | Pure-Python Okapi BM25 index over `data/approved_content/` | `app/retrieval.py`, `scripts/ingest.py` |
| 4. Safety screening | Emergency keyword rules run first, PII is redacted, then input & output moderation run | OpenAI Moderation API (`omni-moderation-latest`) + rules | Policy-following `openai/gpt-oss-safeguard-20b` (`chat.completions`, JSON policy verdict -> `self_harm` / blocked) + rules | `app/safety.py`, `app/prompts.py`, `app/pipeline.py` |
| 5. Appointment lookup | Read-only availability check by department, no personal data, booking via external link | Function calling (`APPOINTMENT_TOOL`) | Function calling (`CHAT_APPOINTMENT_TOOL`, max 3 rounds) | `app/tools.py`, `app/providers.py` |

### Default Models

| Setting | Groq (`PROVIDER=groq`) | OpenAI (`PROVIDER=openai`) | Role |
|---|---|---|---|
| `ANSWER_MODEL` | `openai/gpt-oss-120b` | `gpt-4.1-mini` | Primary grounded answer + tool-calling model (`medium` reasoning effort) |
| `FALLBACK_MODEL` | `openai/gpt-oss-20b` | `gpt-4.1-mini` | Automatic fallback if `ANSWER_MODEL` hits a rate limit |
| `CLASSIFIER_MODEL` | `openai/gpt-oss-20b` | `gpt-4.1-mini` | 6-category JSON intent classifier (`low` reasoning effort + rule fallback) |
| `MODERATION_MODEL` | `openai/gpt-oss-safeguard-20b` | `omni-moderation-latest` | Input & output safety screening (`low` reasoning effort) |

On startup (in live Groq mode) and in `scripts/check_setup.py`, the app calls `GET /models` and flags any configured model missing from the account along with the list of available models.

### How Groq differs from the original OpenAI brief

1. **No Responses API:** Groq uses the OpenAI-compatible `chat.completions` endpoint via the `openai` SDK (`base_url=GROQ_BASE_URL`), so structured classification uses `response_format={"type": "json_object"}` (retrying once without it if rejected) with defensive JSON extraction, validation, and deterministic keyword fallback. Reasoning traces from `gpt-oss` models are stripped and never shown to the user.
2. **No hosted File Search:** `app/retrieval.py` replaces OpenAI's vector store with a local pure-Python BM25 index over overlapping heading/paragraph chunks from `data/approved_content/`. If nothing passes the score threshold, the bot replies that it could not find the answer in approved materials without calling the model.
3. **No `previous_response_id`:** `app/sessions.py` keeps an in-memory `SessionStore` (last 6 turns, 30-minute expiry, bounded capacity, PII-redacted) keyed by the browser's `session_id`.
4. **Policy-based moderation (`openai/gpt-oss-safeguard-20b`):** Unlike fixed-taxonomy endpoints, `openai/gpt-oss-safeguard-20b` is a bring-your-own-policy classifier. `app/safety.py` sends `MODERATION_POLICY_PROMPT` (from `app/prompts.py`) as the system message and the PII-redacted text as the user message on both user input and model output, expecting JSON across `self_harm`, `violence_or_threats`, `sexual_content`, `harassment_or_hate`, `illegal_harm`, `prompt_injection`, and `safe`. `self_harm` routes to the fixed crisis reply, other violations route to the blocked reply, and unparseable or unreachable responses fail open with a logged warning—while deterministic emergency keyword rules (`check_emergency`) always run first before any model call.
5. **Free-tier rate-limit resilience:** `app/providers.py`, `app/sessions.py`, and `app/main.py` honour `Retry-After`, retry up to 3 times with exponential backoff, fall back from `ANSWER_MODEL` to `FALLBACK_MODEL` on rate limits, cache identical queries in a small LRU cache, and apply a per-IP rate limiter.

## Request flow

```
User message
   │
   ▼
[1] Emergency keyword rules (app/safety.py) ──(match)──► Fixed crisis / emergency reply (no AI call)
   │ (none)
   ▼
[2] PII redaction (emails, phones, long IDs) + LRU cache check
   │
   ▼
[3] Input moderation (gpt-oss-safeguard policy / OpenAI Moderation) ──(self_harm/flagged)──► Fixed crisis or blocked reply
   │ (safe)
   ▼
[4] Intent classification (6 categories; JSON -> keyword fallback)
   ├── urgent        ──► Fixed emergency reply (no answer model)
   ├── out_of_scope  ──► Polite fixed refusal (no answer model)
   │
   ▼ (general_info / service_directory / appointment / personal_medical)
[5] Local BM25 retrieval (top 4 chunks, min threshold)
   │  └── no match (non-appointment) ──► Fixed "couldn't find in approved materials" + helpline
   ▼
[6] Model answer (chat.completions + grounded <approved_context> + lookup_appointments tool loop)
   │
   ▼
[7] Output moderation ──► Store redacted turn in SessionStore ──► Reply + sources + snippet + Verified tag
```

## Windows PowerShell setup

Open PowerShell in the project folder (where `requirements.txt` is located):

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation scripts, run once for your user:
# Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create your local .env from the template
Copy-Item .env.example .env
```

### Provider options (`PROVIDER`)

- **Option A — Groq mode (`PROVIDER=groq`):**
  1. Edit `.env` and set `PROVIDER=groq`, `GROQ_API_KEY=...`, and keep `DEMO_MODE=false`.
  2. Run the preflight check:
     ```powershell
     python scripts/check_setup.py
     ```
  3. Start the server and open `http://127.0.0.1:8000`:
     ```powershell
     uvicorn app.main:app --reload
     ```

- **Option B — Offline Demo mode (`PROVIDER=demo` or `DEMO_MODE=true`):**
  Use Demo mode for offline development, UI testing, and live backup when no API key or internet
  is available. The UI displays a **"Demo mode"** badge.
  ```powershell
  $env:PROVIDER="demo"
  uvicorn app.main:app --reload
  ```
  To return to `.env` settings in the same PowerShell window:
  ```powershell
  Remove-Item Env:PROVIDER -ErrorAction SilentlyContinue
  Remove-Item Env:DEMO_MODE -ErrorAction SilentlyContinue
  ```

- **Option C — OpenAI mode (`PROVIDER=openai`):**
  1. Set `PROVIDER=openai` and `OPENAI_API_KEY=...` in `.env`.
  2. Upload approved documents to a vector store (`VECTOR_STORE_ID` written to `.env`):
     ```powershell
     python scripts/ingest.py
     ```
  3. Run `python scripts/check_setup.py` and start `uvicorn app.main:app --reload`.

## Preflight, evaluation, and automated tests

- **Preflight check** (reports `SKIPPED` cleanly when no key is set; never prints secrets):
  ```powershell
  python scripts/check_setup.py
  ```
- **Automated test suite** (runs completely offline with no API key or network):
  ```powershell
  python -m pytest -q
  ```
- **21-question category evaluation harness:**
  ```powershell
  python scripts/eval_questions.py --provider demo
  python scripts/eval_questions.py --provider groq
  ```
- **Manual demo & viva docs:** [`docs/test-plan.md`](docs/test-plan.md) and [`docs/viva-notes.md`](docs/viva-notes.md).

## Troubleshooting

| Symptom / Error | Likely Cause | How to Fix |
|---|---|---|
| `GROQ_API_KEY is not set` (503) | `.env` still has `gsk_...` or is empty | Add a valid Groq key to `.env`, or run with `$env:PROVIDER="demo"` |
| `OPENAI_API_KEY is not set` (503) | `PROVIDER=openai` without a valid key | Add `OPENAI_API_KEY` to `.env`, or switch `PROVIDER=groq` / `demo` |
| "API key is invalid or lacks permission" (503) | Wrong, revoked, or malformed key | Check `GROQ_API_KEY` (or `OPENAI_API_KEY`) in `.env` and run `python scripts/check_setup.py` |
| "Rate limit reached" (429) | Groq free-tier RPM/TPM limit or per-IP limit hit | Wait a moment; backend retries with `Retry-After`, falls back to `FALLBACK_MODEL`, and caches repeats |
| "Network appears down" / timeout (503 / 504) | No internet or firewall blocking outbound HTTPS | Check connection, or switch to `$env:PROVIDER="demo"` offline |
| `VECTOR_STORE_ID is not set` (503) | `PROVIDER=openai` before running ingest | Run `python scripts/ingest.py` (only needed for OpenAI, not Groq) |
| `Activate.ps1 cannot be loaded` in PowerShell | Windows script execution policy | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` or call `.\.venv\Scripts\python.exe` |

## Safety, privacy, and deployment notes

- Emergency keyword rules always run before any model call; urgent and self-harm replies are fixed text.
- Emails, phone numbers, and long ID-like numbers are redacted before any text reaches a model or session memory.
- Server logs never record message text.
- Deployment settings (`HOST`, `PORT`, `CORS_ORIGINS`, `ALLOWED_HOSTS`, `RATE_LIMIT_PER_MIN`) are read from environment variables; `/api/health` reports provider and retrieval index status.
