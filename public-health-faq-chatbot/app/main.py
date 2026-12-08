from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import pipeline, safety
from .config import TOPICS, has_real_api_key, settings
from .pipeline import handle_message, session_store
from .providers import ProviderError, validate_startup_models
from .retrieval import get_index
from .sessions import RateLimiter

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("healthbot.api")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
rate_limiter = RateLimiter(max_requests=settings.rate_limit_per_min, window_seconds=60.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    status = get_index().status()
    log.info("retrieval index ready documents=%d chunks=%d", status["documents"], status["chunks"])
    if not settings.demo_mode and settings.provider == "groq" and has_real_api_key(settings.groq_api_key):
        try:
            validate_startup_models(pipeline.get_groq_client(), settings)
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            log.warning("Startup model validation failed type=%s status=%s", type(exc).__name__, status_code)
    yield


app = FastAPI(title="Public Health FAQ Chatbot", lifespan=lifespan)

if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

if settings.allowed_hosts and "*" not in settings.allowed_hosts:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; style-src 'self' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; script-src 'self'; "
        "connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'",
    )
    return response


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=settings.max_message_chars)
    previous_response_id: str | None = None
    session_id: str | None = Field(default=None, max_length=128)


class ClearSessionRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=128)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


@app.get("/api/config")
def config():
    return {
        "org_name": settings.org_name,
        "contact_phone": settings.contact_phone,
        "appointment_url": settings.appointment_url,
        "emergency": safety.EMERGENCY,
        "ambulance": safety.AMBULANCE,
        "topics": TOPICS,
        "max_chars": settings.max_message_chars,
        "provider": settings.provider,
        "demo_mode": settings.demo_mode,
    }


@app.get("/api/health")
def health():
    if settings.demo_mode or settings.provider == "demo":
        key_set = False
    elif settings.provider == "groq":
        key_set = has_real_api_key(settings.groq_api_key)
    else:
        key_set = has_real_api_key(settings.openai_api_key)
    return {
        "status": "ok",
        "provider": settings.provider,
        "demo_mode": settings.demo_mode,
        "api_key_set": key_set,
        "vector_store_set": bool(settings.vector_store_id),
        "index": get_index().status(),
    }


@app.post("/api/session/clear")
def clear_session(req: ClearSessionRequest):
    session_store.clear(req.session_id)
    return {"cleared": True}


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request):
    if not req.message.strip():
        raise HTTPException(422, "Please type a question.")
    allowed, retry_after = rate_limiter.allow(_client_ip(request))
    if not allowed:
        return JSONResponse(
            {"detail": "Too many requests from your connection. Please wait a moment and try again.", "code": "rate_limit"},
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )
    try:
        return handle_message(req.message, req.previous_response_id, session_id=req.session_id)
    except ProviderError as exc:
        return JSONResponse({"detail": exc.message, "code": exc.code}, status_code=exc.status_code)
    except (RuntimeError, ValueError) as exc:  # missing key / vector store / invalid provider
        return JSONResponse({"detail": str(exc)}, status_code=503)
    except Exception:
        log.exception("chat failed")
        return JSONResponse(
            {"detail": "The assistant is unavailable right now. Please try again or call the helpline."},
            status_code=502,
        )


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.host, port=settings.port)
