"""In-memory session history, LRU response cache, and per-IP rate limiter."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from typing import Callable

from .safety import redact_pii


class SessionStore:
    """Bounded in-memory conversation store (last 6 turns, 30-min TTL, PII-redacted)."""

    def __init__(
        self,
        *,
        max_turns: int = 6,
        ttl_seconds: float = 30 * 60,
        max_sessions: int = 200,
        time_fn: Callable[[], float] = time.monotonic,
    ):
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._now = time_fn
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, tuple[float, list[dict[str, str]]]] = OrderedDict()

    def _evict_expired_locked(self, now: float) -> None:
        expired = [sid for sid, (ts, _) in self._sessions.items() if now - ts > self.ttl_seconds]
        for sid in expired:
            del self._sessions[sid]

    def get_history(self, session_id: str | None) -> list[dict[str, str]]:
        if not session_id or not session_id.strip():
            return []
        sid = session_id.strip()
        now = self._now()
        with self._lock:
            self._evict_expired_locked(now)
            item = self._sessions.get(sid)
            if item is None:
                return []
            ts, msgs = item
            if now - ts > self.ttl_seconds:
                del self._sessions[sid]
                return []
            self._sessions.move_to_end(sid)
            return [dict(m) for m in msgs]

    def append_turn(self, session_id: str | None, user_text: str, assistant_text: str) -> None:
        if not session_id or not session_id.strip():
            return
        sid = session_id.strip()
        safe_user = redact_pii(user_text).strip()
        safe_bot = redact_pii(assistant_text).strip()
        if not safe_user or not safe_bot:
            return
        now = self._now()
        max_messages = self.max_turns * 2
        with self._lock:
            self._evict_expired_locked(now)
            existing = self._sessions.get(sid)
            msgs = list(existing[1]) if existing else []
            msgs.append({"role": "user", "content": safe_user})
            msgs.append({"role": "assistant", "content": safe_bot})
            if len(msgs) > max_messages:
                msgs = msgs[-max_messages:]
            self._sessions[sid] = (now, msgs)
            self._sessions.move_to_end(sid)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def clear(self, session_id: str | None) -> None:
        if not session_id:
            return
        with self._lock:
            self._sessions.pop(session_id.strip(), None)

    def clear_all(self) -> None:
        with self._lock:
            self._sessions.clear()

    def size(self) -> int:
        with self._lock:
            self._evict_expired_locked(self._now())
            return len(self._sessions)


class ResponseCache:
    """Small thread-safe LRU cache with TTL for identical repeated questions."""

    def __init__(
        self,
        *,
        max_size: int = 64,
        ttl_seconds: float = 300.0,
        time_fn: Callable[[], float] = time.monotonic,
    ):
        self.max_size = max(1, max_size)
        self.ttl_seconds = ttl_seconds
        self._now = time_fn
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()

    def get(self, key: tuple) -> dict | None:
        now = self._now()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            ts, payload = item
            if now - ts > self.ttl_seconds:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return dict(payload)

    def set(self, key: tuple, value: dict) -> None:
        now = self._now()
        with self._lock:
            self._entries[key] = (now, dict(value))
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._entries)


class RateLimiter:
    """Sliding-window per-IP rate limiter."""

    def __init__(
        self,
        *,
        max_requests: int = 30,
        window_seconds: float = 60.0,
        time_fn: Callable[[], float] = time.monotonic,
    ):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._now = time_fn
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, key: str) -> tuple[bool, int]:
        if self.max_requests <= 0:
            return True, 0
        client_key = key or "unknown"
        now = self._now()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._buckets.get(client_key)
            if q is None:
                q = deque()
                self._buckets[client_key] = q
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - q[0]) + 0.999))
                return False, retry_after
            q.append(now)
            # Prune empty buckets if map grows large
            if len(self._buckets) > 2000:
                stale = [k for k, vals in self._buckets.items() if not vals or vals[-1] <= cutoff]
                for k in stale:
                    del self._buckets[k]
            return True, 0

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()
