"""Shared test fixtures to keep in-memory state isolated between tests."""
import pytest

from app import main, pipeline


@pytest.fixture(autouse=True)
def reset_in_memory_state():
    pipeline.response_cache.clear()
    pipeline.session_store.clear_all()
    main.rate_limiter.clear()
    yield
    pipeline.response_cache.clear()
    pipeline.session_store.clear_all()
    main.rate_limiter.clear()
