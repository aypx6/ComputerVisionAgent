"""Production guardrails: per-client rate limiting and bounded inference concurrency."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
import math
import threading
import time

from fastapi import HTTPException, Request, status

from app.config.settings import settings


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window HTTP rate limiter keyed by client address."""

    def __init__(self, window_seconds: float = 60.0):
        self.window_seconds = float(window_seconds)
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_key: str, limit: int) -> tuple[bool, int, int]:
        """Return (allowed, remaining, retry_after_seconds)."""
        if limit <= 0:
            return True, 0, 0

        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets.get(client_key)
            if bucket is None:
                bucket = deque()
                self._buckets[client_key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                oldest = bucket[0]
                retry_after = max(1, int(math.ceil((oldest + self.window_seconds) - now)))
                return False, 0, retry_after

            bucket.append(now)
            remaining = max(0, limit - len(bucket))
            return True, remaining, 0


class InferenceConcurrencyGate:
    """Bounded async semaphore limiting simultaneous heavy model inferences."""

    def __init__(self, max_concurrent: int = 2):
        self.max_concurrent = max(1, int(max_concurrent))
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self.in_flight = 0

    @asynccontextmanager
    async def slot(self, timeout_seconds: float = 30.0):
        acquired = False
        try:
            if timeout_seconds <= 0:
                if self._semaphore.locked():
                    raise TimeoutError("Inference concurrency limit reached")
                await self._semaphore.acquire()
            else:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=timeout_seconds)
            acquired = True
            self.in_flight += 1
            yield
        finally:
            if acquired:
                self.in_flight = max(0, self.in_flight - 1)
                self._semaphore.release()


class WebSocketStreamLimiter:
    """Thread-safe active connection limiter for concurrent live camera streams."""

    def __init__(self, max_streams: int = 8):
        self.max_streams = max(1, int(max_streams))
        self._active = 0
        self._lock = threading.Lock()

    @property
    def active_streams(self) -> int:
        with self._lock:
            return self._active

    def try_acquire(self) -> bool:
        """Reserve a stream slot if under max_streams; return False when saturated."""
        with self._lock:
            if self._active >= self.max_streams:
                return False
            self._active += 1
            return True

    def release(self) -> None:
        """Release a previously acquired stream slot."""
        with self._lock:
            self._active = max(0, self._active - 1)


def get_agent(request: Request):
    """Retrieve the shared VisionAgent instance stored in the FastAPI app state."""
    return request.app.state.agent


def get_inference_gate(request: Request) -> InferenceConcurrencyGate:
    """Return the app-scoped concurrency gate, honoring dynamic setting updates."""
    desired = max(1, int(settings.max_concurrent_inferences))
    gate = getattr(request.app.state, "inference_gate", None)
    if gate is None or (gate.max_concurrent != desired and gate.in_flight == 0):
        gate = InferenceConcurrencyGate(desired)
        request.app.state.inference_gate = gate
    return gate


@asynccontextmanager
async def acquire_inference_slot(request: Request):
    """Acquire a bounded inference slot or fail fast with HTTP 503 when saturated."""
    gate = get_inference_gate(request)
    try:
        async with gate.slot(settings.inference_queue_timeout_seconds):
            yield
    except (TimeoutError, asyncio.TimeoutError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vision inference capacity busy; retry shortly.",
            headers={"Retry-After": "1"},
        ) from exc
