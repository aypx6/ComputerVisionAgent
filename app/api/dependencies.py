import asyncio
from contextlib import asynccontextmanager

from fastapi import HTTPException, Request, status

from app.config.settings import settings
from app.services.guardrails import InferenceConcurrencyGate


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
