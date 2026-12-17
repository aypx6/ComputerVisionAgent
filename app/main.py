from contextlib import asynccontextmanager
import ipaddress
import logging
from pathlib import Path
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.agents.vision_agent import VisionAgent
from app.api import camera, detection
from app.config.settings import settings
from app.services.device import describe_hardware
from app.services.guardrails import (
    InferenceConcurrencyGate,
    SlidingWindowRateLimiter,
    WebSocketStreamLimiter,
)

# Uvicorn configures only its own loggers; without this, INFO logs from
# vision_agent.* are silently dropped.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("vision_agent.main")
_RATE_LIMIT_EXEMPT_PATHS = {"/health", "/ready"}


def _parse_cors_origins(raw: str) -> list[str]:
    origins = [item.strip() for item in (raw or "").split(",") if item.strip()]
    return origins or ["http://localhost:5173", "http://127.0.0.1:5173"]


def _resolve_request_id(request: Request) -> str:
    incoming = (request.headers.get("X-Request-ID") or "").strip()
    if incoming:
        return incoming[:128]
    return uuid.uuid4().hex


def _is_trusted_proxy(client_host: str) -> bool:
    raw = (settings.trusted_proxy_ips or "").strip()
    if raw == "*":
        return True
    trusted = [p.strip() for p in raw.split(",") if p.strip()] if raw else ["127.0.0.1", "::1", "testclient"]
    if client_host in trusted:
        return True
    try:
        ip = ipaddress.ip_address(client_host)
        for entry in trusted:
            if "/" in entry and ip in ipaddress.ip_network(entry, strict=False):
                return True
    except ValueError:
        pass
    return False


def _resolve_client_key(request: Request) -> str:
    """Rate-limit callers by client IP (honoring X-Forwarded-For behind trusted proxies)."""
    client_host = request.client.host if request.client else "unknown"
    if _is_trusted_proxy(client_host):
        forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        if forwarded:
            return f"ip:{forwarded}"
    return f"ip:{client_host}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Universal Open-Vocabulary Vision Agent")
    app.state.agent = VisionAgent()
    app.state.rate_limiter = SlidingWindowRateLimiter()
    app.state.inference_gate = InferenceConcurrencyGate(settings.max_concurrent_inferences)
    app.state.ws_limiter = WebSocketStreamLimiter(settings.max_concurrent_ws_streams)
    if settings.preload_models_on_startup:
        logger.info("Preloading vision models and running warmup pass...")
        if hasattr(app.state.agent, "_warmup_dummy_pass"):
            await run_in_threadpool(app.state.agent._warmup_dummy_pass)
        else:
            await run_in_threadpool(app.state.agent._load_models)
        logger.info("Vision models preloaded and ready.")
    else:
        logger.info("API ready; model weights load on first /detect request.")
    yield
    logger.info("Shutdown complete")


app = FastAPI(
    title="Universal Open-Vocabulary Computer Vision Agent",
    description="Open-vocabulary object detection for static images and live camera streams.",
    version=settings.agent_version,
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context_and_rate_limit(request: Request, call_next):
    start = time.perf_counter()
    request_id = _resolve_request_id(request)
    request.state.request_id = request_id

    limit = int(settings.rate_limit_per_minute)
    remaining: int | None = None
    if (
        limit > 0
        and request.method != "OPTIONS"
        and request.url.path not in _RATE_LIMIT_EXEMPT_PATHS
    ):
        limiter = getattr(request.app.state, "rate_limiter", None)
        if limiter is None:
            limiter = SlidingWindowRateLimiter()
            request.app.state.rate_limiter = limiter
        allowed, remaining, retry_after = limiter.check(_resolve_client_key(request), limit)
        if not allowed:
            duration_ms = (time.perf_counter() - start) * 1000.0
            logger.warning(
                "request_id=%s method=%s path=%s status=429 duration_ms=%.2f",
                request_id,
                request.method,
                request.url.path,
                duration_ms,
            )
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded; slow down requests."},
                headers={"Retry-After": str(retry_after), "X-Request-ID": request_id},
            )

    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    if remaining is not None:
        response.headers["X-RateLimit-Remaining"] = str(remaining)

    duration_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


# Register CORS last so it wraps outermost (including 429 rate-limit responses).
app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(settings.cors_allow_origins),
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "Retry-After", "X-RateLimit-Remaining"],
)


@app.get("/")
def home():
    if _FRONTEND_DIST_DIR.is_dir():
        return RedirectResponse(url="/ui/")
    return {
        "project": "Universal Open-Vocabulary Computer Vision Agent",
        "agent_name": settings.agent_name,
        "status": "running",
        "version": settings.agent_version,
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/ready")
def readiness(request: Request, require_loaded: bool = False):
    agent = getattr(request.app.state, "agent", None)
    gate = getattr(request.app.state, "inference_gate", None)
    models_loaded = bool(
        agent.has_loaded_models()
        if hasattr(agent, "has_loaded_models")
        else getattr(agent, "_initialized", False)
    )
    must_be_loaded = require_loaded or settings.preload_models_on_startup
    ready = agent is not None and (not must_be_loaded or models_loaded)
    payload = {
        "ready": ready,
        "models_loaded": models_loaded,
        "preload_models_on_startup": settings.preload_models_on_startup,
        "in_flight_inferences": getattr(gate, "in_flight", 0),
        "max_concurrent_inferences": settings.max_concurrent_inferences,
    }
    return JSONResponse(status_code=200 if ready else 503, content=payload)


@app.get("/models/status")
def model_status(request: Request):
    hardware = describe_hardware(settings.device, settings.torch_dtype)
    agent = getattr(request.app.state, "agent", None)
    gate = getattr(request.app.state, "inference_gate", None)
    models_loaded = bool(
        agent.has_loaded_models()
        if hasattr(agent, "has_loaded_models")
        else getattr(agent, "_initialized", False)
    )
    return {
        "agent_name": settings.agent_name,
        "agent_version": settings.agent_version,
        "preload_models_on_startup": settings.preload_models_on_startup,
        "models_loaded": models_loaded,
        "models_load_on_first_request": not settings.preload_models_on_startup,
        "rate_limit_per_minute": settings.rate_limit_per_minute,
        "max_concurrent_inferences": settings.max_concurrent_inferences,
        "in_flight_inferences": getattr(gate, "in_flight", 0),
        "device": hardware["device"],
        "dtype": hardware["dtype"],
        "gpu_available": hardware["gpu_available"],
        "gpu_name": hardware["gpu_name"],
        "inference_max_side": settings.inference_max_side,
        "max_candidates": settings.max_candidates,
        "florence_tasks": settings.florence_tasks,
        "florence_enabled": settings.enable_florence,
        "grounding_dino_enabled": settings.enable_grounding_dino,
        "rt_detr_enabled": settings.enable_rt_detr,
    }


app.include_router(detection.router, tags=["Detection"])
app.include_router(camera.router, tags=["Camera"])

_FRONTEND_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(_FRONTEND_DIST_DIR), html=True), name="studio_ui")
