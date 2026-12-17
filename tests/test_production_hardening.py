import threading

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from app.config.settings import settings
from app.main import app
from app.services.guardrails import SlidingWindowRateLimiter


def _make_jpeg_bytes() -> bytes:
    img = np.full((80, 100, 3), 200, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", img)
    assert ok
    return encoded.tobytes()


class _SlowStubAgent:
    def __init__(self, delay_s: float = 0.0):
        self._initialized = False
        self.delay_s = delay_s
        self.started_event = threading.Event()
        self.release_event = threading.Event()

    def _load_models(self):
        self._initialized = True

    def process_image(
        self,
        image_bgr,
        profile="comprehensive",
        query=None,
        targets=None,
        image_format=None,
        live_fast=False,
        extra_candidates=None,
    ):
        self.started_event.set()
        if self.delay_s > 0:
            self.release_event.wait(timeout=self.delay_s)
        return {
            "success": True,
            "inference_mode": "local",
            "models_used": ["grounding_dino"],
            "targets": list(targets or []),
            "found": None,
            "target_results": [],
            "detections": [],
            "scene": {"total_objects": 0, "objects": [], "description": "No objects."},
            "warnings": [],
            "image_info": {"original_width": image_bgr.shape[1], "original_height": image_bgr.shape[0]},
            "timings_ms": {"total_ms": 1.0},
        }


def test_request_id_propagation_and_echo():
    jpg_bytes = _make_jpeg_bytes()
    agent = _SlowStubAgent()

    with TestClient(app) as client:
        app.state.agent = agent

        # Auto-generated when omitted
        r1 = client.get("/health")
        assert r1.status_code == 200
        assert r1.headers.get("X-Request-ID")

        # Incoming header echoed on /detect
        r2 = client.post(
            "/detect",
            headers={"X-Request-ID": "trace-001"},
            files={"file": ("a.jpg", jpg_bytes, "image/jpeg")},
        )
        assert r2.status_code == 200
        assert r2.headers["X-Request-ID"] == "trace-001"


def test_ready_endpoint_reflects_preload_and_require_loaded(monkeypatch):
    agent = _SlowStubAgent()

    with TestClient(app) as client:
        app.state.agent = agent

        # Lazy mode default: ready=True even before first inference
        r1 = client.get("/ready")
        assert r1.status_code == 200
        assert r1.json()["ready"] is True
        assert r1.json()["models_loaded"] is False

        # Requiring loaded weights returns 503 until initialized
        r2 = client.get("/ready?require_loaded=true")
        assert r2.status_code == 503
        assert r2.json()["ready"] is False

        monkeypatch.setattr(settings, "preload_models_on_startup", True)
        r3 = client.get("/ready")
        assert r3.status_code == 503

        # Warmup initializes models -> ready becomes 200
        assert client.post("/warmup").status_code == 200
        r4 = client.get("/ready")
        assert r4.status_code == 200
        assert r4.json()["ready"] is True
        assert r4.json()["models_loaded"] is True


def test_rate_limiter_enforces_limit_and_exempts_probes(monkeypatch):
    limiter = SlidingWindowRateLimiter(window_seconds=60.0)
    assert limiter.check("10.0.0.1", 2) == (True, 1, 0)
    assert limiter.check("10.0.0.1", 2) == (True, 0, 0)
    allowed, remaining, retry_after = limiter.check("10.0.0.1", 2)
    assert allowed is False
    assert remaining == 0
    assert retry_after >= 1

    monkeypatch.setattr(settings, "rate_limit_per_minute", 2)
    with TestClient(app) as client:
        assert client.get("/models/status").status_code == 200
        ok2 = client.get("/models/status")
        assert ok2.status_code == 200
        assert ok2.headers.get("X-RateLimit-Remaining") == "0"

        blocked = client.get("/models/status", headers={"X-Request-ID": "rate-hit"})
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) >= 1
        assert blocked.headers["X-Request-ID"] == "rate-hit"

        # Health and readiness probes stay exempt from throttling
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200


def test_concurrency_gate_rejects_excess_burst_with_503(monkeypatch):
    monkeypatch.setattr(settings, "max_concurrent_inferences", 1)
    monkeypatch.setattr(settings, "inference_queue_timeout_seconds", 0.05)

    jpg_bytes = _make_jpeg_bytes()
    agent = _SlowStubAgent(delay_s=2.0)

    with TestClient(app) as client:
        app.state.agent = agent
        results = {}

        def _first_call():
            resp = client.post("/detect", files={"file": ("a.jpg", jpg_bytes, "image/jpeg")})
            results["first"] = resp.status_code

        t1 = threading.Thread(target=_first_call)
        t1.start()
        assert agent.started_event.wait(timeout=2.0)

        # Second concurrent request exceeds capacity=1 and times out at 0.05s -> 503
        second = client.post("/detect", files={"file": ("b.jpg", jpg_bytes, "image/jpeg")})
        assert second.status_code == 503
        assert second.headers.get("Retry-After") == "1"

        agent.release_event.set()
        t1.join(timeout=3.0)
        assert results["first"] == 200


def test_websocket_enforces_frame_size_pixel_bomb_and_stream_cap(monkeypatch):
    from io import BytesIO
    from PIL import Image

    class _NoopStubAgent:
        def process_image(self, image_bgr, **kwargs):
            return {
                "success": True,
                "inference_mode": "local",
                "models_used": ["stub"],
                "targets": [],
                "found": None,
                "target_results": [],
                "detections": [],
                "scene": {"total_objects": 0, "objects": [], "description": "empty"},
                "warnings": [],
            }

    buf = BytesIO()
    Image.new("RGB", (400, 300), (20, 40, 60)).save(buf, format="JPEG")
    jpg_400x300 = buf.getvalue()

    monkeypatch.setattr(settings, "max_concurrent_ws_streams", 1)
    with TestClient(app) as client:
        app.state.agent = _NoopStubAgent()

        with client.websocket_connect("/camera/ws") as ws1:
            # 2nd concurrent WebSocket connection exceeds MAX_CONCURRENT_WS_STREAMS=1 -> 1008.
            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect("/camera/ws"):
                    pass
            assert exc_info.value.code == 1008

            # Oversized byte payload is rejected before decoding.
            monkeypatch.setattr(settings, "max_image_size", 100)
            ws1.send_bytes(jpg_400x300)
            err_size = ws1.receive_json()
            assert err_size["success"] is False
            assert "size limit" in err_size["error"]

            # Decompression-bomb dimensions rejected before decoding pixels.
            monkeypatch.setattr(settings, "max_image_size", 10 * 1024 * 1024)
            monkeypatch.setattr(settings, "max_image_pixels", 1000)
            ws1.send_bytes(jpg_400x300)
            err_pix = ws1.receive_json()
            assert err_pix["success"] is False
            assert "pixel" in err_pix["error"].lower()
