import time

import cv2
from fastapi.testclient import TestClient
import numpy as np

from app.agents.vision_agent import VisionAgent
from app.config.settings import settings
from app.main import app
from app.services.image_preprocessor import generate_overlapping_tiles
from app.services.live_tracker import LiveStreamSession


def _make_image(width: int = 900, height: int = 700) -> np.ndarray:
    img = np.full((height, width, 3), 200, dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (220, 260), (40, 120, 200), -1)
    return img


def test_overlapping_tiles_cover_large_image():
    img = _make_image(1200, 900)
    tiles = generate_overlapping_tiles(img, grid=2, overlap=0.20, max_tile_side=640)
    assert len(tiles) == 4
    assert any(t.offset_x > 0 for t in tiles)
    assert any(t.offset_y > 0 for t in tiles)


def test_tiling_and_zoom_verify_in_vision_agent(monkeypatch):
    monkeypatch.setattr(settings, "inference_max_side", 640)

    class FakeFlorence:
        def analyze(self, image_bgr):
            return {"caption": "Desk view.", "candidates": ["bottle"], "detections": []}

    class FakeGroundingMultiStage:
        def __init__(self):
            self.calls = 0

        def detect(self, image_pil, candidate_labels, box_threshold, text_threshold):
            self.calls += 1
            if self.calls == 1:
                # Initial global pass returns a borderline detection (< zoom_conf_threshold=0.36).
                return [{
                    "class_id": -1,
                    "label": "bottle",
                    "description": "bottle",
                    "confidence": 0.24,
                    "bounding_box": {"x1": 70.0, "y1": 70.0, "x2": 150.0, "y2": 180.0},
                    "source": "grounding_dino",
                }]
            # Subsequent tile/zoom pass returns confident detection.
            return [{
                "class_id": -1,
                "label": "bottle",
                "description": "bottle",
                "confidence": 0.89,
                "bounding_box": {"x1": 10.0, "y1": 10.0, "x2": 90.0, "y2": 120.0},
                "source": "grounding_dino",
            }]

    florence = FakeFlorence()
    grounding = FakeGroundingMultiStage()
    agent = VisionAgent()
    agent._initialized = True
    agent.florence = florence
    agent.grounding = grounding

    img = _make_image(1200, 900)
    # 1. Tiling path recovers tile detections.
    tiled_res = agent.process_image(
        img,
        profile="balanced",
        targets=["bottle"],
        tiling=True,
        zoom_verify=False,
    )
    assert "Overlapping Tiling" in tiled_res["models_used"]
    assert tiled_res["detections"][0]["confidence"] == 0.89

    # 2. Zoom verification elevates a borderline (0.24) global detection via high-res crop.
    grounding.calls = 0
    zoom_res = agent.process_image(
        img,
        profile="balanced",
        targets=["bottle"],
        tiling=False,
        zoom_verify=True,
    )
    assert zoom_res["detections"][0]["verified_by_zoom"] is True
    assert zoom_res["detections"][0]["confidence"] == 0.89


def test_live_motion_gating_and_episodic_scene_memory(monkeypatch):
    monkeypatch.setattr(settings, "live_motion_gate_threshold", 3.0)
    monkeypatch.setattr(settings, "live_motion_max_skip_seconds", 10.0)

    class CountingAgent:
        def __init__(self):
            self.calls = 0

        def process_image(self, image_bgr, profile="comprehensive", targets=None):
            self.calls += 1
            return {
                "success": True,
                "inference_mode": "local",
                "models_used": ["Grounding DINO"],
                "targets": list(targets or []),
                "found": True,
                "target_results": [],
                "detections": [{
                    "class_id": 0,
                    "label": "bottle",
                    "confidence": 0.9,
                    "bounding_box": {"x1": 60.0, "y1": 50.0, "x2": 130.0, "y2": 180.0},
                    "source": "grounding_dino",
                }],
                "scene": {"total_objects": 1, "objects": ["bottle"], "description": "Detected 1 bottle."},
                "warnings": [],
            }

    static_frame = np.full((240, 320, 3), 30, dtype=np.uint8)
    for r in range(60, 180, 12):
        for c in range(60, 130, 12):
            cv2.rectangle(static_frame, (c, r), (c + 8, r + 8), (220, 220, 220), -1)

    agent = CountingAgent()
    session = LiveStreamSession(agent, profile="balanced", enable_tracking=True)
    try:
        res0 = session.process_frame(static_frame)
        assert res0["tracking_mode"] == "ai_detection"
        assert res0["scene_memory"][0]["label"] == "bottle"
        assert agent.calls == 1

        # Sending identical static frames should skip redundant background AI refreshes.
        for _ in range(4):
            session.process_frame(static_frame.copy())
            time.sleep(0.03)
        assert agent.calls == 1

        # WebSocket {"action": "memory"} returns stored episodic memory cleanly.
        mem = session.get_scene_memory()
        assert len(mem) == 1
        assert mem[0]["label"] == "bottle"
        assert mem[0]["count"] == 1
    finally:
        session.close()


def test_websocket_memory_query_returns_items():
    class QuickAgent:
        def process_image(self, image_bgr, profile="comprehensive", targets=None):
            return {
                "success": True,
                "inference_mode": "local",
                "models_used": ["Grounding DINO"],
                "targets": [],
                "found": None,
                "target_results": [],
                "detections": [{
                    "class_id": 0,
                    "label": "laptop",
                    "confidence": 0.91,
                    "bounding_box": {"x1": 30.0, "y1": 40.0, "x2": 140.0, "y2": 130.0},
                    "source": "grounding_dino",
                }],
                "scene": {"total_objects": 1, "objects": ["laptop"], "description": "Detected 1 laptop."},
                "warnings": [],
            }

    frame = _make_image(240, 180)
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok

    with TestClient(app) as client:
        app.state.agent = QuickAgent()
        with client.websocket_connect("/camera/ws") as ws:
            ws.send_bytes(encoded.tobytes())
            first = ws.receive_json()
            assert first["detections"][0]["label"] == "laptop"

            ws.send_json({"action": "memory"})
            mem = ws.receive_json()
            assert mem["type"] == "memory"
            assert mem["items"][0]["label"] == "laptop"
