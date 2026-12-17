"""Tests for OpenCV optical-flow box tracking and background-AI live stream session."""

import threading
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.services.live_tracker import LiveStreamSession, OpticalFlowBoxTracker


def make_textured_frame(box_x: int, box_y: int, width: int = 320, height: int = 240) -> np.ndarray:
    """Create a deterministic frame with strong corner texture inside the target rectangle."""
    frame = np.full((height, width, 3), 24, dtype=np.uint8)
    # Draw checkerboard + diagonal features inside a 60x60 object box so LK flow locks tightly.
    for row in range(0, 60, 10):
        for col in range(0, 60, 10):
            color = (230, 230, 230) if ((row + col) // 10) % 2 == 0 else (50, 180, 240)
            cv2.rectangle(
                frame,
                (box_x + col, box_y + row),
                (box_x + col + 9, box_y + row + 9),
                color,
                -1,
            )
    return frame


def test_optical_flow_tracker_follows_moving_object_across_frames():
    tracker = OpticalFlowBoxTracker()
    frame0 = make_textured_frame(40, 40)
    gray0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)

    seeded = tracker.seed_gray(
        gray0,
        [{
            "label": "printer",
            "confidence": 0.9,
            "bounding_box": {"x1": 40.0, "y1": 40.0, "x2": 100.0, "y2": 100.0},
            "source": "grounding_dino",
            "is_target_match": True,
            "matched_target": "printer",
        }],
    )
    assert len(seeded) == 1
    assert seeded[0]["tracking_id"] == 1

    # Pan object smoothly across several frames (+6 px/frame in X, +4 px/frame in Y).
    last_box = seeded[0]["bounding_box"]
    for step in range(1, 6):
        moved = make_textured_frame(40 + step * 6, 40 + step * 4)
        tracked = tracker.update(moved)
        assert len(tracked) == 1
        last_box = tracked[0]["bounding_box"]

    # After +30px X and +20px Y total motion, box center should have shifted strongly right & down.
    assert last_box["x1"] > 58.0
    assert last_box["y1"] > 50.0


def test_live_session_tracks_while_background_ai_runs_and_reanchors():
    started_bg = threading.Event()
    release_bg = threading.Event()

    class StagedFakeAgent:
        def __init__(self):
            self.calls = 0

        def process_image(self, image_bgr, profile="comprehensive", targets=None):
            self.calls += 1
            if self.calls == 1:
                # Initial synchronous AI pass finds box on the left.
                return {
                    "success": True,
                    "inference_mode": "local",
                    "models_used": ["Grounding DINO"],
                    "targets": list(targets or []),
                    "found": True,
                    "target_results": [],
                    "detections": [{
                        "class_id": 0,
                        "label": "printer",
                        "confidence": 0.9,
                        "bounding_box": {"x1": 40.0, "y1": 50.0, "x2": 100.0, "y2": 110.0},
                        "source": "grounding_dino",
                        "is_target_match": True,
                        "matched_target": "printer",
                    }],
                    "scene": {"total_objects": 1, "objects": ["printer"], "description": "Detected 1 printer."},
                    "warnings": [],
                }
            # Second call runs on background worker and blocks until released.
            started_bg.set()
            release_bg.wait(timeout=3.0)
            return {
                "success": True,
                "inference_mode": "local",
                "models_used": ["Grounding DINO"],
                "targets": list(targets or []),
                "found": True,
                "target_results": [],
                "detections": [{
                    "class_id": 0,
                    "label": "printer",
                    "confidence": 0.95,
                    "bounding_box": {"x1": 180.0, "y1": 50.0, "x2": 240.0, "y2": 110.0},
                    "source": "grounding_dino",
                    "is_target_match": True,
                    "matched_target": "printer",
                }],
                "scene": {"total_objects": 1, "objects": ["printer"], "description": "Detected 1 printer."},
                "warnings": [],
            }

    agent = StagedFakeAgent()
    session = LiveStreamSession(agent, profile="balanced", targets=["printer"], enable_tracking=True)
    try:
        frame0 = make_textured_frame(40, 50)
        res0 = session.process_frame(frame0)
        assert res0["tracking_mode"] == "ai_detection"
        assert agent.calls == 1

        # Frame 1 triggers background AI and immediately returns optical-flow tracking.
        frame1 = make_textured_frame(52, 54)
        res1 = session.process_frame(frame1)
        assert res1["tracking_mode"] == "optical_flow"
        assert res1["found"] is True
        assert res1["detections"][0]["bounding_box"]["x1"] > 44.0
        assert started_bg.wait(timeout=2.0)

        # Frame 2 also returns immediately via optical flow while background AI is still held.
        frame2 = make_textured_frame(64, 58)
        res2 = session.process_frame(frame2)
        assert res2["tracking_mode"] == "optical_flow"
        assert res2["detections"][0]["bounding_box"]["x1"] > res1["detections"][0]["bounding_box"]["x1"]

        # Release background AI worker and wait briefly for completion.
        release_bg.set()
        deadline = time.monotonic() + 2.0
        reanchored = None
        while time.monotonic() < deadline:
            res_next = session.process_frame(make_textured_frame(180, 50))
            if res_next["tracking_mode"] == "ai_reanchor":
                reanchored = res_next
                break
            time.sleep(0.02)

        assert reanchored is not None
        assert reanchored["detections"][0]["spatial"]["horizontal_position"] in {"center", "right"}
    finally:
        release_bg.set()
        session.close()


def test_websocket_streams_moving_tracked_boxes():
    class SingleShotAgent:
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
                    "label": "printer",
                    "confidence": 0.92,
                    "bounding_box": {"x1": 40.0, "y1": 50.0, "x2": 100.0, "y2": 110.0},
                    "source": "grounding_dino",
                    "is_target_match": True,
                    "matched_target": "printer",
                }],
                "scene": {"total_objects": 1, "objects": ["printer"], "description": "Detected 1 printer."},
                "warnings": [],
            }

    def encode_jpg(frame: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(".jpg", frame)
        assert ok
        return buf.tobytes()

    fake_agent = SingleShotAgent()
    with TestClient(app) as client:
        app.state.agent = fake_agent
        with client.websocket_connect("/camera/ws?query=printer&profile=balanced") as ws:
            ws.send_bytes(encode_jpg(make_textured_frame(40, 50)))
            first = ws.receive_json()
            assert first["tracking_mode"] == "ai_detection"

            ws.send_bytes(encode_jpg(make_textured_frame(54, 56)))
            second = ws.receive_json()
            assert second["tracking_mode"] in {"optical_flow", "ai_reanchor"}
            assert second["found"] is True
            assert second["detections"][0]["spatial"]["center"]["x"] > 0.2


def test_forward_backward_check_filters_bad_points_and_drops_inconsistent_tracks(monkeypatch):
    from app.services import live_tracker as lt_module

    tracker = OpticalFlowBoxTracker(max_fb_error=2.0)
    gray0 = cv2.cvtColor(make_textured_frame(40, 40), cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(make_textured_frame(45, 45), cv2.COLOR_BGR2GRAY)
    tracker.seed_gray(
        gray0,
        [{
            "label": "box",
            "confidence": 0.9,
            "bounding_box": {"x1": 40.0, "y1": 40.0, "x2": 100.0, "y2": 100.0},
        }],
    )

    # Half the points shift cleanly by (+5, +5) and round-trip back; the other half
    # jump wildly by (+90, +90) and fail backward consistency.
    call_idx = 0

    def fake_lk_partial(prev_img, next_img, pts, win_next, **kwargs):
        nonlocal call_idx
        call_idx += 1
        out = pts.copy()
        n = len(pts)
        half = n // 2
        if call_idx % 2 == 1:
            # Forward pass
            out[:half, 0, :] += 5.0
            out[half:, 0, :] += 90.0
        else:
            # Backward pass: first half returns to origin; second half has huge FB error
            out[:half, 0, :] -= 5.0
            out[half:, 0, :] += 25.0
        status = np.ones((n, 1), dtype=np.uint8)
        err = np.zeros((n, 1), dtype=np.float32)
        return out, status, err

    monkeypatch.setattr(lt_module.cv2, "calcOpticalFlowPyrLK", fake_lk_partial)
    tracked = tracker.step_gray(gray1)
    assert len(tracked) == 1
    assert abs(tracked[0]["bounding_box"]["x1"] - 45.0) < 0.5
    assert abs(tracked[0]["bounding_box"]["y1"] - 45.0) < 0.5

    # Now simulate all points failing backward consistency (sudden blur/glare).
    def fake_lk_broken(prev_img, next_img, pts, win_next, **kwargs):
        out = pts.copy() + 10.0  # both forward and backward shift +10 -> 20px FB error
        status = np.ones((len(pts), 1), dtype=np.uint8)
        err = np.zeros((len(pts), 1), dtype=np.float32)
        return out, status, err

    monkeypatch.setattr(lt_module.cv2, "calcOpticalFlowPyrLK", fake_lk_broken)
    dropped = tracker.step_gray(gray1)
    assert dropped == []
    assert not tracker.has_tracks()


def test_tracker_expires_unanchored_tracks_by_frame_and_time_ttl():
    frame0 = make_textured_frame(40, 40)
    gray0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    det = [{
        "label": "laptop",
        "confidence": 0.9,
        "bounding_box": {"x1": 40.0, "y1": 40.0, "x2": 100.0, "y2": 100.0},
    }]

    # Frame-count TTL: survives frames 1 and 2, expires on frame 3.
    frame_tracker = OpticalFlowBoxTracker(max_unanchored_frames=2, max_unanchored_seconds=60.0)
    frame_tracker.seed_gray(gray0, det)
    assert len(frame_tracker.step_gray(gray0)) == 1
    assert len(frame_tracker.step_gray(gray0)) == 1
    assert frame_tracker.step_gray(gray0) == []

    # Time TTL: survives immediately, expires after TTL elapses.
    time_tracker = OpticalFlowBoxTracker(max_unanchored_frames=100, max_unanchored_seconds=0.05)
    time_tracker.seed_gray(gray0, det)
    assert len(time_tracker.step_gray(gray0)) == 1
    time.sleep(0.08)
    assert time_tracker.step_gray(gray0) == []


def test_live_open_mode_skips_florence_on_cpu_refresh_but_keeps_on_gpu(monkeypatch):
    from app.agents import vision_agent as va_module
    from app.agents.vision_agent import VisionAgent

    class SpyFlorence:
        def __init__(self):
            self.calls = 0

        def analyze(self, image_bgr):
            self.calls += 1
            return {
                "caption": "Room.",
                "candidates": ["desk"],
                "detections": [],
            }

    class SpyGrounding:
        def __init__(self):
            self.seen_labels = []

        def detect(self, image_pil, candidate_labels, box_threshold, text_threshold):
            self.seen_labels.append(list(candidate_labels))
            return [{
                "class_id": -1,
                "label": "laptop",
                "confidence": 0.8,
                "bounding_box": {"x1": 20.0, "y1": 20.0, "x2": 90.0, "y2": 90.0},
                "source": "grounding_dino",
                "localized": True,
            }]

    florence = SpyFlorence()
    grounding = SpyGrounding()
    agent = VisionAgent()
    agent._initialized = True
    agent.florence = florence
    agent.grounding = grounding

    image = np.zeros((160, 200, 3), dtype=np.uint8)

    # On CPU with live_fast=True: skips Florence-2 and preserves extra_candidates.
    monkeypatch.setattr(va_module, "describe_hardware", lambda *_a, **_kw: {"gpu_available": False})
    res_cpu = agent.process_image(image, profile="balanced", live_fast=True, extra_candidates=["coffee mug"])
    assert florence.calls == 0
    assert res_cpu["models_used"] == ["Grounding DINO"]
    assert "coffee mug" in grounding.seen_labels[-1]

    # On GPU with live_fast=True: keeps full Florence-2 + Grounding DINO.
    monkeypatch.setattr(va_module, "describe_hardware", lambda *_a, **_kw: {"gpu_available": True})
    res_gpu = agent.process_image(image, profile="balanced", live_fast=True)
    assert florence.calls == 1
    assert res_gpu["models_used"] == ["Florence-2", "Grounding DINO"]
