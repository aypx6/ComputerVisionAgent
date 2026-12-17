import numpy as np
from PIL import Image

from app.agents.vision_agent import VisionAgent
from app.config.settings import settings
from app.services.confidence_calibration import (
    calibrate_confidence,
    calibrate_detections,
    fit_temperature_scaling,
)
from app.services.detection_merger import deduplicate
from app.services.live_tracker import LiveStreamSession, _BoxKalmanFilter


def test_wbf_fuses_overlapping_boxes_by_confidence():
    dets = [
        {
            "label": "printer",
            "confidence": 0.90,
            "bounding_box": {"x1": 100.0, "y1": 100.0, "x2": 200.0, "y2": 200.0},
            "source": "grounding_dino",
        },
        {
            "label": "printer",
            "confidence": 0.30,
            "bounding_box": {"x1": 108.0, "y1": 108.0, "x2": 208.0, "y2": 208.0},
            "source": "grounding_dino",
        },
    ]
    merged = deduplicate(dets, iou_threshold=0.50)
    assert len(merged) == 1
    b = merged[0]["bounding_box"]
    # Weighted average: 0.90 * 100 + 0.30 * 108 = 102.0 (NOT hard-NMS 100.0)
    assert abs(b["x1"] - 102.0) < 0.05
    assert abs(b["x2"] - 202.0) < 0.05
    assert merged[0]["confidence"] == 0.90


def test_horizontal_flip_tta_mirrors_and_fuses_predictions():
    class MirrorAwareGrounding:
        def __init__(self):
            self.widths = []

        def detect(self, image_pil, candidate_labels, box_threshold, text_threshold):
            w = float(image_pil.width)
            self.widths.append(w)
            # First call: original image (object on left-center 40..120)
            if len(self.widths) == 1:
                return [{
                    "class_id": -1,
                    "label": "bottle",
                    "confidence": 0.80,
                    "bounding_box": {"x1": 40.0, "y1": 20.0, "x2": 120.0, "y2": 140.0},
                    "source": "grounding_dino",
                    "localized": True,
                }]
            # Flipped image: x in [w-122, w-42] mirrors back to [42, 122] -> fuses via WBF!
            return [{
                "class_id": -1,
                "label": "bottle",
                "confidence": 0.80,
                "bounding_box": {"x1": w - 122.0, "y1": 20.0, "x2": w - 42.0, "y2": 140.0},
                "source": "grounding_dino",
                "localized": True,
            }]

    agent = VisionAgent()
    agent._initialized = True
    agent.grounding = MirrorAwareGrounding()
    img = np.zeros((180, 240, 3), dtype=np.uint8)
    res = agent.process_image(img, targets=["bottle"], tta=True, zoom_verify=False)
    assert "Horizontal-Flip TTA" in res["models_used"]
    assert "tta_ms" in res["timings_ms"]
    assert len(res["detections"]) == 1
    assert abs(res["detections"][0]["bounding_box"]["x1"] - 41.0) < 0.1
    assert abs(res["detections"][0]["bounding_box"]["x2"] - 121.0) < 0.1


def test_kalman_filter_acquires_step_and_smooths_jitter():
    kf = _BoxKalmanFilter({"x1": 100.0, "y1": 100.0, "x2": 160.0, "y2": 160.0})
    step1 = kf.update({"x1": 105.0, "y1": 100.0, "x2": 165.0, "y2": 160.0})
    assert abs(step1["x1"] - 105.0) < 0.5
    for i in range(2, 6):
        kf.update({
            "x1": 100.0 + 5.0 * i,
            "y1": 100.0,
            "x2": 160.0 + 5.0 * i,
            "y2": 160.0,
        })
    # Velocity vx should converge near +5 px/frame.
    assert abs(float(kf.x[4]) - 5.0) < 1.0


def test_confirmation_hysteresis_suppresses_weak_single_frame_noise(monkeypatch):
    monkeypatch.setattr(settings, "live_confirm_hits", 2)
    monkeypatch.setattr(settings, "live_confirm_min_conf", 0.55)

    class DummyAgent:
        def process_image(self, frame_bgr, profile="comprehensive", **kwargs):
            return {"success": True, "detections": [], "models_used": ["Grounding DINO"], "warnings": []}

    session = LiveStreamSession(DummyAgent())
    try:
        noisy_det = [{
            "label": "phantom shadow",
            "confidence": 0.28,
            "bounding_box": {"x1": 20.0, "y1": 20.0, "x2": 70.0, "y2": 70.0},
            "source": "grounding_dino",
        }]
        first_pass = session._apply_confirmation_hysteresis(noisy_det, targets=[])
        assert first_pass == []

        second_pass = session._apply_confirmation_hysteresis(noisy_det, targets=[])
        assert len(second_pass) == 1
        assert second_pass[0]["track_hits"] == 2

        strong_det = [{
            "label": "cup",
            "confidence": 0.85,
            "bounding_box": {"x1": 100.0, "y1": 100.0, "x2": 150.0, "y2": 150.0},
            "source": "grounding_dino",
        }]
        strong_pass = session._apply_confirmation_hysteresis(strong_det, targets=[])
        assert len(strong_pass) == 1
    finally:
        session.close()


def test_confidence_calibration_temperature_fitting():
    assert calibrate_confidence(0.73, 1.0) == 0.73
    softened = calibrate_confidence(0.95, 2.0)
    assert softened is not None and 0.5 < softened < 0.95

    dets = [{"label": "cup", "confidence": 0.90, "source": "grounding_dino"}]
    calibrate_detections(dets, {"grounding_dino": 2.0})
    assert dets[0]["raw_confidence"] == 0.90
    assert 0.5 < dets[0]["confidence"] < 0.90

    samples = [(0.95, 1)] * 6 + [(0.95, 0)] * 6
    fitted = fit_temperature_scaling(samples)
    assert fitted["temperature"] > 1.0
    assert fitted["nll_after"] < fitted["nll_before"]
