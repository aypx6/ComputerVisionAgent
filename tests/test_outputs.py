import numpy as np

from app.schemas.detection import Detection
from app.services.visualizer import draw_detections


def test_detection_allows_missing_confidence_for_models_without_scores():
    item = Detection(
        label="wooden table",
        description="A wooden table near the bed",
        confidence=None,
        bounding_box={"x1": 1, "y1": 2, "x2": 20, "y2": 30},
        source="florence2",
    )
    assert item.confidence is None


def test_visualizer_handles_missing_confidence():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    detections = [{
        "label": "wooden table",
        "confidence": None,
        "bounding_box": {"x1": 5, "y1": 5, "x2": 40, "y2": 40},
    }]
    output = draw_detections(image, detections)
    assert output.shape == image.shape
    assert np.any(output != image)
