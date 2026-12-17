import numpy as np
from app.services.image_preprocessor import prepare_for_inference, map_detections_to_original


def test_large_image_resizes_proportionally():
    prepared = prepare_for_inference(np.zeros((1200, 2400, 3), dtype=np.uint8), max_side=1200)
    assert (prepared.inference_width, prepared.inference_height) == (1200, 600)


def test_boxes_map_to_original_coordinates():
    prepared = prepare_for_inference(np.zeros((1000, 2000, 3), dtype=np.uint8), max_side=1000)
    items = [{"label": "chair", "bounding_box": {"x1": 100, "y1": 50, "x2": 300, "y2": 250}}]
    result = map_detections_to_original(items, prepared)[0]
    assert result["bounding_box"] == {"x1": 200.0, "y1": 100.0, "x2": 600.0, "y2": 500.0}


def test_small_image_is_not_upscaled():
    prepared = prepare_for_inference(np.zeros((300, 500, 3), dtype=np.uint8), max_side=1280)
    assert (prepared.inference_width, prepared.inference_height) == (500, 300)
