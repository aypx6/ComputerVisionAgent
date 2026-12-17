"""Tests for query-guided targeting, spatial indicators, REST API, and WebSocket stream."""

from io import BytesIO

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.agents.vision_agent import VisionAgent
from app.main import app
from app.services.targeting import compute_spatial_indicator, parse_targets
from app.services.visualizer import draw_detections


def make_jpeg_bytes(width: int = 300, height: int = 200) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), (30, 60, 90)).save(buf, format="JPEG")
    return buf.getvalue()


class RecordingFlorence:
    def __init__(self, detections=None):
        self.calls = 0
        self._detections = detections or []

    def analyze(self, image_bgr):
        self.calls += 1
        return {
            "caption": "An office room.",
            "candidates": ["desk", "printer"],
            "detections": list(self._detections),
        }


class RecordingGrounding:
    def __init__(self, detections=None):
        self.calls = 0
        self.last_labels = None
        self._detections = detections if detections is not None else []

    def detect(self, image_pil, candidate_labels, box_threshold, text_threshold):
        self.calls += 1
        self.last_labels = list(candidate_labels)
        return [dict(item) for item in self._detections]


def make_agent(florence=None, grounding=None) -> VisionAgent:
    agent = VisionAgent()
    agent._initialized = True
    agent.florence = florence
    agent.grounding = grounding
    return agent


def test_parse_targets_supports_query_json_and_lists():
    assert parse_targets(query="map on a wall") == ["map on a wall"]
    assert parse_targets(query="map on a wall, printer; Printer") == [
        "map on a wall",
        "printer",
    ]
    assert parse_targets(targets='["map on a wall", "printer"]') == [
        "map on a wall",
        "printer",
    ]
    assert parse_targets(query="Please point toward the bottle and red coffee mug") == [
        "bottle",
        "red coffee mug",
    ]
    assert parse_targets(query="Find my laptop, keys, and phone in this image.") == [
        "laptop",
        "keys",
        "phone",
    ]
    assert parse_targets(query="bottle\nchair\nperson") == [
        "bottle",
        "chair",
        "person",
    ]
    assert parse_targets(query="chair", targets=["printer", "Chair"]) == [
        "printer",
        "Chair",
    ]


def test_compute_spatial_indicator_zones_and_normalized_coords():
    top_left = compute_spatial_indicator(
        {"x1": 0, "y1": 0, "x2": 100, "y2": 50},
        image_width=400,
        image_height=200,
    )
    assert top_left["normalized_box"] == {"x1": 0.0, "y1": 0.0, "x2": 0.25, "y2": 0.25}
    assert top_left["center"] == {"x": 0.125, "y": 0.125}
    assert top_left["horizontal_position"] == "left"
    assert top_left["vertical_position"] == "top"
    assert top_left["direction"] == "top-left"
    assert top_left["area_ratio"] == 0.0625

    center = compute_spatial_indicator(
        {"x1": 150, "y1": 75, "x2": 250, "y2": 125},
        image_width=400,
        image_height=200,
    )
    assert center["direction"] == "center"


def test_targeted_mode_passes_prompts_directly_to_grounding_dino_and_skips_florence():
    florence = RecordingFlorence()
    grounding = RecordingGrounding([
        {
            "class_id": -1,
            "label": "map on a wall",
            "description": "Open-vocabulary match: map on a wall",
            "confidence": 0.85,
            "bounding_box": {"x1": 210, "y1": 20, "x2": 290, "y2": 90},
            "source": "grounding_dino",
        }
    ])
    agent = make_agent(florence=florence, grounding=grounding)
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    result = agent.process_image(image, targets=["map on a wall", "printer"])

    assert florence.calls == 0
    assert grounding.calls == 1
    assert grounding.last_labels == ["map on a wall", "printer"]
    assert result["models_used"] == ["Grounding DINO"]
    assert result["targets"] == ["map on a wall", "printer"]
    assert result["found"] is True

    det = result["detections"][0]
    assert det["is_target_match"] is True
    assert det["matched_target"] == "map on a wall"
    assert det["spatial"]["horizontal_position"] == "right"
    assert det["spatial"]["vertical_position"] == "top"
    assert det["spatial"]["direction"] == "top-right"

    by_target = {item["target"]: item for item in result["target_results"]}
    assert by_target["map on a wall"]["found"] is True
    assert by_target["map on a wall"]["count"] == 1
    assert by_target["printer"]["found"] is False
    assert by_target["printer"]["count"] == 0


def test_targeted_mode_reports_not_found_when_no_detections():
    grounding = RecordingGrounding([])
    agent = make_agent(florence=RecordingFlorence(), grounding=grounding)
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    result = agent.process_image(image, query="printer")

    assert result["found"] is False
    assert result["targets"] == ["printer"]
    assert result["detections"] == []
    assert result["target_results"] == [{
        "target": "printer",
        "found": False,
        "count": 0,
        "best_confidence": None,
        "best_bounding_box": None,
        "best_spatial": None,
    }]
    assert any("printer" in w for w in result["warnings"])


def test_targeted_mode_falls_back_to_florence_when_grounding_disabled():
    florence = RecordingFlorence([
        {
            "label": "printer",
            "description": "printer",
            "confidence": None,
            "bounding_box": {"x1": 100, "y1": 60, "x2": 200, "y2": 140},
            "source": "florence2",
        },
        {
            "label": "chair",
            "description": "chair",
            "confidence": None,
            "bounding_box": {"x1": 10, "y1": 10, "x2": 50, "y2": 50},
            "source": "florence2",
        },
    ])
    agent = make_agent(florence=florence, grounding=None)
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    result = agent.process_image(image, query="printer")

    assert florence.calls == 1
    assert result["found"] is True
    assert [d["label"] for d in result["detections"]] == ["printer"]
    assert result["detections"][0]["spatial"]["direction"] == "center"


def test_rest_detect_and_annotated_accept_targets_and_query():
    grounding = RecordingGrounding([
        {
            "class_id": -1,
            "label": "printer",
            "description": "Open-vocabulary match: printer",
            "confidence": 0.91,
            "bounding_box": {"x1": 100, "y1": 50, "x2": 200, "y2": 150},
            "source": "grounding_dino",
        }
    ])
    fake_agent = make_agent(florence=RecordingFlorence(), grounding=grounding)

    with TestClient(app) as client:
        app.state.agent = fake_agent

        resp = client.post(
            "/detect",
            files={"file": ("room.jpg", make_jpeg_bytes(), "image/jpeg")},
            data={"profile": "balanced", "targets": '["printer", "map on a wall"]'},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["targets"] == ["printer", "map on a wall"]
        assert body["found"] is True
        assert body["detections"][0]["spatial"]["direction"] == "center"
        assert grounding.last_labels == ["printer", "map on a wall"]

        # Query-param style also works for /detect/annotated
        ann = client.post(
            "/detect/annotated?query=printer",
            files={"file": ("room.jpg", make_jpeg_bytes(), "image/jpeg")},
        )
        assert ann.status_code == 200
        assert ann.headers["content-type"] == "image/jpeg"
        decoded = cv2.imdecode(np.frombuffer(ann.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape == (200, 300, 3)


def test_websocket_camera_supports_initial_and_dynamic_targets():
    grounding = RecordingGrounding([
        {
            "class_id": -1,
            "label": "map on a wall",
            "description": "Open-vocabulary match: map on a wall",
            "confidence": 0.78,
            "bounding_box": {"x1": 10, "y1": 20, "x2": 90, "y2": 90},
            "source": "grounding_dino",
        }
    ])
    florence = RecordingFlorence()
    fake_agent = make_agent(florence=florence, grounding=grounding)
    frame_bytes = make_jpeg_bytes()

    with TestClient(app) as client:
        app.state.agent = fake_agent
        with client.websocket_connect("/camera/ws?query=printer") as ws:
            ws.send_bytes(frame_bytes)
            first = ws.receive_json()
            assert first["targets"] == ["printer"]
            assert grounding.last_labels == ["printer"]
            assert first["found"] is False

            ws.send_json({"targets": ["map on a wall", "printer"], "profile": "balanced"})
            ack = ws.receive_json()
            assert ack["type"] == "config"
            assert ack["targets"] == ["map on a wall", "printer"]
            assert ack["profile"] == "balanced"

            ws.send_bytes(frame_bytes)
            second = ws.receive_json()
            assert second["targets"] == ["map on a wall", "printer"]
            assert second["found"] is True
            assert second["detections"][0]["spatial"]["direction"] == "top-left"

            # Clear targets to return to open-vocabulary discovery mode
            ws.send_json({"targets": []})
            cleared = ws.receive_json()
            assert cleared["targets"] == []
            ws.send_bytes(frame_bytes)
            third = ws.receive_json()
            assert third["targets"] == []
            assert third["found"] is None
            assert florence.calls == 1


def test_visualizer_renders_target_overlay_and_not_found_banner():
    blank = np.zeros((160, 240, 3), dtype=np.uint8)
    highlighted = draw_detections(
        blank,
        [{
            "label": "printer",
            "confidence": 0.88,
            "bounding_box": {"x1": 40, "y1": 30, "x2": 140, "y2": 120},
            "is_target_match": True,
            "spatial": {"direction": "center"},
        }],
        targets=["printer"],
    )
    assert highlighted.shape == blank.shape
    assert np.any(highlighted != blank)

    not_found_img = draw_detections(blank, [], targets=["map on a wall"])
    assert not_found_img.shape == blank.shape
    assert np.any(not_found_img != blank)
