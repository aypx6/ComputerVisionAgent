"""Tests for Phase 3 evaluation/timings/format and Phase 5 detection quality."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.agents.vision_agent import VisionAgent
from app.main import app
from app.scripts.evaluate import evaluate_run
from app.services.detection_merger import (
    chunk_prompts,
    deduplicate,
    filter_candidate_labels,
)


def make_jpeg_bytes(width: int = 200, height: int = 160) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), (40, 80, 120)).save(buf, format="JPEG")
    return buf.getvalue()


def test_cross_label_and_containment_deduplication():
    dets = [
        {
            "label": "printer",
            "confidence": 0.90,
            "bounding_box": {"x1": 10.0, "y1": 10.0, "x2": 110.0, "y2": 110.0},
        },
        {
            "label": "office printer",
            "confidence": 0.72,
            "bounding_box": {"x1": 12.0, "y1": 11.0, "x2": 109.0, "y2": 108.0},
        },
        {
            "label": "person",
            "confidence": 0.88,
            "bounding_box": {"x1": 150.0, "y1": 10.0, "x2": 250.0, "y2": 210.0},
        },
        {
            "label": "shirt",
            "confidence": 0.75,
            "bounding_box": {"x1": 160.0, "y1": 60.0, "x2": 240.0, "y2": 150.0},
        },
    ]
    result = deduplicate(dets, iou_threshold=0.65, cross_label_iou_threshold=0.85)
    labels = [d["label"] for d in result]
    assert labels == ["printer", "person", "shirt"]


def test_filter_candidate_labels_and_chunk_prompts():
    filtered = filter_candidate_labels(
        [
            "Printer",
            "a very long dense caption sentence describing the room",
            "desk",
            "printer",
        ],
        ["furniture", "electronic device"],
        max_words=5,
        max_candidates=4,
    )
    assert filtered == ["printer", "desk", "furniture", "electronic device"]

    many = [f"object category {i}" for i in range(25)]
    chunks = chunk_prompts(many, max_chars=100)
    assert len(chunks) > 1
    assert all(len(". ".join(c) + ".") <= 102 for c in chunks)


def test_profiles_differentiate_thresholds_and_record_timings_and_localized():
    recorded = []

    class ThresholdSpyGrounding:
        def detect(self, image_pil, candidate_labels, box_threshold, text_threshold):
            recorded.append((box_threshold, text_threshold, len(candidate_labels)))
            return [{
                "class_id": -1,
                "label": "printer",
                "confidence": 0.85,
                "bounding_box": {"x1": 10.0, "y1": 10.0, "x2": 100.0, "y2": 100.0},
                "source": "grounding_dino",
                "localized": True,
            }]

    class ProposalFlorence:
        def analyze(self, image_bgr):
            return {
                "caption": "An office desk.",
                "candidates": ["printer"],
                "detections": [{
                    "label": "desk",
                    "confidence": None,
                    "bounding_box": {"x1": 5.0, "y1": 5.0, "x2": 150.0, "y2": 150.0},
                    "source": "florence2",
                }],
            }

    agent = VisionAgent()
    agent._initialized = True
    agent.florence = ProposalFlorence()
    agent.grounding = ThresholdSpyGrounding()

    image = np.zeros((160, 200, 3), dtype=np.uint8)
    for prof in ("balanced", "comprehensive", "high_recall"):
        res = agent.process_image(image, profile=prof, image_format="PNG")
        assert res["image_info"]["format"] == "PNG"
        assert "total_ms" in res["timings_ms"]
        assert "florence_ms" in res["timings_ms"]
        assert "grounding_dino_ms" in res["timings_ms"]
        by_source = {d["source"]: d for d in res["detections"]}
        assert by_source["florence2"]["localized"] is False
        assert by_source["grounding_dino"]["localized"] is True

    bal_box, comp_box, hr_box = [r[0] for r in recorded]
    bal_txt, comp_txt, hr_txt = [r[1] for r in recorded]
    assert bal_box > comp_box > hr_box
    assert hr_txt < comp_txt <= bal_txt


def test_detect_endpoint_preserves_image_format_and_timings():
    class SpyGrounding:
        def detect(self, image_pil, candidate_labels, box_threshold, text_threshold):
            return [{
                "class_id": -1,
                "label": "printer",
                "confidence": 0.9,
                "bounding_box": {"x1": 10.0, "y1": 10.0, "x2": 90.0, "y2": 90.0},
                "source": "grounding_dino",
                "localized": True,
            }]

    agent = VisionAgent()
    agent._initialized = True
    agent.grounding = SpyGrounding()

    with TestClient(app) as client:
        app.state.agent = agent
        resp = client.post(
            "/detect",
            files={"file": ("photo.jpg", make_jpeg_bytes(), "image/jpeg")},
            data={"query": "printer"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["image_info"]["format"] == "JPEG"
        assert body["timings_ms"]["total_ms"] >= 0.0
        assert body["detections"][0]["localized"] is True


def test_evaluate_run_computes_accuracy_duplicates_and_separate_latency(tmp_path: Path):
    manifest_path = tmp_path / "manifest.json"
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    manifest_path.write_text(
        json.dumps({
            "images": [
                {
                    "file": "pos_1.jpg",
                    "role": "printer_candidate",
                    "boxes": [{"x1": 10, "y1": 10, "x2": 110, "y2": 110}],
                },
                {"file": "pos_2.jpg", "role": "printer_candidate"},
                {"file": "neg_1.jpg", "role": "distractor_candidate"},
                {"file": "neg_2.jpg", "role": "distractor_candidate"},
            ]
        }),
        encoding="utf-8",
    )

    # pos_1: TP + duplicate overlapping printer box
    (run_dir / "pos_1.json").write_text(
        json.dumps({
            "elapsed_seconds": 12.0,
            "result": {
                "timings_ms": {"grounding_dino_ms": 900.0, "total_ms": 1000.0},
                "detections": [
                    {"label": "printer", "confidence": 0.9, "bounding_box": {"x1": 10, "y1": 10, "x2": 110, "y2": 110}},
                    {"label": "printer", "confidence": 0.6, "bounding_box": {"x1": 12, "y1": 12, "x2": 108, "y2": 108}},
                ],
            },
        }),
        encoding="utf-8",
    )
    # pos_2: FN (missed)
    (run_dir / "pos_2.json").write_text(
        json.dumps({
            "elapsed_seconds": 2.0,
            "result": {"timings_ms": {"grounding_dino_ms": 400.0, "total_ms": 450.0}, "detections": []},
        }),
        encoding="utf-8",
    )
    # neg_1: FP (false positive printer on distractor)
    (run_dir / "neg_1.json").write_text(
        json.dumps({
            "elapsed_seconds": 2.4,
            "result": {
                "timings_ms": {"grounding_dino_ms": 500.0, "total_ms": 550.0},
                "detections": [
                    {"label": "printer", "confidence": 0.35, "bounding_box": {"x1": 20, "y1": 20, "x2": 80, "y2": 80}},
                ],
            },
        }),
        encoding="utf-8",
    )
    # neg_2: TN
    (run_dir / "neg_2.json").write_text(
        json.dumps({
            "elapsed_seconds": 1.8,
            "result": {"timings_ms": {"grounding_dino_ms": 380.0, "total_ms": 420.0}, "detections": []},
        }),
        encoding="utf-8",
    )

    report = evaluate_run(manifest_path, run_dir, target="printer")
    acc = report["accuracy"]
    assert acc["true_positives"] == 1
    assert acc["false_positives"] == 1
    assert acc["true_negatives"] == 1
    assert acc["false_negatives"] == 1
    assert acc["precision"] == 0.5
    assert acc["recall"] == 0.5
    assert acc["false_positive_rate"] == 0.5
    assert acc["duplicate_box_count"] == 1
    assert acc["missed_positives"] == ["pos_2.jpg"]
    assert acc["false_positive_images"] == ["neg_1.jpg"]

    assert report["box_accuracy_iou50"]["tp"] == 1
    assert report["box_accuracy_iou50"]["fp"] == 1
    assert report["box_accuracy_iou50"]["mean_iou"] == 1.0

    lat = report["latency"]
    assert lat["first_image_seconds"] == 12.0
    assert lat["warm_median_seconds"] == 2.0
    assert lat["stage_median_ms"]["grounding_dino_ms"] == 450.0

    # Multi-class evaluation across distinct dataset_label classes
    manifest_multi = tmp_path / "manifest_multi.json"
    manifest_multi.write_text(
        json.dumps({
            "images": [
                {"file": "pos_1.jpg", "dataset_label": "Printer"},
                {"file": "neg_1.jpg", "dataset_label": "Laptop"},
            ]
        }),
        encoding="utf-8",
    )
    multi_report = evaluate_run(manifest_multi, run_dir, all_classes=True)
    assert multi_report["mode"] == "all_classes"
    assert multi_report["per_class_recall"]["printer"]["recall"] == 1.0
    assert multi_report["per_class_recall"]["laptop"]["recall"] == 0.0


def test_grounding_dino_engine_caps_processor_size_without_upscaling():
    import torch
    from app.models.grounding_dino_engine import GroundingDinoEngine

    seen_sizes = []

    class FakeProcessor:
        def __call__(self, *, images, text, size=None, return_tensors="pt"):
            seen_sizes.append(size)
            return {"input_ids": torch.ones((1, 3), dtype=torch.long)}

        def post_process_grounded_object_detection(self, *args, **kwargs):
            return [{"boxes": [], "scores": [], "text_labels": []}]

    class FakeModel:
        def __call__(self, **inputs):
            return {}

    engine = GroundingDinoEngine.__new__(GroundingDinoEngine)
    engine.device = "cpu"
    engine.dtype = torch.float32
    engine.processor = FakeProcessor()
    engine.model = FakeModel()

    small_pil = Image.new("RGB", (480, 360))
    engine.detect(small_pil, ["bottle"], 0.3, 0.2)
    assert seen_sizes[-1] == {"shortest_edge": 360, "longest_edge": 480}
