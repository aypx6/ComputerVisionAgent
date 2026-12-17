"""Unit tests covering visual feature caching and RT-DETR hybrid routing."""

from __future__ import annotations

import numpy as np
from PIL import Image
import torch

from app.agents.vision_agent import VisionAgent
from app.config.settings import settings
from app.models.grounding_dino_engine import GroundingDinoEngine
from app.models.rtdetr_engine import RtDetrEngine


def test_grounding_dino_caches_visual_backbone_across_prompt_chunks():
    backbone_calls = 0
    processor_calls = 0
    tokenizer_calls = 0

    class FakeBackbone:
        def forward(self, pixel_values, pixel_mask=None):
            nonlocal backbone_calls
            backbone_calls += 1
            return (["feat_map"], ["pos_embed"])

    class FakeInnerModel:
        def __init__(self):
            self.backbone = FakeBackbone()

    class FakeGroundingModel:
        def __init__(self):
            self.model = FakeInnerModel()

        def __call__(self, pixel_values=None, input_ids=None, **kwargs):
            vf, pe = self.model.backbone.forward(pixel_values)
            pe.append("extra_level")
            assert len(pe) == 2
            return {"chunk_id": tokenizer_calls}

    class FakeTokenizer:
        def __call__(self, prompt, padding=True, truncation=True, return_tensors="pt"):
            nonlocal tokenizer_calls
            tokenizer_calls += 1
            return {"input_ids": torch.ones((1, 4), dtype=torch.long)}

    class FakeProcessor:
        def __init__(self):
            self.tokenizer = FakeTokenizer()

        def __call__(self, *, images, text, size=None, return_tensors="pt"):
            nonlocal processor_calls
            processor_calls += 1
            return {
                "pixel_values": torch.zeros((1, 3, 16, 16)),
                "pixel_mask": torch.ones((1, 16, 16), dtype=torch.long),
                "input_ids": torch.ones((1, 4), dtype=torch.long),
            }

        def post_process_grounded_object_detection(self, outputs, **kwargs):
            return [{
                "boxes": [torch.tensor([1.0, 2.0, 20.0, 30.0])],
                "scores": [torch.tensor(0.85)],
                "text_labels": ["item"],
            }]

    engine = GroundingDinoEngine.__new__(GroundingDinoEngine)
    engine.device = "cpu"
    engine.dtype = torch.float32
    engine.processor = FakeProcessor()
    engine.model = FakeGroundingModel()

    many_labels = [f"custom category label number {i:02d}" for i in range(45)]
    detections = engine.detect(Image.new("RGB", (320, 240)), many_labels, 0.3, 0.2)

    assert backbone_calls == 1
    assert processor_calls == 1
    assert tokenizer_calls >= 1
    assert len(detections) >= 2


def test_rtdetr_hybrid_routing_and_grounding_fallback(monkeypatch):
    class FakeRtDetr:
        def __init__(self):
            self.calls = 0

        def can_handle_targets(self, targets):
            return all(t in {"bottle", "chair"} for t in targets)

        def detect(self, image_pil, box_threshold, target_labels=None):
            self.calls += 1
            return [{
                "class_id": -1,
                "label": "bottle",
                "description": "RT-DETR detection: bottle",
                "confidence": 0.92,
                "bounding_box": {"x1": 15.0, "y1": 20.0, "x2": 65.0, "y2": 120.0},
                "source": "rt_detr",
                "localized": True,
            }]

    class FailIfCalledGrounding:
        def __init__(self):
            self.calls = 0

        def detect(self, *args, **kwargs):
            self.calls += 1
            return [{
                "class_id": -1,
                "label": "dented metal thermos",
                "description": "Open-vocabulary match",
                "confidence": 0.81,
                "bounding_box": {"x1": 10.0, "y1": 10.0, "x2": 80.0, "y2": 90.0},
                "source": "grounding_dino",
                "localized": True,
            }]

    probe = RtDetrEngine.__new__(RtDetrEngine)
    probe._normalized_vocab = {"bottle", "chair", "laptop"}
    assert probe.can_handle_targets(["bottle", "chair"]) is True
    assert probe.can_handle_targets(["dented metal thermos"]) is False

    rt = FakeRtDetr()
    gd = FailIfCalledGrounding()
    agent = VisionAgent()
    agent._initialized = True
    agent.rt_detr = rt
    agent.grounding = gd

    img = np.zeros((160, 200, 3), dtype=np.uint8)

    r1 = agent.process_image(img, query="bottle")
    assert r1["models_used"] == ["RT-DETR"]
    assert rt.calls == 1 and gd.calls == 0

    r2 = agent.process_image(img, live_fast=True)
    assert r2["models_used"] == ["RT-DETR"]
    assert rt.calls == 2 and gd.calls == 0

    r3 = agent.process_image(img, query="dented metal thermos")
    assert r3["models_used"] == ["Grounding DINO"]
    assert rt.calls == 2 and gd.calls == 1

    # If RT-DETR finds 0 targeted boxes, VisionAgent shifts seamlessly to Grounding DINO.
    assert settings.enable_rt_detr is True

    class EmptyRtDetr:
        def can_handle_targets(self, targets):
            return True

        def detect(self, image_pil, box_threshold, target_labels=None):
            return []

    class RescueGrounding:
        def detect(self, image_pil, labels, box_threshold, text_threshold):
            return [{
                "class_id": -1,
                "label": "bottle",
                "description": "Grounding DINO rescue",
                "confidence": 0.77,
                "bounding_box": {"x1": 20.0, "y1": 20.0, "x2": 90.0, "y2": 130.0},
                "source": "grounding_dino",
                "localized": True,
            }]

    agent.rt_detr = EmptyRtDetr()
    agent.grounding = RescueGrounding()
    rescued = agent.process_image(img, query="bottle")
    assert "RT-DETR" in rescued["models_used"]
    assert "Grounding DINO" in rescued["models_used"]
    assert len(rescued["detections"]) == 1
