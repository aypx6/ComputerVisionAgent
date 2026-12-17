"""Failure-handling and concurrency tests for VisionAgent.

Heavy model engines are replaced with lightweight fakes; these tests verify
orchestration behaviour only, not model accuracy.
"""
import threading
import time

import numpy as np
import pytest

from app.agents import vision_agent as agent_module
from app.agents.vision_agent import VisionAgent
from app.config.settings import settings

IMAGE = np.zeros((200, 300, 3), dtype=np.uint8)


class RaisingFlorence:
    def analyze(self, image):
        raise RuntimeError("florence exploded")


class RaisingGrounding:
    def detect(self, *args, **kwargs):
        raise RuntimeError("grounding exploded")


class WorkingGrounding:
    def detect(self, image_pil, labels, box_threshold, text_threshold):
        return [{
            "class_id": -1, "label": "chair", "description": "chair",
            "confidence": 0.7, "source": "grounding_dino",
            "bounding_box": {"x1": 10, "y1": 10, "x2": 100, "y2": 100},
        }]


def make_agent(florence=None, grounding=None) -> VisionAgent:
    agent = VisionAgent()
    agent._initialized = True  # skip real model loading
    agent.florence = florence
    agent.grounding = grounding
    return agent


def test_all_models_failing_raises_instead_of_empty_success():
    agent = make_agent(RaisingFlorence(), RaisingGrounding())
    with pytest.raises(RuntimeError, match="All enabled models failed"):
        agent._process_local(IMAGE)


def test_one_model_failing_still_returns_result_with_warning():
    agent = make_agent(RaisingFlorence(), WorkingGrounding())
    result = agent._process_local(IMAGE)
    assert result["success"] is True
    assert result["models_used"] == ["Grounding DINO"]
    assert any("Florence-2 failed" in w for w in result["warnings"])
    assert len(result["detections"]) == 1


def test_process_image_propagates_all_models_failure():
    agent = make_agent(RaisingFlorence(), RaisingGrounding())
    with pytest.raises(RuntimeError, match="All enabled models failed"):
        agent.process_image(IMAGE)


def test_concurrent_first_requests_load_models_once(monkeypatch):
    load_count = 0

    class SlowFlorence:
        def __init__(self, model_id):
            nonlocal load_count
            load_count += 1
            time.sleep(0.2)  # widen the race window

    monkeypatch.setattr(agent_module, "FlorenceEngine", SlowFlorence)
    monkeypatch.setattr(settings, "enable_florence", True)
    monkeypatch.setattr(settings, "enable_grounding_dino", False)
    monkeypatch.setattr(settings, "enable_rt_detr", False)

    agent = VisionAgent()
    threads = [threading.Thread(target=agent._load_models) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert load_count == 1


def test_on_demand_lazy_loading_only_loads_needed_engine(monkeypatch):
    counts = {"florence": 0, "grounding": 0, "rtdetr": 0}

    class SpyFlorence:
        def __init__(self, model_id):
            counts["florence"] += 1

        def analyze(self, *args, **kwargs):
            return {"detections": [], "caption": "", "candidates": []}

    class SpyGrounding:
        def __init__(self, model_id):
            counts["grounding"] += 1

        def detect(self, image_pil, labels, box_threshold=0.25, text_threshold=0.2):
            return [{
                "label": "dented metal thermos",
                "confidence": 0.9,
                "bounding_box": {"x1": 1.0, "y1": 1.0, "x2": 20.0, "y2": 20.0},
                "source": "Grounding DINO",
            }]

    class SpyRtDetr:
        def __init__(self, model_id):
            counts["rtdetr"] += 1

        def can_handle_targets(self, targets):
            return not targets

        def detect(self, image_pil, score_threshold=0.35, target_labels=None):
            return [{
                "label": "cup",
                "confidence": 0.92,
                "bounding_box": {"x1": 2.0, "y1": 2.0, "x2": 18.0, "y2": 18.0},
                "source": "RT-DETR",
            }]

    monkeypatch.setattr(agent_module, "FlorenceEngine", SpyFlorence)
    monkeypatch.setattr(agent_module, "GroundingDinoEngine", SpyGrounding)
    monkeypatch.setattr(agent_module, "RtDetrEngine", SpyRtDetr)
    monkeypatch.setattr(agent_module, "describe_hardware", lambda *_args, **_kwargs: {"gpu_available": False, "device": "cpu"})
    monkeypatch.setattr(settings, "enable_florence", True)
    monkeypatch.setattr(settings, "enable_grounding_dino", True)
    monkeypatch.setattr(settings, "enable_rt_detr", True)

    agent = VisionAgent()
    assert agent.has_loaded_models() is False

    res_balanced = agent.process_image(IMAGE, profile="balanced")
    assert counts == {"florence": 0, "grounding": 0, "rtdetr": 1}
    assert agent.has_loaded_models() is True
    assert agent._initialized is False
    assert res_balanced["detections"][0]["label"] == "cup"

    res_query = agent.process_image(IMAGE, query="dented metal thermos")
    assert counts == {"florence": 0, "grounding": 1, "rtdetr": 1}
    assert res_query["detections"][0]["label"] == "dented metal thermos"

