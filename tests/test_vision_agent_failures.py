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
