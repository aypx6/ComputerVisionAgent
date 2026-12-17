"""Tests for dynamic GPU/CPU device selection and /models/status hardware reporting."""

import torch
from fastapi.testclient import TestClient

from app.main import app
from app.services.device import resolve_runtime_device


def test_resolve_runtime_device_prefers_cuda_and_half_precision(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA Test RTX")

    runtime = resolve_runtime_device("auto", "auto")
    assert runtime.device == "cuda"
    assert runtime.dtype == torch.float16
    assert runtime.dtype_name == "float16"
    assert runtime.gpu_available is True
    assert runtime.gpu_name == "NVIDIA Test RTX"


def test_resolve_runtime_device_prefers_bfloat16_when_cuda_supports_it(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA Ada GPU")

    runtime = resolve_runtime_device("auto", "auto")
    assert runtime.device == "cuda"
    assert runtime.dtype == torch.bfloat16
    assert runtime.dtype_name == "bfloat16"


def test_resolve_runtime_device_falls_back_to_cpu_when_no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    runtime = resolve_runtime_device("auto", "auto")
    assert runtime.device == "cpu"
    assert runtime.dtype == torch.float32
    assert runtime.gpu_available is False
    assert runtime.gpu_name is None

    # Even if cuda or float16 is explicitly requested without a GPU, stay safe on CPU.
    forced = resolve_runtime_device("cuda", "float16")
    assert forced.device == "cpu"
    assert forced.dtype == torch.float32


def test_resolve_runtime_device_allows_explicit_cpu_even_when_gpu_exists(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    runtime = resolve_runtime_device("cpu", "auto")
    assert runtime.device == "cpu"
    assert runtime.dtype == torch.float32
    assert runtime.gpu_available is False


def test_models_status_exposes_runtime_hardware(monkeypatch):
    monkeypatch.setattr(
        "app.main.describe_hardware",
        lambda *_args, **_kwargs: {
            "device": "cuda",
            "dtype": "float16",
            "gpu_available": True,
            "gpu_name": "NVIDIA Demo GPU",
        },
    )
    with TestClient(app) as client:
        resp = client.get("/models/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["device"] == "cuda"
        assert body["dtype"] == "float16"
        assert body["gpu_available"] is True
        assert body["gpu_name"] == "NVIDIA Demo GPU"
        assert body["inference_max_side"] == 640
        assert body["max_candidates"] == 25
        assert body["florence_tasks"] == "od"
