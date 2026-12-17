"""Dynamic compute-device (CUDA GPU / Apple MPS / CPU) and dtype selection."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

logger = logging.getLogger("vision_agent.device")


@dataclass(frozen=True)
class RuntimeDevice:
    device: str
    dtype: Any
    dtype_name: str
    gpu_available: bool
    gpu_name: str | None = None
    vram_gb: float | None = None


def is_oom_error(exc: BaseException) -> bool:
    """Return True when an exception indicates GPU/accelerator out-of-memory."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "outofmemory" in name
        or "out of memory" in msg
        or "cudnn_status_alloc_failed" in msg
        or "cuda error: out of memory" in msg
    )


def _resolve_torch_dtype(torch_mod: Any, device: str, dtype_pref: str) -> tuple[Any, str]:
    pref = (dtype_pref or "auto").strip().lower()
    if pref == "float32":
        return torch_mod.float32, "float32"
    if pref == "float16":
        if device == "cpu":
            logger.warning("float16 requested on CPU; falling back to float32.")
            return torch_mod.float32, "float32"
        return torch_mod.float16, "float16"
    if pref == "bfloat16":
        return torch_mod.bfloat16, "bfloat16"

    # Auto mode: use half-precision on CUDA GPUs for faster inference and lower VRAM.
    if device == "cuda":
        is_bf16 = getattr(torch_mod.cuda, "is_bf16_supported", None)
        if callable(is_bf16) and is_bf16():
            return torch_mod.bfloat16, "bfloat16"
        return torch_mod.float16, "float16"

    return torch_mod.float32, "float32"


def resolve_runtime_device(
    device_preference: str = "auto",
    dtype_preference: str = "auto",
) -> RuntimeDevice:
    """Detect available GPU dynamically and return the target torch device and dtype."""
    import torch

    pref = (device_preference or "auto").strip().lower()
    cuda_ok = bool(torch.cuda.is_available())
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    mps_ok = bool(mps_backend is not None and mps_backend.is_available())

    if pref == "auto":
        if cuda_ok:
            device = "cuda"
        elif mps_ok:
            device = "mps"
        else:
            device = "cpu"
    elif pref.startswith("cuda"):
        if cuda_ok:
            device = pref
        else:
            logger.warning("DEVICE=%s requested but no CUDA GPU is available; using CPU.", pref)
            device = "cpu"
    elif pref == "mps":
        if mps_ok:
            device = "mps"
        else:
            logger.warning("DEVICE=mps requested but MPS is unavailable; using CPU.")
            device = "cpu"
    else:
        device = "cpu"

    gpu_name: str | None = None
    gpu_available = False
    vram_gb: float | None = None
    if device.startswith("cuda") and cuda_ok:
        gpu_available = True
        idx = 0 if ":" not in device else int(device.split(":", 1)[1])
        try:
            gpu_name = torch.cuda.get_device_name(idx)
        except Exception:
            gpu_name = "CUDA GPU"
        try:
            props = torch.cuda.get_device_properties(idx)
            total_mem = getattr(props, "total_memory", 0)
            if total_mem:
                vram_gb = round(float(total_mem) / (1024.0 ** 3), 2)
        except Exception:
            vram_gb = None
        cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
        if cudnn is not None:
            cudnn.benchmark = True
    elif device == "mps" and mps_ok:
        gpu_available = True
        gpu_name = "Apple MPS GPU"

    dtype, dtype_name = _resolve_torch_dtype(torch, device, dtype_preference)
    return RuntimeDevice(
        device=device,
        dtype=dtype,
        dtype_name=dtype_name,
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
    )


def describe_hardware(
    device_preference: str = "auto",
    dtype_preference: str = "auto",
) -> dict[str, Any]:
    """Return JSON-safe hardware status and auto-tuned batch/resolution recommendations."""
    try:
        runtime = resolve_runtime_device(device_preference, dtype_preference)
        if runtime.gpu_available:
            if runtime.vram_gb is not None and runtime.vram_gb >= 20.0:
                rec_batch, rec_side = 8, 800
            elif runtime.vram_gb is not None and runtime.vram_gb < 10.0:
                rec_batch, rec_side = 2, 576
            else:
                rec_batch, rec_side = 4, 640
        else:
            rec_batch, rec_side = 2, 512
        return {
            "device": runtime.device,
            "dtype": runtime.dtype_name,
            "gpu_available": runtime.gpu_available,
            "gpu_name": runtime.gpu_name,
            "vram_gb": runtime.vram_gb,
            "recommended_batch_size": rec_batch,
            "recommended_max_side": rec_side,
        }
    except Exception as exc:
        return {
            "device": "cpu",
            "dtype": "float32",
            "gpu_available": False,
            "gpu_name": None,
            "vram_gb": None,
            "recommended_batch_size": 2,
            "recommended_max_side": 512,
            "error": str(exc),
        }


def maybe_compile_model(model: Any, device: str, enabled: bool = False) -> Any:
    """Apply torch.compile on CUDA when opted in, falling back safely if unsupported."""
    if not enabled or not str(device).startswith("cuda"):
        return model
    try:
        import torch
        compile_fn = getattr(torch, "compile", None)
        if callable(compile_fn):
            return compile_fn(model, mode="reduce-overhead")
    except Exception as exc:
        logger.warning("torch.compile unavailable or failed; using eager mode: %s", exc)
    return model
