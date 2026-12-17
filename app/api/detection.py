import inspect
import logging
from typing import Optional

import cv2
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from app.services.guardrails import acquire_inference_slot, get_agent
from app.config.settings import settings
from app.schemas.detection import VisionResponse, WarmupResponse
from app.services.device import describe_hardware
from app.services.image_preprocessor import decode_image_bytes
from app.services.targeting import parse_targets
from app.services.visualizer import draw_detections

logger = logging.getLogger("vision_agent.api")
router = APIRouter()
ALLOWED = {"image/jpeg", "image/png", "image/webp"}
VALID_PROFILES = {"balanced", "comprehensive", "high_recall"}


async def decode_uploaded_image(file):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, "Upload a JPEG, PNG, or WEBP image")
    raw = await file.read(settings.max_image_size + 1)
    if not raw:
        raise HTTPException(400, "Uploaded file is empty")
    if len(raw) > settings.max_image_size:
        raise HTTPException(413, "Image exceeds configured size limit")
    try:
        image, image_format = decode_image_bytes(raw, settings.max_image_pixels)
        logger.info("Decoded %s image: %s x %s", image_format, image.shape[1], image.shape[0])
        return image, image_format
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _resolve_targets(request: Request, query: Optional[str], targets: Optional[str]) -> list[str]:
    eff_query = query if query is not None else request.query_params.get("query")
    eff_targets = targets if targets is not None else request.query_params.get("targets")
    return parse_targets(query=eff_query, targets=eff_targets)


def _run_agent_image(
    agent,
    image,
    profile: str,
    parsed_targets: list[str],
    image_format: str,
    tiling: Optional[bool] = None,
    zoom_verify: Optional[bool] = None,
):
    kwargs = {}
    params = inspect.signature(agent.process_image).parameters
    accepts_kw = any(p.kind == p.VAR_KEYWORD for p in params.values())
    if parsed_targets and ("targets" in params or accepts_kw):
        kwargs["targets"] = parsed_targets
    if "image_format" in params or accepts_kw:
        kwargs["image_format"] = image_format
    if tiling is not None and ("tiling" in params or accepts_kw):
        kwargs["tiling"] = tiling
    if zoom_verify is not None and ("zoom_verify" in params or accepts_kw):
        kwargs["zoom_verify"] = zoom_verify
    return agent.process_image(image, profile, **kwargs)


async def run_guarded_agent_image(
    request: Request,
    agent,
    image,
    profile: str,
    parsed_targets: list[str],
    image_format: str,
    tiling: Optional[bool] = None,
    zoom_verify: Optional[bool] = None,
):
    """Run vision inference under the bounded concurrency gate."""
    async with acquire_inference_slot(request):
        return await run_in_threadpool(
            _run_agent_image,
            agent,
            image,
            profile,
            parsed_targets,
            image_format,
            tiling,
            zoom_verify,
        )


@router.post("/detect", response_model=VisionResponse)
async def detect_objects(
    request: Request,
    file: UploadFile = File(...),
    profile: str = Form("comprehensive"),
    query: Optional[str] = Form(None),
    targets: Optional[str] = Form(None),
    tiling: Optional[bool] = Form(None),
    agent=Depends(get_agent),
):
    if profile not in VALID_PROFILES:
        raise HTTPException(400, "profile must be balanced, comprehensive, or high_recall")
    try:
        parsed_targets = _resolve_targets(request, query, targets)
        image, image_format = await decode_uploaded_image(file)
        result = await run_guarded_agent_image(
            request,
            agent,
            image,
            profile,
            parsed_targets,
            image_format,
            tiling,
            None,
        )
        # Validate the agent output here so schema mismatches become readable API errors.
        return VisionResponse.model_validate(result)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Image detection request failed")
        raise HTTPException(
            status_code=502,
            detail=f"Vision inference failed ({type(exc).__name__}): {exc}",
        ) from exc
    finally:
        await file.close()


@router.post("/detect/annotated")
async def detect_annotated(
    request: Request,
    file: UploadFile = File(...),
    profile: str = Form("comprehensive"),
    query: Optional[str] = Form(None),
    targets: Optional[str] = Form(None),
    agent=Depends(get_agent),
):
    if profile not in VALID_PROFILES:
        raise HTTPException(400, "Invalid detection profile")
    try:
        parsed_targets = _resolve_targets(request, query, targets)
        image, image_format = await decode_uploaded_image(file)
        result = await run_guarded_agent_image(
            request, agent, image, profile, parsed_targets, image_format
        )
        annotated = await run_in_threadpool(
            draw_detections,
            image,
            result["detections"],
            result.get("targets") or parsed_targets or None,
        )
        ok, encoded = cv2.imencode(".jpg", annotated)
        if not ok:
            raise HTTPException(500, "Could not encode annotated image")
        return Response(encoded.tobytes(), media_type="image/jpeg")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Vision inference failed: {exc}") from exc
    finally:
        await file.close()


@router.post("/warmup", response_model=WarmupResponse)
async def warmup_models(agent=Depends(get_agent)):
    """Eagerly load configured model weights and compile kernels so initial requests avoid delay."""
    try:
        if hasattr(agent, "_warmup_dummy_pass"):
            await run_in_threadpool(agent._warmup_dummy_pass)
        elif hasattr(agent, "_load_models"):
            await run_in_threadpool(agent._load_models)
    except Exception as exc:
        logger.exception("Model warmup failed")
        raise HTTPException(
            status_code=502,
            detail=f"Model warmup failed ({type(exc).__name__}): {exc}",
        ) from exc

    hardware = describe_hardware(settings.device, settings.torch_dtype)
    models_loaded = bool(
        agent.has_loaded_models()
        if hasattr(agent, "has_loaded_models")
        else getattr(agent, "_initialized", False)
    )
    return WarmupResponse(
        success=True,
        agent_name=settings.agent_name,
        models_loaded=models_loaded,
        device=str(hardware["device"]),
        dtype=str(hardware["dtype"]),
    )
