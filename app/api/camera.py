import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from app.api.dependencies import get_agent
from app.config.settings import settings
from app.services.guardrails import WebSocketStreamLimiter
from app.services.image_preprocessor import decode_image_bytes
from app.services.live_tracker import LiveStreamSession
from app.services.targeting import parse_targets

logger = logging.getLogger("vision_agent.camera")
router = APIRouter()
VALID_PROFILES = {"balanced", "comprehensive", "high_recall"}


def _get_ws_limiter(websocket: WebSocket) -> WebSocketStreamLimiter:
    desired = max(1, int(settings.max_concurrent_ws_streams))
    limiter = getattr(websocket.app.state, "ws_limiter", None)
    if limiter is None or (limiter.max_streams != desired and limiter.active_streams == 0):
        limiter = WebSocketStreamLimiter(desired)
        websocket.app.state.ws_limiter = limiter
    return limiter


@router.websocket("/camera/ws")
async def camera_stream(websocket: WebSocket):
    ws_limiter = _get_ws_limiter(websocket)
    if not ws_limiter.try_acquire():
        await websocket.close(code=1008, reason="Too many active camera streams")
        return
    await websocket.accept()
    agent = get_agent(websocket)

    active_targets = parse_targets(
        query=websocket.query_params.get("query"),
        targets=websocket.query_params.get("targets"),
    )
    active_profile = websocket.query_params.get("profile", "comprehensive")
    if active_profile not in VALID_PROFILES:
        active_profile = "comprehensive"
    tracking_param = websocket.query_params.get("tracking", "true").strip().lower()
    enable_tracking = tracking_param not in {"0", "false", "no", "off"}

    session = LiveStreamSession(
        agent,
        profile=active_profile,
        targets=active_targets,
        enable_tracking=enable_tracking,
    )

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            text_payload = message.get("text")
            if text_payload is not None:
                try:
                    parsed = json.loads(text_payload)
                except json.JSONDecodeError:
                    parsed = {"query": text_payload}

                if not isinstance(parsed, dict):
                    await websocket.send_json({
                        "type": "error",
                        "success": False,
                        "error": "Control message must be a JSON object or query string.",
                    })
                    continue

                if parsed.get("action") == "memory":
                    await websocket.send_json({
                        "type": "memory",
                        "success": True,
                        "items": session.get_scene_memory(),
                    })
                    continue

                if "profile" in parsed:
                    requested_profile = str(parsed["profile"])
                    if requested_profile not in VALID_PROFILES:
                        await websocket.send_json({
                            "type": "error",
                            "success": False,
                            "error": "profile must be balanced, comprehensive, or high_recall",
                        })
                        continue
                    active_profile = requested_profile

                targets_provided = "query" in parsed or "targets" in parsed
                if targets_provided:
                    active_targets = parse_targets(
                        query=parsed.get("query"),
                        targets=parsed.get("targets"),
                    )

                session.update_config(
                    profile=active_profile,
                    targets=active_targets,
                    targets_provided=targets_provided,
                )

                await websocket.send_json({
                    "type": "config",
                    "success": True,
                    "targets": active_targets,
                    "profile": active_profile,
                    "tracking": enable_tracking,
                })
                continue

            frame_bytes = message.get("bytes")
            if frame_bytes is None:
                continue
            if not frame_bytes or len(frame_bytes) > settings.max_image_size:
                await websocket.send_json({
                    "success": False,
                    "error": "Frame exceeds configured size limit",
                })
                continue

            try:
                frame, _ = await run_in_threadpool(
                    decode_image_bytes, frame_bytes, settings.max_image_pixels
                )
            except ValueError as exc:
                await websocket.send_json({
                    "success": False,
                    "error": str(exc) or "Invalid image frame",
                })
                continue

            result = await run_in_threadpool(session.process_frame, frame)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        logger.info("Camera WebSocket client disconnected")
    finally:
        session.close()
        ws_limiter.release()
