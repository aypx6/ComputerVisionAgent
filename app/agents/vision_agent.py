from contextlib import contextmanager
import logging
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.config.settings import settings
from app.models.florence_engine import FlorenceEngine
from app.models.grounding_dino_engine import GroundingDinoEngine
from app.models.rtdetr_engine import RtDetrEngine
from app.services.confidence_calibration import (
    apply_class_thresholds,
    calibrate_detections,
    parse_class_thresholds,
)
from app.services.detection_merger import deduplicate, filter_candidate_labels
from app.services.device import describe_hardware, is_oom_error
from app.services.image_preprocessor import (
    extract_padded_crop,
    generate_overlapping_tiles,
    map_detections_to_original,
    prepare_for_inference,
)
from app.services.targeting import (
    annotate_spatial_and_targets,
    match_target_label,
    parse_targets,
    summarize_scene,
)

logger = logging.getLogger("vision_agent.agent")

_LIVE_BROAD_CANDIDATES = [
    "person", "chair", "table", "couch", "bed",
    "laptop", "monitor", "phone", "bottle", "cup",
    "book", "bag", "door", "window", "lamp",
]

_BROAD_CANDIDATES = [
    "furniture", "household object", "electronic device", "appliance",
    "container", "tool", "plant", "flower", "animal", "vehicle",
    "food", "fruit", "vegetable", "clothing", "shoe", "bag",
    "book", "toy", "kitchenware", "lighting fixture", "decoration",
    "coin", "banknote", "document", "sports equipment", "accessory",
    "musical instrument", "building component", "artwork",
]


class VisionAgent:
    """Open-vocabulary object detection agent for static images and live camera frames."""

    def __init__(self):
        self.florence = self.grounding = self.rt_detr = None
        self._initialized = False
        # Concurrent first requests must not load the models twice.
        self._load_lock = threading.Lock()
        # Serialize CPU calls to prevent RAM/thread thrashing; allow bounded concurrency on GPU.
        self._inference_lock = threading.Lock()
        self._gpu_semaphore = threading.BoundedSemaphore(max(1, int(settings.max_concurrent_inferences)))

    @contextmanager
    def _compute_slot(self, gpu_available: bool):
        if gpu_available:
            sem = getattr(self, "_gpu_semaphore", None)
            if sem is not None:
                with sem:
                    yield
                return
        with self._inference_lock:
            yield

    def _warmup_dummy_pass(self) -> None:
        """Execute one tiny synthetic pass after model load to compile CUDA kernels."""
        self._load_models()
        dummy = np.zeros((128, 128, 3), dtype=np.uint8)
        try:
            self.process_image(dummy, profile="balanced", live_fast=True)
        except Exception as exc:
            logger.debug("Dummy kernel warmup pass ignored error: %s", exc)

    def has_loaded_models(self) -> bool:
        """Return True if preloaded/initialized or at least one engine has loaded on demand."""
        return bool(
            self._initialized
            or self.florence is not None
            or self.grounding is not None
            or self.rt_detr is not None
        )

    def _instantiate_engine(
        self,
        attr: str,
        engine_cls,
        model_id: str,
        display_name: str,
        *,
        allow_fallback: bool = False,
    ):
        try:
            logger.info("Loading %s...", display_name)
            engine = engine_cls(model_id)
            setattr(self, attr, engine)
            return engine
        except Exception as exc:
            if allow_fallback:
                logger.warning(
                    "%s unavailable (%s); shifting closed-set queries to Grounding DINO / Florence-2.",
                    display_name,
                    exc,
                )
                return None
            raise

    def _ensure_engine(
        self,
        attr: str,
        enabled: bool,
        engine_cls,
        model_id: str,
        display_name: str,
        *,
        allow_fallback: bool = False,
    ):
        current = getattr(self, attr, None)
        if current is not None or self._initialized or not enabled:
            return current
        with self._load_lock:
            current = getattr(self, attr, None)
            if current is None and not self._initialized and enabled:
                return self._instantiate_engine(
                    attr, engine_cls, model_id, display_name, allow_fallback=allow_fallback
                )
        return getattr(self, attr, None)

    def _ensure_florence(self):
        return self._ensure_engine(
            "florence", settings.enable_florence, FlorenceEngine, settings.florence_model_id, "Florence-2"
        )

    def _ensure_grounding(self):
        return self._ensure_engine(
            "grounding", settings.enable_grounding_dino, GroundingDinoEngine, settings.grounding_model_id, "Grounding DINO"
        )

    def _ensure_rt_detr(self):
        return self._ensure_engine(
            "rt_detr",
            settings.enable_rt_detr,
            RtDetrEngine,
            settings.rt_detr_model_id,
            "RT-DETR fast detector",
            allow_fallback=bool(settings.enable_florence or settings.enable_grounding_dino),
        )

    def _load_models(self):
        with self._load_lock:
            if self._initialized:
                return
            if not settings.enable_florence and not settings.enable_grounding_dino and not settings.enable_rt_detr:
                raise RuntimeError("Enable Florence-2, Grounding DINO, or RT-DETR.")
            # The `is None` guards keep a retry after a partial failure from
            # reloading engines that already loaded successfully.
            if settings.enable_florence and self.florence is None:
                self._instantiate_engine("florence", FlorenceEngine, settings.florence_model_id, "Florence-2")
            if settings.enable_grounding_dino and self.grounding is None:
                self._instantiate_engine("grounding", GroundingDinoEngine, settings.grounding_model_id, "Grounding DINO")
            if settings.enable_rt_detr and getattr(self, "rt_detr", None) is None:
                self._instantiate_engine(
                    "rt_detr",
                    RtDetrEngine,
                    settings.rt_detr_model_id,
                    "RT-DETR fast detector",
                    allow_fallback=self.florence is not None or self.grounding is not None,
                )
            self._initialized = True

    def process_image(
        self,
        image_bgr,
        profile="comprehensive",
        query=None,
        targets=None,
        image_format=None,
        live_fast=False,
        extra_candidates=None,
        tiling=None,
        zoom_verify=None,
        tta=None,
    ):
        parsed_targets = parse_targets(query=query, targets=targets)

        def _attach_compute(res, compute_target, device_name, gpu_avail, gpu_name, reason):
            if isinstance(res, dict):
                res["compute"] = {
                    "compute_target": compute_target,
                    "device": device_name,
                    "gpu_available": gpu_avail,
                    "gpu_name": gpu_name,
                    "reason": reason,
                }
            return res

        local_hw = describe_hardware(settings.device, settings.torch_dtype)
        gpu_avail = bool(local_hw.get("gpu_available"))
        gpu_name = local_hw.get("gpu_name")

        try:
            with self._compute_slot(gpu_avail):
                local_result = self._process_local(
                    image_bgr,
                    profile,
                    targets=parsed_targets,
                    image_format=image_format,
                    live_fast=live_fast,
                    extra_candidates=extra_candidates,
                    tiling=tiling,
                    zoom_verify=zoom_verify,
                    tta=tta,
                )
            local_target = "local_gpu" if gpu_avail else "local_cpu"
            return _attach_compute(
                local_result,
                local_target,
                str(local_hw.get("device") or "cpu"),
                gpu_avail,
                gpu_name,
                "Local GPU detected" if local_target == "local_gpu" else "Local CPU execution",
            )
        except Exception as exc:
            if is_oom_error(exc):
                logger.warning("Accelerator OOM encountered (%s); retrying with CPU/reduced resolution.", exc)
                recovered = self._retry_after_oom(
                    image_bgr,
                    profile,
                    parsed_targets=parsed_targets,
                    image_format=image_format,
                    live_fast=live_fast,
                    extra_candidates=extra_candidates,
                    zoom_verify=zoom_verify,
                )
                if recovered is not None:
                    recovered.setdefault("warnings", []).append(
                        "CUDA OOM recovery: downscaled resolution and shifted to CPU fallback."
                    )
                    return _attach_compute(
                        recovered,
                        "local_cpu",
                        "cpu",
                        False,
                        gpu_name,
                        "CUDA OOM recovery fallback to CPU",
                    )

            logger.exception("Local inference failed")
            raise

    def _retry_after_oom(
        self,
        image_bgr,
        profile,
        *,
        parsed_targets,
        image_format,
        live_fast,
        extra_candidates,
        zoom_verify,
    ):
        """Clear CUDA cache, force CPU fallback, and shrink max_side for one OOM recovery retry."""
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        # Note: keep settings immutable; pass max_side_override & force_cpu directly.
        eff_max_side = min(int(settings.inference_max_side), 448)
        try:
            for attr in ("florence", "grounding", "rt_detr"):
                eng = getattr(self, attr, None)
                if eng is not None and hasattr(eng, "model") and eng.model is not None and hasattr(eng.model, "to"):
                    try:
                        eng.model.to("cpu")
                        eng.device = "cpu"
                    except Exception:
                        setattr(self, attr, None)
                        self._initialized = False
            with self._inference_lock:
                return self._process_local(
                    image_bgr,
                    profile,
                    targets=parsed_targets,
                    image_format=image_format,
                    live_fast=live_fast,
                    extra_candidates=extra_candidates,
                    tiling=False,
                    zoom_verify=zoom_verify,
                    tta=False,
                    max_side_override=eff_max_side,
                    force_cpu=True,
                )
        except Exception:
            logger.exception("OOM CPU/reduced-resolution retry also failed")
            return None

    def _select_grounding_candidates(
        self,
        *,
        targeted: bool,
        parsed_targets: list[str],
        skip_florence_live: bool,
        candidate_labels: list[str],
        profile: str,
    ) -> list[str]:
        if targeted:
            return parsed_targets[:settings.max_candidates]
        if skip_florence_live:
            return filter_candidate_labels(
                candidate_labels,
                _LIVE_BROAD_CANDIDATES,
                max_words=5,
                max_candidates=min(settings.max_candidates, 20),
            )
        cap = max(settings.max_candidates, 40) if profile == "high_recall" else settings.max_candidates
        return filter_candidate_labels(
            candidate_labels,
            _BROAD_CANDIDATES,
            max_words=5,
            max_candidates=cap,
        )

    def _run_tiled_grounding(
        self,
        prepared,
        candidate_labels: list[str],
        box_threshold: float,
        text_threshold: float,
    ) -> list[dict]:
        """Run overlapping 2x2 Grounding DINO tiles and project boxes to inference coords."""
        tiles = generate_overlapping_tiles(
            prepared.original_bgr,
            grid=2,
            overlap=settings.tile_overlap,
            max_tile_side=settings.inference_max_side,
        )
        inv_scale_x = 1.0 / max(prepared.scale_x, 1e-6)
        inv_scale_y = 1.0 / max(prepared.scale_y, 1e-6)
        tiled_proposals: list[dict] = []

        tile_pils = [Image.fromarray(cv2.cvtColor(tile.tile_bgr, cv2.COLOR_BGR2RGB)) for tile in tiles]
        if hasattr(self.grounding, "detect_batch"):
            tile_batches = self.grounding.detect_batch(tile_pils, candidate_labels, box_threshold, text_threshold)
        else:
            tile_batches = [
                self.grounding.detect(tp, candidate_labels, box_threshold, text_threshold)
                for tp in tile_pils
            ]

        for tile, dets in zip(tiles, tile_batches):
            for det in dets:
                b = det.get("bounding_box") or {}
                orig_x1 = float(b.get("x1", 0.0)) * tile.scale_x + tile.offset_x
                orig_y1 = float(b.get("y1", 0.0)) * tile.scale_y + tile.offset_y
                orig_x2 = float(b.get("x2", 0.0)) * tile.scale_x + tile.offset_x
                orig_y2 = float(b.get("y2", 0.0)) * tile.scale_y + tile.offset_y
                item = dict(det)
                item["bounding_box"] = {
                    "x1": orig_x1 * inv_scale_x,
                    "y1": orig_y1 * inv_scale_y,
                    "x2": orig_x2 * inv_scale_x,
                    "y2": orig_y2 * inv_scale_y,
                }
                tiled_proposals.append(item)
        return tiled_proposals

    def _run_flipped_tta(
        self,
        image_pil: Image.Image,
        candidate_labels: list[str],
        box_threshold: float,
        text_threshold: float,
    ) -> list[dict]:
        """Run horizontal-flip Test-Time Augmentation and mirror coordinates back."""
        flipped_pil = ImageOps.mirror(image_pil)
        width = float(image_pil.width)
        flipped_dets = self.grounding.detect(flipped_pil, candidate_labels, box_threshold, text_threshold)
        mirrored: list[dict] = []
        for det in flipped_dets:
            b = det.get("bounding_box", {})
            item = dict(det)
            item["bounding_box"] = {
                "x1": max(0.0, width - float(b.get("x2", 0.0))),
                "y1": float(b.get("y1", 0.0)),
                "x2": min(width, width - float(b.get("x1", 0.0))),
                "y2": float(b.get("y2", 0.0)),
            }
            item["tta_view"] = "hflip"
            mirrored.append(item)
        return mirrored

    def _zoom_verify_detections(
        self,
        prepared,
        detections: list[dict],
        box_threshold: float,
        text_threshold: float,
    ) -> int:
        """Re-check borderline detections on padded high-resolution crops."""
        img_area = max(1.0, float(prepared.inference_width * prepared.inference_height))
        inv_sx = 1.0 / max(prepared.scale_x, 1e-6)
        inv_sy = 1.0 / max(prepared.scale_y, 1e-6)
        verified_count = 0

        for det in detections:
            if verified_count >= max(0, int(settings.max_zoom_crops)):
                break
            conf = det.get("confidence")
            if conf is None or not (0.12 <= float(conf) < settings.zoom_conf_threshold):
                continue
            b = det["bounding_box"]
            box_area = max(0.0, (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
            if (box_area / img_area) > 0.35:
                continue

            orig_box = {
                "x1": b["x1"] * prepared.scale_x,
                "y1": b["y1"] * prepared.scale_y,
                "x2": b["x2"] * prepared.scale_x,
                "y2": b["y2"] * prepared.scale_y,
            }
            extracted = extract_padded_crop(prepared.original_bgr, orig_box)
            if extracted is None:
                continue
            crop_bgr, off_x, off_y = extracted
            crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            crop_dets = self.grounding.detect(
                crop_pil,
                [det["label"]],
                max(0.12, box_threshold * 0.85),
                text_threshold,
            )
            verified_count += 1
            if not crop_dets:
                continue
            best = max(crop_dets, key=lambda d: float(d.get("confidence") or 0.0))
            best_conf = best.get("confidence")
            if best_conf is not None and float(best_conf) > float(conf):
                cb = best["bounding_box"]
                det["confidence"] = float(best_conf)
                det["bounding_box"] = {
                    "x1": (float(cb["x1"]) + off_x) * inv_sx,
                    "y1": (float(cb["y1"]) + off_y) * inv_sy,
                    "x2": (float(cb["x2"]) + off_x) * inv_sx,
                    "y2": (float(cb["y2"]) + off_y) * inv_sy,
                }
                det["verified_by_zoom"] = True
        return verified_count

    def _process_local(
        self,
        image_bgr,
        profile="comprehensive",
        query=None,
        targets=None,
        image_format=None,
        live_fast=False,
        extra_candidates=None,
        tiling=None,
        zoom_verify=None,
        tta=None,
        max_side_override=None,
        force_cpu=False,
    ):
        total_start = time.perf_counter()
        if (
            not self._initialized
            and not settings.enable_florence
            and not settings.enable_grounding_dino
            and not settings.enable_rt_detr
        ):
            raise RuntimeError("Enable Florence-2, Grounding DINO, or RT-DETR.")

        parsed_targets = parse_targets(query=query, targets=targets)
        targeted = bool(parsed_targets)
        gpu_available = False if force_cpu else bool(describe_hardware(settings.device, settings.torch_dtype).get("gpu_available"))
        florence_available = bool(
            self.florence is not None or (not self._initialized and settings.enable_florence)
        )
        grounding_available = bool(
            self.grounding is not None or (not self._initialized and settings.enable_grounding_dino)
        )
        rtdetr_available = bool(
            getattr(self, "rt_detr", None) is not None
            or (not self._initialized and settings.enable_rt_detr)
        )
        skip_florence_live = bool(
            live_fast and not targeted and grounding_available and not gpu_available
        )

        eff_max_side = int(max_side_override) if max_side_override is not None else int(settings.inference_max_side)
        t0 = time.perf_counter()
        prepared = prepare_for_inference(
            image_bgr,
            max_side=eff_max_side,
            image_format=image_format or "decoded",
        )
        inference_image = prepared.inference_bgr
        h, w = inference_image.shape[:2]
        image_pil = Image.fromarray(cv2.cvtColor(inference_image, cv2.COLOR_BGR2RGB))
        timings_ms: dict[str, float] = {
            "preprocess_ms": round((time.perf_counter() - t0) * 1000.0, 2)
        }

        if profile == "balanced":
            box_threshold = settings.balanced_box_threshold
            text_threshold = settings.text_threshold
        elif profile == "high_recall":
            box_threshold = settings.high_recall_box_threshold
            text_threshold = settings.high_recall_text_threshold
        else:
            box_threshold = settings.comprehensive_box_threshold
            text_threshold = settings.text_threshold

        proposals, used, warnings, caption = [], [], [], ""
        candidate_labels = list(extra_candidates or [])

        should_try_rtdetr = bool(
            rtdetr_available
            and not extra_candidates
            and tta is not True
            and tiling is not True
            and (
                targeted
                or live_fast
                or (profile == "balanced" and not gpu_available)
                or (not florence_available and not grounding_available)
            )
        )
        rt_detr = None
        if should_try_rtdetr:
            try:
                rt_detr = self._ensure_rt_detr()
            except Exception as exc:
                logger.exception("RT-DETR load failed")
                warnings.append(f"RT-DETR failed: {exc}")
                rt_detr = None

        use_rtdetr_fast = bool(
            rt_detr is not None
            and (
                (targeted and rt_detr.can_handle_targets(parsed_targets))
                or (not targeted and (live_fast or (profile == "balanced" and not gpu_available)))
                or (not florence_available and not grounding_available)
            )
        )

        if not use_rtdetr_fast and florence_available and not skip_florence_live and (not targeted or not grounding_available):
            t_florence = time.perf_counter()
            try:
                florence_eng = self._ensure_florence()
                if florence_eng is not None:
                    result = florence_eng.analyze(inference_image)
                    caption = result.get("caption", "")
                    candidate_labels = list(dict.fromkeys(
                        list(result.get("candidates", [])) + candidate_labels
                    ))
                    florence_detections = result.get("detections", [])
                    if targeted:
                        florence_detections = [
                            d for d in florence_detections
                            if match_target_label(d.get("label", ""), parsed_targets) is not None
                        ]
                    proposals.extend(florence_detections)
                    used.append("Florence-2")
            except Exception as exc:
                logger.exception("Florence-2 failed")
                warnings.append(f"Florence-2 failed: {exc}")
            finally:
                timings_ms["florence_ms"] = round((time.perf_counter() - t_florence) * 1000.0, 2)

        if use_rtdetr_fast and rt_detr is not None:
            t_rtdetr = time.perf_counter()
            try:
                rt_dets = rt_detr.detect(
                    image_pil,
                    box_threshold,
                    target_labels=parsed_targets if targeted else None,
                )
                used.append("RT-DETR")
                if targeted and not rt_dets and grounding_available:
                    logger.info("RT-DETR found 0 boxes for targeted query; shifting cleanly to Grounding DINO.")
                    use_rtdetr_fast = False
                else:
                    proposals.extend(rt_dets)
            except Exception as exc:
                logger.exception("RT-DETR failed; shifting to Grounding DINO")
                warnings.append(f"RT-DETR failed: {exc}")
                use_rtdetr_fast = False
            finally:
                timings_ms["rt_detr_ms"] = round((time.perf_counter() - t_rtdetr) * 1000.0, 2)

        if not use_rtdetr_fast and grounding_available:
            combined_candidates = self._select_grounding_candidates(
                targeted=targeted,
                parsed_targets=parsed_targets,
                skip_florence_live=skip_florence_live,
                candidate_labels=candidate_labels,
                profile=profile,
            )
            t_dino = time.perf_counter()
            grounding_eng = None
            try:
                grounding_eng = self._ensure_grounding()
                if grounding_eng is not None:
                    proposals.extend(grounding_eng.detect(
                        image_pil, combined_candidates, box_threshold, text_threshold
                    ))
                    used.append("Grounding DINO")
            except Exception as exc:
                logger.exception("Grounding DINO failed")
                warnings.append(f"Grounding DINO failed: {exc}")
            finally:
                timings_ms["grounding_dino_ms"] = round((time.perf_counter() - t_dino) * 1000.0, 2)

            if grounding_eng is not None:
                use_tta = (
                    tta is True
                    or (tta is None and settings.enable_tta and profile == "high_recall")
                )
                if use_tta and not live_fast:
                    t_tta = time.perf_counter()
                    try:
                        proposals.extend(
                            self._run_flipped_tta(image_pil, combined_candidates, box_threshold, text_threshold)
                        )
                        used.append("Horizontal-Flip TTA")
                    except Exception as exc:
                        logger.warning("Horizontal-flip TTA failed: %s", exc)
                    finally:
                        timings_ms["tta_ms"] = round((time.perf_counter() - t_tta) * 1000.0, 2)

                use_tiling = (
                    tiling is True
                    or (tiling is None and settings.enable_tiling and profile == "high_recall")
                )
                if (
                    use_tiling
                    and not live_fast
                    and max(prepared.original_width, prepared.original_height) > settings.inference_max_side
                ):
                    t_tile = time.perf_counter()
                    try:
                        proposals.extend(
                            self._run_tiled_grounding(prepared, combined_candidates, box_threshold, text_threshold)
                        )
                        used.append("Overlapping Tiling")
                    except Exception as exc:
                        logger.exception("Tiled Grounding DINO failed")
                        warnings.append(f"Tiled Grounding DINO failed: {exc}")
                    finally:
                        timings_ms["tiling_ms"] = round((time.perf_counter() - t_tile) * 1000.0, 2)

        if not used:
            raise RuntimeError("All enabled models failed: " + "; ".join(warnings))

        t_post = time.perf_counter()
        clean = []
        for item in proposals:
            b = item.get("bounding_box", {})
            x1, y1 = max(0., min(float(w), float(b.get("x1", 0)))), max(0., min(float(h), float(b.get("y1", 0))))
            x2, y2 = max(0., min(float(w), float(b.get("x2", 0)))), max(0., min(float(h), float(b.get("y2", 0))))
            if x2 <= x1 or y2 <= y1:
                continue
            item["bounding_box"] = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
            item.setdefault("description", item.get("label"))
            item.setdefault("localized", item.get("source") != "florence2")
            clean.append(item)

        calibrate_detections(
            clean,
            {
                "grounding_dino": settings.grounding_dino_temperature,
                "rt_detr": settings.rt_detr_temperature,
            },
        )
        detections = deduplicate(
            clean,
            settings.nms_iou_threshold,
            settings.cross_label_iou_threshold,
        )[:settings.max_detections]

        use_zoom = settings.enable_zoom_verify if zoom_verify is None else bool(zoom_verify)
        if use_zoom and not live_fast and self.grounding is not None and detections:
            t_zoom = time.perf_counter()
            try:
                if self._zoom_verify_detections(prepared, detections, box_threshold, text_threshold) > 0:
                    timings_ms["zoom_verify_ms"] = round((time.perf_counter() - t_zoom) * 1000.0, 2)
            except Exception as exc:
                logger.warning("Zoom verification skipped due to error: %s", exc)

        default_floor = (
            settings.high_recall_box_threshold
            if profile == "high_recall"
            else settings.min_confidence_threshold
        )
        detections = apply_class_thresholds(
            detections,
            parse_class_thresholds(settings.class_thresholds_json),
            default_threshold=default_floor,
        )

        detections = map_detections_to_original(detections, prepared)
        detections, found, target_results = annotate_spatial_and_targets(
            detections,
            prepared.original_width,
            prepared.original_height,
            parsed_targets,
        )
        for i, item in enumerate(detections):
            item["class_id"] = i

        scene = summarize_scene(detections)
        if caption:
            scene["description"] = (caption + " " + scene["description"]).strip()
        if not detections and not warnings:
            if targeted:
                warnings.append(f"Requested target(s) not localized: {', '.join(parsed_targets)}.")
            else:
                warnings.append("No objects localized; try a sharper or higher-resolution image.")
        timings_ms["postprocess_ms"] = round((time.perf_counter() - t_post) * 1000.0, 2)
        timings_ms["total_ms"] = round((time.perf_counter() - total_start) * 1000.0, 2)
        return {
            "success": True,
            "inference_mode": "local",
            "models_used": used,
            "targets": parsed_targets,
            "found": found,
            "target_results": target_results,
            "detections": detections,
            "scene": scene,
            "warnings": warnings,
            "image_info": prepared.metadata(),
            "timings_ms": timings_ms,
        }
