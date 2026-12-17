
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
import logging
import threading

import torch

from app.config.settings import settings
from app.services.detection_merger import chunk_prompts
from app.services.device import maybe_compile_model, resolve_runtime_device

logger = logging.getLogger("vision_agent.grounding_dino")


@contextmanager
def _cached_vision_backbone(model, enabled: bool):
    """Cache `model.model.backbone` output across multi-chunk prompts on the same image."""
    inner = getattr(model, "model", None)
    backbone = getattr(inner, "backbone", None) if inner is not None else None
    if not enabled or backbone is None or not hasattr(backbone, "forward"):
        yield
        return

    orig_forward = backbone.forward
    cached_output = None

    def _cached_forward(*args, **kwargs):
        nonlocal cached_output
        if cached_output is None:
            result = orig_forward(*args, **kwargs)
            if isinstance(result, tuple) and len(result) == 2:
                # Shallow-copy outer lists because GroundingDinoModel.forward appends extra levels in place.
                cached_output = (list(result[0]), list(result[1]))
            else:
                cached_output = result
        if isinstance(cached_output, tuple) and len(cached_output) == 2:
            return (list(cached_output[0]), list(cached_output[1]))
        return cached_output

    backbone.forward = _cached_forward
    try:
        yield
    finally:
        backbone.forward = orig_forward


class GroundingDinoEngine:
    def __init__(self, model_id: str):
        from transformers import (
            AutoProcessor,
            AutoModelForZeroShotObjectDetection
        )

        runtime = resolve_runtime_device(settings.device, settings.torch_dtype)
        self.model_id = model_id
        self.device = runtime.device
        self.dtype = runtime.dtype
        self._runtime_dtype_name = runtime.dtype_name
        self._runtime_gpu_name = runtime.gpu_name
        self._chunk_cache_lock = threading.Lock()
        self._prompt_token_cache: OrderedDict[str, dict[str, torch.Tensor]] = OrderedDict()

        self.processor = AutoProcessor.from_pretrained(model_id)
        self._load_torch_model()

    def _load_torch_model(self):
        from transformers import AutoModelForZeroShotObjectDetection

        loaded_model = (
            AutoModelForZeroShotObjectDetection
            .from_pretrained(self.model_id)
            .to(self.device)
            .eval()
        )
        self.model = maybe_compile_model(
            loaded_model, self.device, enabled=settings.enable_torch_compile
        )
        logger.info(
            "Grounding DINO loaded on %s (autocast=%s, gpu=%s)",
            self.device,
            getattr(self, "_runtime_dtype_name", "float32"),
            getattr(self, "_runtime_gpu_name", None) or "none",
        )

    def _tokenize_prompt_cached(self, prompt: str) -> dict[str, torch.Tensor] | None:
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is None:
            return None
        cache = getattr(self, "_prompt_token_cache", None)
        if isinstance(cache, OrderedDict) and prompt in cache:
            cache.move_to_end(prompt)
            return cache[prompt]
        tokens = tokenizer(prompt, padding=True, truncation=True, return_tensors="pt")
        moved = {
            k: v.to(self.device) if hasattr(v, "to") else v
            for k, v in tokens.items()
        }
        if isinstance(cache, OrderedDict):
            cache[prompt] = moved
            if len(cache) > 128:
                cache.popitem(last=False)
        return moved

    @torch.inference_mode()
    def detect(
        self,
        image_pil,
        candidate_labels,
        box_threshold,
        text_threshold
    ):
        if image_pil is None:
            raise ValueError("Grounding DINO received an empty image")

        if not candidate_labels:
            return []

        deduped_labels = list(dict.fromkeys(
            " ".join(str(x).strip().lower().split())
            for x in candidate_labels
            if str(x).strip()
        ))
        chunks = chunk_prompts(deduped_labels)
        found = []

        # Avoid upscaling smaller live/inference frames to Grounding DINO's 800x1333 default.
        short_side = max(2, min(image_pil.width, image_pil.height))
        long_side = max(2, max(image_pil.width, image_pil.height))
        capped_long = min(long_side, max(2, int(settings.inference_max_side)))
        capped_short = min(short_side, capped_long)
        processor_size = {"shortest_edge": capped_short, "longest_edge": capped_long}

        use_cache = len(chunks) > 1
        tokenizer = getattr(self.processor, "tokenizer", None)
        cached_pixel_inputs: dict[str, object] | None = None
        lock = getattr(self, "_chunk_cache_lock", None) or nullcontext()

        with lock, _cached_vision_backbone(self.model, enabled=use_cache):
            for chunk in chunks:
                prompt = ". ".join(chunk) + "."

                if cached_pixel_inputs is not None and tokenizer is not None:
                    text_inputs = self._tokenize_prompt_cached(prompt) or tokenizer(
                        prompt, padding=True, truncation=True, return_tensors="pt"
                    )
                    inputs = {
                        **cached_pixel_inputs,
                        **{
                            key: value.to(self.device) if hasattr(value, "to") else value
                            for key, value in text_inputs.items()
                        },
                    }
                else:
                    raw_inputs = self.processor(
                        images=image_pil,
                        text=prompt,
                        size=processor_size,
                        return_tensors="pt"
                    )
                    inputs = {
                        key: value.to(self.device) if hasattr(value, "to") else value
                        for key, value in raw_inputs.items()
                    }
                    if use_cache and tokenizer is not None and "pixel_values" in inputs:
                        cached_pixel_inputs = {
                            k: inputs[k]
                            for k in ("pixel_values", "pixel_mask")
                            if k in inputs
                        }

                autocast_ctx = (
                    torch.amp.autocast("cuda", dtype=self.dtype)
                    if self.device.startswith("cuda") and self.dtype != torch.float32
                    else nullcontext()
                )
                with autocast_ctx:
                    outputs = self.model(**inputs)

                results = self.processor.post_process_grounded_object_detection(
                    outputs,
                    input_ids=inputs["input_ids"],
                    threshold=box_threshold,
                    text_threshold=text_threshold,
                    target_sizes=[
                        (image_pil.height, image_pil.width)
                    ]
                )

                result = results[0]

                boxes = result.get("boxes", [])
                scores = result.get("scores", [])

                # Newer Transformers versions expose text_labels; avoid accessing
                # deprecated `labels` unless `text_labels` is absent.
                labels = (
                    result["text_labels"]
                    if "text_labels" in result
                    else result.get("labels", [])
                )

                for box, score, label in zip(boxes, scores, labels):
                    x1, y1, x2, y2 = [
                        float(value) for value in box.tolist()
                    ]

                    found.append({
                        "class_id": -1,
                        "label": str(label),
                        "description": f"Open-vocabulary match: {label}",
                        "confidence": float(score.item()),
                        "bounding_box": {
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2
                        },
                        "source": "grounding_dino",
                        "localized": True,
                    })

        logger.info(
            "Grounding DINO detected %d objects",
            len(found)
        )

        return found

    @torch.inference_mode()
    def detect_batch(
        self,
        images_pil: list,
        candidate_labels,
        box_threshold: float,
        text_threshold: float,
    ) -> list[list[dict]]:
        """Run Grounding DINO in one batched pass across tiles/crops, falling back per image on shape mismatch."""
        if not images_pil or not candidate_labels:
            return [[] for _ in images_pil]
        if len(images_pil) == 1 or self.model is None:
            return [self.detect(im, candidate_labels, box_threshold, text_threshold) for im in images_pil]

        deduped_labels = list(dict.fromkeys(
            " ".join(str(x).strip().lower().split())
            for x in candidate_labels
            if str(x).strip()
        ))
        chunks = chunk_prompts(deduped_labels)
        if len(chunks) > 1:
            return [self.detect(im, candidate_labels, box_threshold, text_threshold) for im in images_pil]

        prompt = ". ".join(chunks[0]) + "."
        try:
            ref = images_pil[0]
            short_side = max(2, min(ref.width, ref.height))
            long_side = max(2, max(ref.width, ref.height))
            capped_long = min(long_side, max(2, int(settings.inference_max_side)))
            capped_short = min(short_side, capped_long)
            proc_size = {"shortest_edge": capped_short, "longest_edge": capped_long}

            raw_inputs = self.processor(
                images=images_pil,
                text=[prompt] * len(images_pil),
                size=proc_size,
                padding=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in raw_inputs.items()}
            autocast_ctx = (
                torch.amp.autocast("cuda", dtype=self.dtype)
                if self.device.startswith("cuda") and self.dtype != torch.float32
                else nullcontext()
            )
            with autocast_ctx:
                outputs = self.model(**inputs)

            results = self.processor.post_process_grounded_object_detection(
                outputs,
                input_ids=inputs["input_ids"],
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[(im.height, im.width) for im in images_pil],
            )
            batch_out: list[list[dict]] = []
            for res in results:
                labels = res["text_labels"] if "text_labels" in res else res.get("labels", [])
                items = []
                for box, score, label in zip(res.get("boxes", []), res.get("scores", []), labels):
                    x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                    items.append({
                        "class_id": -1,
                        "label": str(label),
                        "description": f"Open-vocabulary match: {label}",
                        "confidence": float(score.item()),
                        "bounding_box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                        "source": "grounding_dino",
                        "localized": True,
                    })
                batch_out.append(items)
            return batch_out
        except Exception as exc:
            logger.warning("Batched Grounding DINO fallback (%s); running sequential.", exc)
            return [self.detect(im, candidate_labels, box_threshold, text_threshold) for im in images_pil]
