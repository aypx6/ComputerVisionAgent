"""Fast Apache-2.0 closed-set object detector (RT-DETR) for high-FPS fixed-class routing."""

from __future__ import annotations

from contextlib import nullcontext
import logging
from typing import Optional, Sequence

import torch

from app.config.settings import settings
from app.services.detection_merger import normalize_label
from app.services.device import maybe_compile_model, resolve_runtime_device
from app.services.targeting import match_target_label

logger = logging.getLogger("vision_agent.rtdetr")


class RtDetrEngine:
    """Runs Hugging Face RT-DETR (`PekingU/rtdetr_r50vd`) without a text encoder."""

    def __init__(self, model_id: str) -> None:
        from transformers import RTDetrImageProcessor

        runtime = resolve_runtime_device(settings.device, settings.torch_dtype)
        self.model_id = model_id
        self.device = runtime.device
        self.dtype = runtime.dtype

        logger.info(
            "Loading RT-DETR: %s (device=%s, dtype=%s, gpu=%s)",
            model_id,
            self.device,
            runtime.dtype_name,
            runtime.gpu_name or "none",
        )
        self.processor = RTDetrImageProcessor.from_pretrained(model_id)
        self._load_torch_model()

    def _load_torch_model(self) -> None:
        from transformers import RTDetrForObjectDetection

        loaded_model = RTDetrForObjectDetection.from_pretrained(self.model_id).to(self.device).eval()
        self.model = maybe_compile_model(
            loaded_model, self.device, enabled=settings.enable_torch_compile
        )
        self._id2label = {
            int(k): str(v) for k, v in getattr(loaded_model.config, "id2label", {}).items()
        }
        self._normalized_vocab = {
            normalize_label(lbl) for lbl in self._id2label.values() if str(lbl).strip()
        }

    def supported_labels(self) -> set[str]:
        """Return normalized fixed class names supported by this RT-DETR checkpoint."""
        vocab = getattr(self, "_normalized_vocab", None)
        if vocab is not None:
            return set(vocab)
        id2label = getattr(getattr(getattr(self, "model", None), "config", None), "id2label", {})
        return {normalize_label(str(v)) for v in id2label.values() if str(v).strip()}

    def can_handle_targets(self, targets: Sequence[str]) -> bool:
        """Return True when every requested prompt label exists inside RT-DETR's class vocabulary."""
        vocab = self.supported_labels()
        if not targets or not vocab:
            return False
        vocab_list = sorted(vocab)
        for target in targets:
            if match_target_label(target, vocab_list) is None and normalize_label(target) not in vocab:
                return False
        return True

    @torch.inference_mode()
    def detect(
        self,
        image_pil,
        box_threshold: float,
        target_labels: Optional[Sequence[str]] = None,
    ) -> list[dict]:
        """Run fast RT-DETR forward inference and filter by threshold and optional targets."""
        if image_pil is None:
            raise ValueError("RT-DETR received an empty image")

        inputs = self.processor(images=image_pil, return_tensors="pt")
        gpu_inputs = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=self.dtype)
            if self.device.startswith("cuda") and self.dtype != torch.float32
            else nullcontext()
        )
        with autocast_ctx:
            outputs = self.model(**gpu_inputs)

        results = self.processor.post_process_object_detection(
            outputs,
            threshold=box_threshold,
            target_sizes=torch.tensor([[image_pil.height, image_pil.width]], device="cpu"),
        )
        result = results[0]
        id2label = getattr(self, "_id2label", None) or getattr(
            getattr(self.model, "config", None), "id2label", {}
        )

        found: list[dict] = []
        for box, score, label_id in zip(
            result.get("boxes", []),
            result.get("scores", []),
            result.get("labels", []),
        ):
            idx = int(label_id.item()) if hasattr(label_id, "item") else int(label_id)
            label = str(id2label.get(idx, id2label.get(str(idx), idx))).strip()
            if not label:
                continue
            if target_labels and match_target_label(label, target_labels) is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            conf = float(score.item()) if hasattr(score, "item") else float(score)
            found.append({
                "class_id": -1,
                "label": label,
                "description": f"RT-DETR detection: {label}",
                "confidence": conf,
                "bounding_box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "source": "rt_detr",
                "localized": True,
            })

        logger.info("RT-DETR detected %d objects", len(found))
        return found
