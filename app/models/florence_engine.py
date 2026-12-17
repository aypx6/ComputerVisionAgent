import logging

import cv2
import torch
from PIL import Image

from app.config.settings import settings
from app.services.device import maybe_compile_model, resolve_runtime_device

logger = logging.getLogger("vision_agent.florence")

TASK_PRESETS = {
    "od": ("<OD>",),
    "caption_od": ("<MORE_DETAILED_CAPTION>", "<OD>"),
    "all": ("<MORE_DETAILED_CAPTION>", "<DENSE_REGION_CAPTION>", "<OD>"),
}


class FlorenceEngine:
    def __init__(self, model_id: str):
        from transformers import AutoModelForCausalLM, AutoProcessor

        runtime = resolve_runtime_device(settings.device, settings.torch_dtype)
        self.device = runtime.device
        self.dtype = runtime.dtype

        logger.info(
            "Loading Florence-2 processor: %s (device=%s, dtype=%s, gpu=%s)",
            model_id,
            self.device,
            runtime.dtype_name,
            runtime.gpu_name or "none",
        )

        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        loaded_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            dtype=self.dtype,
            attn_implementation="eager",
        ).to(self.device).eval()
        self.model = maybe_compile_model(
            loaded_model, self.device, enabled=settings.enable_torch_compile
        )

        logger.info("Florence-2 loaded on %s (%s)", self.device, runtime.dtype_name)

    def _to_pil(self, image_bgr) -> Image.Image:
        if image_bgr is None:
            raise ValueError("Florence received an empty image")
        if not isinstance(image_bgr, torch.Tensor):
            if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
                raise ValueError(f"Expected a 3-channel BGR image; got {image_bgr.shape}")
        return Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

    def _run_task(self, image_pil: Image.Image, task: str, max_new_tokens: int):
        inputs = self.processor(text=task, images=image_pil, return_tensors="pt")
        if "pixel_values" not in inputs or inputs["pixel_values"] is None:
            raise RuntimeError("Florence processor did not return pixel_values")

        moved_inputs = {}
        for key, value in inputs.items():
            if hasattr(value, "to"):
                if value.is_floating_point():
                    moved_inputs[key] = value.to(device=self.device, dtype=self.dtype)
                else:
                    moved_inputs[key] = value.to(device=self.device)
            else:
                moved_inputs[key] = value

        generated = self.model.generate(
            input_ids=moved_inputs["input_ids"],
            pixel_values=moved_inputs["pixel_values"],
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
            use_cache=False,
        )
        decoded = self.processor.batch_decode(generated, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            decoded,
            task=task,
            image_size=(image_pil.width, image_pil.height),
        )
        return parsed.get(task, parsed) if isinstance(parsed, dict) else {}

    @torch.inference_mode()
    def analyze(self, image_bgr):
        image = self._to_pil(image_bgr)
        candidates = []
        proposals = []
        captions = []

        tasks = TASK_PRESETS.get(
            settings.florence_tasks.strip().lower(),
            TASK_PRESETS["od"],
        )
        max_new_tokens = max(32, int(settings.florence_max_new_tokens))

        for task in tasks:
            logger.info("Florence running task: %s", task)
            payload = self._run_task(image, task, max_new_tokens)

            if task == "<MORE_DETAILED_CAPTION>":
                captions.append(str(payload))
            else:
                for box, label in zip(payload.get("bboxes", []), payload.get("labels", [])):
                    label = str(label).strip()
                    if not label:
                        continue
                    proposals.append({
                        "label": label,
                        "description": label,
                        "confidence": None,
                        "bounding_box": {
                            "x1": float(box[0]),
                            "y1": float(box[1]),
                            "x2": float(box[2]),
                            "y2": float(box[3]),
                        },
                        "source": "florence2",
                    })
                    candidates.append(label)

        candidates = list(dict.fromkeys(candidates))
        return {
            "caption": " ".join(captions).strip(),
            "candidates": candidates[:settings.max_candidates],
            "detections": proposals,
        }
