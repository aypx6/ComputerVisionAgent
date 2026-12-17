"""Cross-engine confidence calibration using temperature scaling (Platt / logit scaling)."""

from __future__ import annotations

import json
import math
from typing import Any, Optional

_EPS = 1e-6


def _clamp_prob(prob: float) -> float:
    return min(max(float(prob), _EPS), 1.0 - _EPS)


def _prob_to_logit(prob: float) -> float:
    p = _clamp_prob(prob)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def calibrate_confidence(confidence: Optional[float], temperature: float = 1.0) -> Optional[float]:
    """Scale a probability score via sigmoid(logit(p) / T) when T != 1.0."""
    if confidence is None:
        return None
    temp = float(temperature)
    if temp <= 0.0 or math.isclose(temp, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        return float(confidence)
    logit = _prob_to_logit(float(confidence))
    return round(_sigmoid(logit / temp), 6)


def _source_key(source: str) -> str:
    norm = (source or "").strip().lower()
    if "rt" in norm and "detr" in norm:
        return "rt_detr"
    if "grounding" in norm or "dino" in norm:
        return "grounding_dino"
    return norm


def calibrate_detections(
    detections: list[dict[str, Any]],
    temperatures: Optional[dict[str, float]] = None,
) -> list[dict[str, Any]]:
    """Apply per-engine temperature scaling in-place across detection proposals."""
    if not detections or not temperatures:
        return detections
    normalized_temps = {_source_key(k): float(v) for k, v in temperatures.items() if v is not None}
    for det in detections:
        src = _source_key(str(det.get("source") or ""))
        temp = normalized_temps.get(src, 1.0)
        if not math.isclose(temp, 1.0, rel_tol=1e-9, abs_tol=1e-9) and det.get("confidence") is not None:
            det["raw_confidence"] = det.get("raw_confidence", det["confidence"])
            det["confidence"] = calibrate_confidence(det["confidence"], temp)
    return detections


def parse_class_thresholds(raw_json: str = "") -> dict[str, float]:
    """Parse optional JSON dict of per-class precision confidence thresholds."""
    text = (raw_json or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except Exception:
        return {}
    if not isinstance(parsed, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in parsed.items():
        try:
            val = float(v)
        except (TypeError, ValueError):
            continue
        lbl = " ".join(str(k).strip().lower().split())
        if lbl and 0.0 <= val <= 1.0:
            out[lbl] = val
    return out


def apply_class_thresholds(
    detections: list[dict[str, Any]],
    class_thresholds: Optional[dict[str, float]] = None,
    *,
    default_threshold: float = 0.30,
) -> list[dict[str, Any]]:
    """Filter scored detections using per-class thresholds or the default 30% floor."""
    if not detections:
        return detections
    per_class = {" ".join(str(k).strip().lower().split()): float(v) for k, v in (class_thresholds or {}).items()}
    floor = max(0.0, min(1.0, float(default_threshold)))
    kept: list[dict[str, Any]] = []
    for det in detections:
        conf = det.get("confidence")
        if conf is None:
            kept.append(det)
            continue
        lbl = " ".join(str(det.get("label") or "").strip().lower().split())
        thresh = per_class.get(lbl, floor)
        if float(conf) >= thresh:
            kept.append(det)
    return kept
