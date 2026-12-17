"""Cross-engine confidence calibration using temperature scaling (Platt / logit scaling)."""

from __future__ import annotations

import json
import math
from typing import Any, Iterable, Optional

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


def fit_temperature_scaling(
    samples: Iterable[tuple[float, int]],
    *,
    t_min: float = 0.25,
    t_max: float = 4.0,
    steps: int = 151,
) -> dict[str, float]:
    """Find optimal positive scalar temperature minimizing binary NLL (log loss) via grid + golden search."""
    data = [(_prob_to_logit(p), 1 if y else 0) for p, y in samples]
    if not data:
        return {"temperature": 1.0, "nll_before": 0.0, "nll_after": 0.0, "sample_count": 0}

    def nll(temp: float) -> float:
        total = 0.0
        for logit, label in data:
            p = _clamp_prob(_sigmoid(logit / temp))
            total -= label * math.log(p) + (1 - label) * math.log(1.0 - p)
        return total / len(data)

    nll_before = nll(1.0)
    grid_vals = [t_min + (t_max - t_min) * i / max(1, steps - 1) for i in range(steps)]
    best_t = min(grid_vals, key=nll)

    # Local refinement around grid optimum
    step = (t_max - t_min) / max(1, steps - 1)
    lo = max(t_min, best_t - step)
    hi = min(t_max, best_t + step)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = nll(c), nll(d)
    for _ in range(25):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = nll(d)

    refined_t = (lo + hi) / 2.0
    best_nll = nll(refined_t)
    if nll_before <= best_nll:
        return {
            "temperature": 1.0,
            "nll_before": round(nll_before, 6),
            "nll_after": round(nll_before, 6),
            "sample_count": len(data),
        }
    return {
        "temperature": round(refined_t, 4),
        "nll_before": round(nll_before, 6),
        "nll_after": round(best_nll, 6),
        "sample_count": len(data),
    }
