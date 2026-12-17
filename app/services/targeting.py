"""Target prompt parsing, sentence extraction, label matching, and spatial indicator helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import json
import re
from typing import Optional, Union

from app.services.detection_merger import normalize_label

_TRAILING_CLAUSES_RE = re.compile(
    r"(?:\b(?:and|or)\s+)?\b(?:verify|check|tell\s+me|determine)\s+(?:if|whether)\b.*$"
    r"|\bwhether\s+(?:it|they|this)\s+is\b.*$"
    r"|(?:\b(?:is|are)\s+)?\bin\s+(?:this|the)\s+(?:image|photo|picture|scene|frame)\b.*$"
    r"|\b(?:is|are)\s+there\b.*$",
    re.IGNORECASE,
)
_LEADING_COMMAND_RE = re.compile(
    r"^(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?"
    r"(?:check\s+(?:if|whether)\s+(?:there\s+(?:is|are)\s+)?|"
    r"is\s+there\s+|are\s+there\s+|where\s+(?:is|are)\s+|"
    r"how\s+many\s+|"
    r"(?:find|locate|detect|look\s+for|search\s+for|spot|track|count|identify|verify|"
    r"point\s+(?:to|toward|towards|at|out)|show\s+(?:me)?|highlight|focus\s+on)\s+)"
    r"(?:(?:a|an|the|my|any|all)\s+)?",
    re.IGNORECASE,
)
_LEADING_COPULA_RE = re.compile(r"^(?:is|are)\s+(?:(?:a|an|the|my)\s+)?", re.IGNORECASE)
_GENERIC_FILLERS = {
    "",
    "it",
    "this",
    "that",
    "they",
    "them",
    "object",
    "objects",
    "item",
    "items",
    "thing",
    "things",
    "anything",
    "everything",
    "something",
    "scene",
    "image",
    "photo",
    "picture",
    "frame",
}


def _clean_prompt_fragment(fragment: str) -> str:
    cleaned = " ".join(fragment.split()).strip(" ,.;:-")
    cleaned = re.sub(r"^(?:and|or)\s+", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^(?:a|an|the|my|any|all)\s+", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def extract_targets_from_text(text: str) -> list[str]:
    """Extract one or more clean object prompts from a list, line, or sentence."""
    raw = text.strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [" ".join(str(item).split()) for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass

    stripped = raw.rstrip("?!.")
    cleaned = _TRAILING_CLAUSES_RE.sub("", stripped).strip(" ,.;:-")
    for _ in range(2):
        updated = _LEADING_COMMAND_RE.sub("", cleaned).strip(" ,.;:-")
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = _LEADING_COPULA_RE.sub("", cleaned).strip(" ,.;:-")
    cleaned = re.sub(r"\s+(?:please)$", "", cleaned, flags=re.IGNORECASE).strip()

    if not cleaned:
        return []

    # Split comma/semicolon/newline lists and "and"/"&" separators cleanly.
    normalized = re.sub(r"\s+(?:and|&)\s+", ", ", cleaned, flags=re.IGNORECASE)
    parts = re.split(r"[,;\n]+", normalized)

    extracted: list[str] = []
    for part in parts:
        item = _clean_prompt_fragment(part)
        if item and item.lower() not in _GENERIC_FILLERS:
            extracted.append(item)
    return extracted


def parse_targets(
    query: Optional[str] = None,
    targets: Optional[Union[str, Sequence[str]]] = None,
) -> list[str]:
    """Parse query and/or targets into a deduplicated list of prompt strings."""
    raw_items: list[str] = []

    if targets is not None:
        if isinstance(targets, str):
            raw_items.extend(extract_targets_from_text(targets))
        elif isinstance(targets, Sequence):
            for item in targets:
                if isinstance(item, str):
                    raw_items.extend(extract_targets_from_text(item))
                elif item is not None:
                    text = " ".join(str(item).split())
                    if text:
                        raw_items.append(text)
        else:
            raise ValueError("targets must be a string or a sequence of strings")

    if query is not None:
        raw_items.extend(extract_targets_from_text(str(query)))

    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        key = normalize_label(item) or item.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def match_target_label(label: str, targets: Sequence[str]) -> Optional[str]:
    """Return the best matching requested target for a detected label, or None."""
    if not targets:
        return None
    norm_label = normalize_label(label)
    if not norm_label:
        return None

    for target in targets:
        if norm_label == normalize_label(target):
            return target

    label_tokens = set(norm_label.split())
    best_target: Optional[str] = None
    best_overlap = 0
    for target in targets:
        norm_target = normalize_label(target)
        if not norm_target:
            continue
        if norm_target in norm_label or norm_label in norm_target:
            overlap = len(set(norm_target.split()) & label_tokens) + 1
            if overlap > best_overlap:
                best_overlap = overlap
                best_target = target
            continue
        target_tokens = set(norm_target.split())
        overlap = len(label_tokens & target_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_target = target
    return best_target


def compute_spatial_indicator(
    bounding_box: dict,
    image_width: int,
    image_height: int,
) -> dict:
    """Compute normalized coordinates, center, relative direction, and area ratio."""
    w = max(float(image_width), 1.0)
    h = max(float(image_height), 1.0)

    x1 = max(0.0, min(w, float(bounding_box.get("x1", 0.0))))
    y1 = max(0.0, min(h, float(bounding_box.get("y1", 0.0))))
    x2 = max(x1, min(w, float(bounding_box.get("x2", x1))))
    y2 = max(y1, min(h, float(bounding_box.get("y2", y1))))

    nx1, ny1, nx2, ny2 = x1 / w, y1 / h, x2 / w, y2 / h
    cx = (nx1 + nx2) / 2.0
    cy = (ny1 + ny2) / 2.0
    area_ratio = max(0.0, min(1.0, (nx2 - nx1) * (ny2 - ny1)))

    if cx < 1.0 / 3.0:
        horiz = "left"
    elif cx > 2.0 / 3.0:
        horiz = "right"
    else:
        horiz = "center"

    if cy < 1.0 / 3.0:
        vert = "top"
    elif cy > 2.0 / 3.0:
        vert = "bottom"
    else:
        vert = "center"

    if horiz == "center" and vert == "center":
        direction = "center"
    elif vert == "center":
        direction = horiz
    elif horiz == "center":
        direction = vert
    else:
        direction = f"{vert}-{horiz}"

    return {
        "normalized_box": {
            "x1": round(nx1, 4),
            "y1": round(ny1, 4),
            "x2": round(nx2, 4),
            "y2": round(ny2, 4),
        },
        "center": {
            "x": round(cx, 4),
            "y": round(cy, 4),
        },
        "horizontal_position": horiz,
        "vertical_position": vert,
        "direction": direction,
        "area_ratio": round(area_ratio, 4),
    }


def annotate_spatial_and_targets(
    detections: list[dict],
    image_width: int,
    image_height: int,
    targets: Sequence[str] = (),
) -> tuple[list[dict], Optional[bool], list[dict]]:
    """Attach spatial metadata and target match summaries to detections."""
    target_list = list(targets)
    annotated: list[dict] = []
    matched_by_target: dict[str, list[dict]] = {t: [] for t in target_list}

    for item in detections:
        enriched = dict(item)
        enriched["spatial"] = compute_spatial_indicator(
            enriched.get("bounding_box", {}),
            image_width,
            image_height,
        )
        matched = match_target_label(enriched.get("label", ""), target_list)
        if target_list:
            enriched["is_target_match"] = matched is not None
            enriched["matched_target"] = matched
            if matched is not None:
                matched_by_target[matched].append(enriched)
        else:
            enriched.setdefault("is_target_match", None)
            enriched.setdefault("matched_target", None)
        annotated.append(enriched)

    if not target_list:
        return annotated, None, []

    target_results: list[dict] = []
    any_found = False
    for target in target_list:
        matches = matched_by_target[target]
        if not matches:
            target_results.append({
                "target": target,
                "found": False,
                "count": 0,
                "best_confidence": None,
                "best_bounding_box": None,
                "best_spatial": None,
            })
            continue
        any_found = True
        best = max(matches, key=lambda d: float(d.get("confidence") or 0.0))
        entry = {
            "target": target,
            "found": True,
            "count": len(matches),
            "best_confidence": best.get("confidence"),
            "best_bounding_box": best.get("bounding_box"),
            "best_spatial": best.get("spatial"),
        }
        target_results.append(entry)

    return annotated, any_found, target_results


def summarize_scene(detections: list[dict]) -> dict:
    """Summarize localized detections into object counts and a human-readable string."""
    if not detections:
        return {
            "total_objects": 0,
            "objects": [],
            "description": "No objects were confidently localized by the enabled models.",
        }
    counts = Counter(x["label"] for x in detections)
    summary = ", ".join(f"{n} {label}" for label, n in counts.items())
    return {
        "total_objects": len(detections),
        "objects": list(counts),
        "description": f"Detected {summary}.",
    }
