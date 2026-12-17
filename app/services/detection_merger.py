import re
from collections.abc import Sequence


def normalize_label(label: str) -> str:
    label = re.sub(r"[_-]+", " ", str(label).lower())
    label = re.sub(r"[^a-z0-9 ]+", "", label)
    return " ".join(label.split())


def box_area(box: dict) -> float:
    return max(0.0, box["x2"] - box["x1"]) * max(0.0, box["y2"] - box["y1"])


def box_intersection(a: dict, b: dict) -> float:
    aa, bb = a["bounding_box"], b["bounding_box"]
    x1, y1 = max(aa["x1"], bb["x1"]), max(aa["y1"], bb["y1"])
    x2, y2 = min(aa["x2"], bb["x2"]), min(aa["y2"], bb["y2"])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_iou(a: dict, b: dict) -> float:
    inter = box_intersection(a, b)
    area_a = box_area(a["bounding_box"])
    area_b = box_area(b["bounding_box"])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def _labels_related(label_a: str, label_b: str) -> bool:
    if label_a == label_b:
        return True
    if label_a in label_b or label_b in label_a:
        return True
    tokens_a = set(label_a.split())
    tokens_b = set(label_b.split())
    return bool(tokens_a and tokens_b and (tokens_a <= tokens_b or tokens_b <= tokens_a))


def filter_candidate_labels(
    candidates: Sequence[str],
    broad_candidates: Sequence[str] = (),
    *,
    max_words: int = 5,
    max_candidates: int = 25,
) -> list[str]:
    """Keep concise lowercase noun-phrase candidates, prioritizing model proposals."""
    cleaned: list[str] = []
    seen: set[str] = set()

    for raw in candidates:
        norm = " ".join(str(raw).strip().lower().split())
        if not norm or len(norm.split()) > max_words:
            continue
        if norm not in seen:
            seen.add(norm)
            cleaned.append(norm)

    for raw in broad_candidates:
        norm = " ".join(str(raw).strip().lower().split())
        if not norm or norm in seen:
            continue
        seen.add(norm)
        cleaned.append(norm)

    return cleaned[:max(1, max_candidates)]


def chunk_prompts(labels: Sequence[str], max_chars: int = 850) -> list[list[str]]:
    """Split candidate labels into prompt chunks that fit Grounding DINO's 256-token limit."""
    chunks: list[list[str]] = []
    current: list[str] = []
    current_len = 0

    for raw in labels:
        label = " ".join(str(raw).strip().lower().split())
        if not label:
            continue
        addition = len(label) + 2  # ". "
        if current and current_len + addition > max_chars:
            chunks.append(current)
            current = [label]
            current_len = addition
        else:
            current.append(label)
            current_len += addition

    if current:
        chunks.append(current)
    return chunks


def _fuse_cluster_box(cluster: list[dict]) -> dict:
    """Average box coordinates across detections in a WBF cluster weighted by confidence."""
    weighted_items = [
        (d, float(d["confidence"]))
        for d in cluster
        if isinstance(d.get("confidence"), (int, float)) and float(d["confidence"]) > 0.0
    ]
    if not weighted_items:
        return dict(cluster[0]["bounding_box"])
    w_sum = sum(w for _, w in weighted_items)
    return {
        coord: round(sum(float(d["bounding_box"][coord]) * w for d, w in weighted_items) / w_sum, 3)
        for coord in ("x1", "y1", "x2", "y2")
    }


def deduplicate(
    detections: list[dict],
    iou_threshold: float = 0.65,
    cross_label_iou_threshold: float = 0.85,
) -> list[dict]:
    """Merge detections via Weighted Boxes Fusion (same-label) and cross-label containment deduplication."""
    ordered = sorted(
        detections,
        key=lambda x: (
            1 if x.get("confidence") is not None else 0,
            x.get("confidence") if x.get("confidence") is not None else 0.0,
        ),
        reverse=True,
    )
    kept: list[dict] = []
    clusters: list[list[dict]] = []
    for item in ordered:
        item["label"] = normalize_label(item.get("label", "unknown")) or "unknown"
        duplicate = False
        for idx, old in enumerate(kept):
            iou = box_iou(item, old)
            if item["label"] == old["label"] and iou >= iou_threshold:
                clusters[idx].append(item)
                old["bounding_box"] = _fuse_cluster_box(clusters[idx])
                duplicate = True
                break
            if iou >= cross_label_iou_threshold and _labels_related(item["label"], old["label"]):
                duplicate = True
                break
            # Collapse a near-identical contained sub-box only when labels are related.
            item_area = box_area(item["bounding_box"])
            old_area = box_area(old["bounding_box"])
            if item_area > 0 and old_area > 0 and _labels_related(item["label"], old["label"]):
                inter = box_intersection(item, old)
                smaller = min(item_area, old_area)
                if (inter / smaller) >= 0.92 and (smaller / max(item_area, old_area)) >= 0.70:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(item)
            clusters.append([item])
    return kept
