"""Render clean color-coded bounding boxes, corner brackets, and collision-free pills."""

import cv2

# BGR equivalents of the frontend CLASS_PALETTE for consistent styling.
_CLASS_PALETTE_BGR = [
    (191, 212, 45),   # teal
    (248, 189, 56),   # sky
    (250, 139, 167),  # violet
    (128, 222, 74),   # green
    (133, 113, 251),  # rose
    (238, 211, 34),   # cyan
    (252, 132, 192),  # purple
    (53, 230, 163),   # lime
]
_TARGET_BGR = (11, 158, 245)  # amber #f59e0b
_DARK_INK = (12, 16, 26)


def _class_color(label: str, is_target: bool) -> tuple[int, int, int]:
    if is_target:
        return _TARGET_BGR
    norm = " ".join(str(label or "").strip().lower().split())
    h = 0
    for ch in norm:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return _CLASS_PALETTE_BGR[h % len(_CLASS_PALETTE_BGR)]


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def _place_tag(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    tag_w: int,
    tag_h: int,
    width: int,
    height: int,
    placed_tags: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    candidates = [
        (x1, y1 - tag_h - 6),
        (x1 + 4, y1 + 4),
        (x1, y2 + 6),
        (x2 - tag_w, y1 - tag_h - 6),
        (x2 - tag_w, y2 + 6),
        (x2 + 6, y1),
        (x1 - tag_w - 6, y1),
        (x1 + 4, y2 - tag_h - 4),
    ]
    max_x = max(4, width - tag_w - 4)
    max_y = max(4, height - tag_h - 4)
    for cx, cy in candidates:
        rx = max(4, min(max_x, cx))
        ry = max(4, min(max_y, cy))
        rect = (rx, ry, tag_w, tag_h)
        if not any(_boxes_overlap(rect, prev) for prev in placed_tags):
            return rect

    rx = max(4, min(max_x, x1))
    ry = max(4, min(max_y, y1 - tag_h - 6 if y1 - tag_h - 6 >= 4 else y2 + 6))
    primary = -1 if ry <= y1 else 1
    for step in range(1, 8):
        for direction in (primary, -primary):
            nxt = ry + direction * step * (tag_h + 4)
            if 4 <= nxt <= max_y:
                rect = (rx, nxt, tag_w, tag_h)
                if not any(_boxes_overlap(rect, prev) for prev in placed_tags):
                    return rect
    return (rx, ry, tag_w, tag_h)


def _draw_corner_brackets(img, x1: int, y1: int, x2: int, y2: int, length: int, color, thickness: int):
    segs = [
        ((x1, y1 + length), (x1, y1), (x1 + length, y1)),
        ((x2 - length, y1), (x2, y1), (x2, y1 + length)),
        ((x1, y2 - length), (x1, y2), (x1 + length, y2)),
        ((x2 - length, y2), (x2, y2), (x2, y2 - length)),
    ]
    for p1, corner, p2 in segs:
        cv2.line(img, p1, corner, color, thickness, cv2.LINE_AA)
        cv2.line(img, corner, p2, color, thickness, cv2.LINE_AA)


def draw_detections(image, detections, targets=None):
    """Return a copy of image with tinted boxes, corner brackets, and clean label pills."""
    output = image.copy()
    height, width = output.shape[:2]
    if width < 2 or height < 2:
        return output

    overlay = output.copy()
    parsed_boxes = []
    any_target_match = False

    # First pass: soft translucent interior tints blended cleanly in one addWeighted call.
    for item in detections:
        box = item.get("bounding_box") or {}
        x1 = max(0, min(int(round(box.get("x1", 0))), width - 2))
        y1 = max(0, min(int(round(box.get("y1", 0))), height - 2))
        x2 = max(x1 + 1, min(int(round(box.get("x2", x1 + 1))), width - 1))
        y2 = max(y1 + 1, min(int(round(box.get("y2", y1 + 1))), height - 1))
        is_target = bool(item.get("is_target_match"))
        if is_target:
            any_target_match = True
        color = _class_color(str(item.get("label", "")), is_target)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        parsed_boxes.append((item, x1, y1, x2, y2, is_target, color))

    if parsed_boxes:
        alpha = 0.14 if any_target_match else 0.10
        output = cv2.addWeighted(overlay, alpha, output, 1.0 - alpha, 0.0)

    placed_tags: list[tuple[int, int, int, int]] = []
    font_scale = max(0.42, min(1.35, width / 960.0))
    font_thick = max(1, min(3, int(round(width / 640.0))))
    line_unit = max(1, min(3, int(round(width / 900.0))))

    # Second pass: crisp dark-backed frames, corner brackets, reticles, and label pills.
    for item, x1, y1, x2, y2, is_target, color in parsed_boxes:
        box_w, box_h = max(2, x2 - x1), max(2, y2 - y1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        cv2.rectangle(output, (x1, y1), (x2, y2), _DARK_INK, (3 if is_target else 2) * line_unit, cv2.LINE_AA)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, (2 if is_target else 1) * line_unit, cv2.LINE_AA)

        corner_len = max(4, min(48, int(min(box_w, box_h) * 0.24)))
        _draw_corner_brackets(output, x1, y1, x2, y2, corner_len, _DARK_INK, (4 if is_target else 3) * line_unit)
        _draw_corner_brackets(output, x1, y1, x2, y2, corner_len, color, 2 * line_unit)

        if is_target and box_w >= 28 and box_h >= 28:
            ret_r = 6 * line_unit
            cv2.circle(output, (cx, cy), ret_r, _DARK_INK, 2 * line_unit, cv2.LINE_AA)
            cv2.circle(output, (cx, cy), ret_r, color, line_unit, cv2.LINE_AA)
            cv2.circle(output, (cx, cy), max(2, 2 * line_unit), color, -1, cv2.LINE_AA)

        label = str(item.get("label", ""))
        confidence = item.get("confidence")
        tracking_id = item.get("tracking_id")
        parts = [label]
        if tracking_id is not None:
            parts.append(f"#{tracking_id}")
        if confidence is not None:
            parts.append(f"{int(round(float(confidence) * 100))}%")
        if is_target:
            direction = (item.get("spatial") or {}).get("direction")
            if direction:
                parts.append(str(direction))
        text = " | ".join(parts)

        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        pad_x = max(7, int(round(8 * font_scale / 0.55)))
        pad_y = max(4, int(round(5 * font_scale / 0.55)))
        tag_w = min(max(20, width - 8), tw + pad_x * 2 + 6)
        tag_h = min(max(16, height - 8), th + baseline + pad_y * 2 + (3 if confidence is not None else 0))

        tx, ty, tw_box, th_box = _place_tag(x1, y1, x2, y2, tag_w, tag_h, width, height, placed_tags)
        placed_tags.append((tx, ty, tw_box, th_box))

        # Draw leader line if collision avoidance pushed the tag away from the box
        rcx, rcy = tx + tw_box // 2, ty + th_box // 2
        bx = max(x1, min(x2, rcx))
        by = max(y1, min(y2, rcy))
        px = max(tx, min(tx + tw_box, bx))
        py = max(ty, min(ty + th_box, by))
        if ((bx - px) ** 2 + (by - py) ** 2) > 100:
            cv2.line(output, (px, py), (bx, by), color, max(1, line_unit), cv2.LINE_AA)

        pill_bg = (14, 18, 30) if not is_target else (24, 18, 8)
        cv2.rectangle(output, (tx, ty), (tx + tw_box, ty + th_box), pill_bg, -1)
        cv2.rectangle(output, (tx, ty), (tx + tw_box, ty + th_box), color, max(1, line_unit), cv2.LINE_AA)
        cv2.rectangle(output, (tx + 1, ty + 2), (min(tx + tw_box - 1, tx + 3 + line_unit), ty + th_box - 2), color, -1)

        if confidence is not None and th_box > 10 and tw_box > 16:
            conf_clamped = max(0.0, min(1.0, float(confidence)))
            bar_x1 = tx + 7
            bar_x2 = max(bar_x1 + 4, tx + tw_box - 6)
            bar_y = ty + th_box - max(3, line_unit + 1)
            cv2.line(output, (bar_x1, bar_y), (bar_x2, bar_y), (55, 65, 81), max(2, line_unit))
            fill_x2 = bar_x1 + max(2, int(round((bar_x2 - bar_x1) * conf_clamped)))
            cv2.line(output, (bar_x1, bar_y), (min(bar_x2, fill_x2), bar_y), color, max(2, line_unit))

        text_color = (224, 247, 255) if is_target else (248, 250, 252)
        cv2.putText(
            output,
            text,
            (tx + pad_x + 2, min(ty + th_box - 4, ty + pad_y + th)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            font_thick,
            cv2.LINE_AA,
        )

    if targets and not any_target_match:
        banner = "Target not localized: " + ", ".join(str(t) for t in targets)
        (tw, th), baseline = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        bx2 = min(width - 4, 24 + tw)
        by2 = min(height - 4, 20 + th + baseline)
        cv2.rectangle(output, (8, 8), (bx2, by2), (16, 20, 34), -1)
        cv2.rectangle(output, (8, 8), (bx2, by2), _TARGET_BGR, 1, cv2.LINE_AA)
        cv2.putText(
            output,
            banner,
            (15, min(by2 - 4, 15 + th)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (170, 225, 255),
            1,
            cv2.LINE_AA,
        )

    return output
