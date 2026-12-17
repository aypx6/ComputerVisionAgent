"""Draw object pointer lines, anchor dots, and clean tag pills."""

import cv2


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def draw_detections(image, detections, targets=None):
    """Return a copy of image with pointer lines, anchor dots, and label tags drawn."""
    output = image.copy()
    height, width = output.shape[:2]
    any_target_match = False
    placed_tags: list[tuple[int, int, int, int]] = []

    for item in detections:
        box = item["bounding_box"]
        x1 = max(0, min(int(round(box["x1"])), width - 1))
        y1 = max(0, min(int(round(box["y1"])), height - 1))
        x2 = max(0, min(int(round(box["x2"])), width - 1))
        y2 = max(0, min(int(round(box["y2"])), height - 1))

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        label = item["label"]
        confidence = item.get("confidence")
        tracking_id = item.get("tracking_id")
        is_target = bool(item.get("is_target_match"))

        # Florence-2 region proposals do not expose calibrated detection scores.
        text = f"{label} {float(confidence):.2f}" if confidence is not None else str(label)
        if is_target:
            any_target_match = True
            direction = (item.get("spatial") or {}).get("direction")
            text = text + (f" ({direction})" if direction else "")
        if tracking_id is not None:
            text += f" ID:{tracking_id}"

        color = (0, 200, 255) if is_target else (34, 197, 94)

        font_scale = max(0.45, min(0.7, width / 950.0))
        thickness = 2 if width >= 480 else 1
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        pad_x = 8
        pad_y = 6
        tag_w = min(max(24, width - 12), tw + pad_x * 2)
        tag_h = th + baseline + pad_y * 2

        go_left = cx > int(width * 0.58)
        go_down = cy < int(height * 0.25)
        step_x = max(18, int(round(width * 0.05)))
        step_y = max(18, int(round(height * 0.06)))

        tag_x = (cx - step_x - tag_w) if go_left else (cx + step_x)
        tag_y = (cy + step_y) if go_down else (cy - step_y - tag_h)
        tag_x = max(4, min(width - tag_w - 4, tag_x))
        tag_y = max(4, min(height - tag_h - 4, tag_y))

        nudge_dir = 1 if go_down else -1
        for attempt in range(6):
            cand = (tag_x, tag_y, tag_w, tag_h)
            if not any(_boxes_overlap(cand, prev) for prev in placed_tags):
                break
            next_y = tag_y + nudge_dir * (tag_h + 6)
            if 4 <= next_y <= height - tag_h - 4:
                tag_y = next_y
            else:
                alt_y = tag_y - nudge_dir * (attempt + 1) * (tag_h + 6)
                if 4 <= alt_y <= height - tag_h - 4:
                    tag_y = alt_y
        placed_tags.append((tag_x, tag_y, tag_w, tag_h))

        tag_mid_y = tag_y + tag_h // 2
        anchor_edge_x = (tag_x + tag_w) if (tag_x + tag_w // 2) < cx else tag_x
        elbow_offset = max(6, int(round(width * 0.018)))
        elbow_x = (
            min(cx, anchor_edge_x + elbow_offset)
            if anchor_edge_x < cx
            else max(cx, anchor_edge_x - elbow_offset)
        )

        # Leader line with subtle dark backing for legibility.
        cv2.line(output, (cx, cy), (elbow_x, tag_mid_y), (15, 23, 42), 4, cv2.LINE_AA)
        cv2.line(output, (elbow_x, tag_mid_y), (anchor_edge_x, tag_mid_y), (15, 23, 42), 4, cv2.LINE_AA)
        cv2.line(output, (cx, cy), (elbow_x, tag_mid_y), color, 2, cv2.LINE_AA)
        cv2.line(output, (elbow_x, tag_mid_y), (anchor_edge_x, tag_mid_y), color, 2, cv2.LINE_AA)

        dot_r = 5 if is_target else 4
        if is_target:
            cv2.circle(output, (cx, cy), dot_r + 4, color, 2, cv2.LINE_AA)
        cv2.circle(output, (cx, cy), dot_r, color, -1, cv2.LINE_AA)
        cv2.circle(output, (cx, cy), dot_r, (15, 23, 42), 1, cv2.LINE_AA)

        bg_color = color if is_target else (20, 27, 45)
        txt_color = (10, 15, 25) if is_target else (248, 250, 252)
        cv2.rectangle(output, (tag_x, tag_y), (tag_x + tag_w, tag_y + tag_h), bg_color, -1)
        cv2.rectangle(output, (tag_x, tag_y), (tag_x + tag_w, tag_y + tag_h), color, 2)
        cv2.putText(
            output,
            text,
            (tag_x + pad_x, tag_y + pad_y + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            txt_color,
            thickness,
            cv2.LINE_AA,
        )

    if targets and not any_target_match:
        banner = "Target not found: " + ", ".join(str(t) for t in targets)
        (tw, th), baseline = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(output, (8, 8), (min(width - 1, 16 + tw), min(height - 1, 16 + th + baseline)), (20, 27, 45), -1)
        cv2.putText(
            output,
            banner,
            (12, min(height - 4, 12 + th)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )

    return output
