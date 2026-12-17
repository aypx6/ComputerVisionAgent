const CLASS_PALETTE = [
  { hex: "#2dd4bf", fill: "rgba(45, 212, 191, 0.09)", soft: "rgba(45, 212, 191, 0.28)" },  // teal
  { hex: "#38bdf8", fill: "rgba(56, 189, 248, 0.09)", soft: "rgba(56, 189, 248, 0.28)" },  // sky
  { hex: "#a78bfa", fill: "rgba(167, 139, 250, 0.09)", soft: "rgba(167, 139, 250, 0.28)" }, // violet
  { hex: "#4ade80", fill: "rgba(74, 222, 128, 0.09)", soft: "rgba(74, 222, 128, 0.28)" },  // green
  { hex: "#fb7185", fill: "rgba(251, 113, 133, 0.09)", soft: "rgba(251, 113, 133, 0.28)" }, // rose
  { hex: "#22d3ee", fill: "rgba(34, 211, 238, 0.09)", soft: "rgba(34, 211, 238, 0.28)" },  // cyan
  { hex: "#c084fc", fill: "rgba(192, 132, 252, 0.09)", soft: "rgba(192, 132, 252, 0.28)" }, // purple
  { hex: "#a3e635", fill: "rgba(163, 230, 53, 0.09)", soft: "rgba(163, 230, 53, 0.28)" },  // lime
];

const TARGET_COLOR = {
  hex: "#f59e0b",
  fill: "rgba(245, 158, 11, 0.14)",
  soft: "rgba(245, 158, 11, 0.36)",
};

export function getDetectionColor(label, isHighlighted = false) {
  if (isHighlighted) return TARGET_COLOR;
  const norm = String(label || "").trim().toLowerCase();
  let hash = 0;
  for (let i = 0; i < norm.length; i++) {
    hash = (hash * 31 + norm.charCodeAt(i)) >>> 0;
  }
  return CLASS_PALETTE[hash % CLASS_PALETTE.length];
}

function mirrorDirection(direction) {
  if (!direction) return "";
  return String(direction)
    .replace(/\bleft\b/gi, "__LEFT__")
    .replace(/\bright\b/gi, "left")
    .replace(/__LEFT__/g, "right");
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const radius = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

function drawCornerBrackets(ctx, x1, y1, x2, y2, len) {
  ctx.beginPath();
  ctx.moveTo(x1, y1 + len);
  ctx.lineTo(x1, y1);
  ctx.lineTo(x1 + len, y1);

  ctx.moveTo(x2 - len, y1);
  ctx.lineTo(x2, y1);
  ctx.lineTo(x2, y1 + len);

  ctx.moveTo(x1, y2 - len);
  ctx.lineTo(x1, y2);
  ctx.lineTo(x1 + len, y2);

  ctx.moveTo(x2 - len, y2);
  ctx.lineTo(x2, y2);
  ctx.lineTo(x2, y2 - len);
  ctx.stroke();
}

function drawTargetReticle(ctx, cx, cy, color) {
  ctx.save();
  ctx.strokeStyle = "rgba(7, 9, 15, 0.85)";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(cx, cy, 8, 0, Math.PI * 2);
  ctx.stroke();

  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(cx, cy, 8, 0, Math.PI * 2);
  ctx.moveTo(cx - 12, cy);
  ctx.lineTo(cx - 5, cy);
  ctx.moveTo(cx + 5, cy);
  ctx.lineTo(cx + 12, cy);
  ctx.moveTo(cx, cy - 12);
  ctx.lineTo(cx, cy - 5);
  ctx.moveTo(cx, cy + 5);
  ctx.lineTo(cx, cy + 12);
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(cx, cy, 2.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function rectsOverlap(a, b) {
  return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
}

function placeLabelRect(x1, y1, x2, y2, tagW, tagH, width, height, placedTags) {
  const candidates = [
    { x: x1, y: y1 - tagH - 6, dir: -1 },
    { x: x1 + 6, y: y1 + 6, dir: 1 },
    { x: x1, y: y2 + 6, dir: 1 },
    { x: x2 - tagW, y: y1 - tagH - 6, dir: -1 },
  ];

  for (const cand of candidates) {
    const clampedX = Math.max(6, Math.min(width - tagW - 6, cand.x));
    const clampedY = Math.max(6, Math.min(height - tagH - 6, cand.y));
    const rect = { x: clampedX, y: clampedY, w: tagW, h: tagH };
    if (!placedTags.some((p) => rectsOverlap(rect, p))) {
      return rect;
    }
  }

  const base = {
    x: Math.max(6, Math.min(width - tagW - 6, x1)),
    y: Math.max(6, Math.min(height - tagH - 6, y1 - tagH - 6 >= 6 ? y1 - tagH - 6 : y2 + 6)),
    w: tagW,
    h: tagH,
  };
  const step = base.y <= y1 ? -1 : 1;
  for (let attempt = 0; attempt < 6; attempt++) {
    if (!placedTags.some((p) => rectsOverlap(base, p))) break;
    const nextY = base.y + step * (tagH + 5);
    if (nextY >= 6 && nextY + tagH <= height - 6) base.y = nextY;
  }
  return base;
}

export function scaleDetectionBoxes(width, height, data, mirrorX = false) {
  if (!data || !Array.isArray(data.detections)) return [];
  const info = data.image_info || {};
  const srcW = Number(info.original_width) || width;
  const srcH = Number(info.original_height) || height;
  const scaleX = width / srcW;
  const scaleY = height / srcH;

  return data.detections
    .map((d, idx) => {
      const b = d.bounding_box;
      if (!b) return null;
      const rawX1 = Math.max(0, Math.min(width, b.x1 * scaleX));
      const rawX2 = Math.max(0, Math.min(width, b.x2 * scaleX));
      const y1 = Math.max(0, Math.min(height, b.y1 * scaleY));
      const y2 = Math.max(0, Math.min(height, b.y2 * scaleY));
      const x1 = mirrorX ? width - rawX2 : rawX1;
      const x2 = mirrorX ? width - rawX1 : rawX2;
      return {
        d,
        idx,
        x1,
        y1,
        x2,
        y2,
        w: Math.max(4, x2 - x1),
        h: Math.max(4, y2 - y1),
      };
    })
    .filter(Boolean);
}

export function drawDetectionsOverlay(ctx, width, height, data, options = {}) {
  if (options.clear !== false) {
    ctx.clearRect(0, 0, width, height);
  }
  if (!data || !Array.isArray(data.detections)) return;

  const mirrorX = Boolean(options.mirrorX);
  const selectedIndices = options.selectedIndices instanceof Set ? options.selectedIndices : new Set();
  const selectedLabels = options.selectedLabels instanceof Set ? options.selectedLabels : new Set();
  const hoveredIndex = typeof options.hoveredIndex === "number" ? options.hoveredIndex : -1;
  const hasExplicitSelection = selectedIndices.size > 0 || selectedLabels.size > 0;
  const showAll = Boolean(options.showAll);
  const hasPromptTargets = Array.isArray(data.targets) && data.targets.length > 0;

  const allScaled = scaleDetectionBoxes(width, height, data, mirrorX);

  let items = allScaled;
  if (hasExplicitSelection) {
    items = allScaled.filter(({ d, idx }) => {
      const normLabel = String(d.label || "").trim().toLowerCase();
      return selectedIndices.has(idx) || selectedLabels.has(normLabel);
    });
  } else if (hasPromptTargets && !showAll) {
    const matched = allScaled.filter(({ d }) => Boolean(d.is_target_match));
    items = matched;
  }

  // Subtle spotlight dimming around focused/targeted objects so they pop immediately
  const spotlightItems = items.filter(({ d, idx }) => {
    const normLabel = String(d.label || "").trim().toLowerCase();
    return (
      idx === hoveredIndex ||
      selectedIndices.has(idx) ||
      selectedLabels.has(normLabel) ||
      (hasPromptTargets && Boolean(d.is_target_match))
    );
  });

  if (spotlightItems.length > 0 && (hasExplicitSelection || hasPromptTargets || hoveredIndex >= 0)) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, width, height);
    for (const s of spotlightItems) {
      const pad = 3;
      const rx = Math.max(0, s.x1 - pad);
      const ry = Math.max(0, s.y1 - pad);
      const rw = Math.min(width - rx, s.w + pad * 2);
      const rh = Math.min(height - ry, s.h + pad * 2);
      ctx.rect(rx, ry, rw, rh);
    }
    ctx.fillStyle = "rgba(5, 7, 12, 0.34)";
    ctx.fill("evenodd");
    ctx.restore();
  }

  if (!items.length && hasPromptTargets && !hasExplicitSelection) {
    ctx.save();
    const banner = `Searching · ${data.targets.join(", ")}`;
    const fs = Math.max(11, Math.min(13, Math.round(width / 54)));
    ctx.font = `600 ${fs}px Inter, system-ui, sans-serif`;
    const bw = Math.min(width - 24, ctx.measureText(banner).width + 22);
    const bh = fs + 14;
    drawRoundedRect(ctx, 12, 12, bw, bh, 8);
    ctx.fillStyle = "rgba(13, 18, 29, 0.88)";
    ctx.fill();
    ctx.strokeStyle = "rgba(245, 158, 11, 0.65)";
    ctx.lineWidth = 1.25;
    ctx.stroke();
    ctx.fillStyle = "#fcd34d";
    ctx.textBaseline = "middle";
    ctx.fillText(banner, 23, 12 + bh / 2 + 0.5, bw - 22);
    ctx.restore();
    return;
  }

  // Draw smaller or focused boxes later so they render crisply on top
  const sorted = [...items].sort((a, b) => {
    const aFocus = a.idx === hoveredIndex || Boolean(a.d.is_target_match);
    const bFocus = b.idx === hoveredIndex || Boolean(b.d.is_target_match);
    if (aFocus !== bFocus) return aFocus ? 1 : -1;
    return b.w * b.h - a.w * a.h;
  });

  const placedTags = [];
  const fs = Math.max(11, Math.min(14, Math.round(width / 52)));
  ctx.font = `600 ${fs}px Inter, system-ui, sans-serif`;

  for (const item of sorted) {
    const { d, idx, x1, y1, x2, y2, w: boxW, h: boxH } = item;
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    const normLabel = String(d.label || "").trim().toLowerCase();
    const isSelected = selectedIndices.has(idx) || selectedLabels.has(normLabel);
    const isHovered = idx === hoveredIndex;
    const isPromptMatch = Boolean(d.is_target_match);
    const isTarget = isPromptMatch || isSelected || isHovered;
    const palette = getDetectionColor(d.label, isTarget);

    const trackPart = d.tracking_id != null ? ` #${d.tracking_id}` : "";
    const confValue = d.confidence == null ? null : Math.max(0, Math.min(1, Number(d.confidence)));
    const confPart = confValue == null ? "" : ` ${(confValue * 100).toFixed(0)}%`;
    const dirText =
      isTarget && d.spatial?.direction
        ? mirrorX
          ? mirrorDirection(d.spatial.direction)
          : d.spatial.direction
        : "";
    const labelText = `${d.label}${trackPart}${confPart}${dirText ? ` · ${dirText}` : ""}`;

    const padX = 9;
    const padY = 5;
    const tw = ctx.measureText(labelText).width;
    const tagW = Math.min(width - 12, tw + padX * 2 + 6);
    const tagH = fs + padY * 2 + (confValue != null ? 2 : 0);
    const tagRect = placeLabelRect(x1, y1, x2, y2, tagW, tagH, width, height, placedTags);
    placedTags.push(tagRect);

    ctx.save();
    const radius = Math.min(10, boxW * 0.12, boxH * 0.12);
    drawRoundedRect(ctx, x1, y1, boxW, boxH, radius);
    ctx.fillStyle = palette.fill;
    ctx.fill();

    // Subtle dark backing halo ensures readability on bright or white surfaces
    ctx.strokeStyle = "rgba(7, 9, 15, 0.78)";
    ctx.lineWidth = isTarget ? 4.2 : 3.0;
    ctx.stroke();

    ctx.strokeStyle = isTarget ? palette.hex : palette.soft;
    ctx.lineWidth = isTarget ? 2.0 : 1.4;
    ctx.stroke();

    // Crisp L-shaped corner brackets on every box
    const cornerLen = Math.max(8, Math.min(22, Math.min(boxW, boxH) * 0.24));
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(7, 9, 15, 0.85)";
    ctx.lineWidth = isTarget ? 5.2 : 3.8;
    drawCornerBrackets(ctx, x1, y1, x2, y2, cornerLen);
    ctx.strokeStyle = palette.hex;
    ctx.lineWidth = isTarget ? 2.8 : 2.0;
    drawCornerBrackets(ctx, x1, y1, x2, y2, cornerLen);

    if (isTarget) {
      drawTargetReticle(ctx, cx, cy, palette.hex);
    }

    // Label pill
    drawRoundedRect(ctx, tagRect.x, tagRect.y, tagRect.w, tagRect.h, 7);
    ctx.fillStyle = isTarget ? "rgba(18, 14, 7, 0.94)" : "rgba(10, 15, 28, 0.90)";
    ctx.fill();
    ctx.strokeStyle = palette.hex;
    ctx.lineWidth = isTarget ? 1.6 : 1.25;
    ctx.stroke();

    // Colored left accent tab inside pill
    drawRoundedRect(ctx, tagRect.x + 2, tagRect.y + 3, 3.5, tagRect.h - 6, 2);
    ctx.fillStyle = palette.hex;
    ctx.fill();

    // Confidence micro-bar along bottom edge of pill
    if (confValue != null) {
      const barPad = 8;
      const barMaxW = Math.max(8, tagRect.w - barPad * 2);
      const barY = tagRect.y + tagRect.h - 3.5;
      ctx.fillStyle = "rgba(148, 163, 184, 0.25)";
      ctx.fillRect(tagRect.x + barPad, barY, barMaxW, 2);
      ctx.fillStyle = palette.hex;
      ctx.fillRect(tagRect.x + barPad, barY, Math.max(3, barMaxW * confValue), 2);
    }

    ctx.fillStyle = isTarget ? "#fef3c7" : "#f1f5f9";
    ctx.textBaseline = "middle";
    ctx.fillText(
      labelText,
      tagRect.x + padX + 3,
      tagRect.y + (tagRect.h - (confValue != null ? 2 : 0)) / 2,
      tagRect.w - padX * 2 - 4
    );
    ctx.restore();
  }
}
