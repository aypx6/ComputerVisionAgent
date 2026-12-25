const CLASS_PALETTE = [
  { hex: "#2dd4bf", fill: "rgba(45, 212, 191, 0.10)", border: "rgba(45, 212, 191, 0.48)" },  // teal
  { hex: "#38bdf8", fill: "rgba(56, 189, 248, 0.10)", border: "rgba(56, 189, 248, 0.48)" },  // sky
  { hex: "#a78bfa", fill: "rgba(167, 139, 250, 0.10)", border: "rgba(167, 139, 250, 0.48)" }, // violet
  { hex: "#4ade80", fill: "rgba(74, 222, 128, 0.10)", border: "rgba(74, 222, 128, 0.48)" },  // green
  { hex: "#fb7185", fill: "rgba(251, 113, 133, 0.10)", border: "rgba(251, 113, 133, 0.48)" }, // rose
  { hex: "#22d3ee", fill: "rgba(34, 211, 238, 0.10)", border: "rgba(34, 211, 238, 0.48)" },  // cyan
  { hex: "#c084fc", fill: "rgba(192, 132, 252, 0.10)", border: "rgba(192, 132, 252, 0.48)" }, // purple
  { hex: "#a3e635", fill: "rgba(163, 230, 53, 0.10)", border: "rgba(163, 230, 53, 0.48)" },  // lime
];

const TARGET_COLOR = {
  hex: "#f59e0b",
  fill: "rgba(245, 158, 11, 0.14)",
  border: "rgba(245, 158, 11, 0.85)",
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

export function syncHiDpiCanvas(canvas, cssWidth, cssHeight) {
  const w = Math.max(1, Math.round(cssWidth || 0));
  const h = Math.max(1, Math.round(cssHeight || 0));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const backingW = Math.round(w * dpr);
  const backingH = Math.round(h * dpr);
  if (canvas.width !== backingW || canvas.height !== backingH) {
    canvas.width = backingW;
    canvas.height = backingH;
  }
  return { width: w, height: h, dpr };
}

function mirrorDirection(direction) {
  if (!direction) return "";
  return String(direction)
    .replace(/\bleft\b/gi, "__LEFT__")
    .replace(/\bright\b/gi, "left")
    .replace(/__LEFT__/g, "right");
}

function drawRoundedRectPath(ctx, x, y, w, h, r) {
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

function appendRoundedSubpath(ctx, x, y, w, h, r) {
  const radius = Math.max(0, Math.min(r, w / 2, h / 2));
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
  ctx.arc(cx, cy, 7, 0, Math.PI * 2);
  ctx.stroke();

  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, 7, 0, Math.PI * 2);
  ctx.moveTo(cx - 11, cy);
  ctx.lineTo(cx - 4.5, cy);
  ctx.moveTo(cx + 4.5, cy);
  ctx.lineTo(cx + 11, cy);
  ctx.moveTo(cx, cy - 11);
  ctx.lineTo(cx, cy - 4.5);
  ctx.moveTo(cx, cy + 4.5);
  ctx.lineTo(cx, cy + 11);
  ctx.stroke();

  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(cx, cy, 2.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function rectsOverlap(a, b, gap = 3) {
  return (
    a.x < b.x + b.w + gap &&
    a.x + a.w + gap > b.x &&
    a.y < b.y + b.h + gap &&
    a.y + a.h + gap > b.y
  );
}

function placeLabelRect(x1, y1, x2, y2, tagW, tagH, width, height, placedTags) {
  const candidates = [
    { x: x1, y: y1 - tagH - 6 },
    { x: x1 + 6, y: y1 + 6 },
    { x: x1, y: y2 + 6 },
    { x: x2 - tagW, y: y1 - tagH - 6 },
    { x: x2 - tagW, y: y2 + 6 },
    { x: x2 + 6, y: y1 },
    { x: x1 - tagW - 6, y: y1 },
    { x: x1 + 6, y: y2 - tagH - 6 },
  ];

  const maxX = Math.max(6, width - tagW - 6);
  const maxY = Math.max(6, height - tagH - 6);

  for (const cand of candidates) {
    const clampedX = Math.max(6, Math.min(maxX, cand.x));
    const clampedY = Math.max(6, Math.min(maxY, cand.y));
    const rect = { x: clampedX, y: clampedY, w: tagW, h: tagH };
    if (!placedTags.some((p) => rectsOverlap(rect, p))) {
      return rect;
    }
  }

  const base = {
    x: Math.max(6, Math.min(maxX, x1)),
    y: Math.max(6, Math.min(maxY, y1 - tagH - 6 >= 6 ? y1 - tagH - 6 : y2 + 6)),
    w: tagW,
    h: tagH,
  };
  const primaryDir = base.y <= y1 ? -1 : 1;
  for (let step = 1; step <= 8; step++) {
    for (const dir of [primaryDir, -primaryDir]) {
      const nextY = base.y + dir * step * (tagH + 4);
      if (nextY < 6 || nextY > maxY) continue;
      const cand = { ...base, y: nextY };
      if (!placedTags.some((p) => rectsOverlap(cand, p))) {
        return cand;
      }
    }
  }
  return base;
}

function closestBoxPoint(rect, x1, y1, x2, y2) {
  const rx = rect.x + rect.w / 2;
  const ry = rect.y + rect.h / 2;
  const bx = Math.max(x1, Math.min(x2, rx));
  const by = Math.max(y1, Math.min(y2, ry));
  const px = Math.max(rect.x, Math.min(rect.x + rect.w, bx));
  const py = Math.max(rect.y, Math.min(rect.y + rect.h, by));
  const dist = Math.hypot(bx - px, by - py);
  return { px, py, bx, by, dist };
}

export function scaleDetectionBoxes(width, height, data, mirrorX = false) {
  if (!data || !Array.isArray(data.detections)) return [];
  const info = data.image_info || {};
  const srcW = Number(info.original_width) || width;
  const srcH = Number(info.original_height) || height;
  const scaleX = width / Math.max(1, srcW);
  const scaleY = height / Math.max(1, srcH);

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

export function hitTestDetection(cssX, cssY, cssWidth, cssHeight, data, options = {}) {
  if (!data?.detections?.length || !cssWidth || !cssHeight) return -1;
  const boxes = scaleDetectionBoxes(cssWidth, cssHeight, data, Boolean(options.mirrorX));
  const hits = boxes
    .filter((b) => cssX >= b.x1 && cssX <= b.x2 && cssY >= b.y1 && cssY <= b.y2)
    .sort((a, b) => a.w * a.h - b.w * b.h);
  return hits.length ? hits[0].idx : -1;
}

export function interpolateDetections(currentDets, targetDets, alpha = 0.36) {
  if (!Array.isArray(targetDets) || !targetDets.length) {
    return { detections: [], settled: true };
  }
  if (!Array.isArray(currentDets) || !currentDets.length) {
    return {
      detections: targetDets.map((d) => ({ ...d, bounding_box: { ...d.bounding_box } })),
      settled: true,
    };
  }

  const usedPrev = new Set();
  const byTrack = new Map();
  currentDets.forEach((p, idx) => {
    if (p.tracking_id != null) byTrack.set(p.tracking_id, { p, idx });
  });

  let maxDelta = 0;
  const next = targetDets.map((t) => {
    let match = null;
    let matchIdx = -1;
    if (t.tracking_id != null && byTrack.has(t.tracking_id)) {
      const entry = byTrack.get(t.tracking_id);
      if (!usedPrev.has(entry.idx)) {
        match = entry.p;
        matchIdx = entry.idx;
      }
    }
    if (!match && t.bounding_box) {
      const tb = t.bounding_box;
      const tcx = (tb.x1 + tb.x2) / 2;
      const tcy = (tb.y1 + tb.y2) / 2;
      const tNorm = String(t.label || "").trim().toLowerCase();
      let bestDist = 90;
      currentDets.forEach((p, idx) => {
        if (usedPrev.has(idx) || !p.bounding_box) return;
        if (String(p.label || "").trim().toLowerCase() !== tNorm) return;
        const pcx = (p.bounding_box.x1 + p.bounding_box.x2) / 2;
        const pcy = (p.bounding_box.y1 + p.bounding_box.y2) / 2;
        const dist = Math.hypot(tcx - pcx, tcy - pcy);
        if (dist < bestDist) {
          bestDist = dist;
          match = p;
          matchIdx = idx;
        }
      });
    }

    if (!match || !match.bounding_box || !t.bounding_box) {
      return { ...t, bounding_box: { ...t.bounding_box } };
    }
    usedPrev.add(matchIdx);
    const pb = match.bounding_box;
    const tb = t.bounding_box;
    const blended = {};
    for (const k of ["x1", "y1", "x2", "y2"]) {
      const diff = Number(tb[k]) - Number(pb[k]);
      maxDelta = Math.max(maxDelta, Math.abs(diff));
      blended[k] = Math.abs(diff) < 0.35 ? Number(tb[k]) : Number(pb[k]) + diff * alpha;
    }
    return { ...t, bounding_box: blended };
  });

  return { detections: next, settled: maxDelta < 0.45 };
}

export function drawDetectionsOverlay(ctx, width, height, data, options = {}) {
  const dpr = Number(options.dpr) || 1;
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (options.clear !== false) {
    ctx.clearRect(0, 0, width, height);
  }

  const overlayMode = options.overlayMode || "full";
  if (overlayMode === "off" || !data || !Array.isArray(data.detections)) {
    ctx.restore();
    return;
  }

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
    items = allScaled.filter(({ d }) => Boolean(d.is_target_match));
  }

  // Spotlight dimming around focused, hovered, or matched target objects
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
      const r = Math.min(10, rw * 0.12, rh * 0.12);
      appendRoundedSubpath(ctx, rx, ry, rw, rh, r);
    }
    ctx.fillStyle = "rgba(5, 7, 13, 0.40)";
    ctx.fill("evenodd");
    ctx.restore();
  }

  if (!items.length && hasPromptTargets && !hasExplicitSelection) {
    ctx.save();
    const banner = `Searching · ${data.targets.join(", ")}`;
    const fs = Math.max(11, Math.min(13, Math.round(width / 46)));
    ctx.font = `600 ${fs}px Inter, system-ui, sans-serif`;
    const bw = Math.min(width - 24, ctx.measureText(banner).width + 24);
    const bh = fs + 14;
    drawRoundedRectPath(ctx, 12, 12, bw, bh, 8);
    ctx.fillStyle = "rgba(10, 15, 28, 0.90)";
    ctx.fill();
    ctx.strokeStyle = "rgba(245, 158, 11, 0.72)";
    ctx.lineWidth = 1.25;
    ctx.stroke();
    ctx.fillStyle = "#fcd34d";
    ctx.textBaseline = "middle";
    ctx.fillText(banner, 24, 12 + bh / 2 + 0.5, bw - 24);
    ctx.restore();
    ctx.restore();
    return;
  }

  // Draw large background boxes first, smaller/focused boxes last
  const sorted = [...items].sort((a, b) => {
    const aFocus = a.idx === hoveredIndex || Boolean(a.d.is_target_match);
    const bFocus = b.idx === hoveredIndex || Boolean(b.d.is_target_match);
    if (aFocus !== bFocus) return aFocus ? 1 : -1;
    return b.w * b.h - a.w * a.h;
  });

  const placedTags = [];
  const fs = Math.max(11, Math.min(13, Math.round(width / 54)));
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

    ctx.save();
    const radius = Math.min(10, boxW * 0.12, boxH * 0.12);
    drawRoundedRectPath(ctx, x1, y1, boxW, boxH, radius);
    ctx.fillStyle = palette.fill;
    ctx.fill();

    // Dual-stroke halo keeps borders crisp on both dark scenes and bright white backgrounds
    ctx.strokeStyle = "rgba(5, 7, 13, 0.72)";
    ctx.lineWidth = isTarget ? 3.8 : 2.6;
    ctx.stroke();

    ctx.strokeStyle = isTarget ? palette.hex : palette.border;
    ctx.lineWidth = isTarget ? 1.8 : 1.25;
    ctx.stroke();

    // L-shaped corner brackets
    const cornerLen = Math.max(7, Math.min(20, Math.min(boxW, boxH) * 0.24));
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(5, 7, 13, 0.85)";
    ctx.lineWidth = isTarget ? 4.8 : 3.4;
    drawCornerBrackets(ctx, x1, y1, x2, y2, cornerLen);
    ctx.strokeStyle = palette.hex;
    ctx.lineWidth = isTarget ? 2.5 : 1.85;
    drawCornerBrackets(ctx, x1, y1, x2, y2, cornerLen);

    if (isTarget && boxW >= 28 && boxH >= 28) {
      drawTargetReticle(ctx, cx, cy, palette.hex);
    }

    const showLabel = overlayMode === "full" || isTarget;
    if (showLabel) {
      const trackPart = d.tracking_id != null ? ` #${d.tracking_id}` : "";
      const confValue = d.confidence == null ? null : Math.max(0, Math.min(1, Number(d.confidence)));
      const confPart = confValue == null ? "" : ` ${Math.round(confValue * 100)}%`;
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

      // Draw subtle leader line back to box perimeter when collision-nudge shifted the tag
      const link = closestBoxPoint(tagRect, x1, y1, x2, y2);
      if (link.dist > 10) {
        ctx.save();
        ctx.strokeStyle = palette.hex;
        ctx.globalAlpha = 0.72;
        ctx.lineWidth = 1.25;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(link.px, link.py);
        ctx.lineTo(link.bx, link.by);
        ctx.stroke();
        ctx.restore();
      }

      drawRoundedRectPath(ctx, tagRect.x, tagRect.y, tagRect.w, tagRect.h, 7);
      ctx.fillStyle = isTarget ? "rgba(22, 16, 7, 0.94)" : "rgba(10, 15, 28, 0.90)";
      ctx.fill();
      ctx.strokeStyle = palette.hex;
      ctx.lineWidth = isTarget ? 1.5 : 1.15;
      ctx.stroke();

      drawRoundedRectPath(ctx, tagRect.x + 2, tagRect.y + 3, 3, tagRect.h - 6, 1.5);
      ctx.fillStyle = palette.hex;
      ctx.fill();

      if (confValue != null) {
        const barPad = 8;
        const barMaxW = Math.max(8, tagRect.w - barPad * 2);
        const barY = tagRect.y + tagRect.h - 3.5;
        ctx.fillStyle = "rgba(148, 163, 184, 0.25)";
        ctx.fillRect(tagRect.x + barPad, barY, barMaxW, 2);
        ctx.fillStyle = palette.hex;
        ctx.fillRect(tagRect.x + barPad, barY, Math.max(3, barMaxW * confValue), 2);
      }

      ctx.fillStyle = isTarget ? "#fef3c7" : "#f8fafc";
      ctx.textBaseline = "middle";
      ctx.fillText(
        labelText,
        tagRect.x + padX + 2,
        tagRect.y + (tagRect.h - (confValue != null ? 2 : 0)) / 2,
        tagRect.w - padX * 2 - 4
      );
    }

    ctx.restore();
  }

  ctx.restore();
}
